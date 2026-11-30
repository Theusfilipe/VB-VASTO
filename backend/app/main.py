import asyncio
import importlib.util
import json
import os
import tempfile
from dataclasses import asdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware

from adaptive_ai.environments.rabbit_survival.config import (
    BrainConfig,
    EnvironmentConfig,
    RabbitPhysiologyConfig,
)
from adaptive_ai.mechanics.metabolism import MetabolismConfig
from backend.app.manager import SNAPSHOT_RATE, SimulationManager
from backend.app.parameter_presets import router as parameter_presets_router
from backend.app.schemas import (
    AgentSnapshot,
    BrainConfigSchema,
    BrainNeuron,
    BrainSnapshot,
    EnvironmentConfigSchema,
    MetabolismConfigSchema,
    OperationResult,
    PolicyCatalog,
    PolicyNameRequest,
    PolicyRequest,
    RabbitCreateRequest,
    RabbitDuplicateRequest,
    RabbitPresetRenameRequest,
    RabbitProfile,
    RabbitPhysiologyConfigSchema,
    RabbitRenameRequest,
    ResetRequest,
    SimulationConfig,
    SimulationSnapshot,
    SpeedRequest,
    StepRequest,
    TrainingRequest,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    manager = SimulationManager()
    app.state.simulation = manager
    await manager.start_runner()
    try:
        yield
    finally:
        await manager.close()


app = FastAPI(title="Adaptive AI Simulation API", version="0.1.0", lifespan=lifespan)
app.include_router(parameter_presets_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("DASHBOARD_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
    allow_credentials=False,
    allow_methods=["DELETE", "GET", "PATCH", "POST", "PUT"],
    allow_headers=["Content-Type"],
)


def manager_from(request: Request | WebSocket) -> SimulationManager:
    return request.app.state.simulation


@app.get("/simulation/state", response_model=SimulationSnapshot)
async def get_state(request: Request) -> SimulationSnapshot:
    return await manager_from(request).snapshot()


@app.get("/simulation/agents/{agent_id}/brain", response_model=BrainSnapshot)
async def get_brain(agent_id: UUID, request: Request) -> BrainSnapshot:
    try:
        return await manager_from(request).brain_snapshot(agent_id)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.get(
    "/simulation/agents/{agent_id}/brain/neurons/{branch}/{layer_index}/{neuron_index}",
    response_model=BrainNeuron,
)
async def get_brain_neuron(
    agent_id: UUID, branch: Literal["actor", "critic"], layer_index: int, neuron_index: int,
    request: Request,
) -> BrainNeuron:
    try:
        return await manager_from(request).brain_neuron(agent_id, branch, layer_index, neuron_index)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.get("/simulation/config", response_model=SimulationConfig)
async def get_config(request: Request, rabbit_id: UUID | None = None) -> SimulationConfig:
    return SimulationConfig.model_validate(
        await manager_from(request).configuration(rabbit_id),
    )


def _physiology_from_schema(schema: RabbitPhysiologyConfigSchema) -> RabbitPhysiologyConfig:
    values = schema.model_dump()
    values["metabolism"] = MetabolismConfig(**values["metabolism"])
    return RabbitPhysiologyConfig(**values)


@app.get("/simulation/rabbits", response_model=tuple[AgentSnapshot, ...])
async def list_rabbits(request: Request) -> tuple[AgentSnapshot, ...]:
    return await manager_from(request).rabbits()


@app.post("/simulation/rabbits", response_model=AgentSnapshot)
async def create_rabbit(body: RabbitCreateRequest, request: Request) -> AgentSnapshot:
    try:
        return await manager_from(request).create_rabbit(
            body.display_name,
            _physiology_from_schema(body.physiology),
            BrainConfig(**body.brain.model_dump()),
            model_name=body.model_name,
            preset_id=body.preset_id,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except (ValueError, LookupError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/simulation/rabbits/{rabbit_id}/duplicate", response_model=AgentSnapshot)
async def duplicate_rabbit(
    rabbit_id: UUID, request: Request, body: RabbitDuplicateRequest | None = None,
) -> AgentSnapshot:
    try:
        return await manager_from(request).duplicate_rabbit(
            rabbit_id, None if body is None else body.display_name,
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/simulation/rabbits/{rabbit_id}/rename", response_model=AgentSnapshot)
async def rename_rabbit(
    rabbit_id: UUID, body: RabbitRenameRequest, request: Request,
) -> AgentSnapshot:
    try:
        return await manager_from(request).rename_rabbit(rabbit_id, body.display_name)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.delete("/simulation/rabbits/{rabbit_id}", response_model=SimulationSnapshot)
async def remove_rabbit(rabbit_id: UUID, request: Request) -> SimulationSnapshot:
    try:
        return await manager_from(request).remove_rabbit(rabbit_id)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/simulation/rabbits/{rabbit_id}/save-preset", response_model=RabbitProfile)
async def save_rabbit_preset(
    rabbit_id: UUID, request: Request, body: RabbitRenameRequest | None = None,
) -> RabbitProfile:
    try:
        return await manager_from(request).save_rabbit_preset(
            rabbit_id, None if body is None else body.display_name,
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/simulation/rabbit-presets", response_model=tuple[RabbitProfile, ...])
async def list_rabbit_presets(request: Request) -> tuple[RabbitProfile, ...]:
    try:
        return await manager_from(request).list_rabbit_presets()
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/simulation/rabbit-presets/{preset_id}/load", response_model=AgentSnapshot)
async def load_rabbit_preset(
    preset_id: UUID, request: Request, body: RabbitRenameRequest | None = None,
) -> AgentSnapshot:
    try:
        return await manager_from(request).load_rabbit_preset(
            preset_id, None if body is None else body.display_name,
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/simulation/rabbit-presets/{preset_id}/rename", response_model=RabbitProfile)
async def rename_rabbit_preset(
    preset_id: UUID, body: RabbitPresetRenameRequest, request: Request,
) -> RabbitProfile:
    try:
        return await manager_from(request).rename_rabbit_preset(
            preset_id, body.display_name,
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.delete("/simulation/rabbit-presets/{preset_id}")
async def delete_rabbit_preset(preset_id: UUID, request: Request) -> dict[str, bool]:
    try:
        await manager_from(request).delete_rabbit_preset(preset_id)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"deleted": True}


@app.patch("/simulation/config/metabolism", response_model=MetabolismConfigSchema)
async def update_metabolism(
    body: MetabolismConfigSchema, request: Request, rabbit_id: UUID | None = None,
) -> MetabolismConfigSchema:
    try:
        updated = await manager_from(request).update_metabolism(
            body.model_dump(exclude_unset=True), rabbit_id,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return MetabolismConfigSchema.model_validate(updated, from_attributes=True)


@app.patch("/simulation/config/environment", response_model=SimulationConfig)
async def update_environment(
    body: EnvironmentConfigSchema, request: Request,
) -> SimulationConfig:
    try:
        updated = await manager_from(request).update_environment(
            body.model_dump(exclude_unset=True),
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return SimulationConfig.model_validate(updated)


@app.post("/simulation/config/environment/reset", response_model=SimulationConfig)
async def reset_environment(request: Request) -> SimulationConfig:
    try:
        updated = await manager_from(request).update_environment(asdict(EnvironmentConfig()))
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return SimulationConfig.model_validate(updated)


@app.patch("/simulation/config/physiology", response_model=SimulationConfig)
async def update_physiology(
    body: RabbitPhysiologyConfigSchema, request: Request, rabbit_id: UUID | None = None,
) -> SimulationConfig:
    try:
        updated = await manager_from(request).update_physiology(
            body.model_dump(exclude_unset=True), rabbit_id,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return SimulationConfig.model_validate(updated)


@app.post("/simulation/config/physiology/reset", response_model=SimulationConfig)
async def reset_physiology(request: Request, rabbit_id: UUID | None = None) -> SimulationConfig:
    try:
        updated = await manager_from(request).update_physiology(
            asdict(RabbitPhysiologyConfig()), rabbit_id,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return SimulationConfig.model_validate(updated)


@app.patch("/simulation/config/brain", response_model=SimulationConfig)
async def update_brain(
    body: BrainConfigSchema, request: Request, unload_policy: bool = False,
    rabbit_id: UUID | None = None,
) -> SimulationConfig:
    try:
        updated = await manager_from(request).update_brain(
            body.model_dump(exclude_unset=True), unload_policy=unload_policy,
            rabbit_id=rabbit_id,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return SimulationConfig.model_validate(updated)


@app.post("/simulation/config/brain/reset", response_model=SimulationConfig)
async def reset_brain(
    request: Request, unload_policy: bool = False, rabbit_id: UUID | None = None,
) -> SimulationConfig:
    try:
        updated = await manager_from(request).update_brain(
            asdict(BrainConfig()), unload_policy=unload_policy,
            rabbit_id=rabbit_id,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return SimulationConfig.model_validate(updated)


@app.post("/simulation/config/metabolism/reset", response_model=MetabolismConfigSchema)
async def reset_metabolism(
    request: Request, rabbit_id: UUID | None = None,
) -> MetabolismConfigSchema:
    try:
        defaults = await manager_from(request).update_metabolism(None, rabbit_id)
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return MetabolismConfigSchema.model_validate(defaults, from_attributes=True)


@app.post("/simulation/start", response_model=SimulationSnapshot)
async def start_simulation(request: Request) -> SimulationSnapshot:
    try:
        return await manager_from(request).start()
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/simulation/pause", response_model=SimulationSnapshot)
async def pause_simulation(request: Request) -> SimulationSnapshot:
    try:
        return await manager_from(request).pause()
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/simulation/reset", response_model=SimulationSnapshot)
async def reset_simulation(body: ResetRequest, request: Request) -> SimulationSnapshot:
    try:
        return await manager_from(request).reset(body.seed)
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/simulation/step", response_model=OperationResult)
async def step_simulation(body: StepRequest, request: Request) -> OperationResult:
    try:
        return await manager_from(request).step(body.action, body.agent_id)
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/simulation/speed", response_model=SimulationSnapshot)
async def set_speed(body: SpeedRequest, request: Request) -> SimulationSnapshot:
    try:
        return await manager_from(request).set_speed(body.speed)
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def local_policy_path(root: Path, model_name: str) -> Path | None:
    model_path = (root / model_name).resolve()
    if not model_path.is_relative_to(root) or not model_path.is_file():
        return None
    config = model_path.with_name("config.json").resolve()
    if not config.is_relative_to(root) or not config.is_file():
        return None
    return model_path


def discover_policies(root: Path) -> tuple[str, ...]:
    names = []
    for path in root.rglob("*.zip"):
        name = path.relative_to(root).as_posix()
        try:
            PolicyRequest(model_name=name)
        except ValueError:
            continue
        if local_policy_path(root, name) is not None:
            names.append(name)
    return tuple(sorted(names))


def read_policy_names(root: Path) -> dict[str, str]:
    path = root / ".policy-names.json"
    if not path.exists():
        return {}
    try:
        names = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=503, detail=f"Could not read policy names: {error}") from error
    if not isinstance(names, dict) or any(
        not isinstance(key, str) or not isinstance(value, str) or not value.strip()
        for key, value in names.items()
    ):
        raise HTTPException(status_code=503, detail="Policy names file must contain a JSON object of non-empty names")
    return names


def save_policy_name(root: Path, model_name: str, display_name: str) -> None:
    names = read_policy_names(root)
    names[model_name] = display_name
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=root, prefix=".policy-names-", suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = temporary.name
            json.dump(names, temporary, ensure_ascii=False, indent=2, sort_keys=True)
            temporary.write("\n")
        os.replace(temporary_path, root / ".policy-names.json")
    except OSError as error:
        raise HTTPException(status_code=500, detail=f"Could not save policy name: {error}") from error
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def policy_catalog_names(root: Path, policies: tuple[str, ...]) -> dict[str, str]:
    explicit_names = read_policy_names(root)
    names: dict[str, str] = {}
    run_names: dict[Path, str | None] = {}
    for policy in policies:
        if policy in explicit_names:
            names[policy] = explicit_names[policy]
            continue
        checkpoint = root / policy
        run = checkpoint.parent
        if run not in run_names:
            name_path = (run / "training-name.txt").resolve()
            if not name_path.is_relative_to(root):
                raise HTTPException(status_code=503, detail="Training name file must be inside the models directory")
            try:
                name = name_path.read_text(encoding="utf-8").strip() if name_path.exists() else None
            except (OSError, UnicodeError) as error:
                raise HTTPException(status_code=503, detail=f"Could not read training name: {error}") from error
            if name is not None and not 1 <= len(name) <= 80:
                raise HTTPException(status_code=503, detail="Training name must contain 1 to 80 characters")
            run_names[run] = name
        name = run_names[run]
        if name is not None:
            if checkpoint.name == "ppo_final.zip":
                names[policy] = name
            else:
                suffix = f" · {checkpoint.stem}"[:79]
                names[policy] = f"{name[:80 - len(suffix)]}{suffix}"
    return names


@app.get("/simulation/policies", response_model=PolicyCatalog)
async def list_policies() -> PolicyCatalog:
    models_directory = os.getenv("ADAPTIVE_AI_MODELS_DIR")
    if not models_directory:
        return PolicyCatalog(configured=False)
    root = Path(models_directory).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise HTTPException(status_code=503, detail="ADAPTIVE_AI_MODELS_DIR must be a directory")
    policies = await asyncio.to_thread(discover_policies, root)
    names = await asyncio.to_thread(policy_catalog_names, root, policies)
    return PolicyCatalog(
        configured=True,
        policies=policies,
        names=names,
    )


@app.post("/simulation/policies/name", response_model=PolicyCatalog)
async def set_policy_name(body: PolicyNameRequest) -> PolicyCatalog:
    models_directory = os.getenv("ADAPTIVE_AI_MODELS_DIR")
    if not models_directory:
        raise HTTPException(status_code=503, detail="Set ADAPTIVE_AI_MODELS_DIR to manage trusted local policies")
    root = Path(models_directory).expanduser().resolve()
    if local_policy_path(root, body.model_name) is None:
        raise HTTPException(status_code=404, detail="Policy and its config.json must be in ADAPTIVE_AI_MODELS_DIR")
    await asyncio.to_thread(save_policy_name, root, body.model_name, body.display_name)
    policies = await asyncio.to_thread(discover_policies, root)
    names = await asyncio.to_thread(policy_catalog_names, root, policies)
    return PolicyCatalog(
        configured=True,
        policies=policies,
        names=names,
    )


@app.post("/simulation/policy", response_model=SimulationSnapshot)
async def load_policy(
    body: PolicyRequest, request: Request, rabbit_id: UUID | None = None,
) -> SimulationSnapshot:
    models_directory = os.getenv("ADAPTIVE_AI_MODELS_DIR")
    if not models_directory:
        raise HTTPException(status_code=503, detail="Set ADAPTIVE_AI_MODELS_DIR to enable trusted local policies")
    root = Path(models_directory).expanduser().resolve()
    model_path = local_policy_path(root, body.model_name)
    if model_path is None:
        raise HTTPException(status_code=404, detail="Policy and its config.json must be in ADAPTIVE_AI_MODELS_DIR")
    try:
        return await manager_from(request).load_policy(
            model_path, body.model_name, rabbit_id,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ImportError as error:
        raise HTTPException(status_code=503, detail="Install the learning extra to load PPO policies") from error
    except (OSError, ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/simulation/policy/unload", response_model=SimulationSnapshot)
async def unload_policy(
    request: Request, rabbit_id: UUID | None = None,
) -> SimulationSnapshot:
    try:
        return await manager_from(request).unload_policy(rabbit_id)
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def remove_policy_checkpoint(root: Path, model_name: str) -> None:
    checkpoint = root / model_name
    try:
        resolved = local_policy_path(root, model_name)
        if resolved is None:
            raise HTTPException(status_code=404, detail="Saved policy checkpoint not found")
        if resolved != checkpoint or checkpoint.is_symlink():
            raise HTTPException(status_code=409, detail="Cannot delete a policy through a linked path")
        checkpoint.unlink()
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Saved policy checkpoint not found") from error
    except OSError as error:
        raise HTTPException(status_code=500, detail=f"Could not delete the policy checkpoint: {error}") from error


@app.post("/simulation/policies/delete", response_model=PolicyRequest)
async def delete_policy(body: PolicyRequest) -> PolicyRequest:
    models_directory = os.getenv("ADAPTIVE_AI_MODELS_DIR")
    if not models_directory:
        raise HTTPException(status_code=503, detail="Set ADAPTIVE_AI_MODELS_DIR to manage trusted local policies")
    root = Path(models_directory).expanduser().resolve()
    await asyncio.to_thread(remove_policy_checkpoint, root, body.model_name)
    return body


@app.post("/training/start", response_model=SimulationSnapshot)
async def start_live_training(body: TrainingRequest, request: Request) -> SimulationSnapshot:
    if importlib.util.find_spec("stable_baselines3") is None:
        raise HTTPException(status_code=503, detail="Install the learning extra to start PPO training")
    models_directory = os.getenv("ADAPTIVE_AI_MODELS_DIR")
    if not models_directory:
        raise HTTPException(status_code=503, detail="Set ADAPTIVE_AI_MODELS_DIR to save trusted training runs")
    root = Path(models_directory).expanduser().resolve()
    try:
        root.mkdir(parents=True, exist_ok=True)
        return await manager_from(request).start_live_training(
            body.total_steps, body.seed, root,
            total_episodes=body.total_episodes, max_episode_steps=body.max_episode_steps,
            display_name=body.display_name, rabbit_id=body.rabbit_id,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=500, detail=f"Could not start training: {error}") from error


@app.post("/training/stop", response_model=SimulationSnapshot)
async def stop_live_training(request: Request) -> SimulationSnapshot:
    return await manager_from(request).stop_live_training()


@app.websocket("/ws/simulation")
async def simulation_events(websocket: WebSocket) -> None:
    await websocket.accept()
    manager = manager_from(websocket)
    try:
        while True:
            snapshot = await manager.snapshot()
            await websocket.send_json(snapshot.model_dump(mode="json"))
            await asyncio.sleep(1 / SNAPSHOT_RATE)
    except WebSocketDisconnect:
        return
