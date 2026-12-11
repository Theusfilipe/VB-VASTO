import asyncio
import logging
import os
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from adaptive_ai.environments.rabbit_survival import RabbitSurvivalConfig, RabbitSurvivalEnv
from adaptive_ai.environments.rabbit_survival.config import (
    BrainConfig,
    RabbitPhysiologyConfig,
)
from adaptive_ai.environments.rabbit_survival.run_config import read_config, write_config
from adaptive_ai.mechanics.metabolism import MetabolismConfig
from gymnasium.spaces.utils import flatdim

from backend.app.population import RabbitPopulation, RabbitState
from backend.app.rabbit_presets import RabbitPresetStore
from backend.app.schemas import (
    AgentSnapshot,
    BrainNeuron,
    BrainSnapshot,
    EpisodeMetric,
    OperationResult,
    Position,
    RabbitProfile,
    RabbitPhysiologyConfigSchema,
    BrainConfigSchema,
    ResourceSnapshot,
    SimulationSnapshot,
    SpeedRequest,
    WorldDimensions,
)

logger = logging.getLogger(__name__)
SNAPSHOT_RATE = 10
SIMULATION_BASE_RATE = 2
ALLOWED_SPEEDS = (1, 2, 3, 5, 10, 20, 50)


class SimulationManager:
    """Owns one shared world and serializes every population operation."""

    def __init__(self) -> None:
        self.config = RabbitSurvivalConfig()
        self.env = RabbitSurvivalEnv(self.config)
        self.observation, _ = self.env.reset(seed=0)
        self.population = RabbitPopulation(
            self.config, self.env.np_random, self.env.world, self.env.rabbit,
        )
        self._primary.observer = self.env.observer
        self.models_directory = Path(os.getenv(
            "ADAPTIVE_AI_MODELS_DIR", str(Path(__file__).resolve().parents[2] / "runs"),
        )).expanduser().resolve()
        self.episode = 1
        self.speed: Literal[1, 2, 3, 5, 10, 20, 50] = 1
        self.running = False
        self.metrics: list[EpisodeMetric] = []
        self._lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._runner: asyncio.Task[None] | None = None
        self._closed = False
        self._training_process: subprocess.Popen[bytes] | None = None
        self._training_task: asyncio.Task[None] | None = None
        self._training_snapshot: SimulationSnapshot | None = None
        self._training_stop_file: Path | None = None

    @property
    def _primary(self) -> RabbitState:
        return next(iter(self.population.rabbits.values()))

    @property
    def policy(self) -> Any:
        return self._primary.policy

    @policy.setter
    def policy(self, value: Any) -> None:
        self._primary.policy = value

    @property
    def policy_name(self) -> str | None:
        return self._primary.policy_name

    @policy_name.setter
    def policy_name(self, value: str | None) -> None:
        self._primary.policy_name = value

    def _rabbit_config(self, state: RabbitState) -> RabbitSurvivalConfig:
        return replace(
            self.config,
            environment=self.population.environment,
            physiology=state.physiology,
            brain=state.brain,
            rewards=self.population.rewards,
        )

    def _rabbit(self, rabbit_id: UUID | None = None) -> RabbitState:
        return self._primary if rabbit_id is None else self.population.state(rabbit_id)

    async def start_runner(self) -> None:
        self._runner = asyncio.create_task(self._run(), name="simulation-runner")

    async def close(self) -> None:
        self._closed = True
        self.running = False
        self._wake.set()
        if self._runner is not None:
            await self._runner
        await self.stop_live_training()
        async with self._lock:
            await asyncio.to_thread(self.env.close)

    async def start(self) -> SimulationSnapshot:
        async with self._lock:
            self._ensure_training_stopped()
            self._training_snapshot = None
            if self.population.finished():
                await asyncio.to_thread(self._reset)
            self.running = True
            self._wake.set()
            return await asyncio.to_thread(self._snapshot)

    async def pause(self) -> SimulationSnapshot:
        async with self._lock:
            self._ensure_training_stopped()
            self._training_snapshot = None
            self.running = False
            self._wake.set()
            return await asyncio.to_thread(self._snapshot)

    async def reset(self, seed: int | None) -> SimulationSnapshot:
        async with self._lock:
            self._ensure_training_stopped()
            snapshot = await asyncio.to_thread(self._reset, seed)
            return snapshot

    async def set_speed(self, speed: int) -> SimulationSnapshot:
        if speed not in ALLOWED_SPEEDS:
            raise ValueError(f"Speed must be one of {ALLOWED_SPEEDS}")
        async with self._lock:
            self._ensure_training_stopped()
            self._training_snapshot = None
            self.speed = SpeedRequest.model_validate({"speed": speed}).speed
            self._wake.set()
            return await asyncio.to_thread(self._snapshot)

    async def step(
        self, action: int | None = None, rabbit_id: UUID | None = None,
    ) -> OperationResult:
        async with self._lock:
            self._ensure_training_stopped()
            self._training_snapshot = None
            if self.running:
                raise RuntimeError("Pause the simulation before stepping manually")
            return await asyncio.to_thread(self._advance, action, rabbit_id)

    async def snapshot(self) -> SimulationSnapshot:
        async with self._lock:
            if self._training_snapshot is not None:
                return self._training_snapshot
            return await asyncio.to_thread(self._snapshot)

    def _brain_policy(self, agent_id: UUID) -> tuple[RabbitState, Any]:
        if self._training_snapshot is not None:
            raise RuntimeError(
                "Brain inspection is unavailable in the training view; load a saved policy or return to simulation",
            )
        state = self.population.state(agent_id)
        if state.policy is None:
            raise RuntimeError("No policy is loaded for this rabbit; load a saved policy to inspect its brain")
        return state, state.policy

    async def brain_snapshot(self, agent_id: UUID) -> BrainSnapshot:
        async with self._lock:
            state, policy = self._brain_policy(agent_id)
            from backend.app.brain import inspect_brain

            return await asyncio.to_thread(
                inspect_brain,
                policy, self.population.observation(agent_id), state.observer.offsets, agent_id,
                state.policy_name, self.episode, state.rabbit.age, self.running,
            )

    async def brain_neuron(
        self, agent_id: UUID, branch: Literal["actor", "critic"], layer_index: int, neuron_index: int,
    ) -> BrainNeuron:
        async with self._lock:
            state, policy = self._brain_policy(agent_id)
            from backend.app.brain import inspect_neuron

            return await asyncio.to_thread(
                inspect_neuron, policy, branch, layer_index, neuron_index,
                agent_id, state.policy_name, self.episode,
            )

    async def configuration(self, rabbit_id: UUID | None = None) -> dict[str, Any]:
        async with self._lock:
            return asdict(self._rabbit_config(self._rabbit(rabbit_id)))

    async def update_environment(self, changes: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            self._ensure_training_stopped()
            if self._training_snapshot is not None:
                raise RuntimeError("Return to the simulation before changing the environment")
            return await asyncio.to_thread(self._update_environment, changes)

    def _update_environment(self, changes: dict[str, Any]) -> dict[str, Any]:
        environment = replace(self.population.environment, **changes)
        dimensions_changed = (
            environment.width != self.population.environment.width
            or environment.height != self.population.environment.height
        )
        if dimensions_changed:
            if self.running:
                raise RuntimeError("Pause the simulation before changing world dimensions")
            if environment.width * environment.height < len(self.population.rabbits):
                raise ValueError("World dimensions must provide one cell per active rabbit")
            self.population.environment = environment
            self.config = replace(self.config, environment=environment)
            self.env.config = self._rabbit_config(self._primary)
            self._reset()
        else:
            self.population.update_environment(changes)
            self.config = replace(self.config, environment=environment)
            self.env.config = self._rabbit_config(self._primary)
            self.env.world = self.population.world
            self.observation = self.population.observation(self._primary.rabbit.identifier)
        return asdict(self._rabbit_config(self._primary))

    async def update_physiology(
        self, changes: dict[str, Any], rabbit_id: UUID | None = None,
    ) -> dict[str, Any]:
        async with self._lock:
            self._ensure_training_stopped()
            if self._training_snapshot is not None:
                raise RuntimeError("Return to the simulation before editing the active rabbit")
            return await asyncio.to_thread(self._update_physiology, changes, rabbit_id)

    def _update_physiology(
        self, changes: dict[str, Any], rabbit_id: UUID | None = None,
    ) -> dict[str, Any]:
        state = self._rabbit(rabbit_id)
        physiology = self.population.update_physiology(state.rabbit.identifier, changes)
        if state is self._primary:
            self.config = replace(self.config, physiology=physiology)
            self.env.config = self._rabbit_config(state)
            self.observation = self.population.observation(state.rabbit.identifier)
        return asdict(self._rabbit_config(state))

    async def update_brain(
        self, changes: dict[str, Any], *, unload_policy: bool = False,
        rabbit_id: UUID | None = None,
    ) -> dict[str, Any]:
        async with self._lock:
            self._ensure_training_stopped()
            if self._training_snapshot is not None:
                raise RuntimeError("Return to the simulation before editing brain configuration")
            return await asyncio.to_thread(
                self._update_brain, changes, unload_policy, rabbit_id,
            )

    def _update_brain(
        self, changes: dict[str, Any], unload_policy: bool = False,
        rabbit_id: UUID | None = None,
    ) -> dict[str, Any]:
        state = self._rabbit(rabbit_id)
        brain = self.population.update_brain(
            state.rabbit.identifier, changes, unload_policy=unload_policy,
        )
        if state is self._primary:
            self.config = replace(self.config, brain=brain)
            self.env.config = self._rabbit_config(state)
            self.env.observer = state.observer
            self.env.observation_space = state.observer.space
            self.observation = self.population.observation(state.rabbit.identifier)
        return asdict(self._rabbit_config(state))

    def _agent_snapshot(self, state: RabbitState) -> AgentSnapshot:
        rabbit = state.rabbit
        return AgentSnapshot(
            identifier=rabbit.identifier,
            display_name=state.name,
            preset_id=state.preset_id,
            policy_name=state.policy_name,
            policy_loaded=state.policy is not None,
            policy_error=state.policy_error,
            active=not state.finished,
            position=Position(x=rabbit.position[0], y=rabbit.position[1]),
            energy=rabbit.energy,
            max_energy=rabbit.max_energy,
            fatigue=rabbit.fatigue,
            max_fatigue=rabbit.max_fatigue,
            inventory=len(rabbit.inventory),
            inventory_capacity=rabbit.inventory_capacity,
            current_action=state.current_action,
            perception_radius=state.brain.perception_radius,
            age=rabbit.age,
            alive=rabbit.alive,
            cumulative_reward=state.cumulative_reward,
        )

    async def rabbits(self) -> tuple[AgentSnapshot, ...]:
        async with self._lock:
            return tuple(self._agent_snapshot(state) for state in self.population.rabbits.values())

    async def create_rabbit(
        self, name: str, physiology: RabbitPhysiologyConfig, brain: BrainConfig,
        *, model_name: str | None = None, preset_id: UUID | None = None,
    ) -> AgentSnapshot:
        async with self._lock:
            self._ensure_training_stopped()
            if self._training_snapshot is not None:
                raise RuntimeError("Return to the simulation before adding a rabbit")
            state = self.population.create(
                name, physiology, brain, policy_name=model_name, preset_id=preset_id,
            )
            if len(self.population.rabbits) == 1:
                self.env.rabbit = state.rabbit
            identifier = state.rabbit.identifier
        if model_name is not None:
            checkpoint = self._trusted_checkpoint(model_name)
            if checkpoint is None:
                state.policy_error = f"Assigned checkpoint {model_name} was not found."
            else:
                try:
                    await self.load_policy(checkpoint, model_name, identifier)
                except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
                    state.policy_error = f"Assigned checkpoint could not be loaded: {error}"
        return self._agent_snapshot(self.population.state(identifier))

    async def duplicate_rabbit(self, rabbit_id: UUID, name: str | None = None) -> AgentSnapshot:
        async with self._lock:
            self._ensure_training_stopped()
            if self._training_snapshot is not None:
                raise RuntimeError("Return to the simulation before duplicating a rabbit")
            source = self.population.state(rabbit_id)
            state = self.population.create(
                name or f"{source.name} copy",
                source.physiology,
                source.brain,
                policy=source.policy,
                policy_name=source.policy_name,
                policy_error=source.policy_error,
                preset_id=source.preset_id,
            )
            return self._agent_snapshot(state)

    async def rename_rabbit(self, rabbit_id: UUID, name: str) -> AgentSnapshot:
        async with self._lock:
            state = self.population.state(rabbit_id)
            state.name = name
            return self._agent_snapshot(state)

    async def remove_rabbit(self, rabbit_id: UUID) -> SimulationSnapshot:
        async with self._lock:
            self._ensure_training_stopped()
            if self._training_snapshot is not None:
                raise RuntimeError("Return to the simulation before removing a rabbit")
            self.population.remove(rabbit_id)
            if rabbit_id not in self.population.rabbits:
                self.env.rabbit = self._primary.rabbit
                self.env.config = self._rabbit_config(self._primary)
                self.env.observer = self._primary.observer
                self.env.observation_space = self._primary.observer.space
                self.observation = self.population.observation(self._primary.rabbit.identifier)
            return await asyncio.to_thread(self._snapshot)

    async def save_rabbit_preset(
        self, rabbit_id: UUID, name: str | None = None,
    ) -> RabbitProfile:
        async with self._lock:
            state = self.population.state(rabbit_id)
            profile = RabbitProfile(
                identifier=uuid4(),
                display_name=name or state.name,
                physiology=RabbitPhysiologyConfigSchema.model_validate(asdict(state.physiology)),
                brain=BrainConfigSchema.model_validate(asdict(state.brain)),
                model_name=state.policy_name,
            )
        return await asyncio.to_thread(RabbitPresetStore(self.models_directory).save, profile, create_only=True)

    async def list_rabbit_presets(self) -> tuple[RabbitProfile, ...]:
        return await asyncio.to_thread(RabbitPresetStore(self.models_directory).list)

    async def rename_rabbit_preset(
        self, preset_id: UUID, name: str,
    ) -> RabbitProfile:
        store = RabbitPresetStore(self.models_directory)
        profile = await asyncio.to_thread(store.get, preset_id)
        updated = profile.model_copy(update={"display_name": name})
        return await asyncio.to_thread(store.save, updated)

    async def delete_rabbit_preset(self, preset_id: UUID) -> None:
        await asyncio.to_thread(RabbitPresetStore(self.models_directory).delete, preset_id)

    async def load_rabbit_preset(
        self, preset_id: UUID, name: str | None = None,
    ) -> AgentSnapshot:
        profile = await asyncio.to_thread(
            RabbitPresetStore(self.models_directory).get, preset_id,
        )
        physiology_values = profile.physiology.model_dump()
        physiology_values["metabolism"] = MetabolismConfig(**physiology_values["metabolism"])
        physiology = RabbitPhysiologyConfig(**physiology_values)
        brain = BrainConfig(**profile.brain.model_dump())
        state = await self._create_from_preset(profile, physiology, brain, name)
        if profile.model_name:
            model_path = self._trusted_checkpoint(profile.model_name)
            try:
                if model_path is None:
                    raise FileNotFoundError(f"Assigned checkpoint {profile.model_name} was not found")
                checkpoint_config = await asyncio.to_thread(
                    read_config, model_path.with_name("config.json"),
                )
                if checkpoint_config.brain.perception_radius != brain.perception_radius:
                    raise ValueError(
                        "Assigned checkpoint has a different perception radius; "
                        "the profile settings were preserved and no policy was loaded",
                    )
                await self.load_policy(model_path, profile.model_name, state.rabbit.identifier)
            except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
                state.policy_error = f"Assigned checkpoint could not be loaded: {error}"
                logger.warning("Rabbit preset %s has an unavailable checkpoint: %s", preset_id, error)
        return self._agent_snapshot(state)

    def _trusted_checkpoint(self, model_name: str) -> Path | None:
        root = self.models_directory.resolve()
        checkpoint = (root / model_name).resolve()
        config = checkpoint.with_name("config.json").resolve()
        if (
            not checkpoint.is_relative_to(root)
            or not config.is_relative_to(root)
            or not checkpoint.is_file()
            or not config.is_file()
        ):
            return None
        return checkpoint

    async def _create_from_preset(
        self, profile: RabbitProfile, physiology: RabbitPhysiologyConfig, brain: BrainConfig,
        name: str | None,
    ) -> RabbitState:
        async with self._lock:
            self._ensure_training_stopped()
            if self._training_snapshot is not None:
                raise RuntimeError("Return to the simulation before loading a rabbit preset")
            state = self.population.create(
                profile.display_name if name is None else name, physiology, brain,
                policy_name=profile.model_name, preset_id=profile.identifier,
            )
            return state

    async def unload_policy(self, rabbit_id: UUID | None = None) -> SimulationSnapshot:
        async with self._lock:
            self._ensure_training_stopped()
            self._unload_policy(rabbit_id)
            return await asyncio.to_thread(self._snapshot)

    def _unload_policy(self, rabbit_id: UUID | None = None) -> None:
        state = self._rabbit(rabbit_id)
        state.policy = None
        state.policy_name = None
        state.policy_error = None
        self._training_snapshot = None

    async def update_metabolism(
        self, changes: dict[str, float] | None, rabbit_id: UUID | None = None,
    ) -> MetabolismConfig:
        physiology = await self.update_physiology({
            "metabolism": asdict(MetabolismConfig()) if changes is None else changes,
        }, rabbit_id)
        return MetabolismConfig(**physiology["physiology"]["metabolism"])

    async def load_policy(
        self, model_path: Path, model_name: str, rabbit_id: UUID | None = None,
    ) -> SimulationSnapshot:
        async with self._lock:
            state = self._rabbit(rabbit_id)
            identifier = state.rabbit.identifier
            config = self._rabbit_config(state)
        candidate = await asyncio.to_thread(self._prepare_policy, model_path, config)
        candidate_env = candidate[0]
        try:
            async with self._lock:
                self._ensure_training_stopped()
                state = self.population.state(identifier)
                latest_config = self._rabbit_config(state)
                if latest_config != config:
                    await asyncio.to_thread(candidate_env.close)
                    candidate = await asyncio.to_thread(
                        self._prepare_policy, model_path, latest_config,
                    )
                    candidate_env = candidate[0]
                snapshot = await asyncio.to_thread(
                    self._install_policy, candidate[2], candidate[3],
                    model_name, identifier,
                )
                self._training_snapshot = None
                return snapshot
        finally:
            await asyncio.to_thread(candidate_env.close)

    async def start_live_training(
        self, total_steps: int | None, seed: int, models_directory: Path, *,
        total_episodes: int | None = None, max_episode_steps: int | None = None,
        display_name: str | None = None, rabbit_id: UUID | None = None,
    ) -> SimulationSnapshot:
        async with self._lock:
            self._ensure_training_stopped()
            if self.running:
                raise RuntimeError("Pause the simulation before starting live training")
            run_name = f"live-{uuid4().hex[:12]}"
            output = models_directory / run_name
            state = self._rabbit(rabbit_id)
            config = self._rabbit_config(state) if max_episode_steps is None else replace(
                self._rabbit_config(state),
                environment=replace(
                    self.population.environment,
                    max_episode_steps=max_episode_steps,
                ),
            )
            await asyncio.to_thread(output.mkdir, parents=True, exist_ok=False)
            await asyncio.to_thread(write_config, output / "config.json", config)
            if display_name is not None:
                await asyncio.to_thread(
                    (output / "training-name.txt").write_text, display_name, encoding="utf-8",
                )
            stop_file = output / "STOP"
            training_snapshot = self._snapshot().model_copy(update={
                "status": "running", "execution_mode": "training",
                "training_run": run_name, "training_name": display_name, "training_timesteps": 0,
                "training_episodes": 0, "training_episode_limit": config.max_episode_steps,
            })
            repository_root = Path(__file__).resolve().parents[2]
            budget_args = ["--episodes", str(total_episodes)] if total_episodes is not None else [
                "--steps", str(total_steps if total_steps is not None else 150_000),
            ]
            process = await asyncio.to_thread(
                subprocess.Popen,
                [
                    sys.executable, "-m", "backend.app.live_training",
                    "--output", str(output), *budget_args, "--seed", str(seed),
                    "--stop-file", str(stop_file),
                ],
                cwd=repository_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            self._training_stop_file = stop_file
            self._training_process = process
            self._training_snapshot = training_snapshot
            self._training_task = asyncio.create_task(
                self._collect_live_training(process, run_name, display_name),
                name=f"live-training-{run_name}",
            )
            return training_snapshot

    async def stop_live_training(self) -> SimulationSnapshot:
        async with self._lock:
            process = self._training_process
            task = self._training_task
            stop_file = self._training_stop_file
            if process is not None and process.poll() is None and stop_file is not None:
                await asyncio.to_thread(stop_file.touch, exist_ok=True)
        if task is not None:
            await task
        elif process is not None:
            await asyncio.to_thread(process.wait)
        return await self.snapshot()

    async def _run(self) -> None:
        next_tick = time.monotonic()
        while not self._closed:
            if not self.running:
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=0.5)
                except TimeoutError:
                    pass
                next_tick = time.monotonic()
                continue
            self._wake.clear()
            next_tick += 1 / (SIMULATION_BASE_RATE * self.speed)
            async with self._lock:
                if self.running and not self._closed:
                    try:
                        await asyncio.to_thread(self._advance)
                    except Exception:
                        logger.exception("Simulation runner paused after an error")
                        self.running = False
            try:
                await asyncio.wait_for(
                    self._wake.wait(), timeout=max(0, next_tick - time.monotonic()),
                )
            except TimeoutError:
                pass
            else:
                next_tick = time.monotonic()

    async def _collect_live_training(
        self, process: subprocess.Popen[bytes], run_name: str, display_name: str | None,
    ) -> None:
        if process.stdout is None:
            raise RuntimeError("Live training worker stdout was not captured")
        prefix = "ADAPTIVE_AI_SNAPSHOT:"
        while line := await asyncio.to_thread(process.stdout.readline):
            decoded = line.decode(errors="replace").strip()
            if decoded.startswith(prefix):
                try:
                    snapshot = SimulationSnapshot.model_validate_json(decoded[len(prefix):])
                    # Keep controls locked until the worker has exited.
                    self._training_snapshot = snapshot.model_copy(update={
                        "status": "running", "training_name": display_name,
                    })
                except ValueError:
                    logger.exception("Ignoring invalid live training snapshot")
            elif decoded:
                logger.info("Live training %s: %s", run_name, decoded)
        process.stdout.close()
        return_code = await asyncio.to_thread(process.wait)
        if return_code:
            logger.error("Live training process exited with status %d", return_code)
        if self._training_snapshot is not None:
            self._training_snapshot = self._training_snapshot.model_copy(update={
                "status": "paused",
                "training_error": (
                    f"Training worker exited with code {return_code}. Check the backend terminal."
                    if return_code else None
                ),
            })
        self._training_process = None
        self._training_task = None

    def _ensure_training_stopped(self) -> None:
        if self._training_task is not None and not self._training_task.done():
            raise RuntimeError("Stop live training before controlling the simulation")

    def _reset(self, seed: int | None = None) -> SimulationSnapshot:
        self._training_snapshot = None
        primary = self._primary
        self.observation, _ = self.env.reset(seed=seed)
        self.env.rabbit.identifier = primary.rabbit.identifier
        self.population.reset(
            self.env.np_random, self.env.world, first_rabbit=self.env.rabbit,
        )
        self.env.config = self._rabbit_config(primary)
        self.env.observer = primary.observer
        self.env.observation_space = primary.observer.space
        self.observation = self.population.observation(primary.rabbit.identifier)
        self.episode += 1
        return self._snapshot()

    def _advance(
        self, action: int | None = None, rabbit_id: UUID | None = None,
    ) -> OperationResult:
        if self.population.finished():
            raise RuntimeError("Episode has ended; reset the simulation before stepping")
        state = self._rabbit(rabbit_id)
        if action is not None and state.finished:
            raise RuntimeError("The selected rabbit has finished this episode")
        results = self.population.tick(action, state.rabbit.identifier if action is not None else None)
        for _, _, terminated, truncated, info in results:
            if terminated or truncated:
                self._record_metric(info)
        self.observation = self.population.observation(self._primary.rabbit.identifier)
        finished = all(item[2] or item[3] for item in results) and self.population.finished()
        all_terminated = self.population.finished() and all(
            not result_state.rabbit.alive for result_state, _, _, _, _ in results
        )
        all_truncated = self.population.finished() and not all_terminated
        selected = next(
            (item for item in results if item[0].rabbit.identifier == state.rabbit.identifier),
            None,
        )
        reward = None if selected is None else selected[1]
        if finished and self.running:
            self._reset()
        snapshot = self._snapshot()
        result = OperationResult(
            snapshot=snapshot, reward=reward, terminated=all_terminated,
            truncated=all_truncated,
        )
        return result

    def _record_metric(self, info: dict[str, Any]) -> None:
        duration = int(info["survival_steps"])
        previous = [metric.survival_duration for metric in self.metrics[-9:]]
        mean_duration = (sum(previous) + duration) / (len(previous) + 1)
        self.metrics.append(EpisodeMetric(
            episode=self.episode,
            reward=float(info["cumulative_reward"]),
            survival_duration=duration,
            mean_survival_duration=mean_duration,
            food_consumption=int(info["food_eaten"]),
            sleeping_frequency=float(info["sleep_steps"] / duration) if duration else 0,
        ))
        self.metrics = self.metrics[-100:]

    def _snapshot(self) -> SimulationSnapshot:
        states = tuple(self.population.rabbits.values())
        has_policy = any(state.policy is not None for state in states)
        return SimulationSnapshot(
            dimensions=WorldDimensions(
                width=self.population.environment.width,
                height=self.population.environment.height,
            ),
            episode=self.episode,
            status="running" if self.running else "paused",
            speed=self.speed,
            simulation_step=self.population.simulation_step,
            execution_mode="evaluation" if has_policy else "simulation",
            resources=tuple(
                ResourceSnapshot(
                    kind=resource.resource_type,
                    position=Position(x=x, y=y),
                    quantity=resource.quantity,
                )
                for (x, y), resource in sorted(self.population.world.plants.items())
            ),
            agents=tuple(self._agent_snapshot(state) for state in states),
            cumulative_reward=sum(state.cumulative_reward for state in states),
            metrics=tuple(self.metrics),
            policy_name=self.policy_name,
        )

    def _prepare_policy(
        self, model_path: Path, active_config: RabbitSurvivalConfig,
    ) -> tuple[RabbitSurvivalEnv, Any, Any, RabbitSurvivalConfig]:
        from stable_baselines3 import PPO

        checkpoint_config = read_config(model_path.with_name("config.json"))
        config = replace(
            active_config,
            brain=replace(
                active_config.brain,
                perception_radius=checkpoint_config.brain.perception_radius,
            ),
        )
        candidate_env = RabbitSurvivalEnv(config)
        observation, _ = candidate_env.reset(seed=0)
        try:
            model = PPO.load(model_path, device="cpu")
            if flatdim(model.observation_space) != flatdim(candidate_env.observation_space):
                raise ValueError("Policy observation space does not match its saved simulation config")
            if model.action_space != candidate_env.action_space:
                raise ValueError("Policy action space does not match this simulation")
        except Exception:
            candidate_env.close()
            raise
        return candidate_env, observation, model, config

    def _install_policy(
        self, model: Any, config: RabbitSurvivalConfig,
        model_name: str, rabbit_id: UUID,
    ) -> SimulationSnapshot:
        state = self.population.state(rabbit_id)
        if state.brain.perception_radius != config.brain.perception_radius:
            from adaptive_ai.environments.rabbit_survival.observations import LocalObservation

            state.observer = LocalObservation(config.brain.perception_radius)
        state.brain = config.brain
        state.policy = model
        state.policy_name = model_name
        state.policy_error = None
        if state is self._primary:
            self.config = replace(self.config, brain=config.brain)
            self.env.config = self._rabbit_config(state)
            self.env.observer = state.observer
            self.env.observation_space = state.observer.space
            self.observation = self.population.observation(rabbit_id)
        return self._snapshot()
