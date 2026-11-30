import asyncio
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request

from backend.app.manager import SimulationManager
from backend.app.rabbit_presets import JsonPresetStore, PresetStorageError
from backend.app.schemas import (
    BrainConfigSchema,
    BrainPreset,
    ParameterPreset,
    ParameterPresetKind,
    ParameterPresetRequest,
    PhysiologyPreset,
    PhysiologyPresetRequest,
    RabbitPhysiologyConfigSchema,
)

router = APIRouter(prefix="/simulation/parameter-presets")


def store_for(
    request: Request, kind: ParameterPresetKind,
) -> JsonPresetStore[PhysiologyPreset | BrainPreset]:
    manager: SimulationManager = request.app.state.simulation
    return JsonPresetStore(
        manager.models_directory, f"{kind}-presets",
        PhysiologyPreset if kind == "physiology" else BrainPreset,
        "Physiology" if kind == "physiology" else "Brain",
    )


@router.get("/{kind}/defaults")
async def defaults(kind: ParameterPresetKind) -> RabbitPhysiologyConfigSchema | BrainConfigSchema:
    return RabbitPhysiologyConfigSchema() if kind == "physiology" else BrainConfigSchema()


@router.get("/{kind}", response_model=tuple[ParameterPreset, ...])
async def list_presets(kind: ParameterPresetKind, request: Request) -> tuple[ParameterPreset, ...]:
    try:
        return await asyncio.to_thread(store_for(request, kind).list)
    except PresetStorageError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


async def save_preset(
    kind: ParameterPresetKind, body: ParameterPresetRequest, request: Request,
    identifier: UUID | None = None,
) -> ParameterPreset:
    if body.kind != kind:
        raise HTTPException(status_code=422, detail="Preset kind must match its library")
    store = store_for(request, kind)
    try:
        if identifier is not None:
            await asyncio.to_thread(store.get, identifier)
        profile = (
            PhysiologyPreset(identifier=identifier or uuid4(), **body.model_dump())
            if isinstance(body, PhysiologyPresetRequest)
            else BrainPreset(identifier=identifier or uuid4(), **body.model_dump())
        )
        return await asyncio.to_thread(store.save, profile, create_only=identifier is None)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PresetStorageError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.post("/{kind}", response_model=ParameterPreset, status_code=201)
async def create_preset(
    kind: ParameterPresetKind, body: ParameterPresetRequest, request: Request,
) -> ParameterPreset:
    return await save_preset(kind, body, request)


@router.put("/{kind}/{identifier}", response_model=ParameterPreset)
async def update_preset(
    kind: ParameterPresetKind, identifier: UUID, body: ParameterPresetRequest, request: Request,
) -> ParameterPreset:
    return await save_preset(kind, body, request, identifier)


@router.delete("/{kind}/{identifier}")
async def delete_preset(
    kind: ParameterPresetKind, identifier: UUID, request: Request,
) -> dict[str, bool]:
    try:
        await asyncio.to_thread(store_for(request, kind).delete, identifier)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PresetStorageError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"deleted": True}
