from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MetabolismConfigSchema(Schema):
    max_energy: float = Field(default=36, gt=0, le=1_000_000)
    max_fatigue: float = Field(default=12, gt=0, le=1_000_000)
    initial_energy_fraction: float = Field(default=1, gt=0, le=1)
    initial_fatigue_fraction: float = Field(default=0, ge=0, le=1)
    basal_energy_cost: float = Field(default=1, gt=0, le=1_000_000)
    sleep_energy_cost: float = Field(default=0.5, gt=0, le=1_000_000)
    awake_fatigue_gain: float = Field(default=0.75, gt=0, le=1_000_000)
    sleep_recovery: float = Field(default=5, gt=0, le=1_000_000)
    activity_fatigue_limit: float = Field(default=0.85, gt=0, le=1)


class RewardConfigSchema(Schema):
    alive: float = 0.1
    nutrition: float = 0.025
    death: float = -4
    invalid: float = -0.15


class EnvironmentConfigSchema(Schema):
    width: int = Field(default=20, ge=1, le=250)
    height: int = Field(default=20, ge=1, le=250)
    max_episode_steps: int = Field(default=200, ge=1, le=10_000)
    initial_food_density: float = Field(default=0.32, ge=0, le=1)
    food_spawn_rate: float = Field(default=0.25, ge=0, le=1)
    min_food_per_spawn: int = Field(default=1, ge=1, le=1000)
    max_food_per_spawn: int = Field(default=1, ge=1, le=1000)
    max_food: int | None = Field(default=None, ge=0, le=1_000_000)
    food_spawn_distribution: Literal["uniform"] = "uniform"

    @model_validator(mode="after")
    def check_spawn_quantities(self) -> "EnvironmentConfigSchema":
        if (
            {"min_food_per_spawn", "max_food_per_spawn"} <= self.model_fields_set
            and self.min_food_per_spawn > self.max_food_per_spawn
        ):
            raise ValueError("Minimum food per spawn cannot exceed the maximum")
        return self


class RabbitPhysiologyConfigSchema(Schema):
    inventory_capacity: int = Field(default=3, ge=0, le=1000)
    food_units_per_eat: int = Field(default=1, ge=1, le=1000)
    plant_nutrition: float = Field(default=14, ge=0, le=1_000_000)
    move_energy_cost: float = Field(default=0.75, ge=0, le=1_000_000)
    move_fatigue_gain: float = Field(default=0.75, ge=0, le=1_000_000)
    collect_energy_cost: float = Field(default=0.25, ge=0, le=1_000_000)
    collect_fatigue_gain: float = Field(default=0.25, ge=0, le=1_000_000)
    metabolism: MetabolismConfigSchema = Field(default_factory=MetabolismConfigSchema)


class BrainConfigSchema(Schema):
    perception_radius: int = Field(default=1, ge=0, le=20)
    policy_hidden_layers: Annotated[
        tuple[Annotated[int, Field(ge=1, le=1_024)], ...],
        Field(max_length=8),
    ] = (64, 64)
    value_hidden_layers: Annotated[
        tuple[Annotated[int, Field(ge=1, le=1_024)], ...],
        Field(max_length=8),
    ] = (64, 64)
    activation_function: Literal[
        "tanh", "relu", "leaky_relu", "elu", "gelu", "silu", "sigmoid", "identity",
    ] = "tanh"
    orthogonal_init: bool = True
    learning_rate: float = Field(default=3e-4, gt=0, le=1)
    gamma: float = Field(default=0.995, ge=0, le=1)
    n_steps: int = Field(default=512, ge=2, le=100_000)
    batch_size: int = Field(default=64, ge=2, le=100_000)
    ent_coef: float = Field(default=0.01, ge=0, le=1_000)
    n_epochs: int = Field(default=10, ge=1, le=1_000)
    gae_lambda: float = Field(default=0.95, ge=0, le=1)
    clip_range: float = Field(default=0.2, gt=0, le=1)
    vf_coef: float = Field(default=0.5, ge=0, le=1_000)
    max_grad_norm: float = Field(default=0.5, gt=0, le=1_000)
    target_kl: float | None = Field(default=None, gt=0, le=1)

    @model_validator(mode="after")
    def check_batch_size(self) -> "BrainConfigSchema":
        if (
            {"batch_size", "n_steps"} <= self.model_fields_set
            and self.batch_size > self.n_steps
        ):
            raise ValueError("PPO batch size cannot exceed rollout length")
        return self


class SimulationConfig(Schema):
    environment: EnvironmentConfigSchema = Field(default_factory=EnvironmentConfigSchema)
    physiology: RabbitPhysiologyConfigSchema = Field(default_factory=RabbitPhysiologyConfigSchema)
    brain: BrainConfigSchema = Field(default_factory=BrainConfigSchema)
    rewards: RewardConfigSchema = Field(default_factory=RewardConfigSchema)


class Position(Schema):
    x: int
    y: int


class WorldDimensions(Schema):
    width: int
    height: int


class ResourceSnapshot(Schema):
    kind: str
    position: Position
    quantity: int


class AgentSnapshot(Schema):
    identifier: UUID
    display_name: str = "Rabbit"
    preset_id: UUID | None = None
    policy_name: str | None = None
    policy_loaded: bool = False
    policy_error: str | None = None
    active: bool = True
    cumulative_reward: float = 0.0
    position: Position
    energy: float
    max_energy: float
    fatigue: float
    max_fatigue: float
    inventory: int
    inventory_capacity: int
    current_action: str
    perception_radius: int
    age: int
    alive: bool


class EpisodeMetric(Schema):
    episode: int
    reward: float
    survival_duration: int
    mean_survival_duration: float
    food_consumption: int
    sleeping_frequency: float


class BrainInput(Schema):
    label: str
    value: float


class BrainLayer(Schema):
    name: str
    activations: tuple[float, ...]


class BrainAction(Schema):
    name: str
    probability: float


class BrainSnapshot(Schema):
    agent_id: UUID
    policy_name: str | None
    episode: int
    simulation_step: int
    status: Literal["running", "paused"]
    inputs: tuple[BrainInput, ...]
    actor: tuple[BrainLayer, ...]
    critic: tuple[BrainLayer, ...]
    actions: tuple[BrainAction, ...]
    selected_action: int
    value: float


class BrainConnection(Schema):
    input_index: int
    weight: float


class BrainNeuron(Schema):
    agent_id: UUID
    policy_name: str | None
    episode: int
    branch: Literal["actor", "critic"]
    layer_index: int
    neuron_index: int
    bias: float | None
    strongest_inputs: tuple[BrainConnection, ...]


class SimulationSnapshot(Schema):
    dimensions: WorldDimensions
    simulation_step: int
    episode: int
    status: Literal["running", "paused"]
    execution_mode: Literal["simulation", "evaluation", "training"] = "simulation"
    speed: Literal[1, 2, 3, 5, 10, 20, 50]
    resources: tuple[ResourceSnapshot, ...]
    agents: tuple[AgentSnapshot, ...]
    cumulative_reward: float
    metrics: tuple[EpisodeMetric, ...]
    policy_name: str | None = None
    training_run: str | None = None
    training_name: str | None = None
    training_timesteps: int | None = None
    training_episodes: int | None = None
    training_episode_limit: int | None = None
    training_error: str | None = None


class StepRequest(Schema):
    action: int = Field(ge=0, le=7)
    agent_id: UUID | None = None


class ResetRequest(Schema):
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)


class SpeedRequest(Schema):
    speed: Literal[1, 2, 3, 5, 10, 20, 50]


class PolicyRequest(Schema):
    model_name: str = Field(
        min_length=1, max_length=200,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)*\.zip$",
    )


class RabbitProfile(Schema):
    schema_version: Literal[1] = 1
    identifier: UUID
    display_name: str = Field(min_length=1, max_length=80)
    physiology: RabbitPhysiologyConfigSchema = Field(default_factory=RabbitPhysiologyConfigSchema)
    brain: BrainConfigSchema = Field(default_factory=BrainConfigSchema)
    model_name: str | None = Field(default=None, min_length=1, max_length=200)

    @field_validator("display_name", mode="before")
    @classmethod
    def strip_display_name(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, value: str | None) -> str | None:
        if value is not None:
            PolicyRequest(model_name=value)
        return value


class RabbitCreateRequest(Schema):
    display_name: str = Field(default="Rabbit", min_length=1, max_length=80)
    physiology: RabbitPhysiologyConfigSchema = Field(default_factory=RabbitPhysiologyConfigSchema)
    brain: BrainConfigSchema = Field(default_factory=BrainConfigSchema)
    model_name: str | None = Field(default=None, min_length=1, max_length=200)
    preset_id: UUID | None = None

    @field_validator("display_name", mode="before")
    @classmethod
    def strip_display_name(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, value: str | None) -> str | None:
        if value is not None:
            PolicyRequest(model_name=value)
        return value


class RabbitDuplicateRequest(Schema):
    display_name: str | None = Field(default=None, min_length=1, max_length=80)

    @field_validator("display_name", mode="before")
    @classmethod
    def strip_display_name(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class RabbitRenameRequest(Schema):
    display_name: str = Field(min_length=1, max_length=80)

    @field_validator("display_name", mode="before")
    @classmethod
    def strip_display_name(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class RabbitPresetRenameRequest(Schema):
    display_name: str = Field(min_length=1, max_length=80)

    @field_validator("display_name", mode="before")
    @classmethod
    def strip_display_name(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


ParameterPresetKind = Literal["physiology", "brain"]


class PhysiologyPresetRequest(RabbitPresetRenameRequest):
    kind: Literal["physiology"]
    parameters: RabbitPhysiologyConfigSchema


class BrainPresetRequest(RabbitPresetRenameRequest):
    kind: Literal["brain"]
    parameters: BrainConfigSchema

    @model_validator(mode="after")
    def check_complete_parameters(self) -> "BrainPresetRequest":
        BrainConfigSchema.model_validate(self.parameters.model_dump())
        return self


class PhysiologyPreset(PhysiologyPresetRequest):
    schema_version: Literal[1] = 1
    identifier: UUID


class BrainPreset(BrainPresetRequest):
    schema_version: Literal[1] = 1
    identifier: UUID


ParameterPresetRequest = Annotated[
    PhysiologyPresetRequest | BrainPresetRequest, Field(discriminator="kind"),
]
ParameterPreset = Annotated[
    PhysiologyPreset | BrainPreset, Field(discriminator="kind"),
]


class PolicyCatalog(Schema):
    configured: bool
    policies: tuple[str, ...] = ()
    names: dict[str, str] = Field(default_factory=dict)


class PolicyNameRequest(PolicyRequest):
    display_name: str = Field(min_length=1, max_length=80)

    @field_validator("display_name", mode="before")
    @classmethod
    def strip_display_name(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class TrainingRequest(Schema):
    total_steps: int | None = Field(default=None, ge=512, le=5_000_000)
    total_episodes: int | None = Field(default=None, ge=1, le=10_000)
    max_episode_steps: int | None = Field(default=None, ge=1, le=10_000)
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    display_name: str | None = Field(default=None, min_length=1, max_length=80)
    rabbit_id: UUID | None = None

    @field_validator("display_name", mode="before")
    @classmethod
    def strip_display_name(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def check_budget(self) -> "TrainingRequest":
        if self.total_steps is not None and self.total_episodes is not None:
            raise ValueError("Choose either a step budget or an episode budget")
        return self


class OperationResult(Schema):
    snapshot: SimulationSnapshot
    reward: float | None = None
    terminated: bool = False
    truncated: bool = False
