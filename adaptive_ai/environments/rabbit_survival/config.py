from dataclasses import astuple, dataclass, field, replace
from math import isfinite
from typing import Literal, cast

from adaptive_ai.mechanics.metabolism import MetabolismConfig

type PolicyActivation = Literal[
    "tanh", "relu", "leaky_relu", "elu", "gelu", "silu", "sigmoid", "identity",
]

POLICY_ACTIVATIONS = frozenset({
    "tanh", "relu", "leaky_relu", "elu", "gelu", "silu", "sigmoid", "identity",
})
MAX_HIDDEN_LAYERS = 8
MAX_HIDDEN_LAYER_WIDTH = 1_024


def _normalize_hidden_layers(name: str, layers: object) -> tuple[int, ...]:
    if not isinstance(layers, (list, tuple)):
        raise ValueError(f"{name} hidden layers must be a sequence of neuron counts")
    normalized = tuple(cast(list[object] | tuple[object, ...], layers))
    if len(normalized) > MAX_HIDDEN_LAYERS:
        raise ValueError(f"{name} MLP cannot exceed {MAX_HIDDEN_LAYERS} hidden layers")
    if any(
        type(width) is not int or not 1 <= width <= MAX_HIDDEN_LAYER_WIDTH
        for width in normalized
    ):
        raise ValueError(
            f"{name} hidden-layer widths must be integers in "
            f"[1, {MAX_HIDDEN_LAYER_WIDTH}]",
        )
    return cast(tuple[int, ...], normalized)


@dataclass(frozen=True)
class EnvironmentConfig:
    width: int = 20
    height: int = 20
    max_episode_steps: int = 200
    initial_food_density: float = 0.32
    food_spawn_rate: float = 0.25
    min_food_per_spawn: int = 1
    max_food_per_spawn: int = 1
    max_food: int | None = None
    food_spawn_distribution: Literal["uniform"] = "uniform"

    def __post_init__(self) -> None:
        counts = (self.width, self.height, self.max_episode_steps,
                  self.min_food_per_spawn, self.max_food_per_spawn)
        if any(type(value) is not int for value in counts):
            raise ValueError("World dimensions, episode duration, and spawn quantities must be integers")
        if min(self.width, self.height, self.max_episode_steps) < 1:
            raise ValueError("World dimensions and episode duration must be positive")
        if max(self.width, self.height) > 250 or self.max_episode_steps > 10_000:
            raise ValueError("World dimensions cannot exceed 250 and episode duration cannot exceed 10,000")
        if self.min_food_per_spawn < 1 or self.max_food_per_spawn < self.min_food_per_spawn:
            raise ValueError("Food spawn quantities must be positive and ordered")
        if self.max_food_per_spawn > 1_000:
            raise ValueError("Food spawn quantities cannot exceed 1,000")
        if self.max_food is not None and (
            type(self.max_food) is not int or not 0 <= self.max_food <= 1_000_000
        ):
            raise ValueError("Maximum food must be an integer in [0, 1,000,000]")
        if not isfinite(self.initial_food_density) or not 0 <= self.initial_food_density <= 1:
            raise ValueError("Initial food density must be finite and in [0, 1]")
        if not isfinite(self.food_spawn_rate) or not 0 <= self.food_spawn_rate <= 1:
            raise ValueError("Food spawn rate must be finite and in [0, 1] spawns per step")
        if self.food_spawn_distribution != "uniform":
            raise ValueError("Only uniform food placement is currently supported")


@dataclass(frozen=True)
class RabbitPhysiologyConfig:
    inventory_capacity: int = 3
    food_units_per_eat: int = 1
    plant_nutrition: float = 14.0
    move_energy_cost: float = 0.75
    move_fatigue_gain: float = 0.75
    collect_energy_cost: float = 0.25
    collect_fatigue_gain: float = 0.25
    metabolism: MetabolismConfig = field(default_factory=MetabolismConfig)

    def __post_init__(self) -> None:
        if type(self.inventory_capacity) is not int or not 0 <= self.inventory_capacity <= 1_000:
            raise ValueError("Inventory capacity must be an integer in [0, 1,000]")
        if type(self.food_units_per_eat) is not int or not 1 <= self.food_units_per_eat <= 1_000:
            raise ValueError("Food units per eating action must be an integer in [1, 1,000]")
        values = (
            self.plant_nutrition, self.move_energy_cost, self.move_fatigue_gain,
            self.collect_energy_cost, self.collect_fatigue_gain,
        )
        if not all(isfinite(value) and 0 <= value <= 1_000_000 for value in values):
            raise ValueError("Nutrition, action costs, and fatigue gains must be in [0, 1,000,000]")


@dataclass(frozen=True)
class BrainConfig:
    perception_radius: int = 1
    policy_hidden_layers: tuple[int, ...] = (64, 64)
    value_hidden_layers: tuple[int, ...] = (64, 64)
    activation_function: PolicyActivation = "tanh"
    orthogonal_init: bool = True
    learning_rate: float = 3e-4
    gamma: float = 0.995
    n_steps: int = 512
    batch_size: int = 64
    ent_coef: float = 0.01
    n_epochs: int = 10
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    def __post_init__(self) -> None:
        if type(self.perception_radius) is not int or not 0 <= self.perception_radius <= 20:
            raise ValueError("Perception radius must be an integer in [0, 20]")
        object.__setattr__(
            self, "policy_hidden_layers",
            _normalize_hidden_layers("Policy", self.policy_hidden_layers),
        )
        object.__setattr__(
            self, "value_hidden_layers",
            _normalize_hidden_layers("Value", self.value_hidden_layers),
        )
        if self.activation_function not in POLICY_ACTIVATIONS:
            raise ValueError(
                "Activation function must be one of "
                f"{sorted(POLICY_ACTIVATIONS)}",
            )
        if type(self.orthogonal_init) is not bool:
            raise ValueError("Orthogonal initialization must be a boolean")
        if type(self.n_steps) is not int or not 2 <= self.n_steps <= 100_000:
            raise ValueError("PPO rollout length must be in [2, 100,000] for advantage normalization")
        if type(self.batch_size) is not int or not 2 <= self.batch_size <= min(self.n_steps, 100_000):
            raise ValueError("PPO batch size must be between 2 and the rollout length for advantage normalization")
        if type(self.n_epochs) is not int or not 1 <= self.n_epochs <= 1_000:
            raise ValueError("PPO update epochs must be an integer in [1, 1,000]")
        if not isfinite(self.learning_rate) or not 0 < self.learning_rate <= 1:
            raise ValueError("Learning rate must be finite and in (0, 1]")
        if not isfinite(self.gamma) or not 0 <= self.gamma <= 1:
            raise ValueError("Gamma must be finite and in [0, 1]")
        if not isfinite(self.ent_coef) or not 0 <= self.ent_coef <= 1_000:
            raise ValueError("Entropy coefficient must be finite and in [0, 1,000]")
        if not isfinite(self.gae_lambda) or not 0 <= self.gae_lambda <= 1:
            raise ValueError("GAE lambda must be finite and in [0, 1]")
        if not isfinite(self.clip_range) or not 0 < self.clip_range <= 1:
            raise ValueError("PPO clip range must be finite and in (0, 1]")
        if not isfinite(self.vf_coef) or not 0 <= self.vf_coef <= 1_000:
            raise ValueError("Value loss coefficient must be finite and in [0, 1,000]")
        if not isfinite(self.max_grad_norm) or not 0 < self.max_grad_norm <= 1_000:
            raise ValueError("Maximum gradient norm must be finite and in (0, 1,000]")
        if self.target_kl is not None and (
            not isfinite(self.target_kl) or not 0 < self.target_kl <= 1
        ):
            raise ValueError("Target KL must be null or finite and in (0, 1]")


@dataclass(frozen=True)
class RewardConfig:
    alive: float = 0.1
    nutrition: float = 0.025
    death: float = -4.0
    invalid: float = -0.15

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in astuple(self)):
            raise ValueError("Reward coefficients must be finite")


@dataclass(frozen=True, init=False)
class RabbitSurvivalConfig:
    environment: EnvironmentConfig
    physiology: RabbitPhysiologyConfig
    brain: BrainConfig
    rewards: RewardConfig

    def __init__(
        self,
        environment: EnvironmentConfig | None = None,
        physiology: RabbitPhysiologyConfig | None = None,
        brain: BrainConfig | None = None,
        rewards: RewardConfig | None = None,
        *,
        width: int | None = None,
        height: int | None = None,
        max_episode_steps: int | None = None,
        resource_density: float | None = None,
        regeneration_probability: float | None = None,
        perception_radius: int | None = None,
        inventory_capacity: int | None = None,
        food_units_per_eat: int | None = None,
        plant_nutrition: float | None = None,
        move_energy_cost: float | None = None,
        move_fatigue_gain: float | None = None,
        collect_energy_cost: float | None = None,
        collect_fatigue_gain: float | None = None,
        metabolism: MetabolismConfig | None = None,
    ) -> None:
        environment_values = {
            "width": width,
            "height": height,
            "max_episode_steps": max_episode_steps,
            "initial_food_density": resource_density,
            "food_spawn_rate": regeneration_probability,
        }
        physiology_values = {
            "inventory_capacity": inventory_capacity,
            "food_units_per_eat": food_units_per_eat,
            "plant_nutrition": plant_nutrition,
            "move_energy_cost": move_energy_cost,
            "move_fatigue_gain": move_fatigue_gain,
            "collect_energy_cost": collect_energy_cost,
            "collect_fatigue_gain": collect_fatigue_gain,
            "metabolism": metabolism,
        }
        brain_values = {"perception_radius": perception_radius}
        env = environment or EnvironmentConfig()
        phys = physiology or RabbitPhysiologyConfig()
        brain_config = brain or BrainConfig()
        env_updates = {key: value for key, value in environment_values.items() if value is not None}
        phys_updates = {key: value for key, value in physiology_values.items() if value is not None}
        brain_updates = {key: value for key, value in brain_values.items() if value is not None}
        if env_updates:
            env = replace(env, **env_updates)
        if phys_updates:
            phys = replace(phys, **phys_updates)
        if brain_updates:
            brain_config = replace(brain_config, **brain_updates)
        object.__setattr__(self, "environment", env)
        object.__setattr__(self, "physiology", phys)
        object.__setattr__(self, "brain", brain_config)
        object.__setattr__(self, "rewards", rewards or RewardConfig())

    @property
    def width(self) -> int:
        return self.environment.width

    @property
    def height(self) -> int:
        return self.environment.height

    @property
    def max_episode_steps(self) -> int:
        return self.environment.max_episode_steps

    @property
    def resource_density(self) -> float:
        return self.environment.initial_food_density

    @property
    def regeneration_probability(self) -> float:
        return self.environment.food_spawn_rate

    @property
    def perception_radius(self) -> int:
        return self.brain.perception_radius

    @property
    def inventory_capacity(self) -> int:
        return self.physiology.inventory_capacity

    @property
    def food_units_per_eat(self) -> int:
        return self.physiology.food_units_per_eat

    @property
    def plant_nutrition(self) -> float:
        return self.physiology.plant_nutrition

    @property
    def move_energy_cost(self) -> float:
        return self.physiology.move_energy_cost

    @property
    def move_fatigue_gain(self) -> float:
        return self.physiology.move_fatigue_gain

    @property
    def collect_energy_cost(self) -> float:
        return self.physiology.collect_energy_cost

    @property
    def collect_fatigue_gain(self) -> float:
        return self.physiology.collect_fatigue_gain

    @property
    def metabolism(self) -> MetabolismConfig:
        return self.physiology.metabolism
