from dataclasses import dataclass, replace
from typing import Any
from uuid import UUID

from numpy.random import Generator

from adaptive_ai.agents.rabbit import Rabbit
from adaptive_ai.environments.rabbit_survival.actions import Action, MOVES, execute
from adaptive_ai.environments.rabbit_survival.config import (
    BrainConfig,
    RabbitPhysiologyConfig,
    RabbitSurvivalConfig,
)
from adaptive_ai.environments.rabbit_survival.observations import LocalObservation
from adaptive_ai.environments.rabbit_survival.rewards import survival_reward
from adaptive_ai.environments.rabbit_survival.world import World
from adaptive_ai.mechanics.inventory import Inventory
from adaptive_ai.mechanics.metabolism import Metabolism


@dataclass
class RabbitState:
    rabbit: Rabbit
    name: str
    physiology: RabbitPhysiologyConfig
    brain: BrainConfig
    observer: LocalObservation
    policy: Any = None
    policy_name: str | None = None
    policy_error: str | None = None
    preset_id: UUID | None = None
    current_action: str = "RESET"
    cumulative_reward: float = 0.0
    food_eaten: int = 0
    move_steps: int = 0
    sleep_steps: int = 0
    finished: bool = False


class RabbitPopulation:
    """Advance independently configured rabbits against one shared resource world."""

    def __init__(
        self,
        config: RabbitSurvivalConfig,
        rng: Generator,
        world: World,
        first_rabbit: Rabbit,
    ) -> None:
        self.environment = config.environment
        self.rewards = config.rewards
        self.rng = rng
        self.world: World = world
        self.simulation_step = 0
        self.rabbits: dict[UUID, RabbitState] = {}
        self.add(
            first_rabbit,
            "Rabbit",
            config.physiology,
            config.brain,
        )

    def add(
        self,
        rabbit: Rabbit,
        name: str,
        physiology: RabbitPhysiologyConfig,
        brain: BrainConfig,
        *,
        policy: Any = None,
        policy_name: str | None = None,
        policy_error: str | None = None,
        preset_id: UUID | None = None,
    ) -> RabbitState:
        state = RabbitState(
            rabbit=rabbit,
            name=name,
            physiology=physiology,
            brain=brain,
            observer=LocalObservation(brain.perception_radius),
            policy=policy,
            policy_name=policy_name,
            policy_error=policy_error,
            preset_id=preset_id,
        )
        self.rabbits[rabbit.identifier] = state
        return state

    def create(
        self,
        name: str,
        physiology: RabbitPhysiologyConfig,
        brain: BrainConfig,
        *,
        policy: Any = None,
        policy_name: str | None = None,
        policy_error: str | None = None,
        preset_id: UUID | None = None,
    ) -> RabbitState:
        occupied = {state.rabbit.position for state in self.rabbits.values()}
        available = [cell for cell in self.world.cells if cell not in occupied]
        if not available:
            raise ValueError("There are no unoccupied world cells for another rabbit")
        position = available[int(self.rng.integers(len(available)))]
        rabbit = Rabbit(
            position,
            Metabolism(physiology.metabolism),
            Inventory(physiology.inventory_capacity),
        )
        return self.add(
            rabbit,
            name,
            physiology,
            brain,
            policy=policy,
            policy_name=policy_name,
            policy_error=policy_error,
            preset_id=preset_id,
        )

    def remove(self, rabbit_id: UUID) -> RabbitState:
        if len(self.rabbits) == 1:
            raise ValueError("The simulation must contain at least one rabbit")
        try:
            return self.rabbits.pop(rabbit_id)
        except KeyError as error:
            raise LookupError("Rabbit not found") from error

    def state(self, rabbit_id: UUID) -> RabbitState:
        try:
            return self.rabbits[rabbit_id]
        except KeyError as error:
            raise LookupError("Rabbit not found") from error

    def update_environment(self, changes: dict[str, Any]) -> None:
        self.environment = replace(self.environment, **changes)
        primary = next(iter(self.rabbits.values()))
        config = RabbitSurvivalConfig(
            environment=self.environment,
            physiology=primary.physiology,
            brain=primary.brain,
            rewards=self.rewards,
        )
        self.world.update_config(config)

    def update_physiology(
        self, rabbit_id: UUID, changes: dict[str, Any],
    ) -> RabbitPhysiologyConfig:
        state = self.state(rabbit_id)
        updates = dict(changes)
        if isinstance(updates.get("metabolism"), dict):
            updates["metabolism"] = replace(
                state.physiology.metabolism, **updates["metabolism"],
            )
        config = replace(state.physiology, **updates)
        state.physiology = config
        state.rabbit.metabolism.config = config.metabolism
        state.rabbit.metabolism.energy = min(
            state.rabbit.metabolism.energy, config.metabolism.max_energy,
        )
        state.rabbit.metabolism.fatigue = min(
            state.rabbit.metabolism.fatigue, config.metabolism.max_fatigue,
        )
        state.rabbit.inventory.set_capacity(config.inventory_capacity)
        return config

    def update_brain(
        self, rabbit_id: UUID, changes: dict[str, Any], *, unload_policy: bool = False,
    ) -> BrainConfig:
        state = self.state(rabbit_id)
        config = replace(state.brain, **changes)
        incompatible = (
            state.policy is not None
            and config.perception_radius != state.brain.perception_radius
        )
        if incompatible and not unload_policy:
            raise RuntimeError(
                "The assigned policy was trained with a perception radius of "
                f"{state.brain.perception_radius}; unload it to change the radius",
            )
        if incompatible:
            state.policy = None
            state.policy_name = None
        if config.perception_radius != state.brain.perception_radius:
            state.observer = LocalObservation(config.perception_radius)
        state.brain = config
        return config

    def reset(
        self, rng: Generator, world: World, first_rabbit: Rabbit | None = None,
    ) -> None:
        self.rng = rng
        self.world = world
        self.simulation_step = 0
        cells = list(world.cells)
        if len(self.rabbits) > len(cells):
            raise ValueError("The world does not have enough cells for the active rabbits")
        states = list(self.rabbits.values())
        if first_rabbit is not None:
            primary = states[0]
            first_rabbit.identifier = primary.rabbit.identifier
            primary.rabbit = first_rabbit
            self._reset_episode_state(primary)
            available = [cell for cell in cells if cell != first_rabbit.position]
            positions = rng.choice(len(available), size=len(states) - 1, replace=False)
            placements = [available[int(index)] for index in positions]
            states = states[1:]
        else:
            positions = rng.choice(len(cells), size=len(states), replace=False)
            placements = [cells[int(index)] for index in positions]
        for state, position in zip(states, placements, strict=True):
            identifier = state.rabbit.identifier
            state.rabbit = Rabbit(
                position,
                Metabolism(state.physiology.metabolism),
                Inventory(state.physiology.inventory_capacity),
            )
            state.rabbit.identifier = identifier
            self._reset_episode_state(state)

    @staticmethod
    def _reset_episode_state(state: RabbitState) -> None:
        state.current_action = "RESET"
        state.cumulative_reward = 0.0
        state.food_eaten = 0
        state.move_steps = 0
        state.sleep_steps = 0
        state.finished = False

    def finished(self) -> bool:
        return all(state.finished for state in self.rabbits.values())

    def observation(self, rabbit_id: UUID) -> Any:
        state = self.state(rabbit_id)
        return state.observer.observe(state.rabbit, self.world)

    def tick(
        self, manual_action: int | None = None, manual_rabbit_id: UUID | None = None,
    ) -> list[tuple[RabbitState, float, bool, bool, dict[str, Any]]]:
        active = [state for state in self.rabbits.values() if not state.finished]
        if not active:
            raise RuntimeError("All rabbits have finished; reset the simulation before stepping")
        observations = {
            state.rabbit.identifier: state.observer.observe(state.rabbit, self.world)
            for state in active
        }
        actions: dict[UUID, int] = {}
        for state in active:
            rabbit_id = state.rabbit.identifier
            if manual_action is not None and rabbit_id == manual_rabbit_id:
                actions[rabbit_id] = manual_action
            elif state.policy is not None:
                predicted, _ = state.policy.predict(
                    observations[rabbit_id], deterministic=True,
                )
                actions[rabbit_id] = int(
                    predicted.item() if hasattr(predicted, "item") else predicted,
                )
            else:
                actions[rabbit_id] = int(Action.IDLE)

        results: list[tuple[RabbitState, float, bool, bool, dict[str, Any]]] = []
        for state in active:
            rabbit = state.rabbit
            outcome = execute(
                actions[rabbit.identifier], rabbit, self.world, state.physiology,
            )
            sleeping = outcome.action == Action.SLEEP
            state.current_action = (
                outcome.action.name if outcome.action is not None else "INVALID"
            )
            if not outcome.invalid:
                state.food_eaten += outcome.food_consumed
                state.move_steps += int(outcome.action in MOVES)
                state.sleep_steps += int(sleeping)
            previous_energy = rabbit.energy
            rabbit.metabolism.advance(
                sleeping=sleeping,
                energy_cost=outcome.energy_cost,
                fatigue_gain=outcome.fatigue_gain,
                nutrition=outcome.nutrition,
            )
            rabbit.age += 1
            rabbit.alive = rabbit.energy > 0
            terminated = not rabbit.alive
            truncated = (
                not terminated and rabbit.age >= self.environment.max_episode_steps
            )
            state.finished = terminated or truncated
            reward = survival_reward(
                self.rewards,
                alive=rabbit.alive,
                energy_gained=max(0.0, rabbit.energy - previous_energy),
                invalid=outcome.invalid,
            )
            state.cumulative_reward += reward
            info: dict[str, Any] = {
                "survival_steps": rabbit.age,
                "food_eaten": state.food_eaten,
                "move_steps": state.move_steps,
                "sleep_steps": state.sleep_steps,
                "cumulative_reward": state.cumulative_reward,
                "invalid_action": outcome.invalid,
            }
            results.append((state, reward, terminated, truncated, info))
        self.world.regenerate()
        self.simulation_step += 1
        return results
