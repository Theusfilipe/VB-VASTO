from math import ceil

from numpy.random import Generator

from adaptive_ai.core.agent import Position
from adaptive_ai.environments.rabbit_survival.config import RabbitSurvivalConfig
from adaptive_ai.resources.plant_fiber import PlantFiber


class World:
    def __init__(self, config: RabbitSurvivalConfig, rng: Generator) -> None:
        self.config = config
        self.rng = rng
        environment = config.environment
        self.cells: tuple[Position, ...] = tuple(
            (x, y) for y in range(environment.height) for x in range(environment.width)
        )
        self.initial_food_count = ceil(
            len(self.cells) * environment.initial_food_density
        )
        self.max_food = min(
            len(self.cells),
            environment.max_food if environment.max_food is not None else self.initial_food_count,
        )
        self.resource_target = min(self.initial_food_count, self.max_food)
        indices = rng.choice(len(self.cells), size=self.resource_target, replace=False)
        self.plants: dict[Position, PlantFiber] = {}
        for raw_index in indices:
            position = self.cells[int(raw_index)]
            self.plants[position] = self._plant(position)

    def contains(self, position: Position) -> bool:
        x, y = position
        environment = self.config.environment
        return 0 <= x < environment.width and 0 <= y < environment.height

    def _plant(self, position: Position) -> PlantFiber:
        return PlantFiber(
            nutritional_value=self.config.physiology.plant_nutrition,
            position=position,
        )

    def update_config(self, config: RabbitSurvivalConfig) -> None:
        previous_nutrition = self.config.physiology.plant_nutrition
        previous_density = self.config.environment.initial_food_density
        self.config = config
        environment = config.environment
        self.max_food = min(
            len(self.cells),
            environment.max_food if environment.max_food is not None
            else ceil(len(self.cells) * environment.initial_food_density),
        )
        self.resource_target = min(
            ceil(len(self.cells) * environment.initial_food_density),
            self.max_food,
        )
        density_changed = environment.initial_food_density != previous_density
        food_limit = self.resource_target if density_changed else self.max_food
        if len(self.plants) > food_limit:
            for position in sorted(self.plants, reverse=True)[:len(self.plants) - food_limit]:
                del self.plants[position]
        if density_changed and len(self.plants) < self.resource_target:
            self._spawn_food(self.resource_target - len(self.plants))
        if config.physiology.plant_nutrition != previous_nutrition:
            self.plants = {
                position: self._plant(position) for position in self.plants
            }

    def regenerate(self) -> None:
        environment = self.config.environment
        if (len(self.plants) >= self.max_food
                or self.rng.random() >= environment.food_spawn_rate):
            return
        spawn_count = environment.min_food_per_spawn
        if environment.min_food_per_spawn != environment.max_food_per_spawn:
            spawn_count = int(self.rng.integers(
                environment.min_food_per_spawn,
                environment.max_food_per_spawn + 1,
            ))
        self._spawn_food(spawn_count)

    def _spawn_food(self, count: int) -> None:
        empty = [cell for cell in self.cells if cell not in self.plants]
        available = min(count, self.max_food - len(self.plants), len(empty))
        if available == 1:
            position = empty[int(self.rng.integers(len(empty)))]
            self.plants[position] = self._plant(position)
        elif available > 1:
            indices = self.rng.choice(len(empty), size=available, replace=False)
            for index in indices:
                position = empty[int(index)]
                self.plants[position] = self._plant(position)
