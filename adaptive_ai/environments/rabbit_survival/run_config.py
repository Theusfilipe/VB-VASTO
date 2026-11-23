import json
from dataclasses import asdict
from pathlib import Path

from adaptive_ai.environments.rabbit_survival.config import (
    BrainConfig,
    EnvironmentConfig,
    RabbitPhysiologyConfig,
    RabbitSurvivalConfig,
    RewardConfig,
)
from adaptive_ai.mechanics.metabolism import MetabolismConfig


def read_config(path: Path) -> RabbitSurvivalConfig:
    with path.open(encoding="utf-8") as stream:
        values = json.load(stream)
    if not isinstance(values, dict):
        raise ValueError("Simulation configuration must be a JSON object")
    if "environment" in values or "physiology" in values or "brain" in values:
        allowed = {"environment", "physiology", "brain", "rewards"}
        unexpected = values.keys() - allowed
        if unexpected:
            raise TypeError(f"Unexpected simulation configuration fields: {sorted(unexpected)}")
        physiology_values = values.get("physiology", {})
        if not isinstance(physiology_values, dict):
            raise ValueError("Physiology configuration must be a JSON object")
        physiology_values = physiology_values.copy()
        physiology_values["metabolism"] = MetabolismConfig(
            **physiology_values.get("metabolism", {}),
        )
        return RabbitSurvivalConfig(
            environment=EnvironmentConfig(**values.get("environment", {})),
            physiology=RabbitPhysiologyConfig(**physiology_values),
            brain=BrainConfig(**values.get("brain", {})),
            rewards=RewardConfig(**values.get("rewards", {})),
        )
    values["metabolism"] = MetabolismConfig(**values.get("metabolism", {}))
    values["rewards"] = RewardConfig(**values.get("rewards", {}))
    return RabbitSurvivalConfig(**values)


def write_config(path: Path, config: RabbitSurvivalConfig) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(asdict(config), stream, indent=2)
        stream.write("\n")
