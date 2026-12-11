import asyncio
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from adaptive_ai.environments.rabbit_survival import RabbitSurvivalConfig, RabbitSurvivalEnv
from adaptive_ai.environments.rabbit_survival.actions import Action
from adaptive_ai.environments.rabbit_survival.config import BrainConfig
from adaptive_ai.environments.rabbit_survival.run_config import read_config, write_config

ROOT = Path(__file__).resolve().parents[1]


def test_live_training_episode_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("stable_baselines3")
    fastapi = pytest.importorskip("fastapi")
    from backend.app.main import app, get_config, get_state, start_live_training
    from backend.app.schemas import TrainingRequest

    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))

    async def verify() -> None:
        async with app.router.lifespan_context(app):
            request = fastapi.Request({"type": "http", "app": app})
            previous_config = await get_config(request)
            started = await start_live_training(
                TrainingRequest(total_episodes=260, max_episode_steps=2, seed=17), request,
            )
            assert started.training_episodes == 0
            assert started.training_episode_limit == 2
            assert started.training_run is not None
            async with asyncio.timeout(60):
                latest = await get_state(request)
                while latest.status == "running":
                    await asyncio.sleep(0.05)
                    latest = await get_state(request)
            assert latest.training_error is None
            assert latest.training_episodes == 260
            assert latest.training_timesteps == 520
            assert await get_config(request) == previous_config

            run = tmp_path / started.training_run
            assert read_config(run / "config.json").max_episode_steps == 2
            assert (run / "ppo_final.zip").is_file()
            with (run / "monitor.csv").open(newline="", encoding="utf-8") as stream:
                stream.readline()
                assert [int(row["l"]) for row in csv.DictReader(stream)] == [2] * 260
            with (run / "progress.csv").open(newline="", encoding="utf-8") as stream:
                updates = list(csv.DictReader(stream))
            assert [int(row["time/total_timesteps"]) for row in updates] == [512]

    asyncio.run(verify())


def test_invalid_config_fails_at_load(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text('{"perception_radius": 1.5}', encoding="utf-8")
    with pytest.raises(ValueError, match="Perception radius"):
        read_config(config_path)
    config_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        read_config(config_path)


@pytest.mark.parametrize("changes", [
    {"n_epochs": 0}, {"gae_lambda": float("nan")}, {"clip_range": 0},
    {"vf_coef": -1}, {"max_grad_norm": float("inf")}, {"target_kl": 0},
    {"batch_size": 1}, {"n_steps": 1}, {"policy_hidden_layers": (0,)},
    {"value_hidden_layers": (1_025,)}, {"policy_hidden_layers": (32,) * 9},
    {"activation_function": "softmax"}, {"orthogonal_init": 1},
])
def test_invalid_ppo_hyperparameters_are_rejected(changes: dict[str, object]) -> None:
    from dataclasses import replace

    with pytest.raises(ValueError):
        replace(BrainConfig(), **changes)


def test_legacy_flat_config_migrates_to_separate_sections(tmp_path: Path) -> None:
    config_path = tmp_path / "legacy.json"
    config_path.write_text(
        '{"width": 6, "height": 4, "resource_density": 0.5, '
        '"regeneration_probability": 0.1, "perception_radius": 2, '
        '"metabolism": {"max_energy": 40}}',
        encoding="utf-8",
    )
    config = read_config(config_path)
    assert config.environment.width == 6
    assert config.environment.height == 4
    assert config.environment.food_spawn_rate == 0.1
    assert config.brain.perception_radius == 2
    assert config.physiology.metabolism.max_energy == 40


def test_rgb_array_is_optional_and_tracks_state() -> None:
    pytest.importorskip("matplotlib")
    env = RabbitSurvivalEnv(render_mode="rgb_array")
    assert env.render() is None
    try:
        env.reset(seed=0)
        first = env.render()
        env.step(Action.SLEEP)
        second = env.render()
        assert first is not None and second is not None
        assert first.shape == second.shape and first.shape[-1] == 3
        assert first.dtype == np.uint8 and not np.array_equal(first, second)
    finally:
        env.close()


def test_train_evaluate_and_resume(tmp_path: Path) -> None:
    sb3 = pytest.importorskip("stable_baselines3")
    pytest.importorskip("matplotlib")

    def run(script: str, *args: str | Path) -> str:
        result = subprocess.run(
            [sys.executable, str(ROOT / script), *map(str, args)],
            text=True, capture_output=True, timeout=60, check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    brain = BrainConfig(
        perception_radius=2, learning_rate=0.0002, gamma=0.98,
        n_epochs=2, gae_lambda=0.9, clip_range=0.15, ent_coef=0.03,
        vf_coef=0.7, max_grad_norm=0.8, target_kl=0.04,
        policy_hidden_layers=(48, 24), value_hidden_layers=(32,),
        activation_function="relu", orthogonal_init=False,
    )
    config = RabbitSurvivalConfig(max_episode_steps=1, brain=brain)
    source = tmp_path / "custom.json"
    write_config(source, config)
    trained = tmp_path / "trained"
    run("train.py", "--steps", "512", "--output", trained,
        "--checkpoint-every", "256", "--config", source, "--plot")
    assert read_config(trained / "config.json") == config
    assert (trained / "training.png").stat().st_size > 0
    with (trained / "progress.csv").open(newline="", encoding="utf-8") as stream:
        progress = next(csv.DictReader(stream))
        assert int(progress["time/total_timesteps"]) == 512
        assert float(progress["train/approx_kl"]) >= 0
    with (trained / "monitor.csv").open(newline="", encoding="utf-8") as stream:
        stream.readline()
        row = next(csv.DictReader(stream))
        assert int(row["l"]) == 1
        assert {"food_eaten", "move_steps", "sleep_steps"} <= row.keys()

    checkpoint = trained / "ppo_512_steps.zip"
    model = sb3.PPO.load(checkpoint, device="cpu")
    assert model._n_updates > 0
    for name in (
        "learning_rate", "gamma", "n_steps", "batch_size", "ent_coef",
        "n_epochs", "gae_lambda", "vf_coef", "max_grad_norm", "target_kl",
    ):
        assert getattr(model, name) == getattr(brain, name)
    assert model.clip_range(1) == brain.clip_range
    assert model.policy.net_arch == {"pi": [48, 24], "vf": [32]}
    assert model.policy.activation_fn.__name__ == "ReLU"
    assert model.policy.ortho_init is False
    before = checkpoint.read_bytes()
    evaluation = run("evaluate.py", checkpoint, "--episodes", "2")
    assert "4294967296" in evaluation and "4294967297" in evaluation
    assert "survival_steps=1" in evaluation
    assert checkpoint.read_bytes() == before

    resumed = tmp_path / "resumed"
    run("train.py", "--steps", "512", "--output", resumed, "--resume", checkpoint)
    assert read_config(resumed / "config.json") == config
    resumed_model = sb3.PPO.load(resumed / "ppo_final.zip", device="cpu")
    assert resumed_model.num_timesteps == 1024
    assert resumed_model.n_epochs == brain.n_epochs
    assert resumed_model.target_kl == brain.target_kl
    assert resumed_model.clip_range(1) == brain.clip_range
    assert resumed_model.policy.net_arch == {"pi": [48, 24], "vf": [32]}
