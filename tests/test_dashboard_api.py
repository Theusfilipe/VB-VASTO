import importlib.util
import time
from math import ceil
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest
from pytest import approx

from backend.app.main import app
from backend.app.schemas import PolicyRequest


def test_snapshot_controls_and_shared_websocket_state() -> None:
    with TestClient(app) as client:
        initial = client.get("/simulation/state")
        assert initial.status_code == 200
        snapshot = initial.json()
        assert snapshot["status"] == "paused"
        assert snapshot["dimensions"] == {"width": 20, "height": 20}
        assert len(snapshot["agents"]) == 1
        assert snapshot["resources"]
        assert client.get("/simulation/config").json()["physiology"]["metabolism"]["max_energy"] == 36

        for speed in (1, 2, 3, 5, 10, 20, 50):
            assert client.post("/simulation/speed", json={"speed": speed}).json()["speed"] == speed
        assert client.post("/simulation/speed", json={"speed": 4}).status_code == 422
        assert client.post("/simulation/start").json()["status"] == "running"
        assert client.post("/simulation/step", json={"action": 0}).status_code == 409
        assert client.post("/simulation/pause").json()["status"] == "paused"
        client.post("/simulation/reset", json={"seed": 12})

        step = client.post("/simulation/step", json={"action": 7})
        assert step.status_code == 200
        assert step.json()["snapshot"]["simulation_step"] == 1
        assert step.json()["reward"] is not None
        assert client.post("/simulation/step", json={"action": 8}).status_code == 422

        with client.websocket_connect("/ws/simulation") as websocket:
            observed = websocket.receive_json()
            assert observed["simulation_step"] == 1
            assert observed["agents"][0]["current_action"] == "SLEEP"
            websocket.receive_json()
            current = client.get("/simulation/state").json()
            assert current["simulation_step"] == 1

        reset = client.post("/simulation/reset", json={"seed": 42})
        assert reset.status_code == 200
        assert reset.json()["simulation_step"] == 0
        assert reset.json()["agents"][0]["position"] == client.post(
            "/simulation/reset", json={"seed": 42},
        ).json()["agents"][0]["position"]


def test_running_simulation_advances_independently_of_websocket_clients() -> None:
    with TestClient(app) as client:
        client.post("/simulation/reset", json={"seed": 9})
        client.post("/simulation/speed", json={"speed": 10})
        client.post("/simulation/start")
        first = client.get("/simulation/state").json()["simulation_step"]
        with client.websocket_connect("/ws/simulation") as websocket:
            websocket.receive_json()
            websocket.receive_json()
            later = client.get("/simulation/state").json()["simulation_step"]
            assert later > first
        paused = client.post("/simulation/pause").json()
        step = paused["simulation_step"]
        assert client.get("/simulation/state").json()["simulation_step"] == step


def test_simulation_speed_changes_step_rate() -> None:
    with TestClient(app) as client:
        client.post("/simulation/start")
        time.sleep(1.15)
        slow = client.get("/simulation/state").json()["simulation_step"]
        assert 2 <= slow <= 3

        assert client.post("/simulation/speed", json={"speed": 5}).status_code == 200
        time.sleep(0.65)
        fast = client.post("/simulation/pause").json()["simulation_step"]
        assert fast - slow >= 4


def test_episode_metrics_are_emitted_from_completed_simulation() -> None:
    with TestClient(app) as client:
        client.post("/simulation/reset", json={"seed": 3})
        for _ in range(36):
            transition = client.post("/simulation/step", json={"action": 0}).json()
        assert transition["terminated"] is True
        metric = transition["snapshot"]["metrics"][-1]
        assert metric["episode"] == transition["snapshot"]["episode"]
        assert metric["survival_duration"] == 36
        assert metric["food_consumption"] == 0
        assert metric["sleeping_frequency"] == 0
        assert metric["reward"] == approx(-0.5)


def test_snapshot_is_immutable() -> None:
    with TestClient(app) as client:
        snapshot = client.app.state.simulation
        snapshot = snapshot._snapshot()
        try:
            snapshot.status = "running"
        except Exception as error:
            assert error.__class__.__name__ == "ValidationError"
        else:
            raise AssertionError("snapshot models must be immutable")
        try:
            snapshot.agents[0].energy = 0
        except Exception as error:
            assert error.__class__.__name__ == "ValidationError"
        else:
            raise AssertionError("agent snapshots must be immutable")


def test_loading_policy_exits_completed_training_view(tmp_path, monkeypatch) -> None:
    class CandidateEnvironment:
        def close(self) -> None:
            return None

    (tmp_path / "brain.zip").touch()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))

    with TestClient(app) as client:
        manager = client.app.state.simulation
        policy = object()
        monkeypatch.setattr(
            manager, "_prepare_policy",
            lambda *_: (CandidateEnvironment(), manager.observation, policy, manager.config),
        )
        manager._training_snapshot = manager._snapshot().model_copy(update={
            "execution_mode": "training",
            "status": "paused",
        })

        loaded = client.post("/simulation/policy", json={"model_name": "brain.zip"})

        assert loaded.status_code == 200, loaded.text
        assert loaded.json()["execution_mode"] == "evaluation"
        assert client.get("/simulation/state").json()["execution_mode"] == "evaluation"
        assert manager._training_snapshot is None
        assert manager.policy is policy


def test_brain_inspector_reports_real_activations_without_changing_policy(tmp_path, monkeypatch) -> None:
    pytest.importorskip("stable_baselines3")
    import torch
    from stable_baselines3 import PPO

    from adaptive_ai.environments.rabbit_survival.run_config import write_config

    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))
    with TestClient(app) as client:
        manager = client.app.state.simulation
        model = PPO(
            "MlpPolicy", manager.env, n_steps=16, batch_size=8,
            policy_kwargs={"net_arch": {"pi": [3, 4], "vf": [5]}},
            seed=17, device="cpu",
        )
        model.save(tmp_path / "brain.zip")
        write_config(tmp_path / "config.json", manager.config)
        loaded = client.post("/simulation/policy", json={"model_name": "brain.zip"})
        assert loaded.status_code == 200, loaded.text
        agent_id = loaded.json()["agents"][0]["identifier"]
        model = manager.policy
        policy = model.policy
        observation = manager.observation.copy()
        obs_tensor, _ = policy.obs_to_tensor(observation)
        policy.set_training_mode(False)
        with torch.no_grad():
            features = policy.extract_features(obs_tensor)
            actor_first = policy.mlp_extractor.policy_net[:2](features)
            actor_second = policy.mlp_extractor.policy_net[2:](actor_first)
            critic_first = policy.mlp_extractor.value_net(features)
            logits = policy.action_net(actor_second)
            value = policy.value_net(critic_first)
            probabilities = policy.get_distribution(obs_tensor).distribution.probs
        expected_action = int(model.predict(observation, deterministic=True)[0])
        policy.set_training_mode(True)
        modes = [module.training for module in policy.modules()]
        weights = {name: tensor.clone() for name, tensor in policy.state_dict().items()}
        rng = torch.get_rng_state().clone()
        before = client.get("/simulation/state").json()

        response = client.get(f"/simulation/agents/{agent_id}/brain")
        assert response.status_code == 200, response.text
        brain = response.json()
        assert brain["agent_id"] == agent_id
        assert brain["episode"] == before["episode"]
        assert brain["simulation_step"] == before["simulation_step"]
        assert [item["value"] for item in brain["inputs"]] == approx(observation.tolist())
        assert brain["inputs"][0]["label"] == "Energy fraction"
        assert len(brain["inputs"]) == 12
        assert [len(layer["activations"]) for layer in brain["actor"]] == [3, 4, 8]
        assert [len(layer["activations"]) for layer in brain["critic"]] == [5, 1]
        assert brain["actor"][0]["activations"] == approx(actor_first[0].tolist())
        assert brain["actor"][1]["activations"] == approx(actor_second[0].tolist())
        assert brain["actor"][2]["activations"] == approx(logits[0].tolist())
        assert brain["critic"][0]["activations"] == approx(critic_first[0].tolist())
        assert brain["value"] == approx(value.item())
        assert [item["probability"] for item in brain["actions"]] == approx(probabilities[0].tolist())
        assert brain["selected_action"] == expected_action

        neuron = client.get(f"/simulation/agents/{agent_id}/brain/neurons/actor/0/1")
        assert neuron.status_code == 200, neuron.text
        neuron = neuron.json()
        assert neuron["agent_id"] == agent_id
        assert neuron["policy_name"] == brain["policy_name"]
        assert neuron["episode"] == brain["episode"]
        linear = policy.mlp_extractor.policy_net[0]
        expected_weights = linear.weight[1].detach()
        expected_indices = torch.topk(expected_weights.abs(), 5).indices.tolist()
        assert neuron["bias"] == approx(linear.bias[1].item())
        assert [item["input_index"] for item in neuron["strongest_inputs"]] == expected_indices
        assert [item["weight"] for item in neuron["strongest_inputs"]] == approx(
            expected_weights[expected_indices].tolist(),
        )
        assert client.get(f"/simulation/agents/{agent_id}/brain/neurons/critic/1/1").status_code == 404
        assert client.get(f"/simulation/agents/{agent_id}/brain/neurons/actor/-1/0").status_code == 404
        assert [module.training for module in policy.modules()] == modes
        assert all(torch.equal(weights[name], tensor) for name, tensor in policy.state_dict().items())
        assert torch.equal(torch.get_rng_state(), rng)
        assert client.get("/simulation/state").json() == before


def test_brain_inspector_unavailable_states_are_explicit() -> None:
    with TestClient(app) as client:
        manager = client.app.state.simulation
        agent_id = str(manager.env.rabbit.identifier)
        path = f"/simulation/agents/{agent_id}/brain"
        assert client.get(path).status_code == 409
        assert "No policy" in client.get(path).json()["detail"]
        assert client.get(f"/simulation/agents/{uuid4()}/brain").status_code == 404

        if importlib.util.find_spec("stable_baselines3") is not None:
            manager.policy = object()
            unsupported = client.get(path)
            assert unsupported.status_code == 409
            assert "standard PPO MLP" in unsupported.json()["detail"]
        manager._training_snapshot = manager._snapshot().model_copy(update={"execution_mode": "training"})
        training = client.get(path)
        assert training.status_code == 409
        assert "training view" in training.json()["detail"]


def test_metabolism_patch_preserves_episode_and_policy_and_changes_next_step() -> None:
    with TestClient(app) as client:
        manager = client.app.state.simulation
        # A loaded policy is opaque to this operation, including its optimizer state.
        policy = manager.policy = object()
        space = manager.env.observation_space
        actions = manager.env.action_space
        before = client.post("/simulation/step", json={"action": 0}).json()["snapshot"]
        initial = client.get("/simulation/config").json()
        updated = client.patch("/simulation/config/metabolism", json={
            "max_energy": 20, "max_fatigue": 20, "basal_energy_cost": 2,
            "awake_fatigue_gain": 2, "sleep_recovery": 1,
        })
        assert updated.status_code == 200, updated.text
        settings = client.get("/simulation/config").json()
        assert settings == initial | {"physiology": initial["physiology"] | {
            "metabolism": initial["physiology"]["metabolism"] | {
                "max_energy": 20, "max_fatigue": 20, "basal_energy_cost": 2,
                "awake_fatigue_gain": 2, "sleep_recovery": 1,
            },
        }}
        after = client.get("/simulation/state").json()
        for key in ("episode", "simulation_step", "metrics", "resources", "cumulative_reward"):
            assert after[key] == before[key]
        agent = after["agents"][0]
        assert agent["identifier"] == before["agents"][0]["identifier"]
        assert (agent["energy"], agent["fatigue"]) == (20, 0.75)
        assert manager.observation[:2] == approx([1, 0.75 / 20])
        assert manager.policy is policy
        assert manager.env.observation_space is space and manager.env.action_space is actions

        awake = client.post("/simulation/step", json={"action": 0}).json()["snapshot"]["agents"][0]
        assert (awake["energy"], awake["fatigue"]) == (18, 2.75)
        sleeping = client.post("/simulation/step", json={"action": 7}).json()["snapshot"]["agents"][0]
        assert (sleeping["energy"], sleeping["fatigue"]) == (17.5, 1.75)

        reset = client.post("/simulation/config/metabolism/reset")
        assert reset.json() == initial["physiology"]["metabolism"]
        assert client.get("/simulation/state").json()["agents"][0]["energy"] == 17.5
        assert manager.policy is policy


def test_metabolism_patch_validates_against_current_settings_atomically() -> None:
    with TestClient(app) as client:
        assert client.patch("/simulation/config/metabolism", json={"sleep_energy_cost": 0.1}).is_success
        assert client.patch("/simulation/config/metabolism", json={"basal_energy_cost": 0.2}).is_success
        saved = client.get("/simulation/config").json()
        state = client.get("/simulation/state").json()
        for invalid in ({"sleep_energy_cost": 0.3}, {"max_energy": 0}, {"perception_radius": 2}):
            rejected = client.patch("/simulation/config/metabolism", json=invalid)
            assert rejected.status_code == 422, rejected.text
            assert client.get("/simulation/config").json() == saved
            assert client.get("/simulation/state").json() == state

        assert client.post("/simulation/start").is_success
        assert client.patch("/simulation/config/metabolism", json={"max_fatigue": 8}).is_success
        assert client.get("/simulation/state").json()["status"] == "running"


def test_environment_and_brain_updates_are_independent_and_preserve_policy() -> None:
    with TestClient(app) as client:
        manager = client.app.state.simulation
        policy = manager.policy = object()
        observation_space = manager.env.observation_space
        action_space = manager.env.action_space

        updated = client.patch("/simulation/config/environment", json={
            "food_spawn_rate": 1,
            "min_food_per_spawn": 2,
            "max_food_per_spawn": 2,
            "max_food": 10,
        })
        assert updated.status_code == 200, updated.text
        before = client.get("/simulation/state").json()
        transition = client.post("/simulation/step", json={"action": 0}).json()
        after = transition["snapshot"]
        assert len(after["resources"]) == min(10, len(before["resources"]) + 2)
        assert all(
            0 <= item["position"]["x"] < after["dimensions"]["width"]
            and 0 <= item["position"]["y"] < after["dimensions"]["height"]
            for item in after["resources"]
        )

        changed_brain = client.patch("/simulation/config/brain", json={"gamma": 0.9})
        assert changed_brain.status_code == 200, changed_brain.text
        assert changed_brain.json()["brain"]["gamma"] == 0.9
        previous = client.get("/simulation/config").json()
        rejected_radius = client.patch("/simulation/config/brain", json={"perception_radius": 2})
        assert rejected_radius.status_code == 409
        assert client.get("/simulation/config").json() == previous
        assert manager.policy is policy
        assert manager.env.observation_space is observation_space
        assert manager.env.action_space is action_space


def test_perception_radius_changes_observation_and_can_replace_loaded_policy() -> None:
    with TestClient(app) as client:
        manager = client.app.state.simulation
        response = client.patch("/simulation/config/brain", json={"perception_radius": 2})
        assert response.status_code == 200, response.text
        assert response.json()["brain"]["perception_radius"] == 2
        assert manager.env.observation_space.shape == (20,)
        assert client.get("/simulation/state").json()["agents"][0]["perception_radius"] == 2
        transition = client.post("/simulation/step", json={"action": 0})
        assert transition.status_code == 200, transition.text
        assert manager.observation.shape == (20,)

        manager.policy, manager.policy_name = object(), "radius-2.zip"
        assert client.patch("/simulation/config/brain", json={"perception_radius": 3}).status_code == 409
        replaced = client.patch(
            "/simulation/config/brain?unload_policy=true", json={"perception_radius": 3},
        )
        assert replaced.status_code == 200, replaced.text
        assert replaced.json()["brain"]["perception_radius"] == 3
        assert manager.policy is None
        assert manager.env.observation_space.shape == (32,)
        snapshot = client.get("/simulation/state").json()
        assert snapshot["policy_name"] is None
        assert snapshot["execution_mode"] == "simulation"
        assert snapshot["agents"][0]["perception_radius"] == 3

        manager.policy, manager.policy_name = object(), "radius-3.zip"
        assert client.post("/simulation/config/brain/reset").status_code == 409
        reset = client.post("/simulation/config/brain/reset?unload_policy=true")
        assert reset.status_code == 200, reset.text
        assert reset.json()["brain"]["perception_radius"] == 1
        assert manager.policy is None

        manager.policy, manager.policy_name = object(), "radius-1.zip"
        unloaded = client.post("/simulation/policy/unload")
        assert unloaded.status_code == 200, unloaded.text
        assert unloaded.json()["policy_name"] is None
        assert manager.policy is None


@pytest.mark.parametrize("max_food", [None, 5])
def test_density_changes_adjust_existing_food_in_both_directions(max_food) -> None:
    with TestClient(app) as client:
        response = client.patch("/simulation/config/environment", json={
            "width": 10, "height": 10, "initial_food_density": 0.4,
            "food_spawn_rate": 0, "max_food": max_food,
        })
        assert response.status_code == 200, response.text
        client.post("/simulation/step", json={"action": 0})
        manager = client.app.state.simulation
        policy = manager.policy = object()
        world = manager.env.world
        before = client.get("/simulation/state").json()

        for density in (0.01, 0.015, 0.4, 0, 1):
            changed = client.patch("/simulation/config/environment", json={
                "initial_food_density": density,
            })
            assert changed.status_code == 200, changed.text
            snapshot = client.get("/simulation/state").json()
            expected = min(ceil(100 * density), max_food if max_food is not None else 100)
            assert len(snapshot["resources"]) == expected
            assert snapshot["agents"] == before["agents"]
            assert snapshot["episode"] == before["episode"]
            assert snapshot["simulation_step"] == before["simulation_step"]
            assert snapshot["cumulative_reward"] == before["cumulative_reward"]
            assert manager.env.world is world
            assert manager.policy is policy

        world.plants.pop(next(iter(world.plants)))
        remaining = dict(world.plants)
        assert client.patch("/simulation/config/physiology", json={
            "move_energy_cost": 0.5,
        }).status_code == 200
        assert world.plants == remaining
        assert client.patch("/simulation/config/environment", json={
            "food_spawn_rate": 0.02, "initial_food_density": 1,
        }).status_code == 200
        assert world.plants == remaining


def test_dimension_change_requires_pause_and_resets_world_without_replacing_policy() -> None:
    class IdlePolicy:
        def predict(self, observation, deterministic=True):
            return 0, None

    with TestClient(app) as client:
        manager = client.app.state.simulation
        policy = manager.policy = IdlePolicy()
        observation_space = manager.env.observation_space
        action_space = manager.env.action_space
        assert client.post("/simulation/start").is_success
        rejected = client.patch("/simulation/config/environment", json={"width": 2})
        assert rejected.status_code == 409
        assert client.post("/simulation/pause").is_success

        response = client.patch("/simulation/config/environment", json={
            "width": 2, "height": 3,
        })
        assert response.status_code == 200, response.text
        snapshot = client.get("/simulation/state").json()
        assert snapshot["dimensions"] == {"width": 2, "height": 3}
        assert snapshot["simulation_step"] == 0
        assert manager.policy is policy
        assert manager.env.observation_space is observation_space
        assert manager.env.action_space is action_space
        assert manager.env.world.contains(manager.env.rabbit.position)


def test_environment_and_physiology_validation_is_atomic() -> None:
    with TestClient(app) as client:
        original = client.get("/simulation/config").json()
        for path, body in (
            ("/simulation/config/environment", {"width": 0}),
            ("/simulation/config/environment", {"min_food_per_spawn": 3, "max_food_per_spawn": 2}),
            ("/simulation/config/physiology", {"food_units_per_eat": 0}),
            ("/simulation/config/brain", {"batch_size": 513, "n_steps": 512}),
        ):
            assert client.patch(path, json=body).status_code == 422
            assert client.get("/simulation/config").json() == original


def test_ppo_hyperparameters_preserve_loaded_policy_and_validate_partial_updates() -> None:
    with TestClient(app) as client:
        manager = client.app.state.simulation
        policy = manager.policy = object()
        before = client.get("/simulation/state").json()
        values = {
            "n_epochs": 3, "gae_lambda": 0.9, "clip_range": 0.15,
            "vf_coef": 0.7, "max_grad_norm": 0.8, "target_kl": 0.02,
            "policy_hidden_layers": [96, 48], "value_hidden_layers": [64],
            "activation_function": "relu", "orthogonal_init": False,
        }
        updated = client.patch("/simulation/config/brain", json=values)
        assert updated.status_code == 200, updated.text
        assert values.items() <= updated.json()["brain"].items()
        assert manager.policy is policy
        assert client.get("/simulation/state").json() == before

        original = client.get("/simulation/config").json()
        for invalid in (
            {"n_epochs": 0}, {"n_epochs": 1.5}, {"gae_lambda": 1.1},
            {"clip_range": 0}, {"vf_coef": -1}, {"max_grad_norm": 0},
            {"target_kl": 0}, {"batch_size": 1}, {"n_steps": 1},
            {"n_steps": 32}, {"policy_hidden_layers": [0]},
            {"value_hidden_layers": [1025]}, {"activation_function": "softmax"},
            {"policy_hidden_layers": [64] * 9},
        ):
            response = client.patch("/simulation/config/brain", json=invalid)
            assert response.status_code == 422, response.text
            assert client.get("/simulation/config").json() == original
        disabled = client.patch("/simulation/config/brain", json={"target_kl": None})
        assert disabled.status_code == 200, disabled.text
        assert disabled.json()["brain"]["target_kl"] is None
        assert manager.policy is policy


def test_loading_checkpoint_keeps_live_environment_and_physiology(tmp_path, monkeypatch) -> None:
    stable_baselines3 = pytest.importorskip("stable_baselines3")
    from adaptive_ai.environments.rabbit_survival import RabbitSurvivalConfig
    from adaptive_ai.environments.rabbit_survival.run_config import write_config

    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))
    run = tmp_path / "policy-run"
    run.mkdir()
    checkpoint = run / "policy.zip"
    checkpoint.touch()
    write_config(run / "config.json", RabbitSurvivalConfig())

    with TestClient(app) as client:
        manager = client.app.state.simulation
        assert client.patch("/simulation/config/environment", json={
            "width": 7, "height": 4, "initial_food_density": 0.25,
        }).is_success
        assert client.patch("/simulation/config/physiology", json={
            "metabolism": {"max_energy": 20},
        }).is_success

        class FakePolicy:
            def predict(self, observation, deterministic=True):
                return 0, None

        policy = FakePolicy()
        policy.observation_space = manager.env.observation_space
        policy.action_space = manager.env.action_space
        monkeypatch.setattr(
            stable_baselines3.PPO, "load",
            lambda *args, **kwargs: policy,
        )
        response = client.post("/simulation/policy", json={"model_name": "policy-run/policy.zip"})
        assert response.status_code == 200, response.text
        assert response.json()["dimensions"] == {"width": 7, "height": 4}
        assert manager.config.physiology.metabolism.max_energy == 20
        assert manager.policy is policy


def test_training_requires_optional_dependencies_and_configured_output(monkeypatch) -> None:
    monkeypatch.delenv("ADAPTIVE_AI_MODELS_DIR", raising=False)
    with TestClient(app) as client:
        assert client.post("/training/start", json={"total_steps": 511}).status_code == 422
        assert client.post("/training/start", json={"display_name": "   "}).status_code == 422
        assert client.post("/training/start", json={"display_name": "x" * 81}).status_code == 422
        assert client.post("/training/start", json={"total_steps": 512}).status_code == 503


def test_live_training_launch_failure_keeps_previous_simulation_state(tmp_path, monkeypatch) -> None:
    import backend.app.manager as manager_module

    def fail_to_start(*args, **kwargs):
        raise OSError("process launch failed")

    monkeypatch.setattr(manager_module.subprocess, "Popen", fail_to_start)
    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))
    with TestClient(app) as client:
        response = client.post("/training/start", json={"total_steps": 512})
        assert response.status_code == 500
        snapshot = client.get("/simulation/state").json()
        assert snapshot["execution_mode"] == "simulation"
        assert snapshot["status"] == "paused"
        assert client.post("/training/stop").json()["execution_mode"] == "simulation"


def test_policy_paths_allow_training_runs_but_reject_traversal() -> None:
    assert PolicyRequest(model_name="live-a1b2c3/ppo_final.zip").model_name
    for model_name in ("../outside.zip", "live/../../outside.zip", "/outside.zip", "bad name.zip"):
        try:
            PolicyRequest(model_name=model_name)
        except ValueError:
            continue
        raise AssertionError(f"unsafe policy path was accepted: {model_name}")


def test_policy_catalog_lists_only_local_checkpoints_with_config(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ADAPTIVE_AI_MODELS_DIR", raising=False)
    with TestClient(app) as client:
        assert client.get("/simulation/policies").json() == {
            "configured": False, "policies": [], "names": {},
        }
        root = tmp_path / "models"
        monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(root))
        assert client.get("/simulation/policies").json() == {
            "configured": True, "policies": [], "names": {},
        }

        run = root / "live-example"
        run.mkdir(parents=True)
        (root / "unpaired.zip").touch()
        (run / "config.json").write_text("{}", encoding="utf-8")
        for name in ("ppo_final.zip", "ppo_512_steps.zip", "bad name.zip"):
            (run / name).touch()
        assert client.get("/simulation/policies").json() == {
            "configured": True,
            "policies": ["live-example/ppo_512_steps.zip", "live-example/ppo_final.zip"],
            "names": {},
        }
        assert client.post("/simulation/policy", json={"model_name": "unpaired.zip"}).status_code == 404


def test_policy_names_are_saved_and_renamed_without_changing_checkpoint_files(tmp_path, monkeypatch) -> None:
    root = tmp_path / "models"
    run = root / "live-example"
    run.mkdir(parents=True)
    checkpoint = run / "ppo_final.zip"
    checkpoint.write_bytes(b"checkpoint")
    (run / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(root))

    with TestClient(app) as client:
        response = client.post("/simulation/policies/name", json={
            "model_name": "live-example/ppo_final.zip",
            "display_name": "  Baseline rabbit  ",
        })
        assert response.status_code == 200, response.text
        assert response.json()["names"] == {"live-example/ppo_final.zip": "Baseline rabbit"}
        assert client.get("/simulation/policies").json()["names"] == {
            "live-example/ppo_final.zip": "Baseline rabbit",
        }
        assert checkpoint.read_bytes() == b"checkpoint"

        renamed = client.post("/simulation/policies/name", json={
            "model_name": "live-example/ppo_final.zip",
            "display_name": "Survival v2",
        })
        assert renamed.status_code == 200, renamed.text
        assert client.get("/simulation/policies").json()["names"] == {
            "live-example/ppo_final.zip": "Survival v2",
        }
        assert client.post("/simulation/policies/name", json={
            "model_name": "missing.zip",
            "display_name": "Missing",
        }).status_code == 404
        assert client.post("/simulation/policies/name", json={
            "model_name": "live-example/ppo_final.zip",
            "display_name": "   ",
        }).status_code == 422


def test_training_name_labels_checkpoints_and_explicit_names_take_precedence(tmp_path, monkeypatch) -> None:
    run = tmp_path / "live-example"
    run.mkdir()
    (run / "config.json").write_text("{}", encoding="utf-8")
    (run / "training-name.txt").write_text("Meadow rabbit", encoding="utf-8")
    for name in ("ppo_final.zip", "ppo_512_steps.zip"):
        (run / name).touch()
    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))

    with TestClient(app) as client:
        names = client.get("/simulation/policies").json()["names"]
        assert names == {
            "live-example/ppo_final.zip": "Meadow rabbit",
            "live-example/ppo_512_steps.zip": "Meadow rabbit · ppo_512_steps",
        }
        response = client.post("/simulation/policies/name", json={
            "model_name": "live-example/ppo_final.zip", "display_name": "Best rabbit",
        })
        assert response.json()["names"]["live-example/ppo_final.zip"] == "Best rabbit"
        assert client.get("/simulation/policies").json()["names"]["live-example/ppo_512_steps.zip"] == names["live-example/ppo_512_steps.zip"]

    with TestClient(app) as client:
        assert client.get("/simulation/policies").json()["names"]["live-example/ppo_final.zip"] == "Best rabbit"
        (run / "training-name.txt").write_text("x" * 80, encoding="utf-8")
        checkpoint = "live-example/ppo_512_steps.zip"
        derived_name = client.get("/simulation/policies").json()["names"][checkpoint]
        assert len(derived_name) == 80
        assert client.post("/simulation/policies/name", json={
            "model_name": checkpoint, "display_name": derived_name,
        }).status_code == 200


def test_delete_policy_removes_only_the_selected_checkpoint(tmp_path, monkeypatch) -> None:
    run = tmp_path / "run"
    run.mkdir()
    checkpoint = run / "ppo_final.zip"
    checkpoint.touch()
    sibling = run / "ppo_512_steps.zip"
    sibling.write_bytes(b"other checkpoint")
    config = run / "config.json"
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))

    with TestClient(app) as client:
        body = {"model_name": "run/ppo_final.zip"}
        assert client.post("/simulation/policies/name", json={**body, "display_name": "Final"}).status_code == 200
        response = client.post("/simulation/policies/delete", json=body)
        assert response.status_code == 200, response.text
        assert response.json() == body
        assert not checkpoint.exists()
        assert sibling.read_bytes() == b"other checkpoint"
        assert config.read_text(encoding="utf-8") == "{}"
        assert client.get("/simulation/policies").json() == {
            "configured": True, "policies": ["run/ppo_512_steps.zip"], "names": {},
        }
        assert client.post("/simulation/policies/delete", json=body).status_code == 404
        assert client.post("/simulation/policies/delete", json={"model_name": "../other.zip"}).status_code == 422


def test_live_training_streams_snapshots_and_loads_saved_policy(tmp_path, monkeypatch) -> None:
    pytest.importorskip("stable_baselines3")
    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))
    with TestClient(app) as client:
        started = client.post("/training/start", json={
            "total_steps": 512, "seed": 17, "display_name": "  Meadow rabbit  ",
        })
        assert started.status_code == 200, started.text
        initial = started.json()
        assert initial["execution_mode"] == "training"
        assert initial["status"] == "running"
        assert initial["training_name"] == "Meadow rabbit"
        run_name = initial["training_run"]
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            latest = client.get("/simulation/state").json()
            if latest["status"] == "paused":
                break
            time.sleep(0.05)
        else:
            client.post("/training/stop")
            pytest.fail("live PPO run did not finish")

        assert latest["execution_mode"] == "training"
        assert latest["training_name"] == "Meadow rabbit"
        assert latest["training_timesteps"] >= 512
        assert (tmp_path / run_name / "ppo_final.zip").is_file()
        assert (tmp_path / run_name / "config.json").is_file()
        assert (tmp_path / run_name / "training-name.txt").read_text(encoding="utf-8") == "Meadow rabbit"

        checkpoint = f"{run_name}/ppo_final.zip"
        assert checkpoint in client.get("/simulation/policies").json()["policies"]
        assert client.get("/simulation/policies").json()["names"][checkpoint] == "Meadow rabbit"
        loaded = client.post(
            "/simulation/policy",
            json={"model_name": checkpoint},
        )
        assert loaded.status_code == 200, loaded.text
        assert loaded.json()["execution_mode"] == "evaluation"
        assert loaded.json()["policy_name"] == checkpoint

        restarted = client.post("/training/start", json={"total_steps": 5_000_000, "seed": 19})
        assert restarted.status_code == 200, restarted.text
        assert restarted.json()["training_name"] is None
        assert client.post("/simulation/start").status_code == 409
        assert client.post("/simulation/pause").status_code == 409
        assert client.post("/simulation/reset", json={"seed": 20}).status_code == 409
        assert client.post("/simulation/speed", json={"speed": 2}).status_code == 409
        assert client.post("/simulation/policy", json={
            "model_name": f"{run_name}/ppo_final.zip",
        }).status_code == 409
        stopped = client.post("/training/stop")
        assert stopped.status_code == 200, stopped.text
        assert stopped.json()["execution_mode"] == "training"
        assert stopped.json()["status"] == "paused"
        assert (tmp_path / stopped.json()["training_run"] / "ppo_final.zip").is_file()
        assert client.post("/simulation/pause").json()["policy_name"] == checkpoint


def test_reset_reactivates_primary_rabbit_after_episode_ends() -> None:
    with TestClient(app) as client:
        manager = client.app.state.simulation
        primary = manager.population.rabbits[manager.env.rabbit.identifier]
        primary.rabbit.metabolism.energy = 0.5

        ended = client.post("/simulation/step", json={"action": 0})
        assert ended.status_code == 200, ended.text
        assert ended.json()["terminated"] is True
        assert ended.json()["snapshot"]["agents"][0]["active"] is False

        reset = client.post("/simulation/reset", json={"seed": 12})
        assert reset.status_code == 200, reset.text
        assert reset.json()["agents"][0]["active"] is True
        assert reset.json()["agents"][0]["age"] == 0
        assert reset.json()["agents"][0]["cumulative_reward"] == 0
        assert client.post("/simulation/step", json={"action": 0}).status_code == 200


def test_rabbits_keep_independent_settings_and_share_food() -> None:
    from adaptive_ai.resources.plant_fiber import PlantFiber

    with TestClient(app) as client:
        manager = client.app.state.simulation
        first = client.get("/simulation/state").json()["agents"][0]
        created = client.post("/simulation/rabbits", json={
            "display_name": "Clover",
            "physiology": {
                "plant_nutrition": 27,
                "metabolism": {"max_energy": 60},
            },
            "brain": {"perception_radius": 2, "gamma": 0.9},
        })
        assert created.status_code == 200, created.text
        second = created.json()
        assert second["identifier"] != first["identifier"]
        assert second["display_name"] == "Clover"

        first_config = client.get(
            f"/simulation/config?rabbit_id={first['identifier']}",
        ).json()
        second_config = client.get(
            f"/simulation/config?rabbit_id={second['identifier']}",
        ).json()
        assert first_config["physiology"]["metabolism"]["max_energy"] == 36
        assert second_config["physiology"]["metabolism"]["max_energy"] == 60
        assert second_config["physiology"]["plant_nutrition"] == 27
        assert second_config["brain"]["perception_radius"] == 2
        assert second_config["brain"]["gamma"] == approx(0.9)

        first_state = manager.population.state(UUID(first["identifier"]))
        second_state = manager.population.state(UUID(second["identifier"]))
        plant_position = manager.population.world.cells[0]
        manager.population.world.plants = {
            plant_position: PlantFiber(position=plant_position),
        }
        first_state.rabbit.position = plant_position
        second_state.rabbit.position = plant_position

        collected = client.post("/simulation/step", json={
            "action": 5, "agent_id": first["identifier"],
        })
        assert collected.status_code == 200, collected.text
        assert len(first_state.rabbit.inventory) == 1
        assert first_state.rabbit.inventory._items[0].nutritional_value == 14
        assert not manager.population.world.plants

        second_collect = client.post("/simulation/step", json={
            "action": 5, "agent_id": second["identifier"],
        })
        assert second_collect.status_code == 200, second_collect.text
        assert len(second_state.rabbit.inventory) == 0
        assert not manager.population.world.plants

        reset = client.post("/simulation/reset", json={"seed": 12}).json()
        assert {agent["identifier"] for agent in reset["agents"]} == {
            first["identifier"], second["identifier"],
        }
        removed = client.delete(f"/simulation/rabbits/{first['identifier']}")
        assert removed.status_code == 200, removed.text
        after_removal = client.get("/simulation/state").json()
        assert [agent["identifier"] for agent in after_removal["agents"]] == [
            second["identifier"],
        ]
        assert after_removal["resources"] == reset["resources"]
        assert after_removal["simulation_step"] == reset["simulation_step"]


def test_rabbit_presets_persist_and_checkpoint_remains_independent(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))
    with TestClient(app) as client:
        created = client.post("/simulation/rabbits", json={
            "display_name": "Moss",
            "physiology": {"plant_nutrition": 31},
            "brain": {"perception_radius": 3, "gamma": 0.8},
        })
        assert created.status_code == 200, created.text
        rabbit = created.json()
        checkpoint = tmp_path / "brain.zip"
        checkpoint.write_bytes(b"checkpoint stays independent")
        (tmp_path / "config.json").write_text("{}", encoding="utf-8")
        state = client.app.state.simulation.population.state(UUID(rabbit["identifier"]))
        state.policy_name = "brain.zip"

        saved = client.post(
            f"/simulation/rabbits/{rabbit['identifier']}/save-preset",
        )
        assert saved.status_code == 200, saved.text
        preset = saved.json()
        assert preset["display_name"] == "Moss"
        assert preset["physiology"]["plant_nutrition"] == 31
        assert preset["brain"]["perception_radius"] == 3
        assert preset["model_name"] == "brain.zip"
        preset_file = tmp_path / "rabbit-presets" / f"{preset['identifier']}.json"
        assert preset_file.is_file()

        duplicate = client.post(
            f"/simulation/rabbits/{rabbit['identifier']}/duplicate",
            json={"display_name": "Moss copy"},
        )
        assert duplicate.status_code == 200, duplicate.text
        assert duplicate.json()["identifier"] != rabbit["identifier"]
        assert duplicate.json()["policy_name"] == "brain.zip"

        loaded = client.post(
            f"/simulation/rabbit-presets/{preset['identifier']}/load",
        )
        assert loaded.status_code == 200, loaded.text
        assert loaded.json()["display_name"] == "Moss"
        assert loaded.json()["policy_loaded"] is False
        assert "could not be loaded" in loaded.json()["policy_error"]
        loaded_config = client.get(
            f"/simulation/config?rabbit_id={loaded.json()['identifier']}",
        ).json()
        assert loaded_config["physiology"]["plant_nutrition"] == 31
        assert loaded_config["brain"]["perception_radius"] == 3

        renamed = client.post(
            f"/simulation/rabbit-presets/{preset['identifier']}/rename",
            json={"display_name": "Meadow Moss"},
        )
        assert renamed.status_code == 200, renamed.text
        assert renamed.json()["display_name"] == "Meadow Moss"

    with TestClient(app) as restarted:
        persisted = restarted.get("/simulation/rabbit-presets")
        assert persisted.status_code == 200, persisted.text
        assert any(item["identifier"] == preset["identifier"] for item in persisted.json())
        deleted = restarted.delete(f"/simulation/rabbit-presets/{preset['identifier']}")
        assert deleted.status_code == 200, deleted.text
        assert checkpoint.read_bytes() == b"checkpoint stays independent"


def test_loading_rabbit_preset_with_custom_name_preserves_preset(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))
    with TestClient(app) as client:
        created = client.post("/simulation/rabbits", json={
            "display_name": "Meadow template",
            "physiology": {"plant_nutrition": 31},
            "brain": {"gamma": 0.8},
        })
        assert created.status_code == 200, created.text
        source = created.json()
        saved = client.post(
            f"/simulation/rabbits/{source['identifier']}/save-preset",
        )
        assert saved.status_code == 200, saved.text
        preset = saved.json()
        load_path = f"/simulation/rabbit-presets/{preset['identifier']}/load"

        loaded = client.post(load_path, json={"display_name": "  Clover  "})
        assert loaded.status_code == 200, loaded.text
        rabbit = loaded.json()
        assert rabbit["display_name"] == "Clover"
        assert rabbit["identifier"] != source["identifier"]
        assert rabbit["preset_id"] == preset["identifier"]
        config = client.get(
            f"/simulation/config?rabbit_id={rabbit['identifier']}",
        ).json()
        assert config["physiology"]["plant_nutrition"] == 31
        assert config["brain"]["gamma"] == 0.8
        presets = client.get("/simulation/rabbit-presets").json()
        assert presets[0]["display_name"] == "Meadow template"

        count = len(client.get("/simulation/rabbits").json())
        for invalid_name in ("", "   ", "x" * 81):
            rejected = client.post(load_path, json={"display_name": invalid_name})
            assert rejected.status_code == 422, rejected.text
        rabbits = client.get("/simulation/rabbits").json()
        assert len(rabbits) == count
        original = next(item for item in rabbits if item["identifier"] == source["identifier"])
        assert original["display_name"] == "Meadow template"


def test_preset_rejects_profile_id_that_does_not_match_filename(tmp_path) -> None:
    from backend.app.rabbit_presets import PresetStorageError, RabbitPresetStore
    from backend.app.schemas import RabbitProfile

    storage = tmp_path / "rabbit-presets"
    storage.mkdir()
    profile = RabbitProfile(identifier=uuid4(), display_name="Mismatch")
    (storage / "different-id.json").write_text(
        profile.model_dump_json(), encoding="utf-8",
    )

    with pytest.raises(PresetStorageError, match="identifier"):
        RabbitPresetStore(tmp_path).list()


@pytest.mark.parametrize(("kind", "parameters", "updated_parameters"), [
    ("physiology", {"metabolism": {"max_energy": 52}}, {"plant_nutrition": 31}),
    (
        "brain",
        {
            "perception_radius": 3,
            "gamma": 0.8,
            "policy_hidden_layers": [128, 64],
            "value_hidden_layers": [64],
            "activation_function": "gelu",
            "orthogonal_init": False,
        },
        {"gamma": 0.9},
    ),
])
def test_parameter_presets_crud_persist_independently(
    tmp_path, monkeypatch, kind, parameters, updated_parameters,
) -> None:
    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))
    path = f"/simulation/parameter-presets/{kind}"
    checkpoint = tmp_path / "brain.zip"
    checkpoint.write_bytes(b"checkpoint is independent")
    with TestClient(app) as client:
        before = client.get("/simulation/config").json()
        assert client.get(path).json() == []
        defaults = client.get(f"{path}/defaults")
        assert defaults.status_code == 200
        assert defaults.json() == before[kind]
        created = client.post(path, json={
            "kind": kind, "display_name": "  Meadow  ", "parameters": parameters,
        })
        assert created.status_code == 201, created.text
        profile = created.json()
        assert profile["display_name"] == "Meadow"
        assert profile["kind"] == kind
        assert (tmp_path / f"{kind}-presets" / f"{profile['identifier']}.json").is_file()
        assert client.get("/simulation/config").json() == before
        changed = {**profile["parameters"], **updated_parameters}
        updated = client.put(f"{path}/{profile['identifier']}", json={
            "kind": kind, "display_name": "Meadow updated", "parameters": changed,
        })
        assert updated.status_code == 200, updated.text
        assert updated.json()["parameters"] == changed
        assert updated.json()["identifier"] == profile["identifier"]
        other_kind = "brain" if kind == "physiology" else "physiology"
        assert client.get(f"/simulation/parameter-presets/{other_kind}").json() == []
        assert client.get("/simulation/rabbit-presets").json() == []
        assert client.get("/simulation/config").json() == before

    with TestClient(app) as restarted:
        persisted = restarted.get(path).json()
        assert len(persisted) == 1
        assert persisted[0]["parameters"] == changed
        assert persisted[0]["display_name"] == "Meadow updated"
        rabbit = restarted.post("/simulation/rabbits", json={}).json()
        applied = restarted.patch(
            f"/simulation/config/{kind}?rabbit_id={rabbit['identifier']}", json=changed,
        )
        assert applied.status_code == 200, applied.text
        assert applied.json()[kind] == changed
        assert restarted.get("/simulation/config").json() == before
        assert restarted.delete(f"{path}/{profile['identifier']}").status_code == 200
        assert restarted.get(path).json() == []
        assert restarted.get(
            f"/simulation/config?rabbit_id={rabbit['identifier']}",
        ).json()[kind] == changed
        assert checkpoint.read_bytes() == b"checkpoint is independent"
        assert restarted.delete(f"{path}/{profile['identifier']}").status_code == 404


def test_parameter_presets_reject_invalid_values_and_missing_updates(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))
    path = "/simulation/parameter-presets/brain"
    with TestClient(app) as client:
        for body in (
            {"kind": "brain", "display_name": "  ", "parameters": {}},
            {"kind": "brain", "display_name": "Invalid", "parameters": {"n_steps": 16}},
            {"kind": "brain", "display_name": "Invalid", "parameters": {"target_kl": 0}},
            {
                "kind": "brain", "display_name": "Invalid",
                "parameters": {"activation_function": "softmax"},
            },
            {"kind": "physiology", "display_name": "Wrong library", "parameters": {}},
        ):
            assert client.post(path, json=body).status_code == 422
        assert client.get(path).json() == []
        assert client.put(f"{path}/{uuid4()}", json={
            "kind": "brain", "display_name": "Missing", "parameters": {},
        }).status_code == 404
        assert client.get("/simulation/parameter-presets/unknown").status_code == 422
        assert client.delete(f"{path}/not-an-id").status_code == 422


def test_parameter_preset_storage_errors_are_explicit(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))
    storage = tmp_path / "brain-presets"
    storage.mkdir()
    (storage / f"{uuid4()}.json").write_text("{invalid json", encoding="utf-8")
    with TestClient(app) as client:
        response = client.get("/simulation/parameter-presets/brain")
        assert response.status_code == 503
        assert "Could not read" in response.json()["detail"]
        assert client.get("/simulation/parameter-presets/physiology").json() == []


def test_each_rabbit_can_load_a_compatible_saved_policy(tmp_path, monkeypatch) -> None:
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO

    from adaptive_ai.environments.rabbit_survival import RabbitSurvivalConfig, RabbitSurvivalEnv
    from adaptive_ai.environments.rabbit_survival.config import BrainConfig
    from adaptive_ai.environments.rabbit_survival.run_config import write_config

    monkeypatch.setenv("ADAPTIVE_AI_MODELS_DIR", str(tmp_path))
    with TestClient(app) as client:
        manager = client.app.state.simulation
        first_id = client.get("/simulation/state").json()["agents"][0]["identifier"]
        second = client.post("/simulation/rabbits", json={
            "display_name": "Wide eyes",
            "brain": {"perception_radius": 2},
        }).json()

        for directory, radius in (("near", 1), ("far", 2)):
            run = tmp_path / directory
            run.mkdir()
            config = RabbitSurvivalConfig(brain=BrainConfig(perception_radius=radius))
            env = RabbitSurvivalEnv(config)
            model = PPO("MlpPolicy", env, n_steps=16, batch_size=8, seed=4, device="cpu")
            model.save(run / "brain.zip")
            write_config(run / "config.json", config)
            env.close()

        for rabbit_id, policy in (
            (first_id, "near/brain.zip"),
            (second["identifier"], "far/brain.zip"),
        ):
            loaded = client.post(
                f"/simulation/policy?rabbit_id={rabbit_id}",
                json={"model_name": policy},
            )
            assert loaded.status_code == 200, loaded.text
            assert next(
                agent for agent in loaded.json()["agents"]
                if agent["identifier"] == rabbit_id
            )["policy_loaded"] is True

        first_brain = client.get(f"/simulation/agents/{first_id}/brain")
        second_brain = client.get(f"/simulation/agents/{second['identifier']}/brain")
        assert first_brain.status_code == 200, first_brain.text
        assert second_brain.status_code == 200, second_brain.text
        assert len(first_brain.json()["inputs"]) == 12
        assert len(second_brain.json()["inputs"]) == 20
        assert manager.population.state(UUID(first_id)).policy is not manager.population.state(
            UUID(second["identifier"]),
        ).policy
        assert client.get("/simulation/state").json()["execution_mode"] == "evaluation"
