from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

import numpy as np
import torch
from numpy.typing import NDArray
from stable_baselines3 import PPO
from stable_baselines3.common.distributions import CategoricalDistribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import FlattenExtractor, MlpExtractor
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from adaptive_ai.environments.rabbit_survival.actions import Action
from backend.app.schemas import (
    BrainAction,
    BrainConnection,
    BrainInput,
    BrainLayer,
    BrainNeuron,
    BrainSnapshot,
)


@dataclass
class _Layer:
    name: str
    linear: nn.Linear
    output: nn.Module


def _hidden_layers(network: nn.Sequential) -> list[_Layer]:
    layers: list[_Layer] = []
    for module in network:
        if isinstance(module, nn.Linear):
            layers.append(_Layer(f"Hidden {len(layers) + 1}", module, module))
        elif layers:
            layers[-1].output = module
        else:
            raise RuntimeError("This policy's network architecture is not supported by the brain inspector")
    return layers


def _network(model: object) -> tuple[ActorCriticPolicy, list[_Layer], list[_Layer]]:
    if not isinstance(model, PPO) or type(model.policy) is not ActorCriticPolicy:
        raise RuntimeError("Brain inspection supports standard PPO MLP policies only")
    policy = model.policy
    if (
        not policy.share_features_extractor
        or type(policy.features_extractor) is not FlattenExtractor
        or type(policy.mlp_extractor) is not MlpExtractor
        or not isinstance(policy.action_dist, CategoricalDistribution)
        or not isinstance(policy.action_net, nn.Linear)
        or policy.action_net.out_features != len(Action)
    ):
        raise RuntimeError("This policy's network architecture is not supported by the brain inspector")
    actor = _hidden_layers(policy.mlp_extractor.policy_net)
    critic = _hidden_layers(policy.mlp_extractor.value_net)
    actor.append(_Layer("Action logits", policy.action_net, policy.action_net))
    critic.append(_Layer("Value", policy.value_net, policy.value_net))
    return policy, actor, critic


def _values(tensor: Tensor, expected: int) -> tuple[float, ...]:
    values = tensor.detach().reshape(-1).cpu()
    if values.numel() != expected or not torch.isfinite(values).all().item():
        raise RuntimeError("The policy produced an invalid activation for the brain inspector")
    return tuple(float(value.item()) for value in values.unbind())


def inspect_brain(
    model: object,
    observation: NDArray[np.float32],
    offsets: tuple[tuple[int, int], ...],
    agent_id: UUID,
    policy_name: str | None,
    episode: int,
    simulation_step: int,
    running: bool,
) -> BrainSnapshot:
    policy, actor, critic = _network(model)
    labels = [
        "Energy fraction", "Fatigue fraction", "Inventory fraction", "Plant on current cell",
        "Distance to left edge", "Distance to right edge",
        "Distance to top edge", "Distance to bottom edge",
        *(f"Plant at Δx={dx:+d}, Δy={dy:+d}" for dx, dy in offsets),
    ]
    if observation.ndim != 1 or len(observation) != len(labels):
        raise RuntimeError("The observation does not match the brain inspector's input labels")
    inputs = tuple(
        BrainInput(label=label, value=float(value))
        for label, value in zip(labels, observation, strict=True)
    )
    if not np.isfinite(observation).all():
        raise RuntimeError("The policy observation contains invalid values")

    layers = actor + critic
    captured: dict[int, Tensor] = {}
    handles: list[RemovableHandle] = []
    modes = [(module, module.training) for module in policy.modules()]

    def capture(index: int) -> Callable[[nn.Module, tuple[object, ...], Tensor], None]:
        def hook(_module: nn.Module, _arguments: tuple[object, ...], output: Tensor) -> None:
            captured[index] = output.detach()
        return hook

    try:
        for index, layer in enumerate(layers):
            handles.append(layer.output.register_forward_hook(capture(index)))
        policy.set_training_mode(False)
        with torch.no_grad():
            obs_tensor, _ = policy.obs_to_tensor(observation)
            action, value, _ = policy(obs_tensor, deterministic=True)
    finally:
        for handle in handles:
            handle.remove()
        for module, training in modes:
            module.training = training

    if len(captured) != len(layers):
        raise RuntimeError("The policy did not execute all layers required by the brain inspector")
    outputs = [
        BrainLayer(name=layer.name, activations=_values(captured[index], layer.linear.out_features))
        for index, layer in enumerate(layers)
    ]
    logits = captured[len(actor) - 1].reshape(-1)
    probabilities = _values(torch.softmax(logits, dim=0), len(Action))
    selected_action = int(action.item())
    if not 0 <= selected_action < len(Action):
        raise RuntimeError("The policy produced an invalid action for the brain inspector")
    return BrainSnapshot(
        agent_id=agent_id,
        policy_name=policy_name,
        episode=episode,
        simulation_step=simulation_step,
        status="running" if running else "paused",
        inputs=inputs,
        actor=tuple(outputs[:len(actor)]),
        critic=tuple(outputs[len(actor):]),
        actions=tuple(
            BrainAction(name=action_name.name, probability=probability)
            for action_name, probability in zip(Action, probabilities, strict=True)
        ),
        selected_action=selected_action,
        value=_values(value, 1)[0],
    )


def inspect_neuron(
    model: object, branch: Literal["actor", "critic"], layer_index: int, neuron_index: int,
    agent_id: UUID, policy_name: str | None, episode: int,
) -> BrainNeuron:
    _, actor, critic = _network(model)
    layers = actor if branch == "actor" else critic
    if not 0 <= layer_index < len(layers):
        raise LookupError("Brain layer not found")
    linear = layers[layer_index].linear
    if not 0 <= neuron_index < linear.out_features:
        raise LookupError("Neuron not found")
    weights = linear.weight[neuron_index].detach().cpu()
    if not torch.isfinite(weights).all().item():
        raise RuntimeError("The selected neuron contains invalid weights")
    strongest = (
        int(index.item())
        for index in torch.topk(weights.abs(), min(5, weights.numel())).indices.unbind()
    )
    bias = _bias_value(linear.bias, neuron_index)
    if bias is not None and not np.isfinite(bias):
        raise RuntimeError("The selected neuron contains an invalid bias")
    return BrainNeuron(
        agent_id=agent_id,
        policy_name=policy_name,
        episode=episode,
        branch=branch,
        layer_index=layer_index,
        neuron_index=neuron_index,
        bias=bias,
        strongest_inputs=tuple(
            BrainConnection(input_index=index, weight=float(weights[index].item()))
            for index in strongest
        ),
    )


def _bias_value(bias: Tensor | None, index: int) -> float | None:
    return None if bias is None else float(bias[index].item())
