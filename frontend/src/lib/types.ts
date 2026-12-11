export type Position = { x: number; y: number };

export type AgentSnapshot = {
  identifier: string;
  display_name: string;
  preset_id: string | null;
  policy_name: string | null;
  policy_loaded: boolean;
  policy_error: string | null;
  active: boolean;
  cumulative_reward: number;
  position: Position;
  energy: number;
  max_energy: number;
  fatigue: number;
  max_fatigue: number;
  inventory: number;
  inventory_capacity: number;
  current_action: string;
  perception_radius: number;
  age: number;
  alive: boolean;
};

export type RabbitProfile = {
  schema_version: 1;
  identifier: string;
  display_name: string;
  physiology: RabbitPhysiologyConfig;
  brain: BrainConfig;
  model_name: string | null;
};

export type ResourceSnapshot = {
  kind: string;
  position: Position;
  quantity: number;
};

export type EpisodeMetric = {
  episode: number;
  reward: number;
  survival_duration: number;
  mean_survival_duration: number;
  food_consumption: number;
  sleeping_frequency: number;
};

export type BrainBranch = "actor" | "critic";

export type BrainLayer = {
  name: string;
  activations: number[];
};

export type BrainSnapshot = {
  agent_id: string;
  policy_name: string | null;
  episode: number;
  simulation_step: number;
  status: "running" | "paused";
  inputs: { label: string; value: number }[];
  actor: BrainLayer[];
  critic: BrainLayer[];
  actions: { name: string; probability: number }[];
  selected_action: number;
  value: number;
};

export type BrainNeuron = {
  agent_id: string;
  policy_name: string | null;
  episode: number;
  branch: BrainBranch;
  layer_index: number;
  neuron_index: number;
  bias: number | null;
  strongest_inputs: { input_index: number; weight: number }[];
};

export type SimulationSnapshot = {
  dimensions: { width: number; height: number };
  simulation_step: number;
  episode: number;
  status: "running" | "paused";
  execution_mode: "simulation" | "evaluation" | "training";
  speed: 1 | 2 | 3 | 5 | 10 | 20 | 50;
  resources: ResourceSnapshot[];
  agents: AgentSnapshot[];
  cumulative_reward: number;
  metrics: EpisodeMetric[];
  policy_name: string | null;
  training_run: string | null;
  training_name: string | null;
  training_timesteps: number | null;
  training_episodes: number | null;
  training_episode_limit: number | null;
  training_error: string | null;
};

export type EnvironmentConfig = {
  width: number;
  height: number;
  max_episode_steps: number;
  initial_food_density: number;
  food_spawn_rate: number;
  min_food_per_spawn: number;
  max_food_per_spawn: number;
  max_food: number | null;
  food_spawn_distribution: "uniform";
};

export type MetabolismConfig = {
  max_energy: number;
  max_fatigue: number;
  initial_energy_fraction: number;
  initial_fatigue_fraction: number;
  basal_energy_cost: number;
  sleep_energy_cost: number;
  awake_fatigue_gain: number;
  sleep_recovery: number;
  activity_fatigue_limit: number;
};

export type RabbitPhysiologyConfig = {
  inventory_capacity: number;
  food_units_per_eat: number;
  plant_nutrition: number;
  move_energy_cost: number;
  move_fatigue_gain: number;
  collect_energy_cost: number;
  collect_fatigue_gain: number;
  metabolism: MetabolismConfig;
};

export type BrainConfig = {
  perception_radius: number;
  policy_hidden_layers: number[];
  value_hidden_layers: number[];
  activation_function:
    | "tanh"
    | "relu"
    | "leaky_relu"
    | "elu"
    | "gelu"
    | "silu"
    | "sigmoid"
    | "identity";
  orthogonal_init: boolean;
  learning_rate: number;
  gamma: number;
  n_steps: number;
  batch_size: number;
  ent_coef: number;
  n_epochs: number;
  gae_lambda: number;
  clip_range: number;
  vf_coef: number;
  max_grad_norm: number;
  target_kl: number | null;
};

export type SimulationConfig = {
  environment: EnvironmentConfig;
  physiology: RabbitPhysiologyConfig;
  brain: BrainConfig;
  rewards: {
    alive: number;
    nutrition: number;
    death: number;
    invalid: number;
  };
};

export type ParameterPresetKind = "physiology" | "brain";
export type ParameterPresetData =
  | { kind: "physiology"; display_name: string; parameters: RabbitPhysiologyConfig }
  | { kind: "brain"; display_name: string; parameters: BrainConfig };
export type ParameterPreset = ParameterPresetData & {
  schema_version: 1;
  identifier: string;
};
export type PhysiologyPreset = Extract<ParameterPreset, { kind: "physiology" }>;
export type BrainPreset = Extract<ParameterPreset, { kind: "brain" }>;

export type PolicyCatalog = {
  configured: boolean;
  policies: string[];
  names: Record<string, string>;
};

export const API_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") ?? "http://localhost:8000";

export const WS_URL = API_URL.replace(/^http/, "ws") + "/ws/simulation";
