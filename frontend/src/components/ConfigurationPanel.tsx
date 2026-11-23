"use client";

import { useState } from "react";
import { API_URL } from "@/lib/types";
import type {
  BrainConfig,
  EnvironmentConfig,
  RabbitPhysiologyConfig,
  SimulationConfig,
} from "@/lib/types";

type Props = {
  config: SimulationConfig;
  running: boolean;
  policyLoaded: boolean;
  configLocked: boolean;
  onConfigChange: (config: SimulationConfig) => void;
  onError: (message: string | null) => void;
};

type Section = "environment" | "physiology" | "brain";

const DEFAULT_PERCEPTION_RADIUS = 1;

function NumberField({
  label,
  value,
  min,
  max,
  step = 1,
  help,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  help: string;
  onChange: (value: number) => void;
}) {
  return (
    <label className="config-field">
      <span>{label}</span>
      <input
        type="number"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      <small>{help}</small>
    </label>
  );
}

export function ConfigurationPanel({
  config,
  running,
  policyLoaded,
  configLocked,
  onConfigChange,
  onError,
}: Props) {
  const [draft, setDraft] = useState(config);
  const [syncedConfig, setSyncedConfig] = useState(config);
  const [saving, setSaving] = useState<Section | null>(null);

  // Loading or unloading a policy changes the backend config outside this panel;
  // refresh only the sections that changed so unsaved edits elsewhere survive.
  if (syncedConfig !== config) {
    const changed = (section: Section) =>
      JSON.stringify(syncedConfig[section]) !== JSON.stringify(config[section]);
    const environmentChanged = changed("environment");
    const physiologyChanged = changed("physiology");
    const brainChanged = changed("brain");
    setSyncedConfig(config);
    setDraft((current) => ({
      ...current,
      environment: environmentChanged ? config.environment : current.environment,
      physiology: physiologyChanged ? config.physiology : current.physiology,
      brain: brainChanged ? config.brain : current.brain,
    }));
  }

  function changeEnvironment<K extends keyof EnvironmentConfig>(
    key: K,
    value: EnvironmentConfig[K],
  ) {
    setDraft((current) => ({
      ...current,
      environment: { ...current.environment, [key]: value },
    }));
  }

  function changePhysiology<K extends keyof RabbitPhysiologyConfig>(
    key: K,
    value: RabbitPhysiologyConfig[K],
  ) {
    setDraft((current) => ({
      ...current,
      physiology: { ...current.physiology, [key]: value },
    }));
  }

  function changeMetabolism<K extends keyof RabbitPhysiologyConfig["metabolism"]>(
    key: K,
    value: RabbitPhysiologyConfig["metabolism"][K],
  ) {
    setDraft((current) => ({
      ...current,
      physiology: {
        ...current.physiology,
        metabolism: { ...current.physiology.metabolism, [key]: value },
      },
    }));
  }

  function changeBrain<K extends keyof BrainConfig>(key: K, value: BrainConfig[K]) {
    setDraft((current) => ({
      ...current,
      brain: { ...current.brain, [key]: value },
    }));
  }

  async function save(section: Section, reset = false, unloadPolicy = false) {
    setSaving(section);
    onError(null);
    try {
      const path = `/simulation/config/${section}${reset ? "/reset" : ""}`;
      const response = await fetch(`${API_URL}${path}${unloadPolicy ? "?unload_policy=true" : ""}`, {
        method: reset ? "POST" : "PATCH",
        headers: reset ? undefined : { "Content-Type": "application/json" },
        body: reset ? undefined : JSON.stringify(draft[section]),
        cache: "no-store",
      });
      if (!response.ok) {
        const detail = await response.json().catch(() => null);
        const errors: unknown = detail?.detail;
        const message = typeof errors === "string" ? errors
          : Array.isArray(errors) ? errors.map((error: unknown) =>
            typeof error === "object" && error !== null && "msg" in error
              && typeof error.msg === "string" ? error.msg : "Invalid configuration value",
          ).join("; ") : `Configuration update failed (${response.status})`;
        throw new Error(message);
      }
      const updated = await response.json() as SimulationConfig;
      onConfigChange(updated);
      setDraft((current) => ({ ...current, [section]: updated[section] }));
    } catch (reason) {
      onError(reason instanceof Error ? reason.message : "Configuration update failed.");
    } finally {
      setSaving(null);
    }
  }

  const dimensionsChanged = draft.environment.width !== config.environment.width
    || draft.environment.height !== config.environment.height;
  const radiusChanged = draft.brain.perception_radius !== config.brain.perception_radius;
  const applyUnloadsPolicy = policyLoaded && radiusChanged;
  const resetUnloadsPolicy = policyLoaded
    && config.brain.perception_radius !== DEFAULT_PERCEPTION_RADIUS;
  const effectiveFoodLimit = draft.environment.max_food
    ?? Math.ceil(draft.environment.width * draft.environment.height * draft.environment.initial_food_density);
  const dimensionPreset = [
    { name: "small", width: 5, height: 5 },
    { name: "medium", width: 10, height: 10 },
    { name: "large", width: 20, height: 20 },
  ].find((preset) => (
    preset.width === draft.environment.width && preset.height === draft.environment.height
  ))?.name ?? "custom";

  return (
    <section className="panel configuration-panel">
      <div className="panel-header">
        <div><p className="section-label">CONFIGURATION</p><h2>Simulation settings</h2></div>
        <span className="metrics-source">BACKEND VALIDATED</span>
      </div>
      {configLocked && <p className="config-notice">Live training is shown. Use “Return to simulation” in the Training controls before applying configuration changes.</p>}

      <details className="config-section" open>
        <summary>Environment</summary>
        <p>Changing initial food density adjusts food in the current world immediately, up to the food cap, without resetting the rabbit. Spawn behavior changes take effect on the next simulation step. Resizing requires a pause and starts a fresh world; the loaded policy is preserved.</p>
        <div className="config-fields">
          <label className="config-field">
            <span>World size preset</span>
            <select
              value={dimensionPreset}
              onChange={(event) => {
                const preset = event.target.value === "small" ? [5, 5]
                  : event.target.value === "medium" ? [10, 10]
                    : event.target.value === "large" ? [20, 20] : null;
                if (preset) {
                  changeEnvironment("width", preset[0]);
                  changeEnvironment("height", preset[1]);
                }
              }}
            >
              <option value="custom">Custom dimensions</option>
              <option value="small">Small · 5 × 5</option>
              <option value="medium">Medium · 10 × 10</option>
              <option value="large">Large · 20 × 20</option>
            </select>
            <small>Presets only set dimensions; choose custom to edit them independently.</small>
          </label>
          <NumberField label="World width (cells)" value={draft.environment.width} min={1} max={250} help="Horizontal cells; coordinates remain integer grid positions." onChange={(value) => changeEnvironment("width", value)} />
          <NumberField label="World height (cells)" value={draft.environment.height} min={1} max={250} help="Vertical cells; visualization preserves square cells." onChange={(value) => changeEnvironment("height", value)} />
          <NumberField label="Initial food density (%)" value={Number((draft.environment.initial_food_density * 100).toFixed(6))} min={0} max={100} help="Percentage of cells populated on creation; applying a change also adjusts the current food population. Enter 40 for 40%." onChange={(value) => changeEnvironment("initial_food_density", value / 100)} />
          <NumberField label="Spawn rate (events/step)" value={draft.environment.food_spawn_rate} min={0} max={1} step={0.01} help="Chance of one spawn event per simulation step." onChange={(value) => changeEnvironment("food_spawn_rate", value)} />
          <NumberField label="Minimum food per event" value={draft.environment.min_food_per_spawn} min={1} max={1000} help="Random uniform quantity per event." onChange={(value) => changeEnvironment("min_food_per_spawn", value)} />
          <NumberField label="Maximum food per event" value={draft.environment.max_food_per_spawn} min={1} max={1000} help="Random uniform quantity per event." onChange={(value) => changeEnvironment("max_food_per_spawn", value)} />
          <label className="config-field">
            <span>Maximum food in world (units)</span>
            <input
              type="number"
              min={0}
              max={1_000_000}
              value={draft.environment.max_food ?? ""}
              placeholder={`Default: ${effectiveFoodLimit}`}
              onChange={(event) => changeEnvironment(
                "max_food",
                event.target.value === "" ? null : Number(event.target.value),
              )}
            />
            <small>Blank keeps the initial population as the cap ({effectiveFoodLimit} now); food occupies at most one unit per cell.</small>
          </label>
          <div className="config-field">
            <span>Food placement</span>
            <b>Uniform random empty cells</b>
            <small>Uniform random is the placement strategy currently supported by the simulation.</small>
          </div>
        </div>
        {running && dimensionsChanged && <p className="config-notice">Pause the simulation before applying world dimensions.</p>}
        <div className="config-actions">
          <button className="button button-primary" disabled={saving !== null || configLocked} onClick={() => void save("environment")}>{saving === "environment" ? "Applying…" : "Apply environment"}</button>
          <button className="button button-outline" disabled={saving !== null || configLocked} onClick={() => void save("environment", true)}>Reset section</button>
        </div>
      </details>

      <details className="config-section">
        <summary>Rabbit physiology</summary>
        <p>Energy and fatigue remain independent. Eating restores energy; movement consumes energy; waking accumulates fatigue; sleep reduces fatigue and still costs energy.</p>
        <div className="config-fields">
          <NumberField label="Maximum energy (units)" value={draft.physiology.metabolism.max_energy} min={0.01} max={1_000_000} step={0.1} help="Energy capacity; current energy is capped when reduced." onChange={(value) => changeMetabolism("max_energy", value)} />
          <NumberField label="Initial energy fraction" value={draft.physiology.metabolism.initial_energy_fraction} min={0.01} max={1} step={0.01} help="Starting energy as a fraction of maximum energy, applied on reset." onChange={(value) => changeMetabolism("initial_energy_fraction", value)} />
          <NumberField label="Basal energy cost (units/step)" value={draft.physiology.metabolism.basal_energy_cost} min={0.01} max={1_000_000} step={0.1} help="Energy consumed during an awake step." onChange={(value) => changeMetabolism("basal_energy_cost", value)} />
          <NumberField label="Movement energy cost (units/action)" value={draft.physiology.move_energy_cost} min={0} max={1_000_000} step={0.1} help="Additional energy spent moving." onChange={(value) => changePhysiology("move_energy_cost", value)} />
          <NumberField label="Energy restored per food unit" value={draft.physiology.plant_nutrition} min={0} max={1_000_000} step={0.1} help="Nutrition value assigned to food, including food already in the world." onChange={(value) => changePhysiology("plant_nutrition", value)} />
          <NumberField label="Sleep energy cost (units/step)" value={draft.physiology.metabolism.sleep_energy_cost} min={0.01} max={1_000_000} step={0.1} help="Sleep costs energy but does not restore it." onChange={(value) => changeMetabolism("sleep_energy_cost", value)} />
          <NumberField label="Maximum fatigue (units)" value={draft.physiology.metabolism.max_fatigue} min={0.01} max={1_000_000} step={0.1} help="Fatigue capacity; current fatigue is capped when reduced." onChange={(value) => changeMetabolism("max_fatigue", value)} />
          <NumberField label="Initial fatigue fraction" value={draft.physiology.metabolism.initial_fatigue_fraction} min={0} max={1} step={0.01} help="Starting fatigue as a fraction of maximum fatigue, applied on reset." onChange={(value) => changeMetabolism("initial_fatigue_fraction", value)} />
          <NumberField label="Awake fatigue gain (units/step)" value={draft.physiology.metabolism.awake_fatigue_gain} min={0.01} max={1_000_000} step={0.1} help="Fatigue accumulated independently of energy." onChange={(value) => changeMetabolism("awake_fatigue_gain", value)} />
          <NumberField label="Movement fatigue gain (units/action)" value={draft.physiology.move_fatigue_gain} min={0} max={1_000_000} step={0.1} help="Additional fatigue from movement." onChange={(value) => changePhysiology("move_fatigue_gain", value)} />
          <NumberField label="Collection energy cost (units/action)" value={draft.physiology.collect_energy_cost} min={0} max={1_000_000} step={0.1} help="Additional energy spent collecting food." onChange={(value) => changePhysiology("collect_energy_cost", value)} />
          <NumberField label="Collection fatigue gain (units/action)" value={draft.physiology.collect_fatigue_gain} min={0} max={1_000_000} step={0.1} help="Additional fatigue from collecting food." onChange={(value) => changePhysiology("collect_fatigue_gain", value)} />
          <NumberField label="Sleep recovery (units/step)" value={draft.physiology.metabolism.sleep_recovery} min={0.01} max={1_000_000} step={0.1} help="Fatigue reduction while sleeping." onChange={(value) => changeMetabolism("sleep_recovery", value)} />
          <NumberField label="Activity fatigue limit" value={draft.physiology.metabolism.activity_fatigue_limit} min={0.01} max={1} step={0.01} help="Movement and collection are blocked at this fraction of maximum fatigue." onChange={(value) => changeMetabolism("activity_fatigue_limit", value)} />
          <NumberField label="Inventory capacity (food units)" value={draft.physiology.inventory_capacity} min={0} max={1000} help="Maximum food units carried." onChange={(value) => changePhysiology("inventory_capacity", value)} />
          <NumberField label="Food consumed per eat action (units)" value={draft.physiology.food_units_per_eat} min={1} max={1000} help="Maximum food units consumed in one eat action." onChange={(value) => changePhysiology("food_units_per_eat", value)} />
        </div>
        <div className="config-actions">
          <button className="button button-primary" disabled={saving !== null || configLocked} onClick={() => void save("physiology")}>{saving === "physiology" ? "Applying…" : "Apply physiology"}</button>
          <button className="button button-outline" disabled={saving !== null || configLocked} onClick={() => void save("physiology", true)}>Reset section</button>
        </div>
      </details>

      <details className="config-section">
        <summary>Brain &amp; training</summary>
        <p>Perception radius applies to the live rabbit immediately and to new training runs. Apply the PPO hyperparameters below before starting a new training session; they do not edit a loaded policy, its learned weights, or optimizer state.</p>
        <div className="config-fields">
          <NumberField label="Perception radius (cells)" value={draft.brain.perception_radius} min={0} max={20} help={`Manhattan distance of plant cells included in the observation (${8 + 2 * draft.brain.perception_radius * (draft.brain.perception_radius + 1)} inputs).`} onChange={(value) => changeBrain("perception_radius", value)} />
          <NumberField label="Learning rate" value={draft.brain.learning_rate} min={0.000001} max={1} step={0.000001} help="Optimizer step size; larger values learn faster but can destabilize training." onChange={(value) => changeBrain("learning_rate", value)} />
          <NumberField label="Discount factor (gamma)" value={draft.brain.gamma} min={0} max={1} step={0.001} help="Weight given to future rewards." onChange={(value) => changeBrain("gamma", value)} />
          <NumberField label="Rollout length (steps)" value={draft.brain.n_steps} min={2} max={100000} help="Steps collected per PPO update; at least 2 for advantage normalization." onChange={(value) => changeBrain("n_steps", value)} />
          <NumberField label="Batch size (samples)" value={draft.brain.batch_size} min={2} max={100000} help="Between 2 and rollout length; preferably a divisor of rollout length." onChange={(value) => changeBrain("batch_size", value)} />
          <NumberField label="Entropy coefficient" value={draft.brain.ent_coef} min={0} max={1000} step={0.001} help="Encourages action diversity during training. Increasing it may help exploration, but too much prevents a focused policy." onChange={(value) => changeBrain("ent_coef", value)} />
          <NumberField label="Update epochs" value={draft.brain.n_epochs} min={1} max={1000} help="Optimization passes over each rollout; more passes cost time and can overfit recent experience." onChange={(value) => changeBrain("n_epochs", value)} />
          <NumberField label="GAE lambda" value={draft.brain.gae_lambda} min={0} max={1} step={0.01} help="Advantage-estimation tradeoff: higher values use longer returns with more variance." onChange={(value) => changeBrain("gae_lambda", value)} />
          <NumberField label="Policy clip range" value={draft.brain.clip_range} min={0.001} max={1} step={0.001} help="Limits the PPO probability-ratio objective; smaller values make updates more conservative." onChange={(value) => changeBrain("clip_range", value)} />
          <NumberField label="Value loss coefficient" value={draft.brain.vf_coef} min={0} max={1000} step={0.01} help="Weight of the critic's value-prediction loss relative to policy learning." onChange={(value) => changeBrain("vf_coef", value)} />
          <NumberField label="Maximum gradient norm" value={draft.brain.max_grad_norm} min={0.001} max={1000} step={0.001} help="Clips gradient magnitude to reduce excessively large optimizer updates." onChange={(value) => changeBrain("max_grad_norm", value)} />
          <label className="config-field">
            <span>Target KL (optional)</span>
            <input type="number" min={0.000001} max={1} step={0.000001}
              value={draft.brain.target_kl ?? ""} placeholder="Disabled"
              onChange={(event) => changeBrain("target_kl", event.target.value === "" ? null : Number(event.target.value))}
            />
            <small>Stops optimization early when approximate KL exceeds 1.5 times this target. Blank disables the limit.</small>
          </label>
          <div className="config-field">
            <span>Policy architecture</span>
            <b>PPO · MLP · 8 fixed actions</b>
            <small>Action definitions remain fixed to preserve policy compatibility.</small>
          </div>
        </div>
        <p>Hyperparameters alone do not guarantee food-seeking behavior. Compare newly trained policies across multiple seeds; rewards, observations, and training budget also affect the result.</p>
        {policyLoaded && <p className="config-notice">The active policy was trained with a perception radius of {config.brain.perception_radius}. A different radius changes the observation size, so applying it unloads the policy and the rabbit runs idle until you load or train a policy with the new radius.</p>}
        <div className="config-actions">
          <button className="button button-primary" disabled={saving !== null || configLocked} onClick={() => void save("brain", false, applyUnloadsPolicy)}>{saving === "brain" ? "Applying…" : applyUnloadsPolicy ? "Apply & unload policy" : "Apply brain settings"}</button>
          <button className="button button-outline" disabled={saving !== null || configLocked} onClick={() => void save("brain", true, resetUnloadsPolicy)}>{resetUnloadsPolicy ? "Reset & unload policy" : "Reset section"}</button>
        </div>
      </details>
    </section>
  );
}
