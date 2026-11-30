"use client";

import { NumberField } from "@/components/ConfigurationPanel";
import type { BrainConfig, RabbitPhysiologyConfig } from "@/lib/types";

export function PhysiologyFields({ value, onChange }: {
  value: RabbitPhysiologyConfig;
  onChange: (value: RabbitPhysiologyConfig) => void;
}) {
  function change<K extends keyof RabbitPhysiologyConfig>(key: K, next: RabbitPhysiologyConfig[K]) {
    onChange({ ...value, [key]: next });
  }
  function changeMetabolism<K extends keyof RabbitPhysiologyConfig["metabolism"]>(
    key: K, next: RabbitPhysiologyConfig["metabolism"][K],
  ) {
    onChange({ ...value, metabolism: { ...value.metabolism, [key]: next } });
  }
  return (
    <>
      <p className="config-scope">Energy and fatigue remain independent. Eating restores energy; movement consumes energy; waking accumulates fatigue; sleep reduces fatigue and still costs energy.</p>
      <div className="config-fields">
        <NumberField label="Maximum energy (units)" value={value.metabolism.max_energy} min={0.01} max={1_000_000} step={0.1} help="Energy capacity; current energy is capped when reduced." onChange={(next) => changeMetabolism("max_energy", next)} />
        <NumberField label="Initial energy fraction" value={value.metabolism.initial_energy_fraction} min={0.01} max={1} step={0.01} help="Starting energy as a fraction of maximum energy, applied on reset." onChange={(next) => changeMetabolism("initial_energy_fraction", next)} />
        <NumberField label="Basal energy cost (units/step)" value={value.metabolism.basal_energy_cost} min={0.01} max={1_000_000} step={0.1} help="Energy consumed during an awake step." onChange={(next) => changeMetabolism("basal_energy_cost", next)} />
        <NumberField label="Movement energy cost (units/action)" value={value.move_energy_cost} min={0} max={1_000_000} step={0.1} help="Additional energy spent moving." onChange={(next) => change("move_energy_cost", next)} />
        <NumberField label="Energy restored per food unit" value={value.plant_nutrition} min={0} max={1_000_000} step={0.1} help="Nutrition value assigned to food, including food already in the world." onChange={(next) => change("plant_nutrition", next)} />
        <NumberField label="Sleep energy cost (units/step)" value={value.metabolism.sleep_energy_cost} min={0.01} max={1_000_000} step={0.1} help="Sleep costs energy but does not restore it." onChange={(next) => changeMetabolism("sleep_energy_cost", next)} />
        <NumberField label="Maximum fatigue (units)" value={value.metabolism.max_fatigue} min={0.01} max={1_000_000} step={0.1} help="Fatigue capacity; current fatigue is capped when reduced." onChange={(next) => changeMetabolism("max_fatigue", next)} />
        <NumberField label="Initial fatigue fraction" value={value.metabolism.initial_fatigue_fraction} min={0} max={1} step={0.01} help="Starting fatigue as a fraction of maximum fatigue, applied on reset." onChange={(next) => changeMetabolism("initial_fatigue_fraction", next)} />
        <NumberField label="Awake fatigue gain (units/step)" value={value.metabolism.awake_fatigue_gain} min={0.01} max={1_000_000} step={0.1} help="Fatigue accumulated independently of energy." onChange={(next) => changeMetabolism("awake_fatigue_gain", next)} />
        <NumberField label="Movement fatigue gain (units/action)" value={value.move_fatigue_gain} min={0} max={1_000_000} step={0.1} help="Additional fatigue from movement." onChange={(next) => change("move_fatigue_gain", next)} />
        <NumberField label="Collection energy cost (units/action)" value={value.collect_energy_cost} min={0} max={1_000_000} step={0.1} help="Additional energy spent collecting food." onChange={(next) => change("collect_energy_cost", next)} />
        <NumberField label="Collection fatigue gain (units/action)" value={value.collect_fatigue_gain} min={0} max={1_000_000} step={0.1} help="Additional fatigue from collecting food." onChange={(next) => change("collect_fatigue_gain", next)} />
        <NumberField label="Sleep recovery (units/step)" value={value.metabolism.sleep_recovery} min={0.01} max={1_000_000} step={0.1} help="Fatigue reduction while sleeping." onChange={(next) => changeMetabolism("sleep_recovery", next)} />
        <NumberField label="Activity fatigue limit" value={value.metabolism.activity_fatigue_limit} min={0.01} max={1} step={0.01} help="Movement and collection are blocked at this fraction of maximum fatigue." onChange={(next) => changeMetabolism("activity_fatigue_limit", next)} />
        <NumberField label="Inventory capacity (food units)" value={value.inventory_capacity} min={0} max={1000} help="Maximum food units carried." onChange={(next) => change("inventory_capacity", next)} />
        <NumberField label="Food consumed per eat action (units)" value={value.food_units_per_eat} min={1} max={1000} help="Maximum food units consumed in one eat action." onChange={(next) => change("food_units_per_eat", next)} />
      </div>
    </>
  );
}

export function BrainFields({ value, onChange }: {
  value: BrainConfig;
  onChange: (value: BrainConfig) => void;
}) {
  function change<K extends keyof BrainConfig>(key: K, next: BrainConfig[K]) {
    onChange({ ...value, [key]: next });
  }
  return (
    <>
      <p className="config-scope">Perception radius applies to a rabbit immediately. PPO parameters affect new training runs, not a loaded policy&apos;s learned weights or optimizer state.</p>
      <div className="config-fields">
        <NumberField label="Perception radius (cells)" value={value.perception_radius} min={0} max={20} help={`Manhattan distance of plant cells included in the observation (${8 + 2 * value.perception_radius * (value.perception_radius + 1)} inputs).`} onChange={(next) => change("perception_radius", next)} />
        <NumberField label="Learning rate" value={value.learning_rate} min={0.000001} max={1} step={0.000001} help="Optimizer step size; larger values learn faster but can destabilize training." onChange={(next) => change("learning_rate", next)} />
        <NumberField label="Discount factor (gamma)" value={value.gamma} min={0} max={1} step={0.001} help="Weight given to future rewards." onChange={(next) => change("gamma", next)} />
        <NumberField label="Rollout length (steps)" value={value.n_steps} min={2} max={100000} help="Steps collected per PPO update; at least 2 for advantage normalization." onChange={(next) => change("n_steps", next)} />
        <NumberField label="Batch size (samples)" value={value.batch_size} min={2} max={100000} help="Between 2 and rollout length; preferably a divisor of rollout length." onChange={(next) => change("batch_size", next)} />
        <NumberField label="Entropy coefficient" value={value.ent_coef} min={0} max={1000} step={0.001} help="Encourages action diversity; too much prevents a focused policy." onChange={(next) => change("ent_coef", next)} />
        <NumberField label="Update epochs" value={value.n_epochs} min={1} max={1000} help="Optimization passes over each rollout; more passes cost time and can overfit recent experience." onChange={(next) => change("n_epochs", next)} />
        <NumberField label="GAE lambda" value={value.gae_lambda} min={0} max={1} step={0.01} help="Advantage-estimation tradeoff: higher values use longer returns with more variance." onChange={(next) => change("gae_lambda", next)} />
        <NumberField label="Policy clip range" value={value.clip_range} min={0.001} max={1} step={0.001} help="Limits the PPO probability-ratio objective; smaller values make updates more conservative." onChange={(next) => change("clip_range", next)} />
        <NumberField label="Value loss coefficient" value={value.vf_coef} min={0} max={1000} step={0.01} help="Weight of the critic's value-prediction loss relative to policy learning." onChange={(next) => change("vf_coef", next)} />
        <NumberField label="Maximum gradient norm" value={value.max_grad_norm} min={0.001} max={1000} step={0.001} help="Clips gradient magnitude to reduce excessively large optimizer updates." onChange={(next) => change("max_grad_norm", next)} />
        <label className="config-field">
          <span>Target KL (optional)</span>
          <input type="number" min={0.000001} max={1} step={0.000001}
            value={value.target_kl ?? ""} placeholder="Disabled"
            onChange={(event) => change("target_kl", event.target.value === "" ? null : Number(event.target.value))}
          />
          <small>Stops optimization early when approximate KL exceeds 1.5 times this target. Blank disables the limit.</small>
        </label>
        <div className="config-field">
          <span>Policy architecture</span><b>PPO · MLP · 8 fixed actions</b>
          <small>Action definitions remain fixed to preserve policy compatibility.</small>
        </div>
      </div>
      <p className="config-scope">Hyperparameters alone do not guarantee food-seeking behavior. Compare newly trained policies across multiple seeds.</p>
    </>
  );
}
