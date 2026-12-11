"use client";

import { useEffect, useState } from "react";
import { apiRequest } from "@/lib/api";
import type { EnvironmentConfig, SimulationConfig } from "@/lib/types";

export function NumberField({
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

export function EnvironmentSettings({
  configLoaded, config, running, configLocked, saving,
  onSavingChange, onConfigChange, onDirtyChange, onError,
}: {
  configLoaded: boolean;
  config: SimulationConfig;
  running: boolean;
  configLocked: boolean;
  saving: boolean;
  onSavingChange: (saving: boolean) => void;
  onConfigChange: (config: SimulationConfig) => void;
  onDirtyChange: (dirty: boolean) => void;
  onError: (message: string | null) => void;
}) {
  const [draft, setDraft] = useState(config.environment);
  const [synced, setSynced] = useState(config.environment);

  if (configLoaded && JSON.stringify(synced) !== JSON.stringify(config.environment)) {
    setSynced(config.environment);
    setDraft(config.environment);
  }

  const dirty = JSON.stringify(draft) !== JSON.stringify(config.environment);
  useEffect(() => onDirtyChange(dirty), [dirty, onDirtyChange]);

  function changeEnvironment<K extends keyof EnvironmentConfig>(key: K, value: EnvironmentConfig[K]) {
    setDraft((current) => ({ ...current, [key]: value }));
  }

  async function save(reset = false) {
    onSavingChange(true);
    onError(null);
    try {
      const updated = await apiRequest<SimulationConfig>(
        `/simulation/config/environment${reset ? "/reset" : ""}`,
        reset ? "POST" : "PATCH", reset ? undefined : draft,
      );
      // Environment responses contain the primary rabbit, which may not be selected.
      onConfigChange({ ...config, environment: updated.environment });
      setDraft(updated.environment);
      setSynced(updated.environment);
    } catch (reason) {
      onError(reason instanceof Error ? reason.message : "Configuration update failed.");
    } finally {
      onSavingChange(false);
    }
  }

  const dimensionsChanged = draft.width !== config.environment.width
    || draft.height !== config.environment.height;
  const effectiveFoodLimit = draft.max_food
    ?? Math.ceil(draft.width * draft.height * draft.initial_food_density);
  const dimensionPreset = [
    { name: "small", width: 10, height: 10 },
    { name: "medium", width: 20, height: 20 },
    { name: "large", width: 30, height: 30 },
  ].find((preset) => (
    preset.width === draft.width && preset.height === draft.height
  ))?.name ?? "custom";

  if (!configLoaded) {
    return <p className="config-scope">Loading environment settings…</p>;
  }

  return (
    <>
      <p className="config-scope">Environment settings are shared by all rabbits.</p>
      {configLocked && <p className="config-notice">Live training is shown. Use “Return to simulation” in the Training controls before applying configuration changes.</p>}
      <details className="config-section" open>
        <summary>World &amp; food</summary>
        <p>Changing initial food density adjusts food in the current world immediately, up to the food cap, without resetting the rabbit. Spawn behavior changes take effect on the next simulation step. Resizing requires a pause and starts a fresh world; the loaded policy is preserved.</p>
        <div className="config-fields">
          <label className="config-field">
            <span>World size preset</span>
            <select
              value={dimensionPreset}
              onChange={(event) => {
                const preset = event.target.value === "small" ? [10, 10]
                  : event.target.value === "medium" ? [20, 20]
                    : event.target.value === "large" ? [30, 30] : null;
                if (preset) {
                  changeEnvironment("width", preset[0]);
                  changeEnvironment("height", preset[1]);
                }
              }}
            >
              <option value="custom">Custom dimensions</option>
              <option value="small">Small · 10 × 10</option>
              <option value="medium">Medium · 20 × 20</option>
              <option value="large">Large · 30 × 30</option>
            </select>
            <small>Presets only set dimensions; choose custom to edit them independently.</small>
          </label>
          <NumberField label="World width (cells)" value={draft.width} min={1} max={250} help="Horizontal cells; coordinates remain integer grid positions." onChange={(value) => changeEnvironment("width", value)} />
          <NumberField label="World height (cells)" value={draft.height} min={1} max={250} help="Vertical cells; visualization preserves square cells." onChange={(value) => changeEnvironment("height", value)} />
          <NumberField label="Initial food density (%)" value={Number((draft.initial_food_density * 100).toFixed(6))} min={0} max={100} help="Percentage of cells populated on creation; applying a change also adjusts the current food population. Enter 40 for 40%." onChange={(value) => changeEnvironment("initial_food_density", value / 100)} />
          <NumberField label="Spawn rate (events/step)" value={draft.food_spawn_rate} min={0} max={1} step={0.01} help="Chance of one spawn event per simulation step." onChange={(value) => changeEnvironment("food_spawn_rate", value)} />
          <NumberField label="Minimum food per event" value={draft.min_food_per_spawn} min={1} max={1000} help="Random uniform quantity per event." onChange={(value) => changeEnvironment("min_food_per_spawn", value)} />
          <NumberField label="Maximum food per event" value={draft.max_food_per_spawn} min={1} max={1000} help="Random uniform quantity per event." onChange={(value) => changeEnvironment("max_food_per_spawn", value)} />
          <label className="config-field">
            <span>Maximum food in world (units)</span>
            <input
              type="number"
              min={0}
              max={1_000_000}
              value={draft.max_food ?? ""}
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
          <button className="button button-primary" disabled={saving || configLocked || !configLoaded} onClick={() => void save()}>{saving ? "Applying…" : "Apply environment"}</button>
          <button className="button button-outline" disabled={saving || configLocked || !configLoaded} onClick={() => void save(true)}>Reset section</button>
        </div>
      </details>
    </>
  );
}
