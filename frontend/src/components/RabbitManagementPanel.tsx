"use client";

import { useState } from "react";
import { API_URL } from "@/lib/types";
import type { AgentSnapshot, RabbitProfile, SimulationSnapshot } from "@/lib/types";

type Props = {
  rabbits: AgentSnapshot[];
  selectedId: string | null;
  presets: RabbitProfile[];
  hasUnsavedConfig: boolean;
  onSelect: (identifier: string) => void;
  onSnapshot: (snapshot: SimulationSnapshot, selectedId?: string) => void;
  onPresetsChange: (presets: RabbitProfile[]) => void;
  onError: (message: string | null) => void;
};

async function request<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: "no-store",
  });
  if (!response.ok) {
    const detail = await response.json().catch(() => null);
    throw new Error(detail?.detail ?? `Backend returned ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export function RabbitManagementPanel({
  rabbits,
  selectedId,
  presets,
  hasUnsavedConfig,
  onSelect,
  onSnapshot,
  onPresetsChange,
  onError,
}: Props) {
  const [presetId, setPresetId] = useState("");
  const [presetName, setPresetName] = useState("");
  const [rabbitNames, setRabbitNames] = useState<Record<string, string>>({});
  const [pending, setPending] = useState(false);
  const selected = rabbits.find((rabbit) => rabbit.identifier === selectedId);
  const selectedPreset = presets.find((preset) => preset.identifier === presetId);
  const activeName = selectedId
    ? rabbitNames[selectedId] ?? selected?.display_name ?? ""
    : "";

  async function refreshSnapshot(nextSelectedId?: string) {
    const snapshot = await request<SimulationSnapshot>("/simulation/state");
    onSnapshot(snapshot, nextSelectedId);
  }

  async function refreshPresets() {
    onPresetsChange(await request<RabbitProfile[]>("/simulation/rabbit-presets"));
  }

  async function run(operation: () => Promise<void>) {
    setPending(true);
    onError(null);
    try {
      await operation();
    } catch (reason) {
      onError(reason instanceof Error ? reason.message : "Rabbit management request failed.");
    } finally {
      setPending(false);
    }
  }

  return (
    <section className="panel rabbit-management">
      <div className="panel-header">
        <div><p className="section-label">POPULATION</p><h2>Rabbit management</h2></div>
        <span className="metrics-source">{rabbits.filter((rabbit) => rabbit.active).length} ACTIVE · {rabbits.length} TOTAL</span>
      </div>
      <div className="rabbit-roster" role="list" aria-label="Rabbits in this simulation">
        {rabbits.map((rabbit) => (
          <button
            type="button"
            className={`rabbit-card ${rabbit.identifier === selectedId ? "rabbit-card-selected" : ""}`}
            key={rabbit.identifier}
            onClick={() => onSelect(rabbit.identifier)}
            aria-pressed={rabbit.identifier === selectedId}
          >
            <span className="rabbit-card-icon" aria-hidden="true" />
            <span className="rabbit-card-copy"><b>{rabbit.display_name}</b><small>{rabbit.active ? "Active" : rabbit.alive ? "Episode complete" : "Deceased"}</small></span>
            <span className={`rabbit-policy-dot ${rabbit.policy_loaded ? "rabbit-policy-loaded" : ""}`} title={rabbit.policy_loaded ? `Using ${rabbit.policy_name}` : rabbit.policy_name ? `Checkpoint unavailable: ${rabbit.policy_name}` : "No assigned brain"} />
          </button>
        ))}
      </div>
      {selected && (
        <div className="rabbit-management-fields">
          <label className="config-field">
            <span>Selected rabbit name</span>
            <input maxLength={80} value={activeName} onChange={(event) => setRabbitNames((current) => ({ ...current, [selected.identifier]: event.target.value }))} />
            <small>{hasUnsavedConfig ? "Physiology or brain changes are not applied yet." : selected.policy_loaded ? `Assigned brain: ${selected.policy_name}` : selected.policy_error ?? (selected.policy_name ? `Assigned checkpoint is unavailable: ${selected.policy_name}` : "No trained brain assigned; the rabbit idles unless manually controlled.")}</small>
          </label>
          <div className="rabbit-management-actions">
            <button type="button" className="button button-outline" disabled={pending || !activeName.trim() || activeName.trim() === selected.display_name} onClick={() => void run(async () => {
              await request(`/simulation/rabbits/${selected.identifier}/rename`, "POST", { display_name: activeName.trim() });
              setRabbitNames((current) => ({ ...current, [selected.identifier]: activeName.trim() }));
              await refreshSnapshot(selected.identifier);
            })}>Rename</button>
            <button type="button" className="button button-outline" disabled={pending || rabbits.length >= 62500} onClick={() => void run(async () => {
              const duplicate = await request<AgentSnapshot>(`/simulation/rabbits/${selected.identifier}/duplicate`, "POST", { display_name: activeName.trim() ? `${activeName.trim()} copy` : undefined });
              await refreshSnapshot(duplicate.identifier);
            })}>Duplicate</button>
            <button type="button" className="button button-outline" disabled={pending || hasUnsavedConfig} title={hasUnsavedConfig ? "Apply the selected rabbit's changes before saving a preset." : undefined} onClick={() => void run(async () => {
              await request<RabbitProfile>(`/simulation/rabbits/${selected.identifier}/save-preset`, "POST");
              await refreshPresets();
            })}>Save as preset</button>
            <button type="button" className="button button-outline" disabled={pending || rabbits.length <= 1} onClick={() => void run(async () => {
              if (!window.confirm(`Remove ${selected.display_name} from this simulation? Saved presets and checkpoints will be kept.`)) return;
              const next = await request<SimulationSnapshot>(`/simulation/rabbits/${selected.identifier}`, "DELETE");
              onSnapshot(next, next.agents[0]?.identifier);
            })}>Remove rabbit</button>
          </div>
        </div>
      )}
      <div className="rabbit-presets">
        <label className="config-field">
          <span>Saved rabbit presets</span>
          <select value={presetId} onChange={(event) => {
            const value = event.target.value;
            setPresetId(value);
            const preset = presets.find((item) => item.identifier === value);
            if (preset) setPresetName(preset.display_name);
          }}>
            <option value="">Choose a saved rabbit</option>
            {presets.map((preset) => <option key={preset.identifier} value={preset.identifier}>{preset.display_name}</option>)}
          </select>
          <small>Preset profiles store physiology, training settings, and an optional checkpoint reference.</small>
        </label>
        <div className="rabbit-management-actions">
          <button type="button" className="button button-outline" disabled={pending || !presetId} onClick={() => void run(async () => {
            const rabbit = await request<AgentSnapshot>(`/simulation/rabbit-presets/${presetId}/load`, "POST");
            await refreshSnapshot(rabbit.identifier);
          })}>Load preset</button>
          <button type="button" className="button button-outline" disabled={pending || !selectedPreset || !presetName.trim()} onClick={() => void run(async () => {
            await request<RabbitProfile>(`/simulation/rabbit-presets/${presetId}/rename`, "POST", { display_name: presetName.trim() });
            await refreshPresets();
          })}>Rename preset</button>
          <button type="button" className="button button-outline" disabled={pending || !selectedPreset} onClick={() => void run(async () => {
            const target = selectedPreset;
            if (!target || !window.confirm(`Delete the saved preset “${target.display_name}”? Its PPO checkpoint will not be deleted.`)) return;
            await request(`/simulation/rabbit-presets/${presetId}`, "DELETE");
            setPresetId("");
            await refreshPresets();
          })}>Delete preset</button>
        </div>
      </div>
      <div className="rabbit-management-footer">
        <button type="button" className="button button-primary" disabled={pending} onClick={() => void run(async () => {
          const rabbit = await request<AgentSnapshot>("/simulation/rabbits", "POST", {
            display_name: activeName.trim() || `Rabbit ${rabbits.length + 1}`,
          });
          await refreshSnapshot(rabbit.identifier);
        })}>Add rabbit</button>
        {hasUnsavedConfig && <span role="status">Apply rabbit settings before saving a preset.</span>}
      </div>
    </section>
  );
}
