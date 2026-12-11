"use client";

import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { apiRequest as request } from "@/lib/api";
import type {
  AgentSnapshot, BrainPreset, PhysiologyPreset, RabbitProfile, SimulationConfig,
  SimulationSnapshot,
} from "@/lib/types";

type Props = {
  rabbits: AgentSnapshot[];
  selectedId: string | null;
  presets: RabbitProfile[];
  hasUnsavedConfig: boolean;
  configLocked: boolean;
  configurationMode: "simulation" | "training";
  policyControls: ReactNode;
  onSelect: (identifier: string) => void;
  onSnapshot: (snapshot: SimulationSnapshot, selectedId?: string) => void;
  onPresetsChange: (presets: RabbitProfile[]) => void;
  onError: (message: string | null) => void;
};

export function RabbitManagementPanel({
  rabbits,
  selectedId,
  presets,
  hasUnsavedConfig,
  configLocked,
  configurationMode,
  policyControls,
  onSelect,
  onSnapshot,
  onPresetsChange,
  onError,
}: Props) {
  const [presetId, setPresetId] = useState("");
  const [presetName, setPresetName] = useState("");
  const [newRabbitName, setNewRabbitName] = useState<string | null>(null);
  const [defaultRabbitName, setDefaultRabbitName] = useState("");
  const [physiologySelections, setPhysiologySelections] = useState<Record<string, string>>({});
  const [physiologyPresets, setPhysiologyPresets] = useState<PhysiologyPreset[]>([]);
  const [brainSelections, setBrainSelections] = useState<Record<string, string>>({});
  const [brainPresets, setBrainPresets] = useState<BrainPreset[]>([]);
  const [brainPresetError, setBrainPresetError] = useState<string | null>(null);
  const [rabbitNames, setRabbitNames] = useState<Record<string, string>>({});
  const [pending, setPending] = useState(false);
  const [dialogError, setDialogError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const addDialog = useRef<HTMLDialogElement>(null);
  const addButton = useRef<HTMLButtonElement>(null);
  const selected = rabbits.find((rabbit) => rabbit.identifier === selectedId);
  const selectedPreset = presets.find((preset) => preset.identifier === presetId);
  const rabbitName = newRabbitName ?? selectedPreset?.display_name ?? defaultRabbitName;
  const physiologyPresetId = selectedId ? physiologySelections[selectedId] ?? "" : "";
  const brainPresetId = selectedId ? brainSelections[selectedId] ?? "" : "";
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

  useEffect(() => {
    let active = true;
    void request<PhysiologyPreset[]>("/simulation/parameter-presets/physiology").then(
      (next) => {
        if (active) setPhysiologyPresets(next);
      },
    ).catch((reason: unknown) => {
      if (active) {
        onError(reason instanceof Error ? reason.message : "Could not load physiology presets.");
      }
    });
    return () => { active = false; };
  }, [onError]);

  useEffect(() => {
    let active = true;
    void request<BrainPreset[]>("/simulation/parameter-presets/brain").then((next) => {
      if (active) {
        setBrainPresets(next);
        setBrainPresetError(null);
      }
    }).catch((reason: unknown) => {
      if (active) {
        setBrainPresetError(reason instanceof Error ? reason.message : "Could not load brain presets.");
      }
    });
    return () => { active = false; };
  }, []);

  async function run(operation: () => Promise<void>, inDialog = false) {
    setPending(true);
    onError(null);
    setDialogError(null);
    setNotice(null);
    try {
      await operation();
    } catch (reason) {
      const message = reason instanceof Error ? reason.message : "Rabbit management request failed.";
      if (inDialog) setDialogError(message);
      else onError(message);
    } finally {
      setPending(false);
    }
  }

  function openAddDialog() {
    setPresetId("");
    setNewRabbitName(null);
    setDefaultRabbitName(`Rabbit ${rabbits.length + 1}`);
    setDialogError(null);
    addDialog.current?.showModal();
  }

  async function applyBrainPreset(preset: BrainPreset) {
    if (!selected) return;
    const unloadPolicy = selected.policy_loaded
      && selected.perception_radius !== preset.parameters.perception_radius;
    if (unloadPolicy && !window.confirm(
      `Changing perception radius unloads ${selected.display_name}'s policy. Its saved checkpoint will not be deleted. Apply "${preset.display_name}"?`,
    )) return;
    await request<SimulationConfig>(
      `/simulation/config/brain?rabbit_id=${encodeURIComponent(selected.identifier)}${unloadPolicy ? "&unload_policy=true" : ""}`,
      "PATCH", preset.parameters,
    );
    setBrainSelections((current) => ({ ...current, [selected.identifier]: preset.identifier }));
    await refreshSnapshot(selected.identifier);
    setNotice(`Applied ${preset.display_name} to ${selected.display_name}${unloadPolicy ? " and unloaded its policy" : ""}.`);
  }

  return (
    <section className="panel rabbit-management">
      <div className="panel-header">
        <div><p className="section-label">POPULATION</p><h2>Rabbit management</h2></div>
        <span className="metrics-source">{rabbits.filter((rabbit) => rabbit.active).length} ACTIVE · {rabbits.length} TOTAL</span>
      </div>
      <div className="rabbit-roster" role="list" aria-label="Rabbits in this simulation">
        {rabbits.map((rabbit) => (
          <div role="listitem" key={rabbit.identifier}>
            <button
              type="button"
              className={`rabbit-card ${rabbit.identifier === selectedId ? "rabbit-card-selected" : ""}`}
              onClick={() => onSelect(rabbit.identifier)}
              aria-pressed={rabbit.identifier === selectedId}
            >
              <span className="rabbit-card-icon" aria-hidden="true" />
              <span className="rabbit-card-copy"><b>{rabbit.display_name}</b><small>{rabbit.active ? "Active" : rabbit.alive ? "Episode complete" : "Deceased"}</small></span>
              <span className={`rabbit-policy-dot ${rabbit.policy_loaded ? "rabbit-policy-loaded" : ""}`} title={rabbit.policy_loaded ? `Using ${rabbit.policy_name}` : rabbit.policy_name ? `Checkpoint unavailable: ${rabbit.policy_name}` : "No assigned brain"} />
            </button>
          </div>
        ))}
        <div role="listitem">
          <button ref={addButton} type="button" className="button button-primary rabbit-add-button"
            disabled={pending || configLocked} onClick={openAddDialog}
            title={configLocked ? "Return to simulation before adding rabbits." : undefined}>
            <span aria-hidden="true">+</span> Add rabbit
          </button>
        </div>
      </div>
      {selected && (
        <div className="rabbit-management-fields">
          <label className="config-field">
            <span>Selected rabbit name</span>
            <input maxLength={80} value={activeName} onChange={(event) => setRabbitNames((current) => ({ ...current, [selected.identifier]: event.target.value }))} />
            <small>{hasUnsavedConfig ? "Configuration changes are not applied yet." : selected.policy_loaded ? `Assigned brain: ${selected.policy_name}` : selected.policy_error ?? (selected.policy_name ? `Assigned checkpoint is unavailable: ${selected.policy_name}` : "No trained brain assigned; the rabbit idles unless manually controlled.")}</small>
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
            <button type="button" className="button button-outline" disabled={pending || hasUnsavedConfig} title={hasUnsavedConfig ? "Apply configuration changes before saving a preset." : undefined} onClick={() => void run(async () => {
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
      {configurationMode === "training" ? (
        <section className="control-section rabbit-policy-controls"
          aria-labelledby="rabbit-brain-preset-heading">
          <h3 id="rabbit-brain-preset-heading">
            Saved brain &amp; training preset for {selected?.display_name ?? "rabbit"}
          </h3>
          <div className="control-row">
            <select className="action-select policy-select"
              aria-label={`Saved brain and training preset for ${selected?.display_name ?? "rabbit"}`}
              value={brainPresetId}
              disabled={pending || configLocked || !selected || brainPresets.length === 0}
              title={configLocked ? "Return to simulation before applying rabbit settings." : undefined}
              onChange={(event) => {
                const preset = brainPresets.find((item) => item.identifier === event.target.value);
                if (preset) void run(() => applyBrainPreset(preset));
              }}>
              <option value="" disabled>Select a saved brain preset</option>
              {brainPresets.map((preset) => (
                <option key={preset.identifier} value={preset.identifier}>
                  {preset.display_name}
                </option>
              ))}
            </select>
            <button type="button" className="button button-outline" disabled={pending || configLocked}
              onClick={() => void run(async () => {
                setBrainPresets(
                  await request<BrainPreset[]>("/simulation/parameter-presets/brain"),
                );
                setBrainPresetError(null);
              })}>Refresh presets</button>
          </div>
          <p>Choosing a preset applies its brain and PPO training parameters to the selected rabbit. Physiology remains unchanged. A different perception radius unloads an assigned policy after confirmation.</p>
          {brainPresetError && <p role="status">{brainPresetError}</p>}
          {!brainPresetError && brainPresets.length === 0 && <p>No saved brain presets found. Create them in the Brain &amp; training page, then refresh.</p>}
          {configLocked && <p>Return to the simulation before changing the selected rabbit&apos;s training parameters.</p>}
        </section>
      ) : policyControls}
      <div className="rabbit-presets">
          <label className="config-field">
            <span>Saved physiology presets</span>
            <select
              value={physiologyPresetId}
              disabled={pending || configLocked || !selected}
              title={configLocked ? "Return to simulation before applying rabbit settings." : undefined}
              onChange={(event) => {
                const preset = physiologyPresets.find((item) => item.identifier === event.target.value);
                if (!selected || !preset) return;
                void run(async () => {
                  await request<SimulationConfig>(
                    `/simulation/config/physiology?rabbit_id=${encodeURIComponent(selected.identifier)}`,
                    "PATCH", preset.parameters,
                  );
                  setPhysiologySelections((current) => ({ ...current, [selected.identifier]: preset.identifier }));
                  await refreshSnapshot(selected.identifier);
                  setNotice(`Applied ${preset.display_name} to ${selected.display_name}.`);
                });
              }}
            >
              <option value="" disabled>Choose a physiology preset</option>
              {physiologyPresets.map((preset) => (
                <option key={preset.identifier} value={preset.identifier}>
                  {preset.display_name}
                </option>
              ))}
            </select>
            <small>
              Choosing a preset applies it to the selected rabbit. Its brain settings and policy remain unchanged.
            </small>
          </label>
      </div>
      {notice && <p className="config-scope" role="status">{notice}</p>}
      <dialog ref={addDialog} className="panel policy-dialog rabbit-add-dialog"
        aria-labelledby="add-rabbit-heading" aria-describedby="add-rabbit-description"
        onCancel={(event) => { if (pending) event.preventDefault(); }}
        onClose={() => addButton.current?.focus()}>
        <form onSubmit={(event) => {
          event.preventDefault();
          void run(async () => {
            const body = { display_name: rabbitName.trim() };
            const rabbit = presetId
              ? await request<AgentSnapshot>(`/simulation/rabbit-presets/${presetId}/load`, "POST", body)
              : await request<AgentSnapshot>("/simulation/rabbits", "POST", body);
            await refreshSnapshot(rabbit.identifier);
            addDialog.current?.close();
          }, true);
        }}>
          <h2 id="add-rabbit-heading">Add rabbit</h2>
          <p id="add-rabbit-description">Create a blank rabbit with default settings, or add one from a saved rabbit preset.</p>
          <fieldset className="rabbit-add-fields" disabled={pending}>
            <label className="config-field">
              <span>Rabbit source</span>
              <select autoFocus value={presetId} onChange={(event) => {
                const value = event.target.value;
                setPresetId(value);
                const preset = presets.find((item) => item.identifier === value);
                if (preset) setPresetName(preset.display_name);
                setDialogError(null);
              }}>
                <option value="">Blank rabbit (default settings)</option>
                {presets.map((preset) => <option key={preset.identifier} value={preset.identifier}>{preset.display_name}</option>)}
              </select>
            </label>
            <label className="config-field">
              <span>Rabbit name</span>
              <input required maxLength={80} value={rabbitName} onChange={(event) => setNewRabbitName(event.target.value)} />
            </label>
            {selectedPreset && (
              <>
                <p className="config-scope">Uses the physiology, brain parameters, and optional policy checkpoint saved in {selectedPreset.display_name}.</p>
                <details className="rabbit-preset-management">
                  <summary>Manage saved preset</summary>
                  <label className="config-field">
                    <span>Preset name</span>
                    <input maxLength={80} value={presetName} onChange={(event) => setPresetName(event.target.value)} />
                  </label>
                  <div className="rabbit-management-actions">
                    <button type="button" className="button button-outline" disabled={!presetName.trim() || presetName.trim() === selectedPreset.display_name} onClick={() => void run(async () => {
                      await request(`/simulation/rabbit-presets/${presetId}/rename`, "POST", { display_name: presetName.trim() });
                      await refreshPresets();
                    }, true)}>Rename preset</button>
                    <button type="button" className="button button-delete" onClick={() => void run(async () => {
                      if (!window.confirm(`Delete the saved preset "${selectedPreset.display_name}"? Its PPO checkpoint will not be deleted.`)) return;
                      await request(`/simulation/rabbit-presets/${presetId}`, "DELETE");
                      setPresetId("");
                      await refreshPresets();
                    }, true)}>Delete preset</button>
                  </div>
                </details>
              </>
            )}
          </fieldset>
          {dialogError && <p className="policy-delete-error" role="alert">{dialogError}</p>}
          <div className="control-row">
            <button type="button" className="button button-outline" disabled={pending} onClick={() => addDialog.current?.close()}>Cancel</button>
            <button type="submit" className="button button-primary" disabled={pending || !rabbitName.trim()}>
              {pending ? "Working..." : presetId ? "Add from preset" : "Create blank rabbit"}
            </button>
          </div>
        </form>
      </dialog>
    </section>
  );
}
