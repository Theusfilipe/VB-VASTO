"use client";

import { useEffect, useRef, useState } from "react";
import { BrainFields, PhysiologyFields } from "@/components/ParameterFields";
import { apiRequest } from "@/lib/api";
import type {
  BrainConfig, ParameterPreset, ParameterPresetData, ParameterPresetKind,
  RabbitPhysiologyConfig, SimulationConfig, SimulationSnapshot,
} from "@/lib/types";

function presetData(preset: ParameterPreset): ParameterPresetData {
  return preset.kind === "physiology"
    ? { kind: preset.kind, display_name: preset.display_name, parameters: preset.parameters }
    : { kind: preset.kind, display_name: preset.display_name, parameters: preset.parameters };
}

async function loadDefaults(kind: ParameterPresetKind): Promise<ParameterPresetData> {
  const path = `/simulation/parameter-presets/${kind}/defaults`;
  return kind === "physiology"
    ? { kind, display_name: "", parameters: await apiRequest<RabbitPhysiologyConfig>(path) }
    : { kind, display_name: "", parameters: await apiRequest<BrainConfig>(path) };
}

export function ParameterPresetManager({ kind }: { kind: ParameterPresetKind }) {
  const [presets, setPresets] = useState<ParameterPreset[]>([]);
  const [defaults, setDefaults] = useState<ParameterPresetData | null>(null);
  const [draft, setDraft] = useState<ParameterPresetData | null>(null);
  const [baseline, setBaseline] = useState<ParameterPresetData | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<SimulationSnapshot | null>(null);
  const [rabbitId, setRabbitId] = useState("");
  const [loading, setLoading] = useState(true);
  const [revision, setRevision] = useState(0);
  const [pending, setPending] = useState<"save" | "delete" | "apply" | "copy" | "refresh" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<ParameterPreset | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const deleteDialog = useRef<HTMLDialogElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const path = `/simulation/parameter-presets/${kind}`;
  const title = kind === "physiology" ? "Rabbit physiology" : "Brain & training parameters";
  const dirty = JSON.stringify(draft) !== JSON.stringify(baseline);
  const selectedPreset = presets.find((preset) => preset.identifier === selectedId);
  const rabbit = snapshot?.agents.find((agent) => agent.identifier === rabbitId);
  const unloadsPolicy = draft?.kind === "brain" && rabbit?.policy_loaded
    && rabbit.perception_radius !== draft.parameters.perception_radius;

  useEffect(() => {
    let active = true;
    void Promise.all([
      apiRequest<ParameterPreset[]>(path),
      loadDefaults(kind),
      apiRequest<SimulationSnapshot>("/simulation/state"),
    ]).then(([saved, initial, state]) => {
      if (!active) return;
      setPresets(saved);
      setDefaults(initial);
      setDraft(initial);
      setBaseline(initial);
      setSelectedId(null);
      setSnapshot(state);
      setRabbitId(state.agents[0]?.identifier ?? "");
      setError(null);
    }).catch((reason: unknown) => {
      if (active) setError(reason instanceof Error ? reason.message : "Could not load parameter presets.");
    }).finally(() => {
      if (active) setLoading(false);
    });
    return () => { active = false; };
  }, [kind, path, revision]);

  function canDiscard() {
    return !dirty || window.confirm("Discard unsaved preset changes?");
  }

  function edit(preset: ParameterPreset | null) {
    if (!canDiscard()) return;
    const next = preset ? presetData(preset) : defaults;
    setSelectedId(preset?.identifier ?? null);
    setDraft(next);
    setBaseline(next);
    setError(null);
    setNotice(null);
  }

  async function save(asNew = false) {
    if (!draft || pending) return;
    if (!draft.display_name.trim()) {
      setError("Enter a preset name before saving.");
      return;
    }
    setPending("save");
    setError(null);
    setNotice(null);
    try {
      const updating = selectedId !== null && !asNew;
      const saved = await apiRequest<ParameterPreset>(
        updating ? `${path}/${selectedId}` : path, updating ? "PUT" : "POST", draft,
      );
      setPresets((current) => [...current.filter((item) => item.identifier !== saved.identifier), saved]
        .sort((a, b) => a.display_name.localeCompare(b.display_name)));
      const next = presetData(saved);
      setSelectedId(saved.identifier);
      setDraft(next);
      setBaseline(next);
      setNotice(`Saved "${saved.display_name}". Apply it below to change a rabbit.`);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not save the preset.");
    } finally {
      setPending(null);
    }
  }

  async function deletePreset() {
    if (!deleteTarget || pending) return;
    setPending("delete");
    setDeleteError(null);
    setNotice(null);
    try {
      await apiRequest(`${path}/${deleteTarget.identifier}`, "DELETE");
      setPresets((current) => current.filter((item) => item.identifier !== deleteTarget.identifier));
      setSelectedId(null);
      setDraft(defaults);
      setBaseline(defaults);
      setError(null);
      setNotice(`Deleted "${deleteTarget.display_name}". Existing rabbits are unchanged.`);
      deleteDialog.current?.close();
      heading.current?.focus();
    } catch (reason) {
      setDeleteError(reason instanceof Error ? reason.message : "Could not delete the preset.");
    } finally {
      setPending(null);
    }
  }

  async function refreshRabbits() {
    setPending("refresh");
    setError(null);
    setNotice(null);
    try {
      const state = await apiRequest<SimulationSnapshot>("/simulation/state");
      setSnapshot(state);
      setRabbitId((current) => state.agents.some((agent) => agent.identifier === current)
        ? current : state.agents[0]?.identifier ?? "");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not refresh rabbits.");
    } finally {
      setPending(null);
    }
  }

  async function copyFromRabbit() {
    if (!draft || !rabbit || !canDiscard()) return;
    setPending("copy");
    setError(null);
    setNotice(null);
    try {
      const config = await apiRequest<SimulationConfig>(
        `/simulation/config?rabbit_id=${encodeURIComponent(rabbitId)}`,
      );
      setDraft(draft.kind === "physiology"
        ? { ...draft, parameters: config.physiology }
        : { ...draft, parameters: config.brain });
      setNotice(`Copied ${rabbit.display_name}'s settings into the editor. Save to keep them as a preset.`);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not copy rabbit settings.");
    } finally {
      setPending(null);
    }
  }

  async function applyToRabbit() {
    if (!draft || !rabbit) return;
    setPending("apply");
    setError(null);
    setNotice(null);
    try {
      const state = await apiRequest<SimulationSnapshot>("/simulation/state");
      setSnapshot(state);
      const target = state.agents.find((agent) => agent.identifier === rabbitId);
      if (!target) throw new Error("This rabbit no longer exists. Refresh the rabbit list.");
      const unload = draft.kind === "brain" && target.policy_loaded
        && target.perception_radius !== draft.parameters.perception_radius;
      if (unload && !window.confirm(
        `Changing perception radius unloads ${target.display_name}'s policy. Its saved checkpoint will not be deleted. Apply these parameters?`,
      )) return;
      await apiRequest<SimulationConfig>(
        `/simulation/config/${kind}?rabbit_id=${encodeURIComponent(rabbitId)}${unload ? "&unload_policy=true" : ""}`,
        "PATCH", draft.parameters,
      );
      setSnapshot((current) => current && {
        ...current,
        agents: current.agents.map((agent) => agent.identifier !== rabbitId ? agent : {
          ...agent,
          ...(draft.kind === "brain" ? { perception_radius: draft.parameters.perception_radius } : {}),
          ...(unload ? { policy_loaded: false, policy_name: null } : {}),
        }),
      });
      setNotice(`Applied ${kind === "physiology" ? "physiology" : "brain and training parameters"} to ${target.display_name}${unload ? " and unloaded its policy" : ""}. Other rabbits and saved presets are unchanged.`);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not apply parameters.");
    } finally {
      setPending(null);
    }
  }

  return (
    <main className="dashboard-shell">
      <section className="page-intro">
        <div>
          <p className="eyebrow">PARAMETER LIBRARY · SAVED PRESETS</p>
          <h1 ref={heading} tabIndex={-1}>{title}</h1>
          <p className="intro-copy">Configure, save, and delete reusable presets. Saving does not change live rabbits or trained policies.</p>
        </div>
      </section>
      {error && <div className="error-banner" role="alert"><span>Parameter library</span>{error}
        {!draft && <button onClick={() => { setLoading(true); setRevision((value) => value + 1); }}>Retry</button>}
      </div>}
      {notice && <p className="success-message" role="status">{notice}</p>}
      {loading ? <div className="panel policy-empty">Loading parameter presets…</div> : draft && (
        <div className="preset-layout">
          <aside className="panel preset-library" aria-label="Saved parameter presets">
            <div className="panel-header"><h2>Saved presets</h2><span className="metrics-source">{presets.length}</span></div>
            <button type="button" className="button button-outline" disabled={pending !== null} onClick={() => edit(null)}>+ New preset</button>
            {presets.length === 0 ? <p className="config-scope">No presets yet. Give your settings a name and save them.</p> : (
              <ul className="preset-list">
                {presets.map((preset) => (
                  <li key={preset.identifier}>
                    <button type="button" className={selectedId === preset.identifier ? "preset-choice active" : "preset-choice"}
                      aria-pressed={selectedId === preset.identifier} disabled={pending !== null}
                      onClick={() => edit(preset)}>{preset.display_name}</button>
                  </li>
                ))}
              </ul>
            )}
            <p className="config-scope">Presets persist on the backend across restarts. They contain parameters, not learned weights.</p>
          </aside>
          <form noValidate className="panel preset-editor" onSubmit={(event) => {
            event.preventDefault();
            void save();
          }}>
            <fieldset className="preset-fieldset" disabled={pending !== null}>
              <div className="panel-header">
                <h2>{selectedId ? "Edit preset" : "New preset"}</h2>
                <span className={`metrics-source ${dirty ? "config-unsaved" : ""}`}>{dirty ? "UNSAVED CHANGES" : selectedId ? "SAVED PRESET" : "DEFAULT PARAMETERS"}</span>
              </div>
              <label className="config-field preset-name">
                <span>Preset name</span>
                <input maxLength={80} placeholder={kind === "physiology" ? "e.g. High-energy rabbit" : "e.g. Exploration PPO"}
                  value={draft.display_name}
                  onChange={(event) => setDraft({ ...draft, display_name: event.target.value })}
                />
              </label>
              {draft.kind === "physiology"
                ? <PhysiologyFields value={draft.parameters} onChange={(parameters) => setDraft({ ...draft, parameters })} />
                : <BrainFields value={draft.parameters} onChange={(parameters) => setDraft({ ...draft, parameters })} />}
              <div className="config-actions">
                <button className="button button-primary" type="submit">{pending === "save" ? "Saving…" : "Save preset"}</button>
                {selectedId && <button className="button button-outline" type="button"
                  onClick={() => void save(true)}>Save as new</button>}
                <button className="button button-outline" type="button" onClick={() => {
                  if (canDiscard() && defaults) setDraft({ ...defaults, display_name: draft.display_name });
                }}>Reset to defaults</button>
                {selectedPreset && <button className="button button-delete" type="button" onClick={() => {
                  setDeleteTarget(selectedPreset);
                  setDeleteError(null);
                  deleteDialog.current?.showModal();
                }}>Delete preset</button>}
              </div>
              <section className="preset-apply" aria-label="Apply parameters to a rabbit">
                <h2>Use with a rabbit</h2>
                <p className="config-scope">Copy existing settings into this editor, or apply the current editor values to one rabbit. Unsaved values can also be applied.</p>
                <div className="control-row">
                  <label className="config-field preset-rabbit">
                    <span>Target rabbit</span>
                    <select value={rabbitId} onChange={(event) => setRabbitId(event.target.value)}>
                      {!snapshot?.agents.length && <option value="">No rabbits available</option>}
                      {snapshot?.agents.map((agent) => <option key={agent.identifier} value={agent.identifier}>{agent.display_name}</option>)}
                    </select>
                  </label>
                  <button className="button button-outline" type="button" onClick={() => void refreshRabbits()}>Refresh rabbits</button>
                  <button className="button button-outline" type="button" disabled={!rabbit}
                    onClick={() => void copyFromRabbit()}>Copy rabbit settings</button>
                  <button className="button button-primary" type="button" disabled={!rabbit || snapshot?.execution_mode === "training"}
                    onClick={() => void applyToRabbit()}>{pending === "apply" ? "Applying…" : unloadsPolicy ? "Apply & unload policy" : "Apply to rabbit"}</button>
                </div>
                {unloadsPolicy && <p className="config-notice">The new perception radius changes the input shape. Applying requires confirmation and unloads this rabbit&apos;s policy, but never deletes its checkpoint.</p>}
                {snapshot?.execution_mode === "training" && <p className="config-notice">Use “Return to simulation” in the Simulation tab, then refresh rabbits before applying parameters. You can still save presets.</p>}
              </section>
            </fieldset>
          </form>
        </div>
      )}
      <dialog ref={deleteDialog} className="panel policy-dialog" aria-labelledby="delete-preset-heading"
        aria-describedby="delete-preset-description"
        onCancel={(event) => { if (pending === "delete") event.preventDefault(); }}
        onClose={() => setDeleteTarget(null)}>
        <h2 id="delete-preset-heading">Delete preset?</h2>
        <p id="delete-preset-description">Permanently delete <strong>{deleteTarget?.display_name}</strong> and discard its unsaved edits? Existing rabbits, other presets, and policy checkpoints will not change.</p>
        {deleteError && <p className="policy-delete-error" role="alert">{deleteError}</p>}
        <div className="control-row">
          <button autoFocus className="button button-outline" type="button" disabled={pending === "delete"}
            onClick={() => deleteDialog.current?.close()}>Cancel</button>
          <button className="button button-danger" type="button" disabled={pending === "delete"}
            onClick={() => void deletePreset()}>{pending === "delete" ? "Deleting…" : "Delete preset"}</button>
        </div>
      </dialog>
    </main>
  );
}
