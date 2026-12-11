"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { WorldCanvas } from "@/components/WorldCanvas";
import { EnvironmentSettings } from "@/components/ConfigurationPanel";
import { TrainingMetrics } from "@/components/TrainingMetrics";
import { RabbitManagementPanel } from "@/components/RabbitManagementPanel";
import { TopNavigation } from "@/components/TopNavigation";
import { API_URL, WS_URL } from "@/lib/types";
import type { AgentSnapshot, PolicyCatalog, RabbitProfile, SimulationConfig, SimulationSnapshot } from "@/lib/types";

const ACTIONS = ["Idle", "Move up", "Move down", "Move left", "Move right", "Collect", "Eat", "Sleep"];
const speeds = [1, 2, 3, 5, 10, 20, 50] as const;

async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    method: body === undefined ? "GET" : "POST",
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

function StatBar({ label, value, max, tone }: { label: string; value: number; max: number; tone: string }) {
  const percent = max > 0 ? Math.max(0, Math.min(100, (value / max) * 100)) : 0;
  return (
    <div className="stat-block">
      <div className="stat-label"><span>{label}</span><b>{value.toFixed(1)} <small>/ {max}</small></b></div>
      <div className="progress-track"><div className={`progress-value ${tone}`} style={{ width: `${percent}%` }} /></div>
    </div>
  );
}

function Inspector({ agent }: { agent: AgentSnapshot | undefined }) {
  if (!agent) {
    return <div className="inspector-empty">Select an agent in the world to inspect its state.</div>;
  }
  return (
    <div className="inspector-content">
      <div className="agent-name"><span className="agent-avatar" aria-hidden="true" /><div><b>{agent.display_name}</b><span>{agent.active ? "Active" : agent.alive ? "Episode complete" : "Deceased"}</span></div></div>
      <p className="agent-id" title={agent.identifier}>{agent.identifier}</p>
      <StatBar label="Energy" value={agent.energy} max={agent.max_energy} tone="energy" />
      <StatBar label="Fatigue" value={agent.fatigue} max={agent.max_fatigue} tone="fatigue" />
      <div className="inspector-grid">
        <div><span>Position</span><b>{agent.position.x}, {agent.position.y}</b></div>
        <div><span>Inventory</span><b>{agent.inventory} / {agent.inventory_capacity} fiber</b></div>
        <div><span>Current action</span><b>{agent.current_action.replaceAll("_", " ")}</b></div>
        <div><span>Age</span><b>{agent.age} steps</b></div>
        <div><span>Cumulative reward</span><b>{agent.cumulative_reward.toFixed(2)}</b></div>
        <div><span>Perception</span><b>{agent.perception_radius} cells</b></div>
      </div>
    </div>
  );
}

export function Dashboard() {
  const [snapshot, setSnapshot] = useState<SimulationSnapshot | null>(null);
  const [rabbitConfigs, setRabbitConfigs] = useState<Record<string, SimulationConfig>>({});
  const [lastConfig, setLastConfig] = useState<SimulationConfig | null>(null);
  const [configRabbitId, setConfigRabbitId] = useState<string | null>(null);
  const [environmentDirty, setEnvironmentDirty] = useState(false);
  const [configSaving, setConfigSaving] = useState(false);
  const [selectedAgent, setSelectedAgent] = useState<string | null>(null);
  const [presets, setPresets] = useState<RabbitProfile[]>([]);
  const [action, setAction] = useState(0);
  const [seed, setSeed] = useState("0");
  const [trainingSteps, setTrainingSteps] = useState("150000");
  const [trainingEpisodes, setTrainingEpisodes] = useState("100");
  const [trainingBudget, setTrainingBudget] = useState<"steps" | "episodes">("steps");
  const [trainingEpisodeLimit, setTrainingEpisodeLimit] = useState("");
  const [trainingSeed, setTrainingSeed] = useState("0");
  const [trainingName, setTrainingName] = useState("");
  const [executionTab, setExecutionTab] = useState<"simulation" | "training" | null>(null);
  const [policyChoices, setPolicyChoices] = useState<Record<string, string>>({});
  const [catalog, setCatalog] = useState<PolicyCatalog | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [catalogRevision, setCatalogRevision] = useState(0);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [trainingRequest, setTrainingRequest] = useState<"starting" | "stopping" | null>(null);
  const [trainingError, setTrainingError] = useState<string | null>(null);
  const brainWindow = useRef<Window | null>(null);

  const openBrain = useCallback((identifier: string) => {
    setSelectedAgent(identifier);
    if (brainWindow.current && !brainWindow.current.closed) {
      brainWindow.current.postMessage(
        { type: "adaptive-field:select-rabbit", identifier }, window.location.origin,
      );
      brainWindow.current.focus();
      return;
    }
    const popup = window.open(
      `/brain?agent=${encodeURIComponent(identifier)}`,
      "adaptive-rabbit-brain",
      "popup=yes,width=1120,height=820,resizable=yes,scrollbars=yes",
    );
    if (!popup) {
      setError("The brain inspector popup was blocked. Allow popups for this dashboard and try again.");
      return;
    }
    brainWindow.current = popup;
    popup.focus();
  }, []);

  useEffect(() => {
    if (selectedAgent && brainWindow.current && !brainWindow.current.closed) {
      brainWindow.current.postMessage(
        { type: "adaptive-field:select-rabbit", identifier: selectedAgent }, window.location.origin,
      );
    }

    function syncBrainSelection(event: MessageEvent<unknown>) {
      const popup = brainWindow.current;
      const data = event.data;
      if (
        selectedAgent && popup && !popup.closed
        && event.origin === window.location.origin && event.source === popup
        && typeof data === "object" && data !== null
        && "type" in data && data.type === "adaptive-field:brain-ready"
      ) {
        popup.postMessage(
          { type: "adaptive-field:select-rabbit", identifier: selectedAgent }, window.location.origin,
        );
      }
    }

    window.addEventListener("message", syncBrainSelection);
    return () => window.removeEventListener("message", syncBrainSelection);
  }, [selectedAgent]);

  const updateSnapshot = useCallback((next: SimulationSnapshot) => {
    setSnapshot(next);
    setSelectedAgent((current) =>
      current && next.agents.some((agent) => agent.identifier === current)
        ? current
        : next.agents[0]?.identifier ?? null,
    );
  }, []);

  useEffect(() => {
    let active = true;
    let retryTimer: ReturnType<typeof setTimeout>;
    let socket: WebSocket | null = null;
    let delay = 400;
    void request<SimulationSnapshot>("/simulation/state").then((state) => {
      if (!active) return;
      updateSnapshot(state);
      setError(null);
    }).catch((reason: unknown) => {
      if (active) setError(reason instanceof Error ? reason.message : "Cannot reach the simulation API.");
    });

    const connect = () => {
      if (!active) return;
      socket = new WebSocket(WS_URL);
      socket.onopen = () => {
        if (!active) return;
        delay = 400;
        setConnected(true);
        setError(null);
      };
      socket.onmessage = (event) => {
        if (!active) return;
        try {
          updateSnapshot(JSON.parse(event.data) as SimulationSnapshot);
        } catch {
          setError("Received an invalid simulation snapshot.");
        }
      };
      socket.onerror = () => socket?.close();
      socket.onclose = () => {
        if (!active) return;
        setConnected(false);
        retryTimer = setTimeout(connect, delay);
        delay = Math.min(delay * 2, 5000);
      };
    };
    connect();
    return () => {
      active = false;
      clearTimeout(retryTimer);
      socket?.close();
    };
  }, [updateSnapshot]);

  const selected = useMemo(
    () => snapshot?.agents.find((agent) => agent.identifier === selectedAgent),
    [snapshot, selectedAgent],
  );
  const policyName = selectedAgent
    ? policyChoices[selectedAgent] ?? selected?.policy_name ?? ""
    : "";
  const config = selectedAgent ? rabbitConfigs[selectedAgent] ?? lastConfig : lastConfig;
  const configLoaded = selectedAgent !== null && configRabbitId === selectedAgent
    && rabbitConfigs[selectedAgent] !== undefined;

  useEffect(() => {
    let active = true;
    if (!selectedAgent) return () => { active = false; };
    void request<SimulationConfig>(
      `/simulation/config?rabbit_id=${encodeURIComponent(selectedAgent)}`,
    ).then((settings) => {
      if (!active) return;
      setRabbitConfigs((current) => ({ ...current, [selectedAgent]: settings }));
      setLastConfig(settings);
      setConfigRabbitId(selectedAgent);
    }).catch((reason: unknown) => {
      if (active) setError(reason instanceof Error ? reason.message : "Could not load rabbit settings.");
    });
    return () => { active = false; };
  }, [selectedAgent]);

  useEffect(() => {
    let active = true;
    void request<RabbitProfile[]>("/simulation/rabbit-presets").then((next) => {
      if (active) setPresets(next);
    }).catch((reason: unknown) => {
      if (active) setError(reason instanceof Error ? reason.message : "Could not load rabbit presets.");
    });
    return () => { active = false; };
  }, []);

  const handlePopulationSnapshot = useCallback((
    next: SimulationSnapshot,
    nextSelectedId?: string,
  ) => {
    updateSnapshot(next);
    if (nextSelectedId) setSelectedAgent(nextSelectedId);
  }, [updateSnapshot]);

  const handleConfigChange = useCallback((updated: SimulationConfig) => {
    setRabbitConfigs((current) => {
      const withSharedEnvironment = Object.fromEntries(
        Object.entries(current).map(([identifier, settings]) => [
          identifier, { ...settings, environment: updated.environment },
        ]),
      );
      return selectedAgent
        ? { ...withSharedEnvironment, [selectedAgent]: updated }
        : withSharedEnvironment;
    });
    setLastConfig(updated);
  }, [selectedAgent]);

  async function control(path: string, body?: unknown) {
    const trainingRequestType = path === "/training/start" ? "starting"
      : path === "/training/stop" ? "stopping" : null;
    if (trainingRequestType) {
      setTrainingError(null);
      setTrainingRequest(trainingRequestType);
    }
    setBusy(true);
    setError(null);
    try {
      const result = await request<SimulationSnapshot | { snapshot: SimulationSnapshot }>(path, body ?? {});
      updateSnapshot("snapshot" in result ? result.snapshot : result);
      if (path.startsWith("/simulation/policy")) {
        if (selectedAgent) {
          const settings = await request<SimulationConfig>(
            `/simulation/config?rabbit_id=${encodeURIComponent(selectedAgent)}`,
          );
          setRabbitConfigs((current) => ({ ...current, [selectedAgent]: settings }));
          setLastConfig(settings);
          setConfigRabbitId(selectedAgent);
        }
      }
    } catch (reason) {
      const message = reason instanceof Error ? reason.message.trim() : "";
      if (trainingRequestType) {
        setTrainingError(message || "The backend rejected the training request without an error message. Check the backend terminal.");
      } else {
        setError(message || "Simulation request failed.");
      }
    } finally {
      if (trainingRequestType) setTrainingRequest(null);
      setBusy(false);
    }
  }

  const running = snapshot?.status === "running";
  const liveTraining = snapshot?.execution_mode === "training";
  const activeExecutionTab = executionTab ?? (liveTraining ? "training" : "simulation");
  const trainingRunning = running && liveTraining;
  const completedRun = liveTraining && !running ? snapshot?.training_run : null;
  const activePolicy = selected?.policy_name;
  const blocked = !snapshot || busy;
  const totalSteps = Number(trainingSteps);
  const totalEpisodes = Number(trainingEpisodes);
  const episodeLimit = trainingEpisodeLimit === "" ? undefined : Number(trainingEpisodeLimit);
  const validTrainingSteps = Number.isInteger(totalSteps) && totalSteps >= 512 && totalSteps <= 5000000;
  const validTrainingEpisodes = Number.isInteger(totalEpisodes) && totalEpisodes >= 1 && totalEpisodes <= 10000;
  const validEpisodeLimit = episodeLimit === undefined
    || (Number.isInteger(episodeLimit) && episodeLimit >= 1 && episodeLimit <= 10000);
  const parsedTrainingSeed = Number(trainingSeed);
  const validTrainingSeed = Number.isInteger(parsedTrainingSeed) && parsedTrainingSeed >= 0
    && parsedTrainingSeed <= 4294967295;
  const trainingHint = !snapshot ? "Waiting for a connection to the simulation backend."
    : running && !liveTraining ? "Pause the simulation before starting training."
    : catalog?.configured === false ? "Restart the backend with ADAPTIVE_AI_MODELS_DIR set to a trusted checkpoint directory."
    : trainingBudget === "steps" && !validTrainingSteps ? "Enter a whole number of training steps from 512 to 5,000,000."
    : trainingBudget === "episodes" && !validTrainingEpisodes ? "Enter a whole number of episodes from 1 to 10,000."
    : !validEpisodeLimit ? "Enter a whole-number episode limit from 1 to 10,000."
    : !validTrainingSeed ? "Enter a whole-number seed from 0 to 4,294,967,295."
    : null;

  useEffect(() => {
    let active = true;
    void request<PolicyCatalog>("/simulation/policies").then((next) => {
      if (!active) return;
      setCatalog(next);
      setCatalogError(null);
    }).catch((reason: unknown) => {
      if (active) setCatalogError(reason instanceof Error ? reason.message : "Could not list saved policies.");
    });
    return () => { active = false; };
  }, [catalogRevision, completedRun]);

  return (
    <main className="dashboard-shell simulation-dashboard">
      <TopNavigation
        current="simulation"
        meta={<><span className={`connection-dot ${connected ? "online" : ""}`} />{connected ? "Live connection" : "Reconnecting"}<i />Simulation dashboard</>}
      />

      <section className="page-intro">
        <div><p className="eyebrow">OBSERVATION STUDIO <span>•</span> RABBIT SURVIVAL</p><h1>Simulation dashboard</h1><p className="intro-copy">A live view into agent behavior and environmental state.</p></div>
        <div className="episode-badge"><span>{liveTraining ? "EPISODES COMPLETED" : "EPISODE"}</span><b>{(liveTraining ? snapshot?.training_episodes : snapshot?.episode) ?? "—"}</b><i />{trainingRunning ? "LIVE TRAINING" : completedRun ? "TRAINING ENDED" : running ? activePolicy ? "POLICY PLAYBACK" : "IDLE PLAYBACK" : "PAUSED"}</div>
      </section>

      {error && <div className="error-banner" role="status"><span>Backend notice</span>{error}<button onClick={() => window.location.reload()}>Retry</button></div>}

      <section className="workspace">
        <aside className="panel environment-panel" aria-labelledby="environment-settings-heading">
          <div className="panel-header">
            <div><p className="section-label">WORLD CONFIGURATION</p><h2 id="environment-settings-heading">Environment settings</h2></div>
            {configLoaded && <span className={`metrics-source ${environmentDirty ? "config-unsaved" : ""}`}>{environmentDirty ? "UNSAVED CHANGES" : "BACKEND VALIDATED"}</span>}
          </div>
          <div className="environment-content">
            {snapshot && selected && config ? <EnvironmentSettings
              configLoaded={configLoaded}
              config={config}
              running={running ?? false}
              configLocked={liveTraining}
              saving={configSaving}
              onSavingChange={setConfigSaving}
              onConfigChange={handleConfigChange}
              onDirtyChange={setEnvironmentDirty}
              onError={setError}
            /> : <p className="config-scope">Waiting for simulation settings…</p>}
          </div>
        </aside>

        <div className="panel world-panel">
          <div className="panel-header"><div><p className="section-label">ENVIRONMENT</p><h2>World view</h2></div><div className="world-status"><span className="live-dot" />{running ? "LIVE" : "STATIC"}<i />{snapshot?.dimensions.width ?? "—"} × {snapshot?.dimensions.height ?? "—"}</div></div>
          {snapshot ? (
            <WorldCanvas
              width={snapshot.dimensions.width}
              height={snapshot.dimensions.height}
              agents={snapshot.agents}
              resources={snapshot.resources}
              selectedAgent={selectedAgent}
              onSelectAgent={openBrain}
            />
          ) : <div className="world-loading">Waiting for simulation snapshot…</div>}
          <div className="world-legend"><span><i className="legend-rabbit" />Rabbit</span><span><i className="legend-resource" />Plant fiber</span><span><i className="legend-radius" />Perception radius</span><span className="world-step">STEP <b>{snapshot?.simulation_step ?? "—"}</b></span></div>
          <div className="controls">
            <section className="control-section" aria-labelledby="manual-heading">
              <h3 id="manual-heading">Manual control</h3>
              <p>Choose an action for {selected?.display_name ?? "the selected rabbit"}. Other rabbits use their assigned policies or idle.</p>
              <div className="control-row">
                <select className="action-select" aria-label="Action for manual step" value={action} onChange={(event) => setAction(Number(event.target.value))} disabled={blocked || running || liveTraining}>{ACTIONS.map((name, index) => <option value={index} key={name}>{name}</option>)}</select>
                <button className="button button-outline" disabled={blocked || running || liveTraining || !selected?.active || !selected.alive} onClick={() => void control("/simulation/step", { action, agent_id: selectedAgent })}>Step once</button>
                <label>World seed <input value={seed} inputMode="numeric" onChange={(event) => setSeed(event.target.value)} disabled={blocked || running || liveTraining} /></label>
                <button className="button button-outline" disabled={blocked || running || liveTraining} onClick={() => void control("/simulation/reset", { seed: seed === "" ? null : Number(seed) })}>Reset world</button>
              </div>
              {!liveTraining && !running && selected && !selected.active && <p>Reset the world to start a new episode.</p>}
            </section>
            <section className="control-section execution-controls" aria-label="Simulation and training">
              <div className="execution-tabs" role="tablist" aria-label="Execution controls"
                onKeyDown={(event) => {
                  let next: "simulation" | "training";
                  if (event.key === "Home") next = "simulation";
                  else if (event.key === "End") next = "training";
                  else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
                    next = activeExecutionTab === "simulation" ? "training" : "simulation";
                  } else return;
                  event.preventDefault();
                  setExecutionTab(next);
                  document.getElementById(`execution-tab-${next}`)?.focus();
                }}>
                {(["simulation", "training"] as const).map((tab) => (
                  <button type="button" role="tab" className="execution-tab" key={tab}
                    id={`execution-tab-${tab}`} aria-controls={`execution-panel-${tab}`}
                    aria-selected={activeExecutionTab === tab}
                    tabIndex={activeExecutionTab === tab ? 0 : -1}
                    onClick={() => setExecutionTab(tab)}>
                    {tab === "simulation" ? "Run simulation" : "Training model"}
                  </button>
                ))}
              </div>
              <div className="execution-tab-panel" role="tabpanel" id="execution-panel-simulation"
                aria-labelledby="execution-tab-simulation" hidden={activeExecutionTab !== "simulation"} tabIndex={0}>
                <p>{liveTraining ? "Load a saved policy or return to the simulation before running it." : activePolicy ? <>Selected rabbit policy: <strong>{catalog?.names[activePolicy] ?? activePolicy}</strong>. Other rabbits use their own assigned brains.</> : "Rabbits without assigned policies idle unless manually controlled."}</p>
                <div className="control-row">
                  <button className="button button-primary" disabled={blocked || running || liveTraining} onClick={() => void control("/simulation/start")}>Run simulation</button>
                  <button className="button button-outline" disabled={blocked || !running || liveTraining} onClick={() => void control("/simulation/pause")}>Pause simulation</button>
                  <div className="speed-control"><span>SPEED</span><div>{speeds.map((speed) => <button key={speed} disabled={blocked || liveTraining} onClick={() => void control("/simulation/speed", { speed })} className={snapshot?.speed === speed ? "speed-active" : ""} aria-pressed={snapshot?.speed === speed}>{speed}×</button>)}</div></div>
                </div>
              </div>
              <div className="execution-tab-panel" role="tabpanel" id="execution-panel-training"
                aria-labelledby="execution-tab-training" hidden={activeExecutionTab !== "training"} tabIndex={0}>
                <p>Train a new PPO policy in a separate simulation. Load its saved checkpoint under Rabbit management to use it.</p>
                <p>{trainingBudget === "steps" ? "PPO finishes its current rollout, so the step budget is a minimum." : "Training stops at the requested number of completed episodes. PPO only learns from full rollouts, so very short runs may save a policy before its first update."}</p>
                <div className="control-row">
                  <label>Session name <input type="text" maxLength={80} placeholder="Optional" value={trainingName} onChange={(event) => setTrainingName(event.target.value)} disabled={trainingRunning} /></label>
                  <label>Training budget <select className="action-select" value={trainingBudget} onChange={(event) => setTrainingBudget(event.target.value === "episodes" ? "episodes" : "steps")} disabled={trainingRunning}><option value="steps">Steps</option><option value="episodes">Episodes</option></select></label>
                  {trainingBudget === "steps"
                    ? <label>Training steps <input type="number" min={512} max={5000000} value={trainingSteps} onChange={(event) => setTrainingSteps(event.target.value)} disabled={trainingRunning} /></label>
                    : <label>Training episodes <input type="number" min={1} max={10000} value={trainingEpisodes} onChange={(event) => setTrainingEpisodes(event.target.value)} disabled={trainingRunning} /></label>}
                  <label>Max steps per episode <input type="number" min={1} max={10000} value={trainingEpisodeLimit} placeholder="Use world limit" onChange={(event) => setTrainingEpisodeLimit(event.target.value)} disabled={trainingRunning} /></label>
                  <label>Training seed <input type="number" min={0} max={4294967295} value={trainingSeed} onChange={(event) => setTrainingSeed(event.target.value)} disabled={trainingRunning} /></label>
                  {trainingRunning
                    ? <button className="button button-outline" disabled={blocked} onClick={() => void control("/training/stop")}>{trainingRequest === "stopping" ? "Stopping training…" : "Stop training"}</button>
                    : <button className="button button-primary" disabled={blocked || running || trainingHint !== null} onClick={() => void control("/training/start", {
                      ...(trainingBudget === "steps" ? { total_steps: totalSteps } : { total_episodes: totalEpisodes }),
                      max_episode_steps: episodeLimit,
                      seed: parsedTrainingSeed,
                      ...(trainingName.trim() ? { display_name: trainingName.trim() } : {}),
                      ...(selectedAgent ? { rabbit_id: selectedAgent } : {}),
                    })}>{trainingRequest === "starting" ? "Starting training…" : "Start live training"}</button>}
                  {completedRun && <button className="button button-outline" disabled={blocked} onClick={() => void control("/simulation/pause")}>Return to simulation</button>}
                </div>
                {!trainingRunning && trainingHint && <p role="status">{trainingHint}</p>}
                {trainingError && <p role="alert"><strong>Training request failed:</strong> {trainingError}</p>}
                {snapshot?.training_error && <p role="alert"><strong>Training stopped unexpectedly:</strong> {snapshot.training_error}</p>}
                <p>Episodes can end before the limit if the rabbit starves. Leave the limit blank to use the current world&apos;s setting.</p>
                {liveTraining && snapshot?.training_timesteps != null && <p>{snapshot.training_timesteps.toLocaleString()} training steps · {snapshot.training_episodes?.toLocaleString()} completed episodes · {snapshot.training_episode_limit} steps max per episode · {snapshot.training_name ?? snapshot.training_run}</p>}
              </div>
            </section>
          </div>
        </div>

        <aside className="panel inspector-panel">
          <div className="panel-header"><div><p className="section-label">ENTITY STATE</p><h2>Rabbit inspector</h2></div><span className="count-badge">{snapshot?.agents.length ?? 0} RABBITS</span></div>
          <Inspector agent={selected} />
          {selected && <button className="button button-outline" onClick={() => openBrain(selected.identifier)}>Open brain inspector</button>}
          <div className="inspector-foot"><span>WORLD RESOURCES</span><b>{snapshot?.resources.reduce((sum, item) => sum + item.quantity, 0) ?? 0} fiber units</b></div>
        </aside>
      </section>

      {snapshot && <RabbitManagementPanel
        rabbits={snapshot.agents}
        selectedId={selectedAgent}
        presets={presets}
        hasUnsavedConfig={environmentDirty}
        configLocked={liveTraining}
        configurationMode={activeExecutionTab}
        policyControls={
          <section className="control-section rabbit-policy-controls" aria-labelledby="rabbit-policy-heading">
            <h3 id="rabbit-policy-heading">Saved policy for {selected?.display_name ?? "rabbit"}</h3>
            <div className="control-row">
              <select className="action-select policy-select" aria-label={`Saved policy for ${selected?.display_name ?? "rabbit"}`} value={policyName} onChange={(event) => {
                if (selectedAgent) setPolicyChoices((current) => ({ ...current, [selectedAgent]: event.target.value }));
              }} disabled={blocked || running || !catalog?.policies.length}>
                <option value="">Select a saved policy</option>
                {catalog?.policies.map((name) => <option key={name} value={name}>{catalog.names[name] ? `${catalog.names[name]} · ${name}` : name}</option>)}
              </select>
              <button className="button button-outline" disabled={blocked || running || !policyName || !selectedAgent} onClick={() => void control(`/simulation/policy?rabbit_id=${encodeURIComponent(selectedAgent ?? "")}`, { model_name: policyName })}>Load policy</button>
              <button className="button button-outline" disabled={blocked || running || !activePolicy || !selectedAgent} onClick={() => void control(`/simulation/policy/unload?rabbit_id=${encodeURIComponent(selectedAgent ?? "")}`)}>Unload policy</button>
              <button className="button button-outline" onClick={() => setCatalogRevision((current) => current + 1)}>Refresh policies</button>
            </div>
            <p>Loading a policy uses its saved perception radius while keeping the configured environment and rabbit physiology. Unload it, or apply a new radius in the Brain &amp; training tab, to change the perception radius.</p>
            {catalogError ? <p role="status">{catalogError}</p> : catalog?.configured === false ? <p>Set <code>ADAPTIVE_AI_MODELS_DIR</code> on the backend to list saved policies and enable training.</p> : catalog?.policies.length === 0 ? <p>No saved policies found. Train a new policy, or put a trusted checkpoint and its <code>config.json</code> in the configured models directory and refresh.</p> : null}
          </section>
        }
        onSelect={setSelectedAgent}
        onSnapshot={handlePopulationSnapshot}
        onPresetsChange={setPresets}
        onError={setError}
      />}

      <section className="panel metrics-panel">
        <div className="panel-header"><div><p className="section-label">PERFORMANCE</p><h2>Episode metrics</h2></div><span className="metrics-source">REPORTED BY SIMULATION</span></div>
        <TrainingMetrics metrics={snapshot?.metrics ?? []} />
      </section>

      <footer className="footer"><span>ADAPTIVE AGENT FRAMEWORK</span><span>{config ? `Episode limit · ${config.environment.max_episode_steps} steps` : "Connecting to environment"} <i /> Backend snapshots at 10 Hz</span></footer>
    </main>
  );
}
