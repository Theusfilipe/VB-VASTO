"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { API_URL } from "@/lib/types";
import type { BrainBranch, BrainLayer, BrainNeuron, BrainSnapshot } from "@/lib/types";

type Selection =
  | { kind: "input"; index: number }
  | { kind: "neuron"; branch: BrainBranch; layer: number; index: number };

type DetailResult = { key: string; neuron?: BrainNeuron; error?: string };

async function getJson<T>(path: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, { signal, cache: "no-store" });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Backend returned ${response.status}`);
  }
  return response.json() as Promise<T>;
}

function actionName(name: string) {
  const words = name.replaceAll("_", " ").toLowerCase();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

function activationColor(value: number) {
  const opacity = 0.14 + 0.86 * Math.min(1, Math.abs(value));
  return value < 0 ? `rgba(74, 112, 172, ${opacity})` : `rgba(71, 133, 87, ${opacity})`;
}

function NodeGrid({
  values,
  labels,
  selected,
  linked,
  onSelect,
}: {
  values: number[];
  labels: string[];
  selected: number | null;
  linked?: number[];
  onSelect: (index: number) => void;
}) {
  return (
    <div className="brain-nodes">
      {values.map((value, index) => {
        const label = `${labels[index]}: ${value.toFixed(4)}`;
        return (
          <button
            type="button"
            className={`brain-node ${linked?.includes(index) ? "brain-source" : ""}`}
            key={index}
            style={{ backgroundColor: activationColor(value) }}
            title={label}
            aria-label={label}
            aria-pressed={selected === index}
            onClick={() => onSelect(index)}
          />
        );
      })}
    </div>
  );
}

function Network({
  branch,
  layers,
  actions,
  selection,
  linked,
  onSelect,
}: {
  branch: BrainBranch;
  layers: BrainLayer[];
  actions: BrainSnapshot["actions"];
  selection: Selection | null;
  linked: number[];
  onSelect: (selection: Selection) => void;
}) {
  return (
    <section className="brain-network" aria-label={`${branch === "actor" ? "Actor" : "Critic"} network`}>
      <div>
        <h2>{branch === "actor" ? "Actor" : "Critic"}</h2>
        <p>{branch === "actor" ? "Action decision" : "Estimated state value"}</p>
      </div>
      <div className="brain-layers">
        {layers.map((layer, layerIndex) => (
          <div className="brain-layer" key={`${layer.name}-${layerIndex}`}>
            <div className="brain-layer-title"><b>{layer.name}</b><span>{layer.activations.length} neurons</span></div>
            <NodeGrid
              values={layer.activations}
              labels={layer.activations.map((_, index) =>
                branch === "actor" && layerIndex === layers.length - 1
                  ? `Actor ${layer.name}, ${actionName(actions[index]?.name ?? `neuron ${index + 1}`)}`
                  : `${branch === "actor" ? "Actor" : "Critic"} ${layer.name}, neuron ${index + 1}`)}
              selected={selection?.kind === "neuron" && selection.branch === branch && selection.layer === layerIndex ? selection.index : null}
              linked={selection?.kind === "neuron" && selection.branch === branch && selection.layer === layerIndex + 1 ? linked : undefined}
              onSelect={(index) => onSelect({ kind: "neuron", branch, layer: layerIndex, index })}
            />
          </div>
        ))}
      </div>
    </section>
  );
}

function BrainView({ agentId }: { agentId: string }) {
  const [brain, setBrain] = useState<BrainSnapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [detail, setDetail] = useState<DetailResult | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    let active = true;
    async function refresh() {
      let delay = 250;
      try {
        const next = await getJson<BrainSnapshot>(
          `/simulation/agents/${encodeURIComponent(agentId)}/brain`, controller.signal,
        );
        if (!active) return;
        setBrain(next);
        setError(null);
      } catch (reason) {
        if (!active) return;
        setBrain(null);
        setError(reason instanceof Error ? reason.message : "Could not inspect the brain.");
        delay = 1000;
      } finally {
        if (active) timer = setTimeout(refresh, delay);
      }
    }
    void refresh();
    return () => {
      active = false;
      controller.abort();
      clearTimeout(timer);
    };
  }, [agentId]);

  const detailPath = selection?.kind === "neuron" && brain
    ? `/simulation/agents/${encodeURIComponent(agentId)}/brain/neurons/${selection.branch}/${selection.layer}/${selection.index}`
    : null;
  const detailKey = detailPath && brain ? `${brain.policy_name}:${brain.episode}:${detailPath}` : null;
  const expectedPolicy = brain?.policy_name;
  const expectedEpisode = brain?.episode;

  useEffect(() => {
    if (!detailPath || !detailKey) return;
    const controller = new AbortController();
    void getJson<BrainNeuron>(detailPath, controller.signal).then((neuron) => {
      if (!controller.signal.aborted) {
        if (neuron.agent_id !== agentId || neuron.policy_name !== expectedPolicy || neuron.episode !== expectedEpisode) {
          setDetail({ key: detailKey, error: "The policy or episode changed; waiting for the current state." });
        } else {
          setDetail({ key: detailKey, neuron });
        }
      }
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) {
        setDetail({
          key: detailKey,
          error: reason instanceof Error ? reason.message : "Could not inspect the neuron.",
        });
      }
    });
    return () => controller.abort();
  }, [agentId, detailPath, detailKey, expectedPolicy, expectedEpisode]);

  if (error) {
    return <div className="panel brain-message" role="status">{error}</div>;
  }
  if (!brain) {
    return <div className="panel brain-message" role="status">Loading the rabbit&apos;s brain…</div>;
  }

  const currentDetail = detail?.key === detailKey ? detail : null;
  const linked = currentDetail?.neuron?.strongest_inputs.map((input) => input.input_index) ?? [];
  const selectedInput = selection?.kind === "input" ? brain.inputs[selection.index] : undefined;
  const selectedLayer = selection?.kind === "neuron" ? brain[selection.branch][selection.layer] : undefined;
  const selectedValue = selection?.kind === "neuron" ? selectedLayer?.activations[selection.index] : undefined;

  function sourceLabel(index: number) {
    if (selection?.kind !== "neuron") return "";
    if (selection.layer === 0) return brain?.inputs[index]?.label ?? `Input ${index + 1}`;
    return `${brain?.[selection.branch][selection.layer - 1]?.name ?? "Previous layer"} · neuron ${index + 1}`;
  }

  return (
    <>
      <div className="brain-summary panel">
        <div><span>POLICY</span><strong title={brain.policy_name ?? ""}>{brain.policy_name ?? "Loaded policy"}</strong></div>
        <div><span>STATE</span><strong>Episode {brain.episode} · step {brain.simulation_step} · {brain.status}</strong></div>
        <div><span>NEXT POLICY ACTION</span><strong>{actionName(brain.actions[brain.selected_action].name)}</strong></div>
        <div><span>VALUE ESTIMATE</span><strong>{brain.value.toFixed(3)}</strong></div>
      </div>
      <p className="brain-explanation">
        This is a read-only preview for the displayed state. The highlighted action is what the policy would choose next;
        manual steps use your chosen action instead. Updates may skip steps at higher speeds.
      </p>
      <div className="brain-layout">
        <div className="brain-networks">
          <section className="panel brain-inputs" aria-label="Policy inputs">
            <div className="brain-layer-title"><b>Inputs</b><span>{brain.inputs.length} values</span></div>
            <NodeGrid
              values={brain.inputs.map((input) => input.value)}
              labels={brain.inputs.map((input) => input.label)}
              selected={selection?.kind === "input" ? selection.index : null}
              linked={selection?.kind === "neuron" && selection.layer === 0 ? linked : undefined}
              onSelect={(index) => setSelection({ kind: "input", index })}
            />
          </section>
          <Network branch="actor" layers={brain.actor} actions={brain.actions} selection={selection} linked={linked} onSelect={setSelection} />
          <Network branch="critic" layers={brain.critic} actions={brain.actions} selection={selection} linked={linked} onSelect={setSelection} />
          <p className="brain-legend"><span className="brain-legend-negative" /> Negative <span className="brain-legend-positive" /> Positive · stronger color means larger magnitude (saturates at ±1). Gold rings mark the strongest incoming weights.</p>
        </div>
        <aside className="brain-side">
          <section className="panel brain-details" aria-label="Neuron details">
            <h2>Selection</h2>
            {!selection && <p>Select an input or neuron to inspect it.</p>}
            {selection?.kind === "input" && selectedInput && (
              <><h3>{selectedInput.label}</h3><p>Input value <strong>{selectedInput.value.toFixed(4)}</strong></p></>
            )}
            {selection?.kind === "neuron" && selectedLayer && selectedValue !== undefined && (
              <>
                <h3>{selection.branch === "actor" ? "Actor" : "Critic"} · {selectedLayer.name} · neuron {selection.index + 1}</h3>
                <p>Activation <strong>{selectedValue.toFixed(4)}</strong></p>
                {currentDetail?.error && <p className="brain-error" role="alert">{currentDetail.error}</p>}
                {!currentDetail && <p>Loading weights…</p>}
                {currentDetail?.neuron && (
                  <>
                    <p>Bias <strong>{currentDetail.neuron.bias === null ? "None" : currentDetail.neuron.bias.toFixed(4)}</strong></p>
                    <h3>Strongest incoming weights</h3>
                    <ol className="brain-weights">
                      {currentDetail.neuron.strongest_inputs.map((input) => (
                        <li key={input.input_index}><span>{sourceLabel(input.input_index)}</span><strong>{input.weight.toFixed(4)}</strong></li>
                      ))}
                    </ol>
                    <p>Weights are connections, not an explanation of what a neuron means.</p>
                  </>
                )}
              </>
            )}
            {selection && !selectedInput && selectedValue === undefined && <p>This selection is not present in the current policy.</p>}
          </section>
          <section className="panel brain-actions" aria-label="Action probabilities">
            <h2>Action probabilities</h2>
            {brain.actions.map((action, index) => (
              <div className={`brain-action ${index === brain.selected_action ? "chosen" : ""}`} key={action.name}>
                <div><span>{actionName(action.name)}{index === brain.selected_action ? " · selected" : ""}</span><strong>{(action.probability * 100).toFixed(1)}%</strong></div>
                <div className="brain-action-track"><span style={{ width: `${action.probability * 100}%` }} /></div>
              </div>
            ))}
          </section>
        </aside>
      </div>
    </>
  );
}

export function BrainInspector({ initialAgent }: { initialAgent: string | null }) {
  const [agentId, setAgentId] = useState(initialAgent);
  const router = useRouter();

  useEffect(() => {
    function selectRabbit(event: MessageEvent<unknown>) {
      if (event.origin !== window.location.origin || event.source !== window.opener) return;
      const data = event.data;
      if (
        typeof data === "object" && data !== null
        && "type" in data && data.type === "adaptive-field:select-rabbit"
        && "identifier" in data && typeof data.identifier === "string"
      ) {
        setAgentId(data.identifier);
      }
    }
    window.addEventListener("message", selectRabbit);
    window.opener?.postMessage({ type: "adaptive-field:brain-ready" }, window.location.origin);
    return () => window.removeEventListener("message", selectRabbit);
  }, []);

  return (
    <main className="brain-shell">
      <header className="brain-header">
        <div><p className="section-label">ADAPTIVE FIELD · READ-ONLY INSPECTOR</p><h1>Rabbit brain</h1><p>Rabbit <code>{agentId ?? "not selected"}</code></p></div>
        <button className="button button-outline" onClick={() => {
          if (window.opener) window.close();
          else router.push("/");
        }}>Close</button>
      </header>
      {agentId ? <BrainView key={agentId} agentId={agentId} /> : <div className="panel brain-message">Select a rabbit from the simulation dashboard.</div>}
    </main>
  );
}
