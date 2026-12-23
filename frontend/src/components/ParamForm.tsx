import { useEffect, useState } from "react";
import type { Param, SimType } from "../api";
import { Icon } from "./Icon";

export function resolvedParams(st: SimType, preset: string | undefined, params: Record<string, any> | undefined) {
  const out: Record<string, any> = {};
  const pre = (preset && st.presets[preset]) || {};
  for (const p of st.params) out[p.name] = params?.[p.name] ?? pre[p.name] ?? p.default;
  return out;
}

const PRESET_LABEL: Record<string, string> = { preview: "Preview", standard: "Standard", high: "High fidelity", custom: "Custom" };

export function PresetPicker({ st, preset, onChange }: { st: SimType; preset?: string; onChange: (p: string) => void }) {
  const names = Object.keys(st.presets);
  if (!names.length) return null;
  const cur = preset && (names.includes(preset) || preset === "custom") ? preset : "standard";
  return (
    <div className="stack" style={{ gap: 4 }}>
      <div className="seg" role="group" aria-label="Accuracy preset" style={{ alignSelf: "flex-start" }}>
        {[...names, "custom"].map((n) => (
          <button key={n} aria-pressed={cur === n} onClick={() => onChange(n)}>{PRESET_LABEL[n] || n}</button>
        ))}
      </div>
      <div className="hint">
        {cur === "custom"
          ? "Your own settings below. Check convergence and mesh quality in the results before relying on them."
          : st.preset_notes[cur] || ""}
      </div>
    </div>
  );
}

const isStructured = (p: Param) => p.kind === "json" || p.kind === "vector";
const asText = (p: Param, v: any) => (isStructured(p) ? JSON.stringify(v ?? null) : String(v ?? ""));

function Field({ p, value, changed, onCommit, onReset }: { p: Param; value: any; changed: boolean; onCommit: (v: any) => void; onReset: () => void }) {
  const [text, setText] = useState(asText(p, value));
  const [bad, setBad] = useState<string | null>(null);
  useEffect(() => { setText(asText(p, value)); setBad(null); }, [value, p]);
  const id = `p-${p.name}`;
  const commitNum = () => {
    const v = p.kind === "int" ? parseInt(text, 10) : parseFloat(text);
    if (!Number.isFinite(v)) return setText(String(value));
    const c = Math.min(p.max ?? Infinity, Math.max(p.min ?? -Infinity, v));
    if (c !== value) onCommit(c);
    setText(String(c));
  };
  let input;
  if (p.kind === "bool") {
    input = <input id={id} type="checkbox" checked={!!value} onChange={(e) => onCommit(e.target.checked)} />;
  } else if (p.kind === "choice") {
    input = (
      <select id={id} value={String(value)} onChange={(e) => onCommit(e.target.value)}>
        {(p.choices || []).map((c) => <option key={c} value={c}>{p.choice_labels?.[c] ?? c}</option>)}
      </select>
    );
  } else if (p.kind === "float" || p.kind === "int") {
    input = (
      <input id={id} type="number" value={text} step={p.kind === "int" ? 1 : "any"} min={p.min} max={p.max}
        onChange={(e) => setText(e.target.value)} onBlur={commitNum} onKeyDown={(e) => e.key === "Enter" && commitNum()} />
    );
  } else if (isStructured(p)) {
    // lists and objects are edited as JSON; text that does not parse is not saved
    const commitJson = () => {
      if (text === asText(p, value)) return setBad(null);
      try {
        const v = JSON.parse(text);
        if (v === null || typeof v !== "object") throw new Error("expected a list or an object");
        setBad(null);
        onCommit(v);
      } catch (e) {
        setBad(`Not saved: ${e instanceof Error ? e.message : String(e)}`);
      }
    };
    input = (
      <textarea id={id} rows={Math.min(6, 1 + Math.floor(text.length / 48))} value={text} spellCheck={false} aria-invalid={!!bad}
        style={{ fontFamily: "var(--f-mono, monospace)", fontSize: 11 }} onChange={(e) => setText(e.target.value)} onBlur={commitJson} />
    );
  } else {
    input = <input id={id} type="text" value={text} onChange={(e) => setText(e.target.value)} onBlur={() => text !== String(value ?? "") && onCommit(text)} />;
  }
  return (
    <>
      <label htmlFor={id} title={p.help || p.label}>
        {p.label}
        {changed && <span style={{ color: "var(--clay)" }} title="Changed from the preset"> •</span>}
      </label>
      <div className="with-unit">
        {input}
        {p.unit && <span className="unit">{p.unit}</span>}
        {changed && <button className="icon-btn" style={{ width: 20 }} title="Reset to the preset value" onClick={onReset}><Icon name="refresh" size={12} /></button>}
      </div>
      {bad && <div className="help err">{bad}</div>}
      {p.help && <div className="help">{p.help}</div>}
    </>
  );
}

export function ParamForm({ st, preset, params, onChange, onReset }: {
  st: SimType;
  preset?: string;
  params?: Record<string, any>;
  onChange: (name: string, v: any) => void;
  onReset: (name: string) => void;
}) {
  const [advanced, setAdvanced] = useState(false);
  const values = resolvedParams(st, preset, params);
  const groups = new Map<string, Param[]>();
  const shown = st.params.filter((p) => !p.hidden);
  for (const p of shown) {
    if (p.advanced && !advanced) continue;
    if (!groups.has(p.group || "General")) groups.set(p.group || "General", []);
    groups.get(p.group || "General")!.push(p);
  }
  const nAdv = shown.filter((p) => p.advanced).length;
  return (
    <div className="stack" style={{ gap: 10 }}>
      {[...groups.entries()].map(([g, ps]) => (
        <div key={g}>
          <div className="section-title" style={{ padding: "0 0 4px", height: "auto" }}>{g}</div>
          <div className="props">
            {ps.map((p) => (
              <Field key={p.name} p={p} value={values[p.name]} changed={params?.[p.name] !== undefined}
                onCommit={(v) => onChange(p.name, v)} onReset={() => onReset(p.name)} />
            ))}
          </div>
        </div>
      ))}
      {nAdv > 0 && (
        <button className="btn ghost small" style={{ alignSelf: "flex-start" }} onClick={() => setAdvanced(!advanced)}>
          {advanced ? "Hide advanced settings" : `Show ${nAdv} advanced settings`}
        </button>
      )}
    </div>
  );
}
