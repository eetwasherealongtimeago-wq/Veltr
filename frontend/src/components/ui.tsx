import { useEffect, useState, type ReactNode } from "react";
import { Icon } from "./Icon";
import { errorToast, useStore } from "../store";
import { api, type Metric } from "../api";
import { fmt, displayUnit } from "../viz/format";

/** Simulation status: validated / verified estimate / experimental, always icon + label. */
export function SimStatus({ status, title }: { status?: string; title?: string }) {
  if (!status) return null;
  const map: Record<string, [string, string, string]> = {
    validated: ["good", "check", "Validated"],
    verified: ["", "info", "Verified estimate"],
    estimate: ["", "info", "Verified estimate"],
    experimental: ["warning", "flask", "Experimental"],
  };
  const [cls, icon, label] = map[status] || ["", "info", status];
  return (
    <span className={`badge ${cls}`} title={title}>
      <Icon name={icon} size={12} />
      {label}
    </span>
  );
}

export function RunState({ status, stale }: { status: string; stale?: boolean }) {
  const map: Record<string, [string, string]> = {
    done: ["good", "Done"], partial: ["warning", "Partial"], failed: ["critical", "Failed"], error: ["critical", "Failed"],
    running: ["", "Running"], queued: ["", "Queued"], cancelled: ["", "Cancelled"], interrupted: ["serious", "Interrupted"],
  };
  const [cls, label] = map[status] || ["", status];
  return (
    <span className="row" style={{ gap: 4 }}>
      <span className={`badge ${cls}`}>{label}</span>
      {stale && <span className="badge serious" title="Inputs changed since this run: results may not match the current model or setup"><Icon name="warn" size={12} />Out of date</span>}
    </span>
  );
}

export function Severity({ severity }: { severity: string }) {
  const map: Record<string, [string, string, string]> = {
    critical: ["critical", "warn", "Critical"],
    warning: ["serious", "warn", "Warning"],
    advisory: ["warning", "info", "Advisory"],
    info: ["", "info", "Note"],
  };
  const [cls, icon, label] = map[severity] || ["", "info", severity];
  return (
    <span className={`badge ${cls}`}>
      <Icon name={icon} size={12} />
      {label}
    </span>
  );
}

export function Section({ title, children, open = true, right }: { title: ReactNode; children: ReactNode; open?: boolean; right?: ReactNode }) {
  return (
    <details className="section" open={open}>
      <summary>
        <span style={{ flex: 1 }}>{title}</span>
        {right && <span onClick={(e) => e.preventDefault()}>{right}</span>}
      </summary>
      <div className="content">{children}</div>
    </details>
  );
}

export function PanelHead({ title, children }: { title: ReactNode; children?: ReactNode }) {
  return (
    <div className="panel-head">
      <span className="title">{title}</span>
      {children}
    </div>
  );
}

export function Modal({ title, onClose, children, foot, wide }: { title: string; onClose: () => void; children: ReactNode; foot?: ReactNode; wide?: boolean }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  return (
    <div className="modal-back" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className={wide ? "modal wide" : "modal"} role="dialog" aria-modal="true" aria-label={title}>
        <div className="panel-head">
          <span className="title">{title}</span>
          <button className="icon-btn" aria-label="Close" onClick={onClose}><Icon name="x" /></button>
        </div>
        <div className="pad">{children}</div>
        {foot && <div className="foot">{foot}</div>}
      </div>
    </div>
  );
}

export function Toasts() {
  const toasts = useStore((s) => s.toasts);
  return (
    <div className="toast-host" role="status" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast ${t.kind === "error" ? "error" : ""}`}>{t.text}</div>
      ))}
    </div>
  );
}

/** One metric with unit, uncertainty and optional change against a baseline. */
export function MetricRow({ m, base }: { m: Metric; base?: Metric }) {
  const du = displayUnit(m.unit, m.value);
  const v = m.value * du.k;
  let delta: ReactNode = null;
  if (base && Number.isFinite(base.value) && base.value !== 0) {
    const d = m.value - base.value;
    const rel = d / Math.abs(base.value);
    const better = m.direction === "min" ? d < 0 : m.direction === "max" ? d > 0 : null;
    // same rule as the backend comparison: 2 x combined uncertainty, else a 0.5 % relative floor
    const unc = m.uncertainty != null && base.uncertainty != null ? Math.hypot(m.uncertainty, base.uncertainty) : 0;
    const threshold = unc > 0 ? 2 * unc : 0.005 * Math.max(Math.abs(m.value), Math.abs(base.value));
    const significant = Math.abs(d) > threshold;
    const cls = !significant || better === null ? "muted" : better ? "" : "";
    const color = !significant || better === null ? undefined : better ? "#7fdc8e" : "#ff9c9c";
    delta = (
      <span className={`delta ${cls}`} style={{ color }} title={significant ? "Change against the baseline run" : unc > 0 ? "Within twice the combined uncertainty: not a demonstrated change" : "Below 0.5 % (uncertainty not quantified): not a demonstrated change"}>
        {d > 0 ? "+" : ""}{fmt(rel * 100, 2)}%{!significant && " (within uncertainty)"}
        {better !== null && significant && (better ? " better" : " worse")}
      </span>
    );
  }
  return (
    <div className="metric" title={m.source?.solver ? `Source: ${m.source.solver}` : undefined}>
      <span className="name">{m.label}</span>
      <span className="val">
        {fmt(v, 4)}
        {du.unit && <span className="u">{du.unit}</span>}
      </span>
      {(m.uncertainty || delta || m.verified === false) && (
        <span className="sub">
          {m.uncertainty ? <span title={m.basis}>± {fmt(m.uncertainty * du.k, 2)} {du.unit} ({m.basis || "1σ"})</span> : null}
          {m.verified === false && <span>estimate (reduced-order model)</span>}
          {delta}
        </span>
      )}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="pad">
      <div style={{ fontWeight: 500, marginBottom: 4 }}>{title}</div>
      <div className="hint">{children}</div>
    </div>
  );
}

interface Dependent { kind: string; id: string; name?: string; note?: string }
const KIND_LABEL: Record<string, string> = { setups: "Setup", environments: "Environment", studies: "Study", models: "Model", vehicles: "Vehicle", tracks: "Track" };

/**
 * A delete button that asks first. With ``dependentsUrl`` the dialog lists what uses the item, so nothing
 * disappears from under a setup without the user seeing it.
 */
export function DeleteButton({ what, name, onConfirm, dependentsUrl, detail, label = "Delete", small = true, disabled }: {
  what: string; name: string; onConfirm: () => Promise<unknown>; dependentsUrl?: string; detail?: ReactNode;
  label?: string; small?: boolean; disabled?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [deps, setDeps] = useState<Dependent[] | null>(null);
  const [busy, setBusy] = useState(false);
  const start = () => {
    setOpen(true);
    setDeps(null);
    if (dependentsUrl) api.get<{ dependents: Dependent[] }>(dependentsUrl).then((r) => setDeps(r.dependents)).catch(() => setDeps([]));
  };
  const go = () => {
    setBusy(true);
    onConfirm().then(() => setOpen(false)).catch(errorToast).finally(() => setBusy(false));
  };
  return (
    <>
      <button className={`btn danger${small ? " small" : ""}`} disabled={disabled} onClick={start}><Icon name="trash" size={12} />{label}</button>
      {open && (
        <Modal title={`Delete ${what}`} onClose={() => setOpen(false)} foot={
          <>
            <button className="btn" onClick={() => setOpen(false)}>Cancel</button>
            <button className="btn primary" disabled={busy} onClick={go} autoFocus>Delete {what}</button>
          </>
        }>
          <div className="stack" style={{ gap: 8 }}>
            <div>Delete <b>{name}</b>?</div>
            {detail}
            {dependentsUrl && deps === null && <div className="hint">Checking what uses it</div>}
            {deps && deps.some((d) => !d.note) && (
              <div className="callout warning">
                Used by {deps.filter((d) => !d.note).map((d) => `${(KIND_LABEL[d.kind] || d.kind).toLowerCase()} "${d.name || d.id}"`).join(", ")}.
                {" "}They stay, but need a new {what} before they can run again.
              </div>
            )}
            {deps?.filter((d) => d.note).map((d) => (
              <div key={d.kind + d.id} className="hint">{KIND_LABEL[d.kind] || d.kind} "{d.name || d.id}" was {d.note}.</div>
            ))}
          </div>
        </Modal>
      )}
    </>
  );
}
