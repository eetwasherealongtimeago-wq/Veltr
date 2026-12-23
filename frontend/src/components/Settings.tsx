import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { api } from "../api";
import { errorToast, useStore, type Quality, type UpdateStatus } from "../store";
import { copyText } from "./CopyStats";
import { Icon } from "./Icon";
import { Modal } from "./ui";
import { bytes } from "../viz/format";
import { useAn } from "../workspaces/Analytics";

/* Settings: everything here is stored in the user's settings file (Storage and data shows where) and
   applies at once. Display settings change only how results are drawn, never how they are computed. */

type Settings = Record<string, any>;

const SECTIONS: { id: string; label: string }[] = [
  { id: "general", label: "General" },
  { id: "compute", label: "Compute" },
  { id: "solvers", label: "Solvers" },
  { id: "display", label: "Display" },
  { id: "updates", label: "Updates" },
  { id: "claude", label: "Claude" },
  { id: "data", label: "Storage and data" },
  { id: "about", label: "About" },
];

function useSettings() {
  const [s, setS] = useState<Settings | null>(null);
  useEffect(() => {
    api.get<Settings>("/settings").then(setS).catch(errorToast);
  }, []);
  const patch = useCallback((p: Settings) => api.patch<Settings>("/settings", p).then(setS).catch(errorToast), []);
  return { s, patch };
}

function useSystem(refreshKey: number) {
  const [sys, setSys] = useState<any>(null);
  useEffect(() => {
    api.get<any>(`/system${refreshKey ? "?refresh=1" : ""}`).then(setSys).catch(errorToast);
  }, [refreshKey]);
  return sys;
}

/** Fetch update status; poll while a check, download or install is in progress. */
export function useUpdates(poll = true) {
  const u = useStore((s) => s.updates);
  const setUpdates = useStore((s) => s.setUpdates);
  const load = useCallback(() => api.get<UpdateStatus>("/updates").then(setUpdates).catch(() => {}), [setUpdates]);
  const busy = !!u && ["checking", "downloading", "verifying", "preparing"].includes(u.phase);
  useEffect(() => {
    if (!u) load();
  }, [u, load]);
  useEffect(() => {
    if (!poll || !busy) return;
    const t = setInterval(load, 400);
    return () => clearInterval(t);
  }, [poll, busy, load]);
  return { u, load, busy };
}

function Row({ label, htmlFor, children, help }: { label: string; htmlFor?: string; children: ReactNode; help?: ReactNode }) {
  return (
    <div className="set-row">
      <label htmlFor={htmlFor} className="set-label">{label}</label>
      <div>
        <div className="set-control">{children}</div>
        {help && <div className="set-help">{help}</div>}
      </div>
    </div>
  );
}

function NumField({ id, value, onCommit, min, max, step = 1, unit, width = 90 }: {
  id: string; value: number; onCommit: (v: number) => void; min?: number; max?: number; step?: number; unit?: string; width?: number;
}) {
  const [v, setV] = useState(String(value));
  useEffect(() => setV(String(value)), [value]);
  const commit = () => {
    let n = Number(v);
    if (!Number.isFinite(n)) return setV(String(value));
    if (min != null) n = Math.max(min, n);
    if (max != null) n = Math.min(max, n);
    setV(String(n));
    if (n !== value) onCommit(n);
  };
  return (
    <span className="with-unit">
      <input id={id} type="number" style={{ width }} value={v} min={min} max={max} step={step}
        onChange={(e) => setV(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
      {unit && <span className="unit">{unit}</span>}
    </span>
  );
}

function PathField({ id, value, placeholder, onCommit }: { id: string; value: string | null; placeholder: string; onCommit: (v: string | null) => void }) {
  const [v, setV] = useState(value || "");
  useEffect(() => setV(value || ""), [value]);
  const commit = () => {
    const n = v.trim() || null;
    if (n !== (value || null)) onCommit(n);
  };
  return (
    <div className="row" style={{ width: "100%" }}>
      <input id={id} type="text" value={v} placeholder={placeholder} onChange={(e) => setV(e.target.value)} onBlur={commit}
        onKeyDown={(e) => e.key === "Enter" && commit()} spellCheck={false} />
      {value && <button className="btn" onClick={() => onCommit(null)}>Use default</button>}
    </div>
  );
}

function Seg<T extends string>({ value, options, onChange, label }: { value: T; options: [T, string][]; onChange: (v: T) => void; label: string }) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map(([k, l]) => <button key={k} aria-pressed={value === k} onClick={() => onChange(k)}>{l}</button>)}
    </div>
  );
}

// ------------------------------------------------------------------ sections
function General({ s, patch }: { s: Settings; patch: (p: Settings) => void }) {
  const [folders, setFolders] = useState<Record<string, string | null> | null>(null);
  useEffect(() => { api.get<any>("/app/folders").then(setFolders).catch(() => {}); }, [s.projects_dir]);
  const level = (s.ui?.level || "beginner") as "beginner" | "advanced";
  return (
    <div className="set-grid">
      <Row label="Projects folder" htmlFor="s-pdir" help="New projects and example projects are created here. Projects you already have stay where they are.">
        <PathField id="s-pdir" value={s.projects_dir} placeholder={folders?.projects || ""} onCommit={(v) => patch({ projects_dir: v })} />
      </Row>
      <Row label="Save open project every" htmlFor="s-auto" help="Saves changes in the background. Ctrl+S saves at any time; 0 turns automatic saving off.">
        <NumField id="s-auto" value={s.autosave_seconds ?? 60} min={0} max={3600} unit="s" onCommit={(v) => patch({ autosave_seconds: v })} />
      </Row>
      <Row label="Backups kept per project" htmlFor="s-bk" help="Earlier states of each project, restorable from Projects, History.">
        <NumField id="s-bk" value={s.backups_kept ?? 10} min={1} max={200} onCommit={(v) => patch({ backups_kept: v })} />
      </Row>
      <Row label="Explanations" help="How findings and recommendations are worded in Analytics. You can switch per run there too.">
        <Seg label="Explanation level" value={level} options={[["beginner", "Overview"], ["advanced", "Engineering detail"]]}
          onChange={(v) => { patch({ ui: { level: v } }); useAn.getState().set({ level: v }); }} />
      </Row>
    </div>
  );
}

function Compute({ s, patch }: { s: Settings; patch: (p: Settings) => void }) {
  const sys = useSystem(0);
  const [cache, setCache] = useState<any>(null);
  useEffect(() => { if (sys) setCache(sys.cache); }, [sys]);
  const c = s.compute || {};
  const totalGb = sys?.memory?.total ? sys.memory.total / 1e9 : null;
  const frac = Math.round((c.max_memory_fraction ?? 0.75) * 100);
  const gpu = sys?.solvers?.gpu_compute;
  const clear = () => api.post<any>("/cache/clear", {}).then((u) => { setCache(u); useStore.getState().toast("Result cache cleared"); }).catch(errorToast);
  return (
    <div className="set-grid">
      <Row label="Solver threads" htmlFor="s-thr"
        help={`0 uses every physical core${sys?.physical_cores ? ` (${sys.physical_cores} on this computer)` : ""}. Fewer threads leave the computer more responsive during long runs.`}>
        <NumField id="s-thr" value={c.threads ?? 0} min={0} max={sys?.logical_cores || 256} onCommit={(v) => patch({ compute: { threads: v } })} />
      </Row>
      <Row label="Memory limit per run" htmlFor="s-mem"
        help={`A run whose estimate needs more than this share of installed memory${totalGb ? ` (${totalGb.toFixed(0)} GB)` : ""} asks before starting.`}>
        <NumField id="s-mem" value={frac} min={20} max={95} unit={totalGb ? `% (${((frac / 100) * totalGb).toFixed(1)} GB)` : "%"} width={70}
          onCommit={(v) => patch({ compute: { max_memory_fraction: v / 100 } })} />
      </Row>
      <Row label="Heavy runs at once" htmlFor="s-heavy" help="Flow, structural and thermal solves. More than one at a time shares the cores and memory between them.">
        <NumField id="s-heavy" value={c.heavy_jobs_in_parallel ?? 1} min={1} max={8} onCommit={(v) => patch({ compute: { heavy_jobs_in_parallel: v } })} />
      </Row>
      <Row label="Light jobs at once" htmlFor="s-light" help="Imports, meshing, estimates and reports.">
        <NumField id="s-light" value={c.light_jobs_in_parallel ?? 2} min={1} max={16} onCommit={(v) => patch({ compute: { light_jobs_in_parallel: v } })} />
      </Row>
      <Row label="Graphics processor" help="The solvers in this version run on the CPU. GPU solvers are planned; this shows what Veltr can see.">
        <span className="muted">{gpu?.available ? `${gpu.name || "CUDA device"} found` : sys?.gpus?.length ? `${sys.gpus[0].name} (not used by solvers yet)` : "No compatible GPU found"}</span>
      </Row>
      <Row label="Result cache limit" htmlFor="s-cache" help="Results are reused when a setup runs again with identical inputs. The oldest are removed past this size.">
        <NumField id="s-cache" value={c.cache_max_gb ?? 20} min={1} max={2000} unit="GB" onCommit={(v) => patch({ compute: { cache_max_gb: v } })} />
      </Row>
      <Row label="Result cache in use">
        <div className="row">
          <span className="muted">{cache ? `${bytes(cache.bytes)} in ${cache.entries} result${cache.entries === 1 ? "" : "s"}` : "…"}</span>
          <button className="btn" onClick={clear} disabled={!cache?.entries}>Clear cache</button>
        </div>
      </Row>
    </div>
  );
}

function Solvers({ s, patch }: { s: Settings; patch: (p: Settings) => void }) {
  const [key, setKey] = useState(0);
  const sys = useSystem(key);
  const sv = sys?.solvers || {};
  const rows: [string, string, string][] = [
    ["openfoam", "OpenFOAM", "High-fidelity steady and transient CFD (external, optional)"],
    ["calculix", "CalculiX", "Cross-checks for structural results (external, optional)"],
    ["gmsh", "gmsh", "STEP and IGES import, volume meshing"],
    ["numba", "numba", "Compiled kernels for the LBM flow solver and fast loops"],
    ["pyamg", "pyamg", "Multigrid for very large structural and thermal models"],
    ["pywebview", "pywebview", "The app window (the browser is used otherwise)"],
  ];
  const of = s.openfoam || {};
  return (
    <>
      <table className="data set-table">
        <thead><tr><th>Component</th><th>Used for</th><th>Status</th></tr></thead>
        <tbody>
          {rows.map(([k, name, use]) => {
            const v = sv[k];
            return (
              <tr key={k}>
                <td>{name}</td>
                <td className="muted">{use}</td>
                <td style={{ whiteSpace: "normal" }}>
                  {!sys ? "…" : v?.available
                    ? <span className="badge good"><Icon name="check" size={12} />{v.version || v.command || "Available"}</span>
                    : <span title={v?.reason}><span className="badge"><Icon name="info" size={12} />Not found</span> <span className="hint">{v?.reason}</span></span>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="row" style={{ margin: "8px 0 18px" }}>
        <button className="btn" onClick={() => setKey((k) => k + 1)}><Icon name="refresh" size={14} />Detect again</button>
        {sv.detect_seconds != null && <span className="hint">Detection took {sv.detect_seconds} s.</span>}
      </div>
      <div className="set-grid">
        <Row label="CalculiX program" htmlFor="s-ccx" help="Leave empty to find ccx on the PATH (and in WSL on Windows). Veltr's own structural solver works without it.">
          <PathField id="s-ccx" value={s.calculix?.path || null} placeholder="Automatic" onCommit={(v) => { patch({ calculix: { path: v } }); setTimeout(() => setKey((k) => k + 1), 300); }} />
        </Row>
        <Row label="OpenFOAM environment" htmlFor="s-ofm" help="Automatic finds an ESI OpenFOAM install (in WSL on Windows). Choose one explicitly if several are installed.">
          <select id="s-ofm" style={{ width: 200 }} value={of.mode || "auto"} onChange={(e) => patch({ openfoam: { mode: e.target.value } })}>
            <option value="auto">Automatic</option>
            <option value="native">This computer</option>
            <option value="wsl">WSL (Windows)</option>
          </select>
        </Row>
        <Row label="OpenFOAM bashrc" htmlFor="s-ofb" help="The etc/bashrc of the OpenFOAM version to use, for example /usr/lib/openfoam/openfoam2406/etc/bashrc.">
          <PathField id="s-ofb" value={of.bashrc || null} placeholder="Automatic" onCommit={(v) => { patch({ openfoam: { bashrc: v } }); setTimeout(() => setKey((k) => k + 1), 300); }} />
        </Row>
        <Row label="OpenFOAM processes" htmlFor="s-ofn" help="Parallel processes for OpenFOAM runs; 0 uses the physical cores.">
          <NumField id="s-ofn" value={of.nprocs ?? 0} min={0} max={256} onCommit={(v) => patch({ openfoam: { nprocs: v } })} />
        </Row>
      </div>
    </>
  );
}

function Display() {
  const quality = useStore((s) => s.quality);
  const setQuality = useStore((s) => s.setQuality);
  return (
    <div className="set-grid">
      <Row label="Viewport quality" help="Fast turns off shadows, reflections and edge lines and renders at lower resolution, for large models or a weak graphics processor. This changes only how results are drawn, never how they are computed.">
        <Seg<Quality> label="Viewport quality" value={quality} options={[["low", "Fast"], ["medium", "Balanced"], ["high", "Best"]]} onChange={setQuality} />
      </Row>
    </div>
  );
}

function ago(t: number | null) {
  if (!t) return "never";
  const s = Date.now() / 1000 - t;
  if (s < 90) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} minutes ago`;
  if (s < 86400 * 2) return `${Math.round(s / 3600)} hours ago`;
  return `${Math.round(s / 86400)} days ago`;
}

/** Release notes are Markdown; show headings, bullets and paragraphs without pulling in a Markdown library. */
function ReleaseNotes({ text }: { text: string }) {
  const clean = (l: string) => l.replace(/\*\*(.+?)\*\*/g, "$1").replace(/`([^`]+)`/g, "$1").replace(/\[([^\]]+)\]\([^)]+\)/g, "$1");
  const out: ReactNode[] = [];
  let list: string[] = [];
  const flush = () => {
    if (list.length) out.push(<ul key={out.length}>{list.map((l, i) => <li key={i}>{clean(l)}</li>)}</ul>);
    list = [];
  };
  for (const raw of text.replace(/\r/g, "").split("\n")) {
    const l = raw.trim();
    if (/^[-*] /.test(l)) { list.push(l.slice(2)); continue; }
    flush();
    if (!l) continue;
    if (l.startsWith("#")) out.push(<div key={out.length} className="set-notes-h">{clean(l.replace(/^#+\s*/, ""))}</div>);
    else out.push(<p key={out.length}>{clean(l)}</p>);
  }
  flush();
  return <div className="set-notes">{out}</div>;
}

function Updates() {
  const { u, load } = useUpdates();
  const [confirm, setConfirm] = useState<null | "install" | "back">(null);
  if (!u) return <div className="hint">Loading…</div>;
  const call = (path: string, body: unknown = {}) => api.post<UpdateStatus>(path, body).then((r) => useStore.getState().setUpdates(r)).catch(errorToast);
  const L = u.latest;
  const busy = ["checking", "downloading", "verifying", "preparing", "installing"].includes(u.phase);
  const downloading = ["downloading", "verifying", "preparing"].includes(u.phase);
  const canGet = u.available && L?.asset && u.install.can_install;
  return (
    <>
      {u.notice && (
        <div className={`callout ${u.notice.kind === "restored" ? "warning" : ""}`} style={{ marginBottom: 14 }}>
          <div className="row">
            <span style={{ flex: 1 }}>{u.notice.text}</span>
            <button className="btn small" onClick={() => call("/updates/dismiss")}>Dismiss</button>
          </div>
        </div>
      )}
      <div className="set-grid">
        <Row label="Installed version">
          <span>Veltr {u.current}</span>
        </Row>
        <Row label="Channel" help="Beta receives pre-release versions first. They have passed the same install checks but have had less use.">
          <Seg label="Update channel" value={u.channel} options={[["stable", "Stable"], ["beta", "Beta"]]}
            onChange={(v) => call("/updates/check", { channel: v })} />
        </Row>
        <Row label="Check automatically" htmlFor="s-uauto" help="Once a day, Veltr asks GitHub for the newest release. Nothing about you or your projects is sent.">
          <input id="s-uauto" type="checkbox" checked={u.auto_check}
            onChange={(e) => api.patch("/settings", { updates: { auto_check: e.target.checked } }).then(load).catch(errorToast)} />
        </Row>
      </div>

      <div className="set-update">
        <div className="row" style={{ alignItems: "flex-start" }}>
          <div style={{ flex: 1 }}>
            <div className="set-update-title">
              {u.phase === "error" ? "Couldn't check for updates"
                : u.available && L ? `Veltr ${L.version} is available`
                : u.phase === "checking" ? "Checking for updates…"
                : L ? "Veltr is up to date" : "No update information yet"}
              {L?.prerelease && u.available && <span className="badge warning" style={{ marginLeft: 8 }}>Beta</span>}
            </div>
            <div className="hint">
              {u.phase === "error" ? u.error
                : (!L || (u.available && !L.asset)) && u.phase === "idle" ? `${u.message || ""} Last checked ${ago(u.last_check)}.`
                : u.phase === "checking" ? "" : `Last checked ${ago(u.last_check)}.`}
            </div>
          </div>
          <button className="btn" onClick={() => call("/updates/check")} disabled={busy}><Icon name="refresh" size={14} />Check now</button>
        </div>

        {u.available && L && (
          <>
            <div className="hint" style={{ marginTop: 10 }}>
              Released {L.published_at ? new Date(L.published_at).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" }) : ""}
              {L.asset?.size ? `, ${bytes(L.asset.size)} download` : ""}.{" "}
              <a href={L.url} target="_blank" rel="noreferrer">Release page <Icon name="external" size={12} /></a>
            </div>
            {L.notes && <ReleaseNotes text={L.notes} />}
            {!u.install.can_install && <div className="callout" style={{ marginTop: 10 }}>{u.install.reason}</div>}
            {canGet && (
              <div className="row" style={{ marginTop: 10 }}>
                {u.phase === "ready" ? (
                  <button className="btn primary" onClick={() => setConfirm("install")}><Icon name="download" size={14} />Install and restart</button>
                ) : downloading ? (
                  <>
                    <div className="progress" style={{ width: 240 }}><i style={{ width: `${Math.max(2, (u.progress ?? 0) * 100)}%` }} /></div>
                    <span className="hint">{u.message}</span>
                    {u.phase === "downloading" && <button className="btn small" onClick={() => call("/updates/cancel")}>Cancel</button>}
                  </>
                ) : u.phase === "installing" ? (
                  <span className="hint">{u.message}</span>
                ) : (
                  <button className="btn primary" onClick={() => call("/updates/download")}><Icon name="download" size={14} />Download Veltr {L.version}</button>
                )}
              </div>
            )}
          </>
        )}
      </div>

      {u.previous && (
        <div className="set-grid" style={{ marginTop: 18 }}>
          <Row label="Previous version" help="Kept after each update, so you can go back if something in the new version doesn't suit your work. Switching restarts Veltr.">
            <div className="row">
              <span>Veltr {u.previous.version}</span>
              <button className="btn" onClick={() => setConfirm("back")} disabled={busy}>Switch back to {u.previous.version}</button>
            </div>
          </Row>
        </div>
      )}

      <p className="set-explain">
        Each download is checked against the SHA-256 checksum published with the release before anything changes
        {u.install.kind === "mac" ? "; on a Mac the new app is then unpacked and signed on this computer, as the install command does" : ""}.
        Installing quits Veltr, puts the new version in place and starts it. If it doesn't start properly, the previous version is put back automatically.
        Projects, settings and the result cache are kept.
      </p>

      {confirm && (
        <Modal title={confirm === "install" ? `Install Veltr ${u.ready?.version || L?.version}` : `Switch back to Veltr ${u.previous?.version}`}
          onClose={() => setConfirm(null)}
          foot={<>
            <button className="btn" onClick={() => setConfirm(null)}>Not now</button>
            <button className="btn primary" onClick={() => { setConfirm(null); call(confirm === "install" ? "/updates/install" : "/updates/switch-back"); }}>
              {confirm === "install" ? "Install and restart" : "Switch and restart"}
            </button>
          </>}>
          <p style={{ marginTop: 0 }}>Veltr will quit and start again in about a minute. The open project is saved first. Simulations still running are stopped; flow runs that keep checkpoints can be resumed afterwards from the Runs panel.</p>
        </Modal>
      )}
    </>
  );
}

type ClaudeConfig = {
  entry: { command: string; args: string[]; env?: Record<string, string> };
  command_exists: boolean;
  json: string;
  claude_code: string;
  claude_desktop: { config_path: string; exists: boolean; readable: boolean; configured: boolean; has_other_entry: boolean };
};

function CopyBlock({ text, label }: { text: string; label: string }) {
  const [done, setDone] = useState(false);
  const copy = () => copyText(text).then(() => { setDone(true); setTimeout(() => setDone(false), 1600); }).catch(errorToast);
  return (
    <div className="set-copy">
      <pre className="set-code" aria-label={label}>{text}</pre>
      <button className="btn small" onClick={copy} title={`Copy ${label.toLowerCase()}`}>
        <Icon name={done ? "check" : "copy"} size={12} />{done ? "Copied" : "Copy"}
      </button>
    </div>
  );
}

/* Claude: Veltr's MCP server (veltr-cli mcp) lets Claude Desktop and Claude Code drive the app's own solvers. */
function Claude() {
  const [c, setC] = useState<ClaudeConfig | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { api.get<ClaudeConfig>("/claude").then(setC).catch(errorToast); }, []);
  const add = () => {
    setBusy(true);
    api.post<{ config: ClaudeConfig; config_path: string }>("/claude/desktop")
      .then((r) => {
        setC(r.config);
        useStore.getState().toast("Added to Claude Desktop. Quit and reopen Claude Desktop to use it.");
      })
      .catch(errorToast)
      .finally(() => setBusy(false));
  };
  if (!c) return <div className="hint">Loading…</div>;
  const d = c.claude_desktop;
  return (
    <>
      <p className="set-explain" style={{ marginTop: 0 }}>
        Claude can use Veltr through its MCP server. It can open and create projects, import models, set up and run
        simulations, and read results. Claude runs the same solvers you do, and it reports each result with the solver
        and its validation status. While this window is open, Claude works in it and you see every change. When the
        window is closed, Claude starts Veltr without a window.
      </p>
      {!c.command_exists && (
        <p className="set-explain warn-text"><Icon name="warn" size={12} /> {c.entry.command} was not found, so Claude could not start Veltr from it.</p>
      )}
      <h3 className="set-h3">Claude Desktop</h3>
      <div className="set-grid">
        <Row label="Status" help={<>Config file: <span className="set-path">{d.config_path}</span></>}>
          <span className={d.configured ? "" : "muted"}>
            {d.configured ? "Added. Claude Desktop starts Veltr when it needs it."
              : d.has_other_entry ? "Claude Desktop has an older Veltr entry that points somewhere else."
              : !d.readable ? "The config file could not be read: fix it in Claude Desktop (Settings, Developer, Edit Config)."
              : "Not added yet."}
          </span>
        </Row>
        <Row label="" help={d.exists ? "Only the Veltr entry is changed. A copy of the old file is kept next to it, ending in .before-veltr." : undefined}>
          <button className="btn" onClick={add} disabled={busy || !d.readable || d.configured}>
            <Icon name={d.configured ? "check" : "link"} size={14} />
            {d.configured ? "Added to Claude Desktop" : d.has_other_entry ? "Update in Claude Desktop" : "Add to Claude Desktop"}
          </button>
        </Row>
      </div>
      <p className="set-explain">After adding it, quit Claude Desktop fully and open it again. Veltr then appears under its connectors (the tools menu in a chat).</p>
      <h3 className="set-h3">Claude Code</h3>
      <p className="set-explain" style={{ marginTop: 0 }}>Run this once in a terminal, then Veltr is available in every Claude Code session:</p>
      <CopyBlock text={c.claude_code} label="Claude Code command" />
      <h3 className="set-h3">Other MCP clients</h3>
      <p className="set-explain" style={{ marginTop: 0 }}>Veltr's MCP server talks over stdio. Add this to the client's MCP server configuration:</p>
      <CopyBlock text={c.json} label="MCP server configuration" />
    </>
  );
}

function Data() {
  const [f, setF] = useState<Record<string, string | null> | null>(null);
  const { u } = useUpdates(false);
  const [unOpen, setUnOpen] = useState(false);
  const [purge, setPurge] = useState(false);
  useEffect(() => { api.get<any>("/app/folders").then(setF).catch(errorToast); }, []);
  const reveal = (folder: string) => api.post("/app/reveal", { folder }).catch(errorToast);
  const rows: [string, string, string][] = [
    ["projects", "Projects", "Your projects. Never deleted by Veltr, including when it's uninstalled."],
    ["data", "Settings and history", "Settings, update downloads and the window's stored layout."],
    ["cache", "Cache", "Reusable results and compiled solver kernels; safe to delete."],
    ["logs", "Logs", "Useful when reporting a problem."],
    ["app", "Program", "The installed app."],
  ];
  const uninstall = () => {
    setUnOpen(false);
    api.post("/app/uninstall", { purge }).then(() => useStore.getState().toast("Veltr is quitting to uninstall itself")).catch(errorToast);
  };
  const installed = !!u?.install.frozen && (u.install.kind === "windows" || u.install.kind === "mac");
  return (
    <>
      <table className="data set-table">
        <thead><tr><th>Folder</th><th>Location</th><th /></tr></thead>
        <tbody>
          {rows.filter(([k]) => f?.[k]).map(([k, name, what]) => (
            <tr key={k}>
              <td title={what}>{name}<div className="hint" style={{ whiteSpace: "normal" }}>{what}</div></td>
              <td className="set-path">{f![k]}</td>
              <td className="num"><button className="btn small" onClick={() => reveal(k)}><Icon name="folder" size={12} />Show</button></td>
            </tr>
          ))}
        </tbody>
      </table>

      <h3 className="set-h3">Uninstall</h3>
      {installed ? (
        <>
          <p className="set-explain" style={{ marginTop: 0 }}>
            Veltr quits and removes itself{u?.install.kind === "windows" ? ", its Start menu and desktop shortcuts" : ""}. Your projects are never touched.
          </p>
          <button className="btn danger" onClick={() => setUnOpen(true)}><Icon name="trash" size={14} />Uninstall Veltr…</button>
        </>
      ) : (
        <p className="set-explain" style={{ marginTop: 0 }}>This copy runs from source or a Python environment. Remove it with <code>pip uninstall veltr</code>, or delete the folder you cloned. The folders above stay until you delete them.</p>
      )}
      {unOpen && (
        <Modal title="Uninstall Veltr" onClose={() => setUnOpen(false)}
          foot={<>
            <button className="btn" onClick={() => setUnOpen(false)}>Keep Veltr</button>
            <button className="btn primary" onClick={uninstall}>Uninstall</button>
          </>}>
          <p style={{ marginTop: 0 }}>Veltr will quit and remove itself. Projects in {f?.projects} stay where they are.</p>
          <label className="row" style={{ alignItems: "flex-start", gap: 8 }}>
            <input type="checkbox" checked={purge} onChange={(e) => setPurge(e.target.checked)} style={{ marginTop: 2 }} />
            <span>Also delete Veltr's settings, cache, logs and kept previous version. Leave this off to keep them for a later install.</span>
          </label>
        </Modal>
      )}
    </>
  );
}

function About() {
  const sys = useSystem(0);
  const { u } = useUpdates(false);
  return (
    <>
      <div className="set-grid">
        <Row label="Version"><span>Veltr {u?.current || sys?.veltr}</span></Row>
        <Row label="Running as"><span className="muted">{u?.install.frozen ? `Installed app (${u.install.app_path})` : "Source or Python environment"}</span></Row>
        <Row label="Computer"><span className="muted">{sys ? `${sys.cpu}, ${sys.physical_cores} cores / ${sys.logical_cores} threads, ${sys.memory?.total ? `${Math.round(sys.memory.total / 1e9)} GB` : ""}` : "…"}</span></Row>
        <Row label="Graphics"><span className="muted">{sys?.gpus?.length ? sys.gpus.map((g: any) => g.name).join(", ") : "No dedicated GPU reported"}</span></Row>
        <Row label="System"><span className="muted">{sys ? `${sys.os}, Python ${sys.python}` : "…"}</span></Row>
        <Row label="Source and releases">
          <a href={`https://github.com/${u?.repo || "eetwasherealongtimeago-wq/Veltr"}`} target="_blank" rel="noreferrer">github.com/{u?.repo || "eetwasherealongtimeago-wq/Veltr"} <Icon name="external" size={12} /></a>
        </Row>
      </div>
      <p className="set-explain">
        Results are engineering estimates. Each run states its solver, fidelity and known limitations, and results marked experimental
        have not been validated against reference cases. Nothing in Veltr is a safety certification.
      </p>
    </>
  );
}

export function SettingsPage() {
  const section = useStore((s) => s.settingsOpen);
  const open = useStore((s) => s.openSettings);
  const close = useStore((s) => s.closeSettings);
  const { s, patch } = useSettings();
  const updates = useStore((x) => x.updates);
  const body = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && !document.querySelector(".modal-back") && close();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [close]);
  useEffect(() => { body.current?.scrollTo(0, 0); }, [section]);
  if (!section) return null;
  const cur = SECTIONS.find((x) => x.id === section) || SECTIONS[0];
  return (
    <div className="settings" role="dialog" aria-label="Settings">
      <nav className="set-nav" aria-label="Settings sections">
        <div className="panel-head"><span className="title">Settings</span></div>
        {SECTIONS.map((x) => (
          <button key={x.id} className="tree-item" aria-selected={x.id === cur.id} onClick={() => open(x.id)}>
            <span className="name">{x.label}</span>
            {x.id === "updates" && updates?.available && <span className="set-dot" title="An update is available" />}
          </button>
        ))}
      </nav>
      <div className="set-body" ref={body}>
        <div className="set-inner">
          <div className="row" style={{ marginBottom: 14 }}>
            <h1 className="set-title">{cur.label}</h1>
            <span className="spacer" />
            <button className="btn" onClick={close} title="Close settings (Esc)"><Icon name="x" size={14} />Close</button>
          </div>
          {!s ? <div className="hint">Loading…</div>
            : cur.id === "general" ? <General s={s} patch={patch} />
            : cur.id === "compute" ? <Compute s={s} patch={patch} />
            : cur.id === "solvers" ? <Solvers s={s} patch={patch} />
            : cur.id === "display" ? <Display />
            : cur.id === "updates" ? <Updates />
            : cur.id === "claude" ? <Claude />
            : cur.id === "data" ? <Data />
            : <About />}
        </div>
      </div>
    </div>
  );
}
