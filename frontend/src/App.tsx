import { useEffect, useRef, useState, type CSSProperties, useLayoutEffect } from "react";
import { copyText, statsText, type StatRow } from "./components/CopyStats";
import { api } from "./api";
import { errorToast, useStore, type Workspace } from "./store";
import { Viewport, ViewportTools, useVp } from "./viewport/Viewport";
import { Icon, Logo } from "./components/Icon";
import { Toasts } from "./components/ui";
import { SettingsPage } from "./components/Settings";
import { useAn } from "./workspaces/Analytics";
import type { Quality, UpdateStatus } from "./store";
import { JobsDock, activeJobs } from "./components/Jobs";
import { duration } from "./viz/format";
import type { WorkspaceDef } from "./workspaces/types";
import { projectsWs } from "./workspaces/Projects";
import { modelWs } from "./workspaces/Model";
import { environmentWs } from "./workspaces/Environment";
import { vehiclesWs } from "./workspaces/Vehicles";
import { simulationWs } from "./workspaces/Simulation";
import { analyticsWs } from "./workspaces/Analytics";
import { optimiseWs } from "./workspaces/Optimise";
import { provingWs } from "./workspaces/Proving";

const WORKSPACES: WorkspaceDef[] = [projectsWs, modelWs, environmentWs, vehiclesWs, simulationWs, analyticsWs, optimiseWs, provingWs];

function useDrag(onMove: (dx: number, dy: number) => void) {
  const [active, setActive] = useState(false);
  const start = (e: React.PointerEvent) => {
    e.preventDefault();
    const x0 = e.clientX, y0 = e.clientY;
    setActive(true);
    const move = (ev: PointerEvent) => onMove(ev.clientX - x0, ev.clientY - y0);
    const up = () => {
      setActive(false);
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };
  return { active, start };
}

function Side({ which, title, children }: { which: "left" | "right"; title: string; children: React.ReactNode }) {
  const layout = useStore((s) => s.layout);
  const setLayout = useStore((s) => s.setLayout);
  const open = layout[which];
  const w0 = useRef(0);
  const drag = useDrag((dx) => {
    const w = Math.min(560, Math.max(200, w0.current + (which === "left" ? dx : -dx)));
    setLayout(which === "left" ? { leftW: w } : { rightW: w });
  });
  return (
    <aside className={`side ${which} ${open ? "" : "collapsed"}`} style={open ? { width: which === "left" ? layout.leftW : layout.rightW } : undefined} aria-label={title}>
      <button className="side-rail" onClick={() => setLayout({ [which]: true })} title={`Show ${title.toLowerCase()}`}>{title}</button>
      {children}
      <div className={`resizer ${drag.active ? "active" : ""}`} onPointerDown={(e) => { w0.current = which === "left" ? layout.leftW : layout.rightW; drag.start(e); }}
        onDoubleClick={() => setLayout(which === "left" ? { leftW: 260 } : { rightW: 330 })} role="separator" aria-orientation="vertical" aria-label={`Resize ${title.toLowerCase()}`} />
    </aside>
  );
}

function SideHead({ which, title }: { which: "left" | "right"; title: string }) {
  const setLayout = useStore((s) => s.setLayout);
  return (
    <div className="panel-head">
      <span className="title">{title}</span>
      <button className="icon-btn" title={`Hide ${title.toLowerCase()}`} onClick={() => setLayout({ [which]: false })}>
        <Icon name={which === "left" ? "left" : "right"} />
      </button>
    </div>
  );
}

function Dock({ ws }: { ws: WorkspaceDef }) {
  const layout = useStore((s) => s.layout);
  const setLayout = useStore((s) => s.setLayout);
  const jobs = useStore((s) => s.jobs);
  const shown = useStore((s) => (ws.docks || []).map((t) => (!t.when || t.when(s) ? "1" : "0")).join(""));
  const tabs = [...(ws.docks || []).filter((_, i) => shown[i] === "1"), { id: "jobs", label: "Jobs", C: JobsDock }];
  const [tab, setTab] = useState<Record<string, string>>({});
  const cur = tabs.find((t) => t.id === tab[ws.id]) || tabs[0];
  const h0 = useRef(0);
  const drag = useDrag((_, dy) => setLayout({ dockH: Math.min(window.innerHeight * 0.7, Math.max(120, h0.current - dy)) }));
  const nActive = activeJobs(jobs).length;
  useEffect(() => {
    const open = (e: Event) => {
      setTab((t) => ({ ...t, [ws.id]: (e as CustomEvent).detail }));
      setLayout({ dock: true });
    };
    window.addEventListener("veltr:dock", open);
    return () => window.removeEventListener("veltr:dock", open);
  }, [ws.id, setLayout]);
  return (
    <section className={`dock ${layout.dock ? "" : "collapsed"}`} style={layout.dock ? { height: layout.dockH } : undefined} aria-label="Bottom panel">
      <div className={`resizer-h ${drag.active ? "active" : ""}`} onPointerDown={(e) => { h0.current = layout.dockH; drag.start(e); }} role="separator" aria-orientation="horizontal" aria-label="Resize bottom panel" />
      <div className="tabs" role="tablist">
        {tabs.map((t) => (
          <button key={t.id} role="tab" className="tab" aria-selected={layout.dock && cur.id === t.id}
            onClick={() => { setTab({ ...tab, [ws.id]: t.id }); setLayout({ dock: true }); }}>
            {t.label}
            {t.id === "jobs" && nActive > 0 && <span className="hint" style={{ marginLeft: 5 }}>{nActive}</span>}
          </button>
        ))}
        <span className="spacer" />
        <button className="icon-btn" title={layout.dock ? "Hide bottom panel" : "Show bottom panel"} onClick={() => setLayout({ dock: !layout.dock })}>
          <Icon name={layout.dock ? "chevronDown" : "dock"} />
        </button>
      </div>
      {layout.dock && (
        <div className="panel-body" role="tabpanel">
          <cur.C />
        </div>
      )}
    </section>
  );
}

/** Ask the dock to show a tab (used by toolbar buttons in workspaces). */
export function openDock(tab: string) {
  window.dispatchEvent(new CustomEvent("veltr:dock", { detail: tab }));
}

function TopBar({ ws }: { ws: WorkspaceDef }) {
  const project = useStore((s) => s.project);
  const setWorkspace = useStore((s) => s.setWorkspace);
  const jobs = useStore((s) => s.jobs);
  const setLayout = useStore((s) => s.setLayout);
  const settingsOpen = useStore((s) => s.settingsOpen);
  const openSettings = useStore((s) => s.openSettings);
  const closeSettings = useStore((s) => s.closeSettings);
  const updates = useStore((s) => s.updates);
  const active = activeJobs(jobs);
  const running = active.filter((j) => j.status === "running");
  const lead = running[0];
  const save = () => api.post("/project/save", {}).then(() => useStore.getState().toast("Project saved")).catch(errorToast);
  const copyAll = () => api.get<{ title: string; rows: StatRow[] }>("/project/stats")
    .then(async (r) => {
      await copyText(statsText(r.title, r.rows));
      useStore.getState().toast(`Copied ${r.rows.filter((x) => x[2] != null).length} statistics to the clipboard`);
    })
    .catch(errorToast);
  return (
    <header className="topbar">
      <div className="brand"><Logo />Veltr</div>
      {project && (
        <div className="project-name" title={project.overview.path}>
          <b>{project.overview.name}</b>
          {project.overview.dirty && <span className="dirty" title="Unsaved changes (autosave is on)">●</span>}
        </div>
      )}
      <nav className="ws-tabs" role="tablist" aria-label="Workspaces">
        {WORKSPACES.map((w) => (
          <button key={w.id} role="tab" className="ws-tab" aria-selected={ws.id === w.id} disabled={w.needsProject && !project}
            onClick={() => setWorkspace(w.id as Workspace)} title={w.needsProject && !project ? "Open or create a project first" : undefined}>
            {w.label}
          </button>
        ))}
      </nav>
      <span className="spacer" />
      {updates?.available && updates.latest?.asset && (
        <button className="top-jobs top-update" onClick={() => openSettings("updates")} title={`Veltr ${updates.latest.version} is available`}>
          <span className="set-dot" />{updates.phase === "ready" ? "Update ready to install" : "Update available"}
        </button>
      )}
      {project && (
        <button className="top-jobs" onClick={copyAll} title="Copy all statistics: every vehicle, model, track and run result, as a table for a spreadsheet">
          <Icon name="copy" />
        </button>
      )}
      {project && (
        <button className="top-jobs" onClick={save} title="Save the project now (Ctrl+S)">
          <Icon name="save" />
        </button>
      )}
      <button className="top-jobs" onClick={() => { setLayout({ dock: true }); openDock("jobs"); }} title="Show jobs">
        {lead ? (
          <>
            <div className="progress" style={{ width: 70 }}><i style={{ width: `${Math.max(2, lead.progress * 100)}%` }} /></div>
            <span style={{ maxWidth: 220, overflow: "hidden", textOverflow: "ellipsis" }}>
              {lead.title}
              {lead.eta_s != null && ` · ${duration(lead.eta_s)} left`}
            </span>
            {active.length > 1 && <span className="hint">+{active.length - 1}</span>}
          </>
        ) : (
          <span>{active.length ? `${active.length} queued` : "No jobs running"}</span>
        )}
      </button>
      <button className="top-jobs" aria-pressed={!!settingsOpen} onClick={() => (settingsOpen ? closeSettings() : openSettings())} title="Settings (Ctrl+,)">
        <Icon name="sliders" />
      </button>
    </header>
  );
}

function StatusBar() {
  const conn = useStore((s) => s.conn);
  const project = useStore((s) => s.project);
  const quality = useStore((s) => s.quality);
  const legend = useVp((s) => s.legend);
  const [sys, setSys] = useState<{ cpu?: string; logical_cores?: number; gpus?: { name: string }[]; memory?: { total: number } } | null>(null);
  useEffect(() => {
    if (conn === "online" && !sys) api.get<any>("/system").then(setSys).catch(() => {});
  }, [conn, sys]);
  const color = conn === "online" ? "var(--good)" : conn === "connecting" ? "var(--warning)" : "var(--critical)";
  const units = project?.overview.settings?.units;
  return (
    <footer className="statusbar">
      <span><span className="conn-dot" style={{ background: color }} />{conn === "online" ? "Solver service connected" : conn === "connecting" ? "Connecting" : "Solver service offline: retrying"}</span>
      {project && <span>Revision {project.overview.revision}</span>}
      {units && <span>Display units: {units.length}, {units.speed}, °{units.temperature}</span>}
      <span>Frame: x rearward, y right, z up</span>
      {legend && <span>Showing {legend.title}</span>}
      <span className="sep" />
      <span title="Viewport display quality: independent of simulation accuracy">Display {quality === "low" ? "fast" : quality === "high" ? "best" : "balanced"}</span>
      {sys && (
        <span>
          {sys.logical_cores} threads, {sys.memory ? `${Math.round(sys.memory.total / 1e9)} GB` : ""}
          {sys.gpus && sys.gpus.length ? `, ${sys.gpus[0].name}` : ", CPU solvers"}
        </span>
      )}
    </footer>
  );
}

export function App() {
  const workspace = useStore((s) => s.workspace);
  const project = useStore((s) => s.project);
  const loadError = useStore((s) => s.loadError);
  const layout = useStore((s) => s.layout);
  const setWorkspace = useStore((s) => s.setWorkspace);
  const ws = WORKSPACES.find((w) => w.id === workspace && (!w.needsProject || project)) || projectsWs;

  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      const typing = t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT");
      if ((e.ctrlKey || e.metaKey) && e.key === ",") {
        e.preventDefault();
        const st = useStore.getState();
        if (st.settingsOpen) st.closeSettings();
        else st.openSettings();
      } else if ((e.ctrlKey || e.metaKey) && e.key === "s") {
        e.preventDefault();
        if (useStore.getState().project) api.post("/project/save", {}).then(() => useStore.getState().toast("Project saved")).catch(errorToast);
      } else if (!typing && e.altKey && /^[1-7]$/.test(e.key)) {
        const w = WORKSPACES[+e.key - 1];
        if (!w.needsProject || useStore.getState().project) setWorkspace(w.id as Workspace);
      }
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [setWorkspace]);

  // once connected: tell a waiting update helper this version started, apply stored preferences, check for updates
  const conn = useStore((s) => s.conn);
  const started = useRef(false);
  useEffect(() => {
    if (conn !== "online" || started.current) return;
    started.current = true;
    const st = useStore.getState();
    api.post("/app/ready", {}).catch(() => {});
    api.get<any>("/settings").then((s) => {
      const q = s?.ui?.visual_quality as Quality | undefined;
      if (q && ["low", "medium", "high"].includes(q) && q !== useStore.getState().quality) {
        localStorage.setItem("veltr.quality", q);
        useStore.setState({ quality: q });
      }
      if (s?.ui?.level === "advanced" || s?.ui?.level === "beginner") useAn.getState().set({ level: s.ui.level });
    }).catch(() => {});
    const poll = (n: number) => api.get<UpdateStatus>(n === 0 ? "/updates?auto=1" : "/updates").then((u) => {
      st.setUpdates(u);
      if (u.notice && n === 0) {
        st.toast(u.notice.text, u.notice.kind === "restored" ? "error" : "info");
        api.post<UpdateStatus>("/updates/dismiss", {}).then(st.setUpdates).catch(() => {});
      }
      if (u.phase === "checking" && n < 30) setTimeout(() => poll(n + 1), 1000);
    }).catch(() => {});
    poll(0);
  }, [conn]);

  // a workspace change resets transient viewport state (a layout effect, so it runs before the new
  // workspace's own effects set their click handler, legend or empty-state text)
  useLayoutEffect(() => {
    useVp.getState().set({ legend: null, extra: [], measure: [], probe: null, empty: null, onPick: null, tags: [] });
  }, [ws.id]);

  const style = { "--left-w": `${layout.leftW}px`, "--right-w": `${layout.rightW}px`, "--dock-h": `${layout.dockH}px` } as CSSProperties;
  const Page = ws.Page;
  return (
    <div className="app" style={style}>
      <TopBar ws={ws} />
      <div className="main">
        {ws.Outline && (
          <Side which="left" title={ws.outlineTitle || "Outline"}>
            <SideHead which="left" title={ws.outlineTitle || "Outline"} />
            <div className="panel-body"><ws.Outline /></div>
          </Side>
        )}
        <div className="center">
          {!Page && (
            <div className="toolbar" role="toolbar" aria-label={`${ws.label} tools`}>
              {ws.Tools && <ws.Tools />}
              <span style={{ flex: 1 }} />
              <ViewportTools />
            </div>
          )}
          <div style={{ flex: 1, position: "relative", minHeight: 0, display: "flex", flexDirection: "column" }}>
            <Viewport hidden={!!Page} />
            {Page && <div className="page"><Page /></div>}
            {ws.Scene && <ws.Scene />}
          </div>
          {!Page && <Dock ws={ws} />}
        </div>
        {ws.Inspector && (
          <Side which="right" title={ws.inspectorTitle || "Inspector"}>
            <SideHead which="right" title={ws.inspectorTitle || "Inspector"} />
            <div className="panel-body"><ws.Inspector /></div>
          </Side>
        )}
        <SettingsPage />
      </div>
      <StatusBar />
      {loadError && (
        <div className="toast-host" style={{ left: 12, right: "auto" }}>
          <div className="toast error">{loadError}</div>
        </div>
      )}
      <Toasts />
    </div>
  );
}
