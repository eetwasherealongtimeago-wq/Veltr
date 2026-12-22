import { create } from "zustand";
import { api, eventsUrl, type Job, type ProjectState, type SimType } from "./api";

export type Workspace = "projects" | "model" | "environment" | "vehicles" | "simulation" | "analytics" | "optimise" | "proving";
export type Quality = "low" | "medium" | "high";

export interface Layout {
  left: boolean;
  right: boolean;
  dock: boolean;
  leftW: number;
  rightW: number;
  dockH: number;
}

interface Selection {
  model?: string;
  environment?: string;
  setup?: string;
  run?: string;
  compare?: string;
  study?: string;
}

interface Toast { id: number; text: string; kind: "info" | "error" }

export interface UpdateStatus {
  phase: "idle" | "checking" | "downloading" | "verifying" | "preparing" | "ready" | "installing" | "error";
  progress: number | null;
  message: string | null;
  error: string | null;
  available: boolean;
  current: string;
  channel: "stable" | "beta";
  auto_check: boolean;
  last_check: number | null;
  repo: string;
  platform_supported: boolean;
  latest: {
    version: string; name: string; notes: string; published_at: string | null; url: string; prerelease: boolean;
    asset: { name: string; url: string; size: number | null } | null; asset_expected: string | null;
  } | null;
  ready: { version: string } | null;
  install: { frozen: boolean; kind: string; app_path: string | null; can_install: boolean; reason: string | null };
  previous: { version: string } | null;
  notice: { kind: "updated" | "restored"; text: string } | null;
}

interface State {
  conn: "connecting" | "online" | "offline";
  project: ProjectState | null;
  simTypes: SimType[];
  jobs: Record<string, Job>;
  workspace: Workspace;
  sel: Selection;
  layout: Layout;
  quality: Quality;
  toasts: Toast[];
  loadError: string | null;
  settingsOpen: string | null;
  updates: UpdateStatus | null;
  openSettings: (section?: string) => void;
  closeSettings: () => void;
  setUpdates: (u: UpdateStatus | null) => void;
  setWorkspace: (w: Workspace) => void;
  select: (s: Partial<Selection>) => void;
  setLayout: (l: Partial<Layout>) => void;
  setQuality: (q: Quality) => void;
  toast: (text: string, kind?: "info" | "error") => void;
  refresh: () => Promise<void>;
  loadSimTypes: () => Promise<void>;
  setProject: (p: ProjectState | null) => void;
}

const LAYOUT_KEY = "veltr.layout";
const defaultLayout: Layout = { left: true, right: true, dock: true, leftW: 260, rightW: 330, dockH: 230 };

function loadLayout(): Layout {
  try {
    return { ...defaultLayout, ...JSON.parse(localStorage.getItem(LAYOUT_KEY) || "{}") };
  } catch {
    return defaultLayout;
  }
}

let toastId = 0;

export const useStore = create<State>((set, get) => ({
  conn: "connecting",
  project: null,
  simTypes: [],
  jobs: {},
  workspace: "projects",
  sel: {},
  layout: loadLayout(),
  quality: (localStorage.getItem("veltr.quality") as Quality) || "medium",
  toasts: [],
  loadError: null,
  settingsOpen: null,
  updates: null,
  openSettings: (section = "general") => set({ settingsOpen: section }),
  closeSettings: () => set({ settingsOpen: null }),
  setUpdates: (u) => set({ updates: u }),
  setWorkspace: (w) => set({ workspace: w, settingsOpen: null }),
  select: (s) => set({ sel: { ...get().sel, ...s } }),
  setLayout: (l) => {
    const layout = { ...get().layout, ...l };
    localStorage.setItem(LAYOUT_KEY, JSON.stringify(layout));
    set({ layout });
  },
  setQuality: (q) => {
    localStorage.setItem("veltr.quality", q);
    set({ quality: q });
    api.patch("/settings", { ui: { visual_quality: q } }).catch(() => {});
  },
  toast: (text, kind = "info") => {
    const id = ++toastId;
    set({ toasts: [...get().toasts, { id, text, kind }] });
    setTimeout(() => set({ toasts: get().toasts.filter((t) => t.id !== id) }), kind === "error" ? 8000 : 4000);
  },
  refresh: async () => {
    try {
      const p = await api.get<ProjectState | null>("/project?optional=1");
      get().setProject(p);
    } catch (e: any) {
      if (e?.status === 409 || e?.status === 404) get().setProject(null);
      else set({ loadError: String(e?.message || e) });
    }
  },
  loadSimTypes: async () => {
    try {
      set({ simTypes: await api.get<SimType[]>("/sim-types") });
    } catch {
      /* retried on reconnect */
    }
  },
  setProject: (p) => {
    const prev = get().project;
    const sel = { ...get().sel };
    if (!p || prev?.overview.id !== p.overview.id) {
      // new project: pick sensible first selections
      const first = (o?: Record<string, unknown>) => (o ? Object.keys(o)[0] : undefined);
      const runs = p ? Object.values(p.runs).sort((a, b) => (b.created || "").localeCompare(a.created || "")) : [];
      Object.assign(sel, {
        model: first(p?.models),
        environment: first(p?.environments),
        setup: first(p?.setups),
        run: runs.find((r) => r.status === "done")?.id,
        compare: undefined,
        study: first(p?.studies),
      });
    } else {
      // drop selections that no longer exist
      if (sel.model && !p.models[sel.model]) sel.model = Object.keys(p.models)[0];
      if (sel.environment && !p.environments[sel.environment]) sel.environment = Object.keys(p.environments)[0];
      if (sel.setup && !p.setups[sel.setup]) sel.setup = Object.keys(p.setups)[0];
      if (sel.run && !p.runs[sel.run]) sel.run = undefined;
      if (sel.compare && !p.runs[sel.compare]) sel.compare = undefined;
      if (sel.study && !p.studies[sel.study]) sel.study = Object.keys(p.studies)[0];
    }
    set({ project: p, sel, loadError: null });
    if (!p && get().workspace !== "projects") set({ workspace: "projects" });
  },
}));

// ------------------------------------------------------------------ live events
let refreshTimer: number | undefined;
function scheduleRefresh(delay = 150) {
  window.clearTimeout(refreshTimer);
  refreshTimer = window.setTimeout(() => useStore.getState().refresh(), delay);
}

export function connectEvents() {
  let retry = 500;
  const open = () => {
    useStore.setState({ conn: "connecting" });
    const ws = new WebSocket(eventsUrl());
    ws.onopen = () => {
      retry = 500;
      useStore.setState({ conn: "online" });
      useStore.getState().loadSimTypes();
      scheduleRefresh(0);
    };
    ws.onmessage = (m) => {
      const msg = JSON.parse(m.data);
      if (msg.type === "hello") {
        const jobs: Record<string, Job> = {};
        for (const j of msg.jobs || []) jobs[j.id] = j;
        useStore.setState({ jobs });
      } else if (msg.type === "batch") {
        const jobs = { ...useStore.getState().jobs };
        let projectChanged = false;
        for (const ev of msg.events) {
          if (typeof ev.type === "string" && ev.type.startsWith("job.")) {
            if (ev.data) jobs[ev.job] = ev.data;
            else if (ev.type === "job.progress" && jobs[ev.job]) {
              // live data arrives in parts (coefficients often, a flow picture now and then): merge, do not replace
              const prev = (jobs[ev.job] as Job & { live?: Record<string, unknown> }).live;
              jobs[ev.job] = { ...jobs[ev.job], progress: ev.progress, message: ev.message, eta_s: ev.eta_s, ...(ev.live ? { live: { ...(prev || {}), ...ev.live } } : {}) } as Job;
            } else if (ev.type === "job.log" && jobs[ev.job]) {
              const log = [...(jobs[ev.job].log || []), ev.line].slice(-400);
              jobs[ev.job] = { ...jobs[ev.job], log };
            }
            if (ev.type === "job.finished" || ev.type === "job.started" || ev.type === "job.queued") projectChanged = true;
          } else {
            projectChanged = true;
          }
        }
        useStore.setState({ jobs });
        if (projectChanged) scheduleRefresh();
      }
    };
    ws.onclose = (e) => {
      useStore.setState({ conn: "offline" });
      if (e.code === 4401) {
        useStore.setState({ loadError: "This window has no valid session token. Start Veltr again from the launcher." });
        return;
      }
      window.setTimeout(open, retry);
      retry = Math.min(retry * 2, 8000);
    };
  };
  open();
}

// ------------------------------------------------------------------ helpers
export function runSetupAction(setupId: string, opts: { force?: boolean; no_cache?: boolean } = {}) {
  const st = useStore.getState();
  return api
    .post<{ run: { id: string }; job: Job }>(`/setups/${setupId}/run`, opts)
    .then((r) => {
      st.toast(`Started ${st.project?.setups[setupId]?.name ?? "run"}`);
      scheduleRefresh(0);
      return r;
    })
    .catch((e) => {
      st.toast(String(e.message || e), "error");
      throw e;
    });
}

export function errorToast(e: unknown) {
  useStore.getState().toast(String((e as Error)?.message || e), "error");
}
