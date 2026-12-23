// Typed client for the local Veltr backend.

export type Vec3 = [number, number, number];

export interface Metric {
  name: string;
  value: number;
  unit: string;
  label: string;
  uncertainty: number | null;
  basis: string;
  direction: "min" | "max" | null;
  group: string;
  source: Record<string, string>;
  verified: boolean;
}

export interface Suggestion {
  action: string;
  reasoning: string;
  expected_effect?: string;
  tradeoffs?: string[];
  verify_with?: string;
  confidence?: string;
}

export interface Insight {
  id: string;
  category: string;
  severity: "info" | "advisory" | "warning" | "critical" | string;
  title: string;
  summary: string;
  detail?: string;
  impact?: string | number;
  location?: unknown;
  evidence?: { metric: string; value: number; unit: string; source?: string }[];
  suggestions?: Suggestion[];
}

export interface ChartSeries { name: string; x: number[]; y: number[] }
export interface ChartSpec {
  title: string;
  x_label: string;
  y_label: string;
  series: ChartSeries[];
  kind?: string;
  categories?: string[];
  shade_from?: number;
  step?: boolean;
  log_x?: boolean;
}

export interface RunSummary {
  id: string;
  setup: string;
  setup_name: string;
  type: string;
  status: string;
  created: string;
  started?: string;
  finished?: string;
  duration_s?: number;
  label?: string;
  stale?: boolean;
  error?: string | null;
  cached_from?: string | null;
  study?: string | null;
  job?: string;
  metrics?: Record<string, Metric>;
  headline?: unknown;
  model_revisions?: Record<string, number>;
  estimate?: Record<string, number>;
  pinned?: boolean;
}

export interface RunRecord extends RunSummary {
  assumptions: string[];
  charts: Record<string, ChartSpec>;
  insights: Insight[];
  fidelity_note?: string;
  files: string[];
  params: Record<string, unknown>;
  preset?: string;
  sim_status?: string;
  solver?: string;
  summary: Record<string, any>;
  validation?: string;
  viewport?: {
    surface?: string;
    field?: string;
    streamlines?: string;
    fields?: Record<string, FieldInfo>;
    default_field?: string;
    frame?: string;
    frames?: string;
    modes?: number;
    deform?: string;
    track_map?: boolean;
    kinematics?: boolean;
  };
  notes: string[];
  checks?: { name: string; ok: boolean; value?: string; limit?: string; detail?: string }[];
  setup_snapshot?: Setup;
}

export interface FieldInfo {
  label: string;
  unit?: string;
  colormap?: "sequential" | "diverging" | "status" | string;
  center?: number;
  thresholds?: number[];
  range?: number[] | null;
}

export interface Component {
  key: string;
  name: string;
  role?: string | null;
  material?: string | null;
  visible?: boolean;
  closed?: boolean;
  color?: string | null;
  faces?: number;
  vertices?: number;
  repair?: unknown[];
  group?: string | null;
  wheel?: string | null;
  assembly?: string | null;
}

// ------------------------------------------------------------------ vehicle components
export interface CompSetting {
  key: string; label: string; default: unknown; unit: string; kind: "float" | "int" | "bool" | "choice" | "text";
  min: number | null; max: number | null; choices: string[]; choice_labels: string[]; help: string; optional: boolean;
  show_if: Record<string, unknown[]> | null;
}
export interface CompKind {
  id: string; label: string; short: string; category: string; positions: string[]; position_labels: string[];
  role: string | null; unsprung: number; structure: boolean; settings: CompSetting[]; description: string;
}
export interface CompCatalogue { categories: string[]; kinds: CompKind[]; mass_sources: string[]; occupant_kg: number }
export interface AssemblyState {
  id: string; kind: string; position: string | null; name: string; settings: Record<string, any>; category: string;
  mass_source: "auto" | "solid" | "shell" | "entered"; mass_source_used: string; mass_kg: number | null; shell_thickness_mm: number;
  cg_mm: number[] | null; notes: string; parts: string[]; mass: number | null; mass_note: string; cg: number[] | null;
  area: number; open_parts: number; size: number[] | null;
}
export interface AssembliesResponse {
  components: AssemblyState[]; rest: { parts: number; area: number; cg: number[] | null; solid_mass: number | null };
  bounds: number[][] | null; options: { kerb_mass_kg: number | null; line_pressure_bar: number; rear_pressure_pct: number };
}
export interface BuildField { key: string; label: string; value: any; unit: string; scale?: number; source: string; previous: any }
export interface BuildReport {
  fields: BuildField[]; warnings: string[]; extra: Record<string, number>; vehicle: string | null;
  masses: { name: string; kind: string; position: string | null; mass: number; cg_mm: number[] | null; source: string }[];
  totals: { mass: number; cg_mm: number[] | null; components: number; with_mass: number };
}

export interface Model {
  id: string;
  name: string;
  revision: number;
  components: Component[];
  transform?: { translate: Vec3; rotate_deg: Vec3; scale: number };
  source?: { original_name?: string; format?: string; unit?: string; notes?: string[]; warnings?: string[] };
  history?: { revision: number; time: string; file: string; note: string; changes?: unknown }[];
  stale?: boolean;
  [k: string]: any;
}

export interface Instance {
  id: string;
  name?: string;
  model: string;
  pose?: { position?: Vec3; roll_deg?: number; pitch_deg?: number; yaw_deg?: number };
  motion?: { kind: string; [k: string]: any };
  [k: string]: any;
}

export interface Environment {
  id: string;
  name: string;
  instances: Instance[];
  [k: string]: any;
}

export interface Setup {
  id: string;
  name: string;
  type: string;
  preset?: string;
  params?: Record<string, any>;
  model?: string;
  environment?: string;
  vehicle?: string;
  track?: string;
  [k: string]: any;
}

export interface Study { id: string; name: string; setup: string; method: string; [k: string]: any }

export interface Overview {
  id: string;
  name: string;
  path: string;
  description?: string;
  created: string;
  modified: string;
  revision: number;
  dirty: boolean;
  counts: Record<string, number>;
  settings?: { units?: Record<string, string>; [k: string]: any };
}

export interface ProjectState {
  overview: Overview;
  models: Record<string, Model>;
  environments: Record<string, Environment>;
  setups: Record<string, Setup>;
  vehicles: Record<string, any>;
  tracks: Record<string, any>;
  studies: Record<string, Study>;
  materials: Record<string, any>;
  notes: Record<string, any>;
  runs: Record<string, RunSummary>;
  history: { revision: number; time: string; message: string; counts?: Record<string, number> }[];
}

export interface Param {
  name: string;
  default: any;
  label: string;
  unit: string;
  kind: "float" | "int" | "bool" | "choice" | "str" | string;
  min?: number;
  max?: number;
  choices?: string[];
  choice_labels?: Record<string, string>;
  help: string;
  advanced: boolean;
  group: string;
  hidden?: boolean;
}

export interface SimType {
  id: string;
  name: string;
  category: string;
  description: string;
  params: Param[];
  presets: Record<string, Record<string, any>>;
  preset_notes: Record<string, string>;
  needs: string[];
  resource: string;
  solver: string;
  status: string;
  validation: string;
  available: boolean;
  unavailable_reason?: string;
}

export interface Job {
  id: string;
  title: string;
  kind: string;
  resource: string;
  status: string;
  progress: number;
  message: string;
  eta_s: number | null;
  estimate_s?: number | null;
  created: number;
  started: number | null;
  finished: number | null;
  error: string | null;
  elapsed_s: number;
  meta: Record<string, any>;
  log?: string[];
  /** Live data of a running job (merged from its progress events). */
  live?: Record<string, any>;
}

export interface MeshPayload {
  name: string;
  positions: string;
  indices: string;
  n_vertices: number;
  n_faces: number;
  bounds?: [Vec3, Vec3];
  scalars?: Record<string, string>;
  vectors?: Record<string, string>;
  group?: string;
}

// ------------------------------------------------------------------ token
const TOKEN_KEY = "veltr.token";

function initToken(): string {
  const url = new URL(window.location.href);
  const t = url.searchParams.get("token");
  if (t) {
    sessionStorage.setItem(TOKEN_KEY, t);
    url.searchParams.delete("token");
    window.history.replaceState(null, "", url.pathname + url.search + url.hash);
    return t;
  }
  return sessionStorage.getItem(TOKEN_KEY) || "";
}

export const token = initToken();

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(method: string, path: string, body?: unknown, isForm = false): Promise<T> {
  const headers: Record<string, string> = {};
  if (token) headers["x-veltr-token"] = token;
  let payload: BodyInit | undefined;
  if (body !== undefined) {
    if (isForm) payload = body as FormData;
    else {
      headers["content-type"] = "application/json";
      payload = JSON.stringify(body);
    }
  }
  const res = await fetch("/api" + path, { method, headers, body: payload, credentials: "same-origin" });
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const j = await res.json();
      msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, msg);
  }
  const ct = res.headers.get("content-type") || "";
  return (ct.includes("json") ? res.json() : res.text()) as Promise<T>;
}

export const api = {
  get: <T>(p: string) => request<T>("GET", p),
  post: <T>(p: string, b: unknown = {}) => request<T>("POST", p, b),
  patch: <T>(p: string, b: unknown) => request<T>("PATCH", p, b),
  put: <T>(p: string, b: unknown) => request<T>("PUT", p, b),
  del: <T>(p: string) => request<T>("DELETE", p),
  form: <T>(p: string, f: FormData) => request<T>("POST", p, f, true),
};

export function apiUrl(path: string): string {
  return "/api" + path + (token ? (path.includes("?") ? "&" : "?") + "token=" + encodeURIComponent(token) : "");
}

export function eventsUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/api/events${token ? "?token=" + encodeURIComponent(token) : ""}`;
}

// ------------------------------------------------------------------ binary arrays in JSON
function bytes(b64: string): ArrayBuffer {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out.buffer;
}
export const f32 = (b64: string) => new Float32Array(bytes(b64));
export const u32 = (b64: string) => new Uint32Array(bytes(b64));
