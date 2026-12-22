// The driving session's websocket client and the browser's own inputs (keyboard and gamepad).
import { token } from "../api";
import { gamepadControls, HKEYS, KEYMAP, PRESSMAP, type TrackGeo } from "./math";
import type { Frame, VehicleGeo } from "./scene";

export interface Corner { id: number; s_start: number; s_end: number; s_apex: number; radius: number; direction: "left" | "right" }
export interface Ready {
  track: TrackGeo; corners: Corner[]; mode: "human" | "ai"; input: string; gearbox: string; auto_clutch: boolean; skill: string;
  aids: { abs: boolean; tc: boolean }; weather: { kind: string; name?: string; mu?: number };
  vehicle: VehicleGeo & { id: string; mass: number; redline: number; idle: number; gears: number; driven: string; electric: boolean;
    tyre_window: { front: [number, number]; rear: [number, number] } };
  reference: { label: string; time: number; s: number[]; t: number[]; x: number[]; y: number[] } | null;
  rotation_deg: number; lock_swa_deg: number; notes: string[]; limitations: string[];
}
export interface LapMsg {
  id?: string | null; lap: number; time: number; valid: boolean; invalid_reason: string; incidents: number; mistakes: (string | null)[];
  belief: Record<string, number>; best: number | null; measures: Record<string, number | number[]>;
  adaptation?: { status: string; settled_lap?: number; time_to_adapt?: number; distance_to_adapt?: number; improvement_pct?: number };
}
export interface StartConfig {
  vehicle: string; track: string; weather: string; wind_speed?: number; mode: "human" | "ai"; skill?: string; input: string;
  gearbox: string; auto_clutch: boolean; abs: boolean; tc: boolean; tyres: string; time_scale?: number; rotation_deg?: number;
  reference?: { run?: string; case?: number; skill?: string; lap?: string } | null; roughness?: string;
}

export function driveUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/api/drive/ws${token ? "?token=" + encodeURIComponent(token) : ""}`;
}

type Listener = () => void;

/** One websocket per driving view. ``frame`` always holds the newest frame (read it in the render loop). */
export class DriveClient {
  ws: WebSocket | null = null;
  frame: Frame | null = null;
  ready: Ready | null = null;
  status = "";
  error: string | null = null;
  laps: LapMsg[] = [];
  incidents: { kind: string; s: number; t: number }[] = [];
  running = false;
  private listeners = new Set<Listener>();
  private queue: unknown[] = [];

  subscribe(f: Listener) { this.listeners.add(f); return () => { this.listeners.delete(f); }; }
  private emit() { this.listeners.forEach((f) => f()); }

  private open(): Promise<WebSocket> {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) return Promise.resolve(this.ws);
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(driveUrl());
      this.ws = ws;
      ws.onopen = () => {
        for (const m of this.queue) ws.send(JSON.stringify(m));
        this.queue = [];
        resolve(ws);
      };
      ws.onerror = () => reject(new Error("could not connect to the driving simulator"));
      ws.onclose = () => {
        if (this.running) { this.running = false; this.status = ""; this.error = this.error || "The connection to the simulator closed."; this.emit(); }
        this.ws = null;
      };
      ws.onmessage = (ev) => this.onMessage(JSON.parse(ev.data));
    });
  }

  private onMessage(m: { type: string } & Record<string, unknown>) {
    switch (m.type) {
      case "frame":
        this.frame = m as unknown as Frame;
        return;
      case "status":
        this.status = String(m.message || "");
        break;
      case "ready":
        this.ready = m as unknown as Ready;
        this.status = "";
        this.error = null;
        this.running = true;
        this.laps = [];
        this.incidents = [];
        break;
      case "lap":
        this.laps = [...this.laps, m as unknown as LapMsg];
        break;
      case "incident":
        this.incidents = [...this.incidents, m as unknown as { kind: string; s: number; t: number }];
        break;
      case "error":
        this.error = String(m.message || "error");
        this.status = "";
        if (!this.ready) this.running = false;
        break;
      case "stopped":
        this.running = false;
        this.status = "";
        break;
    }
    this.emit();
  }

  send(m: unknown) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(m));
    else this.queue.push(m);
  }

  async start(cfg: StartConfig) {
    this.error = null;
    this.ready = null;
    this.frame = null;
    this.status = "Connecting";
    this.emit();
    try {
      await this.open();
    } catch (e) {
      this.error = (e as Error).message;
      this.status = "";
      this.emit();
      return;
    }
    this.send({ type: "start", ...cfg });
  }

  stop() {
    this.send({ type: "stop" });
    this.running = false;
    this.emit();
  }

  close() {
    this.running = false;
    this.ws?.close();
    this.ws = null;
  }
}

/** Keyboard and browser gamepad, sent to the session. Keys are sent when they change (and twice a second, so a
 *  lost message never leaves a pedal held); gamepad values every frame they change. */
export class InputCapture {
  keys: Record<string, boolean> = {};
  private hgear: string | null = null;
  private padPrev: Record<string, boolean> = {};
  private padLast = "";
  private timer = 0;
  constructor(private client: DriveClient, private onLocal: (action: string) => void, private usePad: () => boolean) {}

  attach() {
    window.addEventListener("keydown", this.down);
    window.addEventListener("keyup", this.up);
    window.addEventListener("blur", this.blur);
    this.timer = window.setInterval(() => this.sendKeys(), 500);
  }

  detach() {
    window.removeEventListener("keydown", this.down);
    window.removeEventListener("keyup", this.up);
    window.removeEventListener("blur", this.blur);
    window.clearInterval(this.timer);
  }

  private typing(e: KeyboardEvent) {
    const t = e.target as HTMLElement | null;
    return !!t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA" || t.isContentEditable);
  }

  private sendKeys() {
    const k = { ...this.keys };
    if (this.hgear) k[this.hgear] = true;
    this.client.send({ type: "input", keys: k });
  }

  private down = (e: KeyboardEvent) => {
    if (this.typing(e) || !this.client.running) return;
    const c = e.code;
    if (c in KEYMAP) {
      e.preventDefault();
      if (!this.keys[KEYMAP[c]]) { this.keys[KEYMAP[c]] = true; this.sendKeys(); }
    } else if (c in PRESSMAP) {
      e.preventDefault();
      if (!e.repeat) this.client.send({ type: "press", key: PRESSMAP[c] });
    } else if (c in HKEYS) {
      e.preventDefault();
      this.hgear = HKEYS[c];
      this.sendKeys();
    } else if (c === "KeyV" && !e.repeat) this.onLocal("camera");
    else if (c === "KeyM" && !e.repeat) this.onLocal("sound");
    else if (c === "Escape" && !e.repeat) this.client.send({ type: "press", key: "pause" });
  };

  private up = (e: KeyboardEvent) => {
    const c = e.code;
    if (c in KEYMAP && this.keys[KEYMAP[c]]) {
      this.keys[KEYMAP[c]] = false;
      this.sendKeys();
    }
  };

  private blur = () => {
    this.keys = {};
    this.sendKeys();
  };

  /** Call once per animation frame. */
  pollGamepad() {
    if (!this.usePad() || !this.client.running || !navigator.getGamepads) return;
    const pad = Array.from(navigator.getGamepads()).find((p) => p && p.connected);
    if (!pad) return;
    const { analog, pressed } = gamepadControls(pad.axes, pad.buttons);
    const sig = Object.values(analog).map((x) => x.toFixed(3)).join(",");
    if (sig !== this.padLast) {
      this.padLast = sig;
      this.client.send({ type: "input", analog });
    }
    for (const [k, v] of Object.entries(pressed)) {
      if (v && !this.padPrev[k]) {
        if (k === "camera") this.onLocal("camera");
        else this.client.send({ type: "press", key: k });
      }
      this.padPrev[k] = v;
    }
  }
}
