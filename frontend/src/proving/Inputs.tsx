import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { Icon } from "../components/Icon";
import { Section } from "../components/ui";
import { errorToast, useStore } from "../store";

interface Device {
  guid: string; name: string; type: string; vendor: number; product: number; axes: number; buttons: number; hats: number;
  ffb: boolean; ffb_note: string; known: { label: string; max_rotation_deg: number } | null; thrustmaster: boolean; virtual: boolean;
}
interface Binding { device: string; axis?: number | null; button?: number | null; hat?: number | null; mask?: number; [k: string]: unknown }
interface DriveSettings {
  input: string; device_rotation_deg: number; gearbox: string; auto_clutch: boolean; bindings: Record<string, Binding>;
  ffb: { enabled: boolean; gain: number; full_scale_nm: number; damping: number; friction: number; min_force: number; soft_lock: boolean; invert: boolean; road_detail: number };
  gamepad: { deadzone: number; gamma: number; speed_sensitivity: number; steer_rate_dps: number };
  keyboard: { steer_rate_dps: number; return_rate_dps: number; pedal_rise_s: number };
}
interface DevicesResponse {
  available: boolean; error: string | null; sdl: string; devices: Device[];
  controls: { axes: string[]; buttons: string[]; labels: Record<string, string> }; settings: DriveSettings;
}
interface Raw { raw: Record<string, { axes: number[]; buttons: number[]; hats: number[] }>; controls: Record<string, number | boolean>; calibration: CalStatus | null }
interface CalStatus { control: string; moved: { device: string; axis: number; range: number }[]; result: Binding | null; seconds: number }

const HOW: Record<string, string> = {
  steer: "Turn the wheel to full left, then full right, then back to the centre and let go. Then choose Done.",
  throttle: "Press the throttle all the way down and release it. Then choose Done.",
  brake: "Press the brake all the way down and release it. Then choose Done.",
  clutch: "Press the clutch all the way down and release it. Then choose Done.",
  handbrake: "Pull the handbrake fully and release it. Then choose Done.",
};

function Num({ value, onChange, min, max, step, unit }: { value: number; onChange: (v: number) => void; min: number; max: number; step: number; unit?: string }) {
  return (
    <div className="with-unit pv-num">
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(+e.target.value)} />
      <input type="number" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Math.max(min, Math.min(max, +e.target.value)))} />
      {unit && <span className="unit">{unit}</span>}
    </div>
  );
}

function Row({ label, help, children }: { label: string; help?: string; children: React.ReactNode }) {
  return (
    <div className="set-row">
      <div className="set-label">{label}</div>
      <div><div className="set-control">{children}</div>{help && <div className="set-help">{help}</div>}</div>
    </div>
  );
}

export function InputsView() {
  const toast = useStore((s) => s.toast);
  const [d, setD] = useState<DevicesResponse | null>(null);
  const [raw, setRaw] = useState<Raw | null>(null);
  const [cal, setCal] = useState<string | null>(null);
  const timer = useRef(0);
  const finishing = useRef(false);
  const load = () => api.get<DevicesResponse>("/drive/devices").then(setD).catch(errorToast);
  useEffect(() => { load(); }, []);
  // live values while this page is open
  useEffect(() => {
    if (!d?.available) return;
    let busy = false;
    timer.current = window.setInterval(() => {
      if (busy) return;
      busy = true;
      api.get<Raw>("/drive/devices/raw").then((r) => {
        setRaw(r);
        // a button binds itself as soon as it is pressed
        const c = r.calibration;
        if (c?.result && (c.result.button != null || c.result.hat != null) && !d.controls.axes.includes(c.control) && !finishing.current) {
          finishing.current = true;
          finish(c.control).finally(() => { finishing.current = false; });
        }
      }).catch(() => {}).finally(() => { busy = false; });
    }, 70);
    return () => window.clearInterval(timer.current);
  }, [d?.available]); // eslint-disable-line react-hooks/exhaustive-deps

  const s = d?.settings;
  const patch = (p: Record<string, unknown>) => api.patch<{ drive: DriveSettings }>("/settings", { drive: p })
    .then((r) => setD((cur) => (cur ? { ...cur, settings: r.drive } : cur))).catch(errorToast);
  const start = (control: string) => api.post("/drive/calibrate", { action: "start", control }).then(() => setCal(control)).catch(errorToast);
  const finish = (control: string) => api.post<{ settings: DriveSettings }>("/drive/calibrate", { action: "finish", control })
    .then((r) => { setCal(null); setD((cur) => (cur ? { ...cur, settings: r.settings } : cur)); toast(`${d?.controls.labels[control] ?? control} set`); })
    .catch((e) => { errorToast(e); });
  const cancel = () => api.post("/drive/calibrate", { action: "cancel" }).then(() => setCal(null)).catch(errorToast);
  const unbind = (control: string) => api.post<DriveSettings>("/drive/unbind", { control }).then((r) => setD((cur) => (cur ? { ...cur, settings: r } : cur))).catch(errorToast);
  const test = (level: number) => {
    const dev = s?.bindings?.steer?.device || d?.devices.find((x) => x.ffb)?.guid;
    if (!dev) return toast("Calibrate the steering first", "error");
    api.post("/drive/ffb-test", { device: dev, level, seconds: 0.6 }).catch(errorToast);
  };
  if (!d || !s) return <div className="pv-empty hint">Looking for input devices…</div>;
  const devName = (g?: string) => d.devices.find((x) => x.guid === g)?.name || (g ? "a device that is not connected" : "");
  const describe = (b?: Binding) => !b || !b.device ? "Not set" :
    `${devName(b.device)}: ${b.axis != null ? `axis ${b.axis + 1}` : b.button != null ? `button ${b.button + 1}` : `hat ${(b.hat ?? 0) + 1}`}`;
  const steerDev = d.devices.find((x) => x.guid === s.bindings?.steer?.device);
  const known = steerDev?.known;
  const live = raw?.controls || {};

  return (
    <div className="pv-page">
      <div className="set-inner">
        <h2 className="set-title">Wheel, pedals and controllers</h2>
        {!d.available && <div className="callout warning" style={{ marginTop: 10 }}>{d.error || "No input devices."}</div>}
        {d.available && (
          <p className="set-explain">
            Devices are read through SDL {d.sdl} and work while the window is in the background. Bind each control by moving it: no axis layout is
            assumed, so any wheel (Thrustmaster T300RS, Logitech, Fanatec…), loose pedals, a separate shifter or a controller works.
          </p>
        )}

        <Section title={`Connected devices (${d.devices.length})`}>
          {d.devices.length === 0 && <p className="hint pad">Nothing connected. Plug in the wheel, then <button className="btn small" onClick={load}>Look again</button></p>}
          {d.devices.map((x) => (
            <div key={x.guid} className="pv-dev">
              <div className="row">
                <b>{x.name}</b><span className="badge">{x.type}</span>
                {x.ffb ? <span className="badge good">Force feedback</span> : <span className="badge" title={x.ffb_note}>No force feedback</span>}
                {x.known && <span className="hint">{x.known.label}, up to {x.known.max_rotation_deg}° rotation</span>}
              </div>
              {!x.ffb && x.ffb_note && <div className="hint">{x.ffb_note}</div>}
              <div className="pv-axes">
                {(raw?.raw[x.guid]?.axes || []).map((a, i) => (
                  <div key={i} className="pv-axis" title={`Axis ${i + 1}: ${a}`}><span>{i + 1}</span><i style={{ left: `${((a + 32768) / 65535) * 100}%` }} /></div>
                ))}
              </div>
              <div className="pv-btns">
                {(raw?.raw[x.guid]?.buttons || []).map((b, i) => <span key={i} data-on={b ? "1" : ""} title={`Button ${i + 1}`}>{i + 1}</span>)}
              </div>
            </div>
          ))}
        </Section>

        {d.available && (
          <Section title="Controls">
            <table className="data set-table">
              <thead><tr><th>Control</th><th>Bound to</th><th className="num">Now</th><th /></tr></thead>
              <tbody>
                {[...d.controls.axes, ...d.controls.buttons].map((c) => (
                  <tr key={c} aria-selected={cal === c}>
                    <td>{d.controls.labels[c]}</td>
                    <td className="hint">{cal === c ? (HOW[c] || "Press the button or move the lever now.") : describe(s.bindings?.[c])}</td>
                    <td className="num mono-num">{typeof live[c] === "number" ? (c === "steer" ? `${Math.round((live[c] as number) * s.device_rotation_deg / 2)}°` : `${Math.round((live[c] as number) * 100)} %`)
                      : live[c] === true ? "pressed" : ""}</td>
                    <td style={{ textAlign: "right" }}>
                      {cal === c ? <>
                        {d.controls.axes.includes(c) && <button className="btn small primary" onClick={() => finish(c)}>Done</button>}
                        <button className="btn small ghost" onClick={cancel}>Cancel</button>
                      </> : <>
                        <button className="btn small" disabled={!!cal} onClick={() => start(c)}>{s.bindings?.[c] ? "Set again" : "Set"}</button>
                        {s.bindings?.[c] && <button className="btn small ghost" disabled={!!cal} onClick={() => unbind(c)}>Clear</button>}
                      </>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {cal && raw?.calibration && raw.calibration.moved.length > 0 && (
              <p className="hint pv-note">Moving: {raw.calibration.moved.map((m) => `${devName(m.device)} axis ${m.axis + 1}`).join(", ")}</p>
            )}
          </Section>
        )}

        <Section title="Steering">
          <div className="set-grid">
            <Row label="Wheel rotation" help={`Lock to lock, as set in the wheel's own driver or control panel; the two must match. ${known ? `${known.label}: up to ${known.max_rotation_deg}°.` : "Most wheels: 900°."} The car's own steering lock is reached before that on most cars; the force feedback then holds the wheel there (soft lock).`}>
              <Num value={s.device_rotation_deg} min={180} max={2520} step={10} unit="°" onChange={(v) => patch({ device_rotation_deg: v })} />
            </Row>
            <Row label="Default input" help="What the driving view starts with.">
              <select value={s.input} onChange={(e) => patch({ input: e.target.value })} style={{ width: 240 }}>
                <option value="keyboard">Keyboard</option><option value="gamepad">Controller (browser)</option><option value="device">Wheel, pedals or controller</option>
              </select>
            </Row>
            <Row label="Default gearbox">
              <select value={s.gearbox} onChange={(e) => patch({ gearbox: e.target.value })} style={{ width: 240 }}>
                <option value="automatic">Automatic</option><option value="sequential">Sequential (paddles)</option><option value="h_pattern">H-pattern (shifter)</option>
              </select>
            </Row>
            <Row label="Clutch" help="With a pedal clutch, an H-pattern shift needs the clutch pressed (or matched engine speed), and the engine can stall.">
              <label className="row"><input type="checkbox" checked={s.auto_clutch} onChange={(e) => patch({ auto_clutch: e.target.checked })} />Automatic clutch</label>
            </Row>
          </div>
        </Section>

        <Section title="Force feedback">
          <p className="set-explain" style={{ marginTop: 0 }}>
            The force is the vehicle model's torque about the steering axes (the tyres' aligning moment and the caster trail) at the steering wheel:
            it goes light as the front tyres pass their peak grip, and kerbs and bumps come through the tyre loads. Power steering, column friction and
            compliance are represented only by the settings below.
          </p>
          <div className="set-grid">
            <Row label="Force feedback"><label className="row"><input type="checkbox" checked={s.ffb.enabled} onChange={(e) => patch({ ffb: { enabled: e.target.checked } })} />On</label></Row>
            <Row label="Strength" help="Share of the device's force. Lower it if the driving view shows the force clipping.">
              <Num value={s.ffb.gain} min={0} max={1.5} step={0.05} onChange={(v) => patch({ ffb: { gain: v } })} />
            </Row>
            <Row label="Torque for full force" help="Steering-wheel torque from the model that gives the device's full force. Lower: stronger forces, more clipping.">
              <Num value={s.ffb.full_scale_nm} min={1} max={40} step={0.5} unit="N·m" onChange={(v) => patch({ ffb: { full_scale_nm: v } })} />
            </Row>
            <Row label="Damping"><Num value={s.ffb.damping} min={0} max={0.5} step={0.01} onChange={(v) => patch({ ffb: { damping: v } })} /></Row>
            <Row label="Friction"><Num value={s.ffb.friction} min={0} max={0.3} step={0.01} onChange={(v) => patch({ ffb: { friction: v } })} /></Row>
            <Row label="Minimum force" help="Lifts small forces over the wheel's own dead zone (gear- and belt-driven wheels have one).">
              <Num value={s.ffb.min_force} min={0} max={0.3} step={0.01} onChange={(v) => patch({ ffb: { min_force: v } })} />
            </Row>
            <Row label="Road detail" help="Extra weight of quick changes in the steering torque (kerbs, bumps, the tyres letting go).">
              <Num value={s.ffb.road_detail} min={0} max={2} step={0.05} onChange={(v) => patch({ ffb: { road_detail: v } })} />
            </Row>
            <Row label="Soft lock"><label className="row"><input type="checkbox" checked={s.ffb.soft_lock} onChange={(e) => patch({ ffb: { soft_lock: e.target.checked } })} />Hold the wheel at the car's steering lock</label></Row>
            <Row label="Direction" help="Push left should turn the wheel to the left. If it turns to the right, reverse the force.">
              <div className="row">
                <button className="btn small" onClick={() => test(0.3)}><Icon name="left" size={12} />Push left</button>
                <button className="btn small" onClick={() => test(-0.3)}>Push right<Icon name="right" size={12} /></button>
                <label className="row" style={{ marginLeft: 12 }}><input type="checkbox" checked={s.ffb.invert} onChange={(e) => patch({ ffb: { invert: e.target.checked } })} />Reverse the force</label>
              </div>
            </Row>
          </div>
        </Section>

        <Section title="Controllers and keyboard" open={false}>
          <div className="set-grid">
            <Row label="Stick dead zone"><Num value={s.gamepad.deadzone} min={0} max={0.3} step={0.01} onChange={(v) => patch({ gamepad: { deadzone: v } })} /></Row>
            <Row label="Stick curve" help="Above 1: finer steering near the centre."><Num value={s.gamepad.gamma} min={1} max={3} step={0.1} onChange={(v) => patch({ gamepad: { gamma: v } })} /></Row>
            <Row label="Speed sensitivity" help="0: the stick reaches full lock at any speed. 1: at speed it reaches only the angle that uses the front tyres' grip (an input aid).">
              <Num value={s.gamepad.speed_sensitivity} min={0} max={1} step={0.05} onChange={(v) => patch({ gamepad: { speed_sensitivity: v } })} />
            </Row>
            <Row label="Controller steering speed"><Num value={s.gamepad.steer_rate_dps} min={90} max={1500} step={10} unit="°/s" onChange={(v) => patch({ gamepad: { steer_rate_dps: v } })} /></Row>
            <Row label="Keyboard steering speed"><Num value={s.keyboard.steer_rate_dps} min={60} max={900} step={10} unit="°/s" onChange={(v) => patch({ keyboard: { steer_rate_dps: v } })} /></Row>
            <Row label="Keyboard centring speed"><Num value={s.keyboard.return_rate_dps} min={60} max={1500} step={10} unit="°/s" onChange={(v) => patch({ keyboard: { return_rate_dps: v } })} /></Row>
            <Row label="Keyboard pedal travel time"><Num value={s.keyboard.pedal_rise_s} min={0.02} max={1} step={0.01} unit="s" onChange={(v) => patch({ keyboard: { pedal_rise_s: v } })} /></Row>
          </div>
        </Section>
      </div>
    </div>
  );
}
