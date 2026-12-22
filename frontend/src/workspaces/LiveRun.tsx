/**
 * Watching a run while it computes: drag and lift coefficients as they come in, the convergence of the averaging
 * window, and (for the lattice-Boltzmann solver) the flow on the body's centre plane with velocity arrows in the
 * viewport. Everything here comes from the solver's live job events; nothing is interpolated or predicted.
 */
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { create } from "zustand";
import { f32, type ChartSpec, type Job } from "../api";
import { useStore } from "../store";
import { Chart } from "../components/Chart";
import { useScene, useVp } from "../viewport/Viewport";
import { mapFor } from "../viz/colormaps";
import { duration, fmt } from "../viz/format";

interface Conv { state: string; mean: number; std: number; sem: number; drift: number; oscillation: number; samples: number }
export interface LiveCoeffs { t: number[]; Cd: number[]; Cl: number[]; warm_t?: number | null; step?: number; x_label?: string; bodies?: string[]; conv?: Record<string, Conv> }
export interface LiveFlow {
  step: number; t: number; plane: string; corner: number[]; du: number[]; dv: number[]; shape: [number, number];
  speed: string; points: string; vectors: string; arrow_speed: string; spacing: number; speed_range: number[];
}
export interface JobLive { coeffs?: LiveCoeffs; flow?: LiveFlow; mlups?: number }

interface LiveUi { flow: boolean; plane: boolean; arrows: boolean; set: (p: Partial<LiveUi>) => void }
export const useLiveUi = create<LiveUi>((set) => ({ flow: true, plane: false, arrows: true, set: (p) => set(p) }));

/** The running (or queued) job of a setup's latest run, if any. */
export function useSetupJob(setupId: string | undefined): Job | undefined {
  return useStore((s) => {
    if (!setupId) return undefined;
    const runs = Object.values(s.project?.runs || {}).filter((r) => r.setup === setupId && !r.study);
    const r = runs.sort((a, b) => (b.created || "").localeCompare(a.created || ""))[0];
    const j = r?.job ? s.jobs[r.job] : undefined;
    return j && (j.status === "running" || j.status === "queued") ? j : undefined;
  });
}

const STATE: Record<string, [string, string]> = {
  converged: ["good", "Settled"],
  oscillating: ["warning", "Oscillating"],
  drifting: ["serious", "Still drifting"],
  insufficient: ["serious", "Too few samples yet"],
};

/** Live charts and convergence for a running job (inspector section). */
export function LiveRunPanel({ job, hasFlow }: { job: Job; hasFlow: boolean }) {
  const live = job.live as JobLive | undefined;
  const c = live?.coeffs;
  const ui = useLiveUi();
  const spec = useMemo<ChartSpec | null>(() => (c && c.t.length > 1 ? {
    title: "Force coefficients while running",
    x_label: c.x_label || "Flow time (s)",
    y_label: "Coefficient",
    series: [{ name: "Cd", x: c.t, y: c.Cd }, { name: "Cl", x: c.t, y: c.Cl }],
    shade_from: c.warm_t ?? undefined,
  } as ChartSpec : null), [c]);
  if (job.status === "queued") return <div className="hint">Waiting for a free solver slot.</div>;
  const averaging = c?.warm_t != null && c.t.length > 0 && c.t[c.t.length - 1] > c.warm_t;
  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row" style={{ gap: 8 }}>
        <div className="progress" style={{ flex: 1 }} role="progressbar" aria-valuenow={Math.round(job.progress * 100)} aria-valuemin={0} aria-valuemax={100}>
          <i style={{ width: `${Math.max(2, job.progress * 100)}%` }} />
        </div>
        <span className="mono-num hint">{Math.round(job.progress * 100)}%{job.eta_s != null ? `, ${duration(job.eta_s)} left` : ""}</span>
      </div>
      <div className="hint" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={job.message}>{job.message}</div>
      {spec ? <Chart spec={spec} height={170} /> : <div className="hint">The coefficients appear after the first solver steps.</div>}
      {c && (
        <div className="props">
          {(["Cd", "Cl"] as const).map((k) => {
            const v = c.conv?.[k];
            const now = c[k][c[k].length - 1];
            return (
              <FragmentRow key={k} k={k === "Cd" ? "Drag coefficient" : "Lift coefficient"}>
                {v ? (
                  <span title={`Window mean of ${v.samples} samples; standard error ${fmt(v.sem, 2)}; half-to-half drift ${fmt(100 * v.drift, 2)}%`}>
                    <b className="mono-num">{fmt(v.mean, 4)}</b>{v.sem != null && Number.isFinite(v.sem) && <span className="hint"> ± {fmt(v.sem, 2)}</span>}{" "}
                    <span className={`badge ${STATE[v.state]?.[0] || ""}`}>{STATE[v.state]?.[1] || v.state}</span>
                  </span>
                ) : (
                  <span><span className="mono-num">{now != null ? fmt(now, 4) : "-"}</span> <span className="hint">now</span></span>
                )}
              </FragmentRow>
            );
          })}
          {live?.mlups != null && <FragmentRow k="Throughput"><span className="mono-num">{fmt(live.mlups, 3)}</span> <span className="hint">million cell updates/s</span></FragmentRow>}
        </div>
      )}
      <div className="help">
        {c?.x_label === "Iteration"
          ? "Coefficients of each written solution. Shaded: the averaging window the result will use (the last part of the iterations)."
          : averaging
            ? "Values are the mean of the averaging window so far (shaded). They settle as the window grows; the final result uses the whole window."
            : c?.warm_t != null
              ? `Start-up transient: the flow is still developing. Averaging starts at ${fmt(c.warm_t, 3)} s.`
              : "Coefficients as they are computed."}
      </div>
      {hasFlow ? (
        <div className="row wrap" style={{ gap: 12 }}>
          <label className="row" style={{ gap: 4 }}><input type="checkbox" checked={ui.flow} onChange={(e) => ui.set({ flow: e.target.checked })} />Flow in the viewport</label>
          {ui.flow && <label className="row" style={{ gap: 4 }}><input type="checkbox" checked={ui.arrows} onChange={(e) => ui.set({ arrows: e.target.checked })} />Arrows round the body</label>}
          {ui.flow && <label className="row" style={{ gap: 4 }}><input type="checkbox" checked={ui.plane} onChange={(e) => ui.set({ plane: e.target.checked })} />Speed on the centre plane</label>}
        </div>
      ) : (
        <div className="help">This solver shows its flow field when the run finishes (Analytics: slices, arrows, streamlines).</div>
      )}
    </div>
  );
}

function FragmentRow({ k, children }: { k: string; children: React.ReactNode }) {
  return (
    <>
      <span className="k">{k}</span>
      <span className="v">{children}</span>
    </>
  );
}

/** Draws the live flow picture of a running job in the viewport (instantaneous speed plane and arrows). */
export function LiveFlowLayer({ job }: { job: Job | undefined }) {
  const scene = useScene();
  const ui = useLiveUi();
  const flow = (job?.live as JobLive | undefined)?.flow;
  const top = useRef(1.2);
  const jid = job?.id;
  useEffect(() => { top.current = 1.2; }, [jid]);
  useEffect(() => {
    if (!scene) return;
    if (!flow || !ui.flow) {
      scene.clearFlowKind("slice");
      scene.clearFlowKind("arrows");
      useVp.getState().set({ extra: [] });
      return;
    }
    // a colour scale that only grows during the run, so colours do not flicker from one picture to the next
    top.current = Math.max(top.current, Math.ceil((flow.speed_range?.[1] ?? 1) * 10) / 10);
    const spec = mapFor({ colormap: "sequential" }, [0, top.current]);
    const [n0, n1] = flow.shape;
    if (ui.plane) {
      scene.setSlice(new THREE.Vector3(...(flow.corner as [number, number, number])), new THREE.Vector3(...(flow.du as [number, number, number])),
        new THREE.Vector3(...(flow.dv as [number, number, number])), n0, n1, f32(flow.speed), spec);
    } else scene.clearFlowKind("slice");
    if (ui.arrows) scene.setArrows(f32(flow.points), f32(flow.vectors), f32(flow.arrow_speed), ui.plane ? null : spec, 0.9 * flow.spacing);
    else scene.clearFlowKind("arrows");
    useVp.getState().set({
      extra: [{ title: `Live, step ${flow.step}: speed / U∞${ui.plane && ui.arrows ? " (arrows: direction, length = speed)" : ""}`, unit: "", k: 1, spec,
        note: ui.arrows && !ui.plane
          ? "Instantaneous flow, not yet time-averaged: arrows close to the body and in its wake (free-stream air left out)"
          : "Instantaneous flow on the centre plane, not yet time-averaged" }],
    });
  }, [scene, flow, ui.flow, ui.plane, ui.arrows]);
  useEffect(() => () => { if (scene) { scene.clearFlowKind("slice"); scene.clearFlowKind("arrows"); } useVp.getState().set({ extra: [] }); }, [scene]);
  return null;
}
