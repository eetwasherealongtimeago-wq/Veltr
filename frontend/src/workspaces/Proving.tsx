import { useStore } from "../store";
import type { WorkspaceDef } from "./types";

/** The real-time proving ground follows the core engineering tools; until then this page says what exists today. */
function ProvingPage() {
  const setWorkspace = useStore((s) => s.setWorkspace);
  return (
    <div className="page-inner">
      <h1>Virtual proving ground</h1>
      <p className="lede">
        Real-time driving of your vehicle on test tracks, with keyboard, controller or wheel input, automated drivers, several cars
        with drafting, telemetry, replays and lap comparison.
      </p>
      <div className="callout warning" style={{ maxWidth: 640 }}>
        Not available yet. The proving ground will reuse the validated vehicle model behind the lap simulation (tyres, suspension,
        powertrain and aero map), so driving results match the engineering analyses. It is not released until that model runs
        in real time with the same physics.
      </div>
      <h2>Available now</h2>
      <div className="list" style={{ maxWidth: 640 }}>
        <button className="list-row" onClick={() => setWorkspace("simulation")}>
          <span className="n">Lap time simulation</span>
          <span className="d">Quasi-steady-state lap on the built-in tracks or your own, with speed, gear, throttle and brake traces and a track map.</span>
          <span className="side-txt">Simulation</span>
        </button>
        <button className="list-row" onClick={() => setWorkspace("simulation")}>
          <span className="n">Straight-line performance</span>
          <span className="d">Acceleration, top speed and braking distances.</span>
          <span className="side-txt">Simulation</span>
        </button>
        <button className="list-row" onClick={() => setWorkspace("simulation")}>
          <span className="n">Cornering: mid-corner balance and limit</span>
          <span className="d">Constant-radius test to the limit with braking or throttle mid-corner, uphill or downhill, banked or off-camber, wet, gravel, snow or ice.</span>
          <span className="side-txt">Simulation</span>
        </button>
        <button className="list-row" onClick={() => setWorkspace("simulation")}>
          <span className="n">Hills and slopes</span>
          <span className="d">Climbing by gear, hill starts, parking brake, braking and acceleration on slopes, brake heat on long descents, side-slope tip-over.</span>
          <span className="side-txt">Simulation</span>
        </button>
        <button className="list-row" onClick={() => setWorkspace("simulation")}>
          <span className="n">Ride over rough roads, bumps and potholes</span>
          <span className="d">Comfort, suspension travel and tyre grip on standard road roughness classes, and wheel lift over obstacles.</span>
          <span className="side-txt">Simulation</span>
        </button>
        <button className="list-row" onClick={() => setWorkspace("vehicles")}>
          <span className="n">Tracks and roads with hills and banking</span>
          <span className="d">Build circuits and open roads from straights and corners for the lap simulation.</span>
          <span className="side-txt">Vehicles</span>
        </button>
        <button className="list-row" onClick={() => setWorkspace("simulation")}>
          <span className="n">Brake temperatures over laps</span>
          <span className="d">Disc temperatures through repeated laps (experimental).</span>
          <span className="side-txt">Simulation</span>
        </button>
      </div>
    </div>
  );
}

export const provingWs: WorkspaceDef = { id: "proving", label: "Proving ground", needsProject: true, Page: ProvingPage };
