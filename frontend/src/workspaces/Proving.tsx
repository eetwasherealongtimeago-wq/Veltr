import { useState } from "react";
import { DriveView } from "../proving/Drive";
import { InputsView } from "../proving/Inputs";
import { LapsView } from "../proving/Laps";
import { TestsView } from "../proving/Tests";
import type { WorkspaceDef } from "./types";

type View = "drive" | "tests" | "laps" | "inputs";
const VIEWS: { id: View; label: string }[] = [
  { id: "drive", label: "Drive" },
  { id: "tests", label: "Automated tests" },
  { id: "laps", label: "Lap comparison" },
  { id: "inputs", label: "Wheel and controls" },
];

/** The virtual proving ground: drive the car in real time, or have automated drivers test it, on the same physics. */
function ProvingPage() {
  const [view, setView] = useState<View>(() => (localStorage.getItem("veltr.proving.view") as View) || "drive");
  const go = (v: View) => { setView(v); localStorage.setItem("veltr.proving.view", v); };
  return (
    <div className="pg">
      <div className="tabs pg-tabs" role="tablist">
        {VIEWS.map((v) => (
          <button key={v.id} className="tab" role="tab" aria-selected={view === v.id} onClick={() => go(v.id)}>{v.label}</button>
        ))}
        <span className="spacer" />
        <span className="pg-note">Results are from the vehicle model and modelled drivers: engineering estimates, not a safety certification.</span>
      </div>
      <div className="pg-body">
        {view === "drive" && <DriveView />}
        {view === "tests" && <TestsView />}
        {view === "laps" && <LapsView />}
        {view === "inputs" && <InputsView />}
      </div>
    </div>
  );
}

export const provingWs: WorkspaceDef = { id: "proving", label: "Proving ground", needsProject: true, Page: ProvingPage };
