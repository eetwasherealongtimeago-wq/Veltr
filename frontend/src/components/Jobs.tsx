import { useEffect, useRef, useState } from "react";
import { api, type Job } from "../api";
import { errorToast, useStore } from "../store";
import { duration } from "../viz/format";
import { Icon } from "./Icon";
import { RunState } from "./ui";

export function activeJobs(jobs: Record<string, Job>) {
  return Object.values(jobs).filter((j) => j.status === "running" || j.status === "queued");
}

function JobProgress({ j }: { j: Job }) {
  if (j.status !== "running") return null;
  return (
    <div className="progress" style={{ width: 120 }} role="progressbar" aria-valuenow={Math.round(j.progress * 100)} aria-valuemin={0} aria-valuemax={100}>
      <i style={{ width: `${Math.max(2, j.progress * 100)}%` }} />
    </div>
  );
}

/** Queue, progress, ETA and log of background jobs (all workspaces). */
export function JobsDock() {
  const jobs = useStore((s) => s.jobs);
  const sel = useStore((s) => s.sel);
  const select = useStore((s) => s.select);
  const setWorkspace = useStore((s) => s.setWorkspace);
  const list = Object.values(jobs).sort((a, b) => b.created - a.created).slice(0, 60);
  const [jid, setJid] = useState<string | null>(null);
  const cur = jid ? jobs[jid] : list[0];
  const [log, setLog] = useState<string[]>([]);
  const logRef = useRef<HTMLPreElement>(null);

  useEffect(() => {
    if (!cur) return setLog([]);
    let alive = true;
    api.get<Job>(`/jobs/${cur.id}?log=400`).then((j) => alive && setLog(j.log || [])).catch(() => {});
    return () => {
      alive = false;
    };
    // fetch the stored log once per job and status; live lines arrive through events
  }, [cur?.id, cur?.status]);
  const lines = cur?.log && cur.log.length > log.length ? cur.log : log;
  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [lines.length]);

  if (!list.length) return <div className="pad hint">No jobs in this session. Runs, meshing and imports appear here with progress, time remaining and their log.</div>;
  return (
    <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1.3fr) minmax(0, 1fr)", height: "100%", minHeight: 0 }}>
      <div style={{ overflow: "auto", borderRight: "1px solid var(--line-soft)" }}>
        <table className="data">
          <thead>
            <tr><th>Job</th><th>State</th><th>Progress</th><th className="num">Elapsed</th><th className="num">Remaining</th><th></th></tr>
          </thead>
          <tbody>
            {list.map((j) => (
              <tr key={j.id} aria-selected={cur?.id === j.id} onClick={() => setJid(j.id)} style={{ cursor: "pointer" }}>
                <td style={{ maxWidth: 260, overflow: "hidden", textOverflow: "ellipsis" }} title={j.title}>{j.title}</td>
                <td><RunState status={j.status} /></td>
                <td>
                  <div className="row">
                    <JobProgress j={j} />
                    <span className="hint" style={{ maxWidth: 180, overflow: "hidden", textOverflow: "ellipsis" }} title={j.message}>{j.status === "running" ? j.message : j.error || ""}</span>
                  </div>
                </td>
                <td className="num">{j.started ? duration(j.elapsed_s) : ""}</td>
                <td className="num" title={j.estimate_s ? `Estimated before start: ${duration(j.estimate_s)}` : undefined}>
                  {j.status === "running" ? (j.eta_s != null ? duration(j.eta_s) : "estimating") : j.status === "queued" && j.estimate_s ? `~${duration(j.estimate_s)}` : ""}
                </td>
                <td style={{ textAlign: "right" }}>
                  {(j.status === "running" || j.status === "queued") && (
                    <button className="btn small" onClick={(e) => { e.stopPropagation(); api.post(`/jobs/${j.id}/cancel`).catch(errorToast); }}>
                      Cancel
                    </button>
                  )}
                  {j.status === "done" && j.meta?.run && (
                    <button className="btn small ghost" onClick={(e) => { e.stopPropagation(); select({ run: j.meta.run }); setWorkspace("analytics"); }}>
                      Results
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div style={{ display: "flex", flexDirection: "column", minHeight: 0 }}>
        <div className="panel-head" style={{ fontWeight: 500 }}>
          <span className="title">{cur ? `Log: ${cur.title}` : "Log"}</span>
          {cur?.meta?.run && sel.run !== cur.meta.run && cur.status === "done" && (
            <button className="icon-btn" title="Open the results" onClick={() => { select({ run: cur.meta.run }); setWorkspace("analytics"); }}><Icon name="chevronRight" /></button>
          )}
        </div>
        <pre ref={logRef} style={{ margin: 0, padding: "6px 10px", overflow: "auto", flex: 1, fontSize: 11, lineHeight: 1.45, color: "var(--ink-2)", whiteSpace: "pre-wrap" }}>
          {cur?.error ? <span className="err">{cur.error}{"\n"}</span> : null}
          {lines.join("\n") || "No log output yet."}
        </pre>
      </div>
    </div>
  );
}
