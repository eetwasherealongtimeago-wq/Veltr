import { useEffect, useRef, useState } from "react";
import { api, apiUrl, type ProjectState } from "../api";
import { errorToast, useStore } from "../store";
import { useFetch } from "../hooks";
import { Icon } from "../components/Icon";
import { Modal } from "../components/ui";
import { when, bytes } from "../viz/format";
import type { WorkspaceDef } from "./types";

interface Recent { recent: { path: string; name: string }[]; projects_dir: string }
interface Example { id: string; title: string; category: string; description: string }

function useOpen() {
  const setProject = useStore((s) => s.setProject);
  const setWorkspace = useStore((s) => s.setWorkspace);
  const [busy, setBusy] = useState<string | null>(null);
  const run = (key: string, p: Promise<ProjectState>, ws: "model" | "simulation" | "analytics" = "model") => {
    setBusy(key);
    p.then((s) => {
      setProject(s);
      const hasRuns = Object.values(s.runs).some((r) => r.status === "done");
      setWorkspace(hasRuns ? "analytics" : ws);
    })
      .catch(errorToast)
      .finally(() => setBusy(null));
  };
  return { busy, run };
}

function StartPanel() {
  const recent = useFetch<Recent>("/projects/recent");
  const examples = useFetch<Example[]>("/examples");
  const { busy, run } = useOpen();
  const [name, setName] = useState("");
  const [folder, setFolder] = useState("");
  const [path, setPath] = useState("");
  const fileRef = useRef<HTMLInputElement>(null);
  const project = useStore((s) => s.project);
  const create = (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    run("new", api.post<ProjectState>("/projects", { name: name.trim(), folder: folder.trim() || undefined }), "model");
  };
  const importArchive = (f: File) => {
    const fd = new FormData();
    fd.append("file", f);
    run("import", api.form<ProjectState>("/projects/import", fd));
  };
  const others = (recent.data?.recent || []).filter((r) => r.path !== project?.overview.path);
  return (
    <div className="stack" style={{ gap: 0 }}>
      <h2>Recent projects</h2>
      <div className="list">
        {recent.data && !others.length && <div className="hint" style={{ padding: "9px 4px" }}>No other recent projects.</div>}
        {others.map((r) => (
          <button key={r.path} className="list-row" disabled={!!busy} onClick={() => run(r.path, api.post<ProjectState>("/projects/open", { path: r.path }))}>
            <span className="n">{r.name}</span>
            <span className="d" title={r.path} style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{r.path}</span>
            <span className="side-txt">{busy === r.path ? "Opening" : "Open"}</span>
          </button>
        ))}
      </div>

      <h2>New project</h2>
      <form onSubmit={create} className="props" style={{ maxWidth: 520 }}>
        <label htmlFor="np-name">Name</label>
        <input id="np-name" type="text" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Front wing development" />
        <label htmlFor="np-folder">Folder</label>
        <input id="np-folder" type="text" value={folder} onChange={(e) => setFolder(e.target.value)} placeholder={recent.data?.projects_dir || "Default projects folder"} />
        <span />
        <div className="row">
          <button className="btn primary" disabled={!name.trim() || !!busy}>{busy === "new" ? "Creating" : "Create project"}</button>
        </div>
      </form>

      <h2>Open from disk</h2>
      <div className="row" style={{ maxWidth: 520 }}>
        <input type="text" aria-label="Project folder path" value={path} onChange={(e) => setPath(e.target.value)} placeholder="Path to a .veltr project folder" />
        <button className="btn" disabled={!path.trim() || !!busy} onClick={() => run("path", api.post<ProjectState>("/projects/open", { path: path.trim() }))}>Open</button>
      </div>
      <div className="row" style={{ marginTop: 8 }}>
        <button className="btn" disabled={!!busy} onClick={() => fileRef.current?.click()}><Icon name="upload" />Import archive (.veltrz)</button>
        <input ref={fileRef} type="file" accept=".veltrz,.zip" hidden onChange={(e) => e.target.files?.[0] && importArchive(e.target.files[0])} />
      </div>

      <h2>Examples</h2>
      <p className="lede" style={{ marginBottom: 8 }}>Complete projects with geometry, setups and the reference values to check results against. Each opens as a new copy.</p>
      <div className="list">
        {(examples.data || []).map((x) => (
          <button key={x.id} className="list-row" disabled={!!busy} onClick={() => run(x.id, api.post<ProjectState>(`/examples/${x.id}`, {}), "simulation")}>
            <span className="n">{x.title}</span>
            <span className="d">{x.description}</span>
            <span className="side-txt">{busy === x.id ? "Creating" : x.category}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

interface Diff { [kind: string]: { added: string[]; removed: string[]; changed: string[]; fields: Record<string, { path: string; a: unknown; b: unknown }[]> } }

function CurrentProject() {
  const project = useStore((s) => s.project)!;
  const setProject = useStore((s) => s.setProject);
  const toast = useStore((s) => s.toast);
  const ov = project.overview;
  const [msg, setMsg] = useState("");
  const [name, setName] = useState(ov.name);
  const [desc, setDesc] = useState(ov.description || "");
  const [restore, setRestore] = useState<{ revision?: number; backup?: string; label: string } | null>(null);
  const [diffRev, setDiffRev] = useState<number | null>(null);
  const backups = useFetch<{ file: string; bytes: number; time: string }[]>("/project/backups", [ov.revision]);
  const diff = useFetch<Diff>(diffRev != null ? `/project/diff?a=${diffRev}` : null);
  useEffect(() => {
    setName(ov.name);
    setDesc(ov.description || "");
  }, [ov.name, ov.description]);
  const patch = (body: Record<string, string>) => api.patch("/project", body).catch(errorToast);
  const history = [...project.history].reverse();
  const counts = ov.counts;
  return (
    <div>
      <h1>{ov.name}</h1>
      <p className="lede" style={{ marginBottom: 6 }}>{ov.path}</p>
      <div className="row wrap hint" style={{ gap: 14, marginBottom: 16 }}>
        <span>{counts.models} models</span><span>{counts.environments} environments</span><span>{counts.setups} setups</span>
        <span>{counts.runs} runs</span><span>{counts.studies} studies</span><span>Modified {when(ov.modified)}</span>
      </div>
      <div className="props" style={{ maxWidth: 560 }}>
        <label htmlFor="pn">Name</label>
        <input id="pn" type="text" value={name} onChange={(e) => setName(e.target.value)} onBlur={() => name.trim() && name !== ov.name && patch({ name: name.trim() })} />
        <label htmlFor="pd">Description</label>
        <textarea id="pd" rows={2} value={desc} onChange={(e) => setDesc(e.target.value)} onBlur={() => desc !== (ov.description || "") && patch({ description: desc })} />
      </div>
      <div className="row wrap" style={{ marginTop: 12 }}>
        <a className="btn" href={apiUrl("/project/export")} download><Icon name="upload" />Export archive</a>
        <button className="btn" onClick={() => api.post("/projects/close").then(() => setProject(null)).catch(errorToast)}>Close project</button>
      </div>

      <h2>Versions</h2>
      <p className="lede" style={{ marginBottom: 8 }}>A version records every model, environment and setup. Runs are kept when you restore an older version.</p>
      <form className="row" style={{ maxWidth: 560, marginBottom: 8 }} onSubmit={(e) => {
        e.preventDefault();
        api.post("/project/save", { message: msg.trim() }).then(() => { setMsg(""); toast("Version saved"); }).catch(errorToast);
      }}>
        <input type="text" aria-label="Version description" value={msg} onChange={(e) => setMsg(e.target.value)} placeholder="Describe this version, e.g. Larger rear wing" />
        <button className="btn primary" disabled={!msg.trim()}>Save version</button>
      </form>
      <table className="data">
        <thead><tr><th className="num">Version</th><th>Description</th><th>Saved</th><th></th></tr></thead>
        <tbody>
          {history.map((h) => (
            <tr key={h.revision} aria-selected={diffRev === h.revision}>
              <td className="num">{h.revision}</td>
              <td style={{ whiteSpace: "normal" }}>{h.message}</td>
              <td>{when(h.time)}</td>
              <td style={{ textAlign: "right" }}>
                <button className="btn small ghost" onClick={() => setDiffRev(diffRev === h.revision ? null : h.revision)}>{diffRev === h.revision ? "Hide changes" : "Changes since"}</button>
                <button className="btn small" onClick={() => setRestore({ revision: h.revision, label: `version ${h.revision}` })}>Restore</button>
              </td>
            </tr>
          ))}
          {!history.length && <tr><td colSpan={4} className="hint">No saved versions yet.</td></tr>}
        </tbody>
      </table>
      {diffRev != null && diff.data && <DiffView d={diff.data} rev={diffRev} />}

      <h2>Automatic backups</h2>
      <table className="data">
        <thead><tr><th>Backup</th><th>Time</th><th className="num">Size</th><th></th></tr></thead>
        <tbody>
          {(backups.data || []).slice(0, 10).map((b) => (
            <tr key={b.file}>
              <td>{b.file}</td><td>{when(b.time)}</td><td className="num">{bytes(b.bytes)}</td>
              <td style={{ textAlign: "right" }}><button className="btn small" onClick={() => setRestore({ backup: b.file, label: `backup ${b.file}` })}>Restore</button></td>
            </tr>
          ))}
          {backups.data && !backups.data.length && <tr><td colSpan={4} className="hint">Backups are written while you work.</td></tr>}
        </tbody>
      </table>
      {restore && (
        <Modal title="Restore project state" onClose={() => setRestore(null)} foot={
          <>
            <button className="btn" onClick={() => setRestore(null)}>Cancel</button>
            <button className="btn primary" onClick={() => {
              api.post("/project/restore", restore.revision != null ? { revision: restore.revision } : { backup: restore.backup })
                .then(() => toast(`Restored ${restore.label}`)).catch(errorToast).finally(() => setRestore(null));
            }}>Restore {restore.label}</button>
          </>
        }>
          Models, environments, setups and studies return to {restore.label}. The current state is backed up first, and all runs stay in the project.
        </Modal>
      )}
    </div>
  );
}

function DiffView({ d, rev }: { d: Diff; rev: number }) {
  const rows: { kind: string; id: string; what: string }[] = [];
  for (const [kind, v] of Object.entries(d)) {
    v.added.forEach((id) => rows.push({ kind, id, what: "added" }));
    v.removed.forEach((id) => rows.push({ kind, id, what: "removed" }));
    v.changed.forEach((id) => rows.push({ kind, id, what: (v.fields[id] || []).map((f) => f.path).slice(0, 6).join(", ") || "changed" }));
  }
  return (
    <div className="callout" style={{ marginTop: 8 }}>
      <b>Changes since version {rev}</b>
      {!rows.length ? <div>No differences.</div> : (
        <table className="data" style={{ marginTop: 4 }}>
          <tbody>{rows.map((r) => <tr key={r.kind + r.id}><td>{r.kind}</td><td>{r.id}</td><td style={{ whiteSpace: "normal" }}>{r.what}</td></tr>)}</tbody>
        </table>
      )}
    </div>
  );
}

function ProjectsPage() {
  const project = useStore((s) => s.project);
  return (
    <div className="page-inner">
      {project ? (
        <div className="two-col">
          <CurrentProject />
          <StartPanel />
        </div>
      ) : (
        <div className="two-col">
          <div>
            <h1>Veltr</h1>
            <p className="lede">
              Engineering simulation for vehicles and mechanical products: aerodynamics, structures, heat transfer and vehicle dynamics,
              with each result labelled by how far it has been validated.
            </p>
            <p className="lede">
              Start from an example to see a complete workflow, or create a project and import geometry exported from Fusion
              (STEP, IGES, STL, OBJ, PLY).
            </p>
            <div className="callout" style={{ maxWidth: 520 }}>
              Simulation results support design decisions. They are not a safety certification, and experimental solvers are marked
              as such wherever their results appear.
            </div>
          </div>
          <StartPanel />
        </div>
      )}
    </div>
  );
}

export const projectsWs: WorkspaceDef = { id: "projects", label: "Projects", needsProject: false, Page: ProjectsPage };
