import { useEffect, useState } from "react";
import { api, type RunRecord, type SimType } from "./api";
import { useStore } from "./store";

const runCache = new Map<string, Promise<RunRecord>>();

/** Full run record; re-fetched when the run's status or finish time changes. */
export function useRun(rid: string | undefined) {
  const summary = useStore((s) => (rid ? s.project?.runs[rid] : undefined));
  const key = rid ? `${rid}:${summary?.status}:${summary?.finished}:${summary?.label}:${summary?.stale}` : "";
  const [run, setRun] = useState<RunRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    setError(null);
    if (!rid) return setRun(null);
    if (!runCache.has(key)) {
      const p = api.get<RunRecord>(`/runs/${rid}`);
      p.catch(() => runCache.delete(key));
      runCache.set(key, p);
    }
    runCache.get(key)!.then((r) => alive && setRun(r)).catch((e) => alive && setError(String(e.message || e)));
    return () => {
      alive = false;
    };
  }, [key, rid]);
  return { run: run && run.id === rid ? run : null, error };
}

export function useSimType(id: string | undefined): SimType | undefined {
  return useStore((s) => s.simTypes.find((t) => t.id === id));
}

/** Fetch JSON when deps change. */
export function useFetch<T>(path: string | null, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [n, setN] = useState(0);
  useEffect(() => {
    let alive = true;
    if (!path) {
      setData(null);
      return;
    }
    setLoading(true);
    setError(null);
    api.get<T>(path)
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(String(e.message || e)))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, n, ...deps]);
  return { data, error, loading, reload: () => setN((x) => x + 1) };
}

export const CATEGORY_LABEL: Record<string, string> = {
  aero: "Aerodynamics",
  structural: "Structures",
  thermal: "Thermal",
  multiphysics: "Multiphysics",
  vehicle: "Vehicle dynamics",
};
