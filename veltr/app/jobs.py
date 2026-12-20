"""Background job queue.

* Two resource classes: ``heavy`` jobs (CFD, large FEA - they use every core)
  run one at a time by default; ``light`` jobs (lap sims, kinematics, VLM,
  post-processing) run alongside.
* Cancellation is cooperative (``ctx.cancelled()``) and external processes
  registered with ``ctx.attach_process`` are terminated.
* Progress, log lines, live data and the ETA are streamed to subscribers
  (the WebSocket bridge) and kept on the job for late joiners.
* The ETA blends the pre-run estimate with the observed progress rate, so it
  is sensible at 1 % and accurate at 50 %.
"""
from __future__ import annotations

import itertools
import queue
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field


class Cancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    title: str
    kind: str
    fn: object
    resource: str = "heavy"
    priority: int = 0
    estimate_s: float | None = None
    meta: dict = field(default_factory=dict)
    status: str = "queued"  # queued | running | done | failed | cancelled
    progress: float = 0.0
    message: str = ""
    eta_s: float | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    error: str | None = None
    result: object = None
    log: deque = field(default_factory=lambda: deque(maxlen=2000))
    live: dict = field(default_factory=dict)
    _cancel: threading.Event = field(default_factory=threading.Event)
    _procs: list = field(default_factory=list)
    _seq: int = 0

    def to_dict(self, log_tail: int = 0) -> dict:
        d = {"id": self.id, "title": self.title, "kind": self.kind, "resource": self.resource, "status": self.status,
             "progress": round(self.progress, 4), "message": self.message, "eta_s": self.eta_s, "estimate_s": self.estimate_s,
             "created": self.created, "started": self.started, "finished": self.finished, "error": self.error,
             "elapsed_s": (self.finished or time.time()) - self.started if self.started else 0.0, "meta": self.meta,
             "cancel_requested": self._cancel.is_set()}
        if log_tail:
            d["log"] = list(self.log)[-log_tail:]
        return d


class JobContext:
    """Handed to job functions."""

    def __init__(self, mgr: "JobManager", job: Job):
        self._m = mgr
        self.job = job

    @property
    def id(self) -> str:
        return self.job.id

    def cancelled(self) -> bool:
        return self.job._cancel.is_set()

    def check(self) -> None:
        if self.job._cancel.is_set():
            raise Cancelled()

    def progress(self, frac: float, message: str | None = None, live: dict | None = None) -> None:
        j = self.job
        j.progress = float(min(max(frac, 0.0), 1.0))
        if message is not None:
            j.message = message
        el = time.time() - (j.started or time.time())
        rate_eta = el * (1 - j.progress) / j.progress if j.progress > 0.01 else None
        est_eta = max(j.estimate_s - el, 0.0) if j.estimate_s else None
        if rate_eta is not None and est_eta is not None:
            w = min(j.progress / 0.2, 1.0)  # trust the observed rate after ~20 %
            j.eta_s = w * rate_eta + (1 - w) * est_eta
        else:
            j.eta_s = rate_eta if rate_eta is not None else est_eta
        if live:
            j.live.update(live)
        self._m._emit({"type": "job.progress", "job": j.id, "progress": j.progress, "message": j.message,
                       "eta_s": j.eta_s, **({"live": live} if live else {})}, throttle_key=j.id)

    def log(self, line: str) -> None:
        line = line.rstrip("\n")
        self.job.log.append(line)
        self._m._emit({"type": "job.log", "job": self.job.id, "line": line}, throttle_key=None)

    def emit(self, kind: str, data: dict) -> None:
        self._m._emit({"type": f"job.{kind}", "job": self.job.id, **data})

    def attach_process(self, proc) -> None:
        self.job._procs.append(proc)
        if self.cancelled():
            self._m._terminate(self.job)


class JobManager:
    def __init__(self, heavy_slots: int = 1, light_slots: int = 2, keep_finished: int = 200):
        self.slots = {"heavy": heavy_slots, "light": light_slots}
        self.jobs: dict[str, Job] = {}
        self._order = itertools.count()
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._subs: list[queue.Queue] = []
        self._last_emit: dict = {}
        self._stop = False
        self.keep_finished = keep_finished
        self._dispatcher = threading.Thread(target=self._dispatch, name="veltr-jobs", daemon=True)
        self._dispatcher.start()

    # -------------------------------------------------------------- API
    def submit(self, fn, title: str, kind: str = "task", resource: str = "heavy", priority: int = 0,
               estimate_s: float | None = None, meta: dict | None = None, job_id: str | None = None) -> Job:
        """``fn(ctx) -> result``; raise ``Cancelled`` (or return) when ``ctx.cancelled()``."""
        if resource not in self.slots:
            raise ValueError(f"resource must be one of {list(self.slots)}")
        j = Job(job_id or f"j{next(self._order):05d}{int(time.time() * 1000) % 100000:05d}", title, kind, fn, resource,
                priority, estimate_s, meta or {})
        j._seq = next(self._order)
        with self._lock:
            self.jobs[j.id] = j
            self._prune()
        self._emit({"type": "job.queued", "job": j.id, "data": j.to_dict()})
        self._wake.set()
        return j

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            j = self.jobs.get(job_id)
            if not j or j.status in ("done", "failed", "cancelled"):
                return False
            j._cancel.set()
            if j.status == "queued":
                j.status = "cancelled"
                j.finished = time.time()
                self._emit({"type": "job.finished", "job": j.id, "status": j.status, "data": j.to_dict()})
                return True
        self._terminate(j)
        self._emit({"type": "job.cancelling", "job": j.id})
        return True

    def get(self, job_id: str) -> Job:
        return self.jobs[job_id]

    def list(self) -> list[dict]:
        with self._lock:
            return [j.to_dict() for j in sorted(self.jobs.values(), key=lambda j: j._seq)]

    def wait(self, job_id: str, timeout: float | None = None) -> Job:
        t0 = time.time()
        j = self.jobs[job_id]
        while j.status in ("queued", "running"):
            if timeout is not None and time.time() - t0 > timeout:
                raise TimeoutError(job_id)
            time.sleep(0.02)
        return j

    def subscribe(self, maxsize: int = 5000) -> queue.Queue:
        q = queue.Queue(maxsize=maxsize)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def publish(self, event: dict) -> None:
        """Broadcast a non-job event (project changes, notifications)."""
        self._emit(event)

    def set_slots(self, heavy: int | None = None, light: int | None = None) -> None:
        if heavy:
            self.slots["heavy"] = max(1, int(heavy))
        if light:
            self.slots["light"] = max(1, int(light))
        self._wake.set()

    def shutdown(self, cancel_running: bool = True, timeout: float = 10.0) -> None:
        self._stop = True
        if cancel_running:
            for j in list(self.jobs.values()):
                if j.status in ("queued", "running"):
                    self.cancel(j.id)
        self._wake.set()
        t0 = time.time()
        while any(j.status == "running" for j in self.jobs.values()) and time.time() - t0 < timeout:
            time.sleep(0.05)

    # -------------------------------------------------------------- internals
    def _emit(self, ev: dict, throttle_key: str | None = None) -> None:
        if throttle_key is not None:  # progress events: at most ~10 per second per job
            t = time.time()
            if t - self._last_emit.get(throttle_key, 0.0) < 0.1 and ev.get("progress", 0) < 1.0 and "live" not in ev:
                return
            self._last_emit[throttle_key] = t
        ev.setdefault("time", time.time())
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(ev)
            except queue.Full:  # slow consumer: drop the oldest event rather than block solvers
                try:
                    q.get_nowait()
                    q.put_nowait(ev)
                except (queue.Empty, queue.Full):
                    pass

    def _terminate(self, j: Job) -> None:
        for p in j._procs:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass

    def _prune(self) -> None:
        done = sorted((j for j in self.jobs.values() if j.status in ("done", "failed", "cancelled")),
                      key=lambda j: j.finished or 0)
        for j in done[:max(len(done) - self.keep_finished, 0)]:
            self.jobs.pop(j.id, None)

    def _dispatch(self) -> None:
        while not self._stop:
            self._wake.wait(0.5)
            self._wake.clear()
            with self._lock:
                running = {"heavy": 0, "light": 0}
                for j in self.jobs.values():
                    if j.status == "running":
                        running[j.resource] += 1
                queued = sorted((j for j in self.jobs.values() if j.status == "queued"), key=lambda j: (-j.priority, j._seq))
                for j in queued:
                    if running[j.resource] < self.slots[j.resource]:
                        running[j.resource] += 1
                        j.status = "running"
                        j.started = time.time()
                        threading.Thread(target=self._run, args=(j,), name=f"veltr-job-{j.id}", daemon=True).start()

    def _run(self, j: Job) -> None:
        ctx = JobContext(self, j)
        self._emit({"type": "job.started", "job": j.id, "data": j.to_dict()})
        try:
            j.result = j.fn(ctx)
            j.status = "cancelled" if j._cancel.is_set() else "done"
            if j.status == "done":
                j.progress = 1.0
        except Cancelled:
            j.status = "cancelled"
        except Exception as e:  # report, never crash the app
            j.status = "cancelled" if j._cancel.is_set() else "failed"
            j.error = f"{type(e).__name__}: {e}"
            j.log.append(traceback.format_exc())
        finally:
            j.finished = time.time()
            j.eta_s = 0.0
            self._emit({"type": "job.finished", "job": j.id, "status": j.status, "error": j.error, "data": j.to_dict()})
            self._wake.set()
