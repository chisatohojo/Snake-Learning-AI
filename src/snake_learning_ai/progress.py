"""Experiment-side status publisher. No GUI, ML imports, or experiment RNG calls."""
import argparse
import json
import math
import os
import subprocess
import threading
from pathlib import Path
from time import monotonic, sleep, time
from uuid import uuid4

import psutil

STAGES = {
    "ready": "起動待ち", "pilot": "パイロット試験", "training": "学習中", "saving": "チェックポイント保存",
    "trained": "学習完了", "evaluation": "評価中", "aggregation": "集計中", "replay": "リプレイ生成中",
    "test": "テスト中", "commit": "Git commit", "push": "GitHub push", "done": "完了",
    "waiting": "一時停止・待機", "error": "エラー", "stale": "更新途絶",
}
PASSIVE = {"done", "waiting", "error", "ready", "stale"}
HEARTBEAT = 6
STALE_AFTER = 20
OUTPUTS = Path("outputs")


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(data, encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                sleep(0.02)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    # Windows can briefly deny opening a file during an atomic replacement.
    for attempt in range(5):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == 4:
                raise
            sleep(0.02)


def read_status(folder):
    obj = read_json(folder / "status.json")
    if not isinstance(obj, dict) or obj.get("version") != 1 or obj.get("stage") not in STAGES:
        raise ValueError("Unsupported status")
    for key in ("run_id", "phase"):
        if not isinstance(obj.get(key), str) or not obj[key]:
            raise ValueError(key)
    for key in ("started", "updated", "pid", "process_started"):
        if not isinstance(obj.get(key), (int, float)) or not 0 < obj[key] < 1e11:
            raise ValueError(key)
    for key in ("done_trials", "total_trials", "transitions", "total_transitions", "trial_steps",
                "trial_total", "evaluated", "total_evaluations", "updates", "generation"):
        value = obj.get(key)
        if value is not None and (type(value) is not int or not 0 <= value <= 10**18):
            raise ValueError(key)
    for key in ("speed", "score", "best", "ended", "remaining_s"):
        value = obj.get(key)
        if value is not None and (not isinstance(value, (float, int)) or not math.isfinite(value)
                                  or abs(value) > 1e18):
            raise ValueError(key)
    return obj


class Progress:
    """One owning process per output directory. Use resume=True for explicit handoff."""

    def __init__(self, output, phase, *, resume=False, outputs=OUTPUTS, **fields):
        self.folder = Path(output).resolve()
        self.outputs = Path(outputs)
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._heartbeat, daemon=True)
        if resume:
            state = read_status(self.folder)
            if state["phase"] != str(phase):
                raise ValueError("Phase mismatch")
        else:
            state = dict(version=1, run_id=uuid4().hex, phase=str(phase), started=time(), stage="ready")
        self.state = dict(state, pid=os.getpid(), process_started=psutil.Process().create_time(),
                          ended=None, error=None, remaining_s=None)
        self.state.update(fields)
        self.last_error = None
        self._sample = None

    def __enter__(self):
        self.stage("ready")
        self.activate()
        self.worker.start()
        return self

    def activate(self):
        try:
            atomic_json(self.outputs / "current.json", dict(output=str(self.folder), run_id=self.state["run_id"]))
        except OSError as exc:
            self.last_error = str(exc)

    def _heartbeat(self):
        while not self.stop.wait(HEARTBEAT):
            self.flush()

    def flush(self):
        with self.lock:
            self.state["updated"] = time()
            try:
                atomic_json(self.folder / "status.json", self.state)
                self.last_error = None
            except OSError as exc:
                # Telemetry loss must not abort or retry an optimizer update.
                self.last_error = str(exc)

    def update(self, **fields):
        with self.lock:
            self.state.update(fields)

    def stage(self, stage, **fields):
        if stage not in STAGES or stage == "stale":
            raise ValueError(stage)
        if stage == "waiting" and not (fields.get("waiting_reason") and fields.get("resume_condition")):
            raise ValueError("Waiting needs a reason and resume condition")
        with self.lock:
            self.state.update(stage=stage, waiting_reason=None, resume_condition=None, error=None,
                              remaining_s=None, detail=None, ended=time() if stage in ("done", "error") else None)
            self.state.update(fields)
            self.flush()

    def training(self, trial, seed, *, completed_steps, steps, budget, updates=0, **fields):
        """completed_steps excludes the current trial. steps comes from the restored trainer."""
        self._offset = completed_steps
        self._sample = monotonic(), steps
        self.stage("training", trial=trial, seed=seed, transitions=completed_steps + steps,
                   trial_steps=steps, trial_total=budget, updates=updates, speed=None, **fields)

    def tick(self, steps, updates):
        now = monotonic()
        when, count = self._sample
        with self.lock:
            self.state.update(trial_steps=steps, transitions=self._offset + steps, updates=updates)
            if self.state.get("total_transitions") == self.state["transitions"]:
                self.state["remaining_s"] = None
            if now - when >= 1 and steps > count:
                speed = (steps - count) / (now - when)
                total = self.state.get("total_transitions")
                left = total - self.state["transitions"] if total else 0
                self.state.update(speed=speed, remaining_s=left / speed if left > 0 else None)
                self._sample = now, steps

    def evaluation(self, score):
        with self.lock:
            best = self.state.get("best")
            self.update(evaluated=self.state.get("evaluated", 0) + 1, score=score,
                        best=score if best is None else max(best, score))

    def wait(self, reason, condition):
        self.stage("waiting", waiting_reason=reason, resume_condition=condition)

    def __exit__(self, kind, exc, tb):
        self.stop.set()
        self.worker.join()
        if exc is not None and self.state["stage"] != "error":
            self.stage("error", error=f"{kind.__name__}: {exc}")
        elif self.state["stage"] not in PASSIVE:
            self.wait("この工程は終了しました", "次の工程の実行開始")
        else:
            self.flush()


def main():
    parser = argparse.ArgumentParser(description="Report a workflow step or wrap a command without a shell")
    parser.add_argument("--phase", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stage", required=True, choices=sorted(STAGES.keys() - {"stale"}))
    parser.add_argument("--detail")
    parser.add_argument("--reason")
    parser.add_argument("--condition")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if (args.stage in PASSIVE) == bool(cmd):
        parser.error("Active stages require a command. Passive stages take no command.")
    if args.stage == "waiting" and not (args.reason and args.condition):
        parser.error("Specify --reason and --condition")
    with Progress(args.output, args.phase, resume=args.resume) as reporter:
        if args.stage == "waiting":
            reporter.wait(args.reason, args.condition)
        else:
            reporter.stage(args.stage, detail=args.detail, error=args.detail if args.stage == "error" else None)
        if cmd:
            code = subprocess.run(cmd).returncode
            if code:
                reporter.stage("error", error=f"{STAGES[args.stage]} 終了コード {code}")
                raise SystemExit(code)
            reporter.wait(args.reason or f"{STAGES[args.stage]}が終了しました", args.condition or "次の工程の実行開始")
    if reporter.last_error:
        parser.error(reporter.last_error)


if __name__ == "__main__":
    main()
