import os
import random
import sys
import time

import numpy as np
import pytest
import torch

from snake_learning_ai import progress, progress_monitor as monitor
from snake_learning_ai.dqn import Trainer, settings
from snake_learning_ai.training import evaluate


def reporter(root, **kwargs):
    return progress.Progress(root / "phase5_0", "5.0", outputs=root, **kwargs)


def test_atomic_publication_and_run_continuity(tmp_path, monkeypatch):
    folder = tmp_path / "phase5_0"
    assert monitor.automatic(tmp_path) is None
    assert monitor.snapshot(None)["stage"] == "ready"
    with reporter(tmp_path, total_transitions=2000) as report:
        assert monitor.automatic(tmp_path) == monitor.phase_dir(tmp_path, "5.0")
        report.training("trial-B", 0, completed_steps=1000, steps=150, budget=1000, updates=50)
        state = monitor.snapshot(folder)
        assert state["pid"] == os.getpid() and state["stage"] == "training"
        assert monitor.values(state, {}, 0)[:2] == (57.5, 15)
        with monkeypatch.context() as patch:
            def fail(*_):
                raise OSError("write interrupted")
            patch.setattr(os, "replace", fail)
            report.stage("saving")
            assert report.last_error and progress.read_status(folder) == state
            assert not list(folder.glob("*.tmp"))
        report.wait("空き容量不足", "容量回復")
        assert monitor.snapshot(folder)["stage"] == "waiting"
    with reporter(tmp_path, resume=True) as resumed:
        assert resumed.state["run_id"] == state["run_id"]
        assert resumed.state["transitions"] == 1150
        resumed.stage("trained", transitions=2000)
        assert monitor.snapshot(folder)["stage"] == "trained"
        resumed.stage("test")
        assert monitor.snapshot(folder)["stage"] == "test"
        resumed.stage("done")
    assert monitor.snapshot(folder, now=time.time()+999)["stage"] == "done"


def test_read_retries_transient_windows_contention(tmp_path, monkeypatch):
    with reporter(tmp_path) as report:
        report.stage("training")
        path_type = type(tmp_path)
        read = path_type.read_text
        blocked = {"current.json", "status.json"}

        def first_open_denied(path, **kwargs):
            if path.name in blocked:
                blocked.remove(path.name)
                raise PermissionError()
            return read(path, **kwargs)

        monkeypatch.setattr(path_type, "read_text", first_open_denied)
        assert monitor.snapshot(monitor.automatic(tmp_path))["stage"] == "training"
        assert not blocked


def test_stage_heartbeat_stale_and_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(progress, "HEARTBEAT", 0.05)
    with reporter(tmp_path) as report:
        for stage in ("training", "evaluation", "aggregation", "test", "replay", "commit", "push"):
            report.stage(stage)
            first = progress.read_status(report.folder)["updated"]
            timeout = time.monotonic()+2
            while time.monotonic() < timeout and progress.read_status(report.folder)["updated"] <= first:
                time.sleep(0.01)
            assert progress.read_status(report.folder)["updated"] > first
        assert monitor.snapshot(report.folder, now=time.time()+21)["stage"] == "stale"
        assert monitor.snapshot(report.folder)["stage"] == "push"
        report.stage("test", process_started=1)
        assert monitor.snapshot(report.folder)["stage"] == "stale"
        with pytest.raises(ValueError):
            report.wait("reason", "")
        report.wait("capacity", "available")
        assert monitor.snapshot(report.folder, now=time.time()+90)["resume_condition"] == "available"


def test_eta_speed_and_evaluation(tmp_path, monkeypatch):
    clock = iter([1.0, 3.0])
    monkeypatch.setattr(progress, "monotonic", lambda: next(clock))
    with reporter(tmp_path, total_transitions=1000, total_evaluations=2) as report:
        report.training("trial", 42, completed_steps=0, steps=250, budget=1000, updates=50)
        report.tick(500, 100)
        report.flush()
        state = monitor.snapshot(report.folder)
        all_pct, pct, fields, _ = monitor.values(state, {}, 0, state["updated"])
        assert state["speed"] == 125 and state["remaining_s"] == 4
        assert (all_pct, pct) == (50, 50)
        assert fields["終了予定（学習）"] != monitor.UNKNOWN
        report.stage("evaluation")
        report.evaluation(17)
        report.evaluation(5)
        report.flush()
        state = monitor.snapshot(report.folder)
        assert state["evaluated"] == 2 and state["score"] == 5 and state["best"] == 17
        assert monitor.values(state, {}, 0)[2]["終了予定（学習）"] == monitor.UNKNOWN


@pytest.mark.parametrize("content", [b"{", b"[]", b'{"stage":"training"}', b"\xff", b"null"])
def test_bad_status_does_not_look_live(tmp_path, content):
    assert monitor.snapshot(tmp_path)["stage"] == "ready"
    (tmp_path / "status.json").write_bytes(content)
    assert monitor.snapshot(tmp_path)["stage"] == "error"
    assert (tmp_path / "status.json").read_bytes() == content


def test_current_pointer_manual_and_corruption(tmp_path):
    with reporter(tmp_path) as first:
        first.stage("test")
        with progress.Progress(tmp_path / "elsewhere", "6", outputs=tmp_path, method="NEAT") as second:
            second.stage("training", generation=12)
            assert monitor.automatic(tmp_path) == second.folder
            assert monitor.snapshot(monitor.phase_dir(tmp_path, "phase5_0"))["stage"] == "test"
            assert monitor.values(monitor.snapshot(second.folder), {}, None)[2]["最適化更新回数 / 世代"].endswith("12")
    (tmp_path / "current.json").write_text("not JSON")
    assert monitor.automatic(tmp_path) in (first.folder, second.folder)
    with pytest.raises(ValueError):
        monitor.phase_dir(tmp_path, "../..")


def test_no_gpu_is_supported(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError()
    monkeypatch.setattr(monitor.subprocess, "run", unavailable)
    data = monitor.resources(tmp_path)
    assert "gpu" not in data and data["free"] > 0
    system = monitor.values({"stage": "ready"}, data, 0)[3]
    assert monitor.DASH in system["VRAM 使用 / 空き"]


def test_cli_command_handoff_and_failure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "outputs" / "phase5_0"
    base = ["progress", "--output", str(folder), "--phase", "5.0"]
    monkeypatch.setattr(sys, "argv", base + ["--stage", "test", "--", sys.executable, "-c", "pass"])
    progress.main()
    state = monitor.snapshot(folder)
    assert state["stage"] == "waiting" and state["resume_condition"]

    base.append("--resume")
    monkeypatch.setattr(sys, "argv", base + ["--stage", "aggregation", "--", sys.executable,
                                            "-c", "raise SystemExit(7)"])
    with pytest.raises(SystemExit) as failure:
        progress.main()
    assert failure.value.code == 7
    failed = monitor.snapshot(folder)
    assert failed["stage"] == "error" and failed["run_id"] == state["run_id"]


def test_errors_published(tmp_path):
    with pytest.raises(RuntimeError):
        with reporter(tmp_path) as report:
            report.stage("pilot")
            raise RuntimeError("pilot failed")
    s = monitor.snapshot(report.folder)
    assert s["stage"] == "error" and "pilot failed" in s["error"]


def test_progress_does_not_change_rng_training_or_evaluation(tmp_path):
    torch.set_num_threads(1)
    config = dict(settings(), steps=320, capacity=64, learning_starts=16, batch_size=8, target_interval=32)
    reference = Trainer("DDQN", 1729, config, "cpu")
    expected = reference.advance(320)
    trainer = Trainer("DDQN", 1729, config, "cpu")
    trainer.advance(160)
    path = tmp_path / "saved.pt"
    trainer.save(path)
    restored = Trainer("DDQN", 1729, config, "cpu")
    restored.restore(path)
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.get_rng_state()
    with reporter(tmp_path, total_transitions=320, total_evaluations=2) as report:
        report.training("T", 1729, completed_steps=0, steps=restored.steps, budget=320, updates=restored.updates)
        assert monitor.snapshot(report.folder)["transitions"] == 160
        episodes, losses = restored.advance(320, progress=report)
        assert [row for row in expected[0] if row["transition"] > 160] == episodes
        assert expected[1][-len(losses):] == losses
        np.testing.assert_array_equal(reference.buffer.data, restored.buffer.data)
        torch.testing.assert_close(reference.online.state_dict(), restored.online.state_dict(), atol=0, rtol=0)
        report.stage("evaluation")
        _, baseline = evaluate(reference, "T", [1000000, 1000001])
        _, observed = evaluate(restored, "T", [1000000, 1000001], progress=report)
        assert baseline == observed
        report.stage("done")
    assert random.getstate() == python_rng
    for old, new in zip(numpy_rng, np.random.get_state()):
        np.testing.assert_array_equal(old, new)
    assert torch.equal(torch_rng, torch.get_rng_state())
    assert progress.read_status(report.folder)["evaluated"] == 2


def test_tk_refresh_switch_and_close(tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    try:
        win = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk requires a display")
    win.withdraw()
    monkeypatch.setattr(monitor, "GAP", 25)
    monkeypatch.setattr(monitor, "resources", lambda _: {})
    with reporter(tmp_path, total_transitions=100) as report:
        report.training("A", 7, completed_steps=0, steps=30, budget=50)
        ui = monitor.Dashboard(win, tmp_path)
        assert [bar["value"] for bar, _ in ui.bars] == [30, 60]
        report.stage("evaluation")
        win.after(130, win.quit)
        win.mainloop()
        assert ui.banner.cget("text") == "評価中"
        report.wait("メモリ不足", "空き容量の回復")
        ui.refresh()
        assert "空き容量の回復" in ui.banner.cget("text")
        (report.folder / "status.json").write_text("{")
        ui.refresh()
        assert "エラー" in ui.banner.cget("text")
        report.stage("training")
        ui.refresh()
        assert ui.banner.cget("text") == "学習中"
        ui.close()
        report.stage("aggregation", transitions=100)
        assert monitor.snapshot(report.folder)["transitions"] == 100
