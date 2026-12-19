from types import SimpleNamespace

import numpy as np
import pytest
import torch

from snake_learning_ai import phase90 as phase
from snake_learning_ai.cnn import CNNTrainer
from snake_learning_ai.dqn import epsilon
from snake_learning_ai.phase3 import load_state
from snake_learning_ai.phase90_eval import length_counts
from snake_learning_ai.progress import Progress, read_status


def test_original_identity_and_resume_paths():
    cfg = phase.config_for("C")
    assert phase.START == 2_000_000 and phase.END == 4_000_000 and phase.TOTAL == 10_000_000
    assert cfg["steps"] == 1000000 and cfg["parity"] and cfg["gamma"] == .99
    assert [phase.SEEDS[n[-1]] for n in phase.NAMES] == [1729, 2718, 3141, 5772, 7919]
    assert all(epsilon(i, cfg) == .05 for i in range(phase.START, phase.END+1, 10000))
    for name in phase.NAMES:
        assert phase.source(name).is_relative_to(phase.old.ROOT)
        assert phase.weights(name, phase.START).is_relative_to(phase.old.ROOT)
        assert phase.weights(name, 2100000).is_relative_to(phase.ROOT)
        assert not phase.ROOT.is_relative_to(phase.old.ROOT)


def test_continuation_counters():
    for step, updates in [(2000000, 497501), (3990000, 995001), (4000000, 997501)]:
        phase.validate_count(step, updates)
        with pytest.raises(ValueError):
            phase.validate_count(step, updates+1)
    for step in (1999999, 4000001):
        with pytest.raises(ValueError):
            phase.validate_count(step, 497501+(step-2000000)//4)


def test_dashboard_counts_only_new_transitions(tmp_path):
    t = SimpleNamespace(seed=3141, steps=2450000, updates=610001)
    folder = tmp_path/"phase9_0"
    with Progress(folder, "9.0", outputs=tmp_path, total_transitions=phase.TOTAL) as p:
        counter = phase.AddedProgress(p, 2, t)
        counter.tick(2451000, 610251)
        p.flush()
        state = read_status(folder)
        assert (state["transitions"], state["trial_steps"], state["cumulative"]) == (4451000, 451000, 2451000)
        assert state["trial_total"] == 2000000 and state["total_transitions"] == 10000000
        assert state["seed"] == 3141 and state["trial"] == "Wide-C"
        assert state["done_trials"] == 2 and state["updates"] == 610251
    with Progress(folder, "9.0", outputs=tmp_path, resume=True) as p:
        assert p.state["transitions"] == 4451000
        p.stage("trained", transitions=phase.TOTAL)
        assert p.state["ended"] is None


def test_resume_packed_wide_and_diagnostic_noninterference(tmp_path):
    torch.set_num_threads(1)
    cfg = dict(phase.config_for("C"), capacity=256, batch_size=4, learning_starts=8, target_interval=16)
    a, b = [CNNTrainer("DDQN", 1729, cfg, "cpu") for _ in range(2)]
    try:
        a.advance(37)
        path = tmp_path/"state.pt"
        a.save(path)
        bank = torch.tensor(np.stack([a.obs]*8))
        previous = {k: v.clone() for k, v in a.online.state_dict().items()}
        _, losses = a.advance(64)
        # The production bank has 500 observations per half.
        phase.diagnose(a, bank[:1].expand(1000, -1, -1, -1), 37, previous, losses)
        after = a.advance(93)
        a.save(tmp_path/"a.pt")
        b.restore(path)
        assert b.advance(64)[1] == losses
        assert b.advance(93) == after
        b.save(tmp_path/"b.pt")
        left, right = load_state(tmp_path/"a.pt"), load_state(tmp_path/"b.pt")
        phase.same_state(left, right)
        right["generators"][0]["state"]["state"] += 1
        with pytest.raises(ValueError):
            phase.same_state(left, right)
    finally:
        a.env.close()
        b.env.close()


def test_stream_viewer_embeds_a_single_json_array(tmp_path):
    import json
    from snake_learning_ai.phase90_media import viewer

    clips = [dict(trial=f"Wide-{k}", frames=[[0, 1]], windows=[]) for k in "AB"]
    with viewer(tmp_path) as add:
        for clip in clips:
            add(clip)
    html = (tmp_path/"viewer.html").read_text(encoding="utf-8")
    assert json.loads(html.split('id="data">')[1].split("</script>")[0]) == clips


def test_length_exposure_uses_pre_action_length():
    counts = length_counts(list(range(1, 398)))
    assert sum(counts) == 397 and counts[:3] == [7, 10, 10]
    assert counts[-3:] == [50, 100, 100]
    assert length_counts([0, 0, 1, 1])[0] == 4
