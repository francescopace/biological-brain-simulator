"""Verify arrival pairing independently of the production event-index logic."""

import copy
import json
import math

import numpy as np
import pytest
import torch

import examples.mnist_benchmark as mn
from examples.mnist_arrival_stdp import ArrivalPairSTDP
from examples.mnist_optimization_check import simulation_digest
from examples.training_checkpoint import load_training_checkpoint, save_training_checkpoint
from src.region import MAX_DELAY_STEPS
from src.synaptic_events import SynapseEventIndex


@pytest.fixture
def network(monkeypatch):
    for name, value in {"N_INPUT": 3, "N_CORTEX_EXC": 8, "N_CORTEX_INH": 8}.items():
        monkeypatch.setattr(mn, name, value)
    brain = mn.build_brain(seed=3, input_density=0.)
    proj = brain.get_projection("input", "cortex")
    proj.n_synapses = 3
    proj.syn_alive[:3] = True
    proj.syn_pre[:3] = torch.tensor([0, 0, 1])
    proj.syn_post[:3] = torch.tensor([0, 1, 1])
    proj.syn_delay[:3] = torch.tensor([1, 3, 1])
    proj.syn_weight[:3] = 1.
    proj.syn_max_weight[:3] = 2.
    proj.syn_A_plus[:3] = .2
    proj.syn_A_minus[:3] = .1
    brain.stdp.learning_rate = .5
    brain.stdp.tau_plus, brain.stdp.tau_minus = 3., 7.
    return brain, proj


def tick(rule, *, pre=(), post=(), learn=True):
    """Supply emissions and postsynaptic spikes without simulating voltages."""
    brain = rule.brain
    brain.step_count += 1
    brain.time += brain.dt
    for region, indices in ((rule.source, pre), (rule.target_region, post)):
        region.fired.zero_()
        region.fired[list(indices)] = True
        region.last_spike_time[list(indices)] = brain.time
    return rule.step(learn=learn)


def test_distinct_delays_change_pair_order_for_the_same_presynaptic_spike(network):
    brain, proj = network
    rule = ArrivalPairSTDP(brain)
    tick(rule, pre=[0])
    tick(rule)
    tick(rule, post=[0, 1])
    # The first branch arrived at step 2. The second is still in flight.
    assert proj.syn_weight[0].item() == pytest.approx(1. + .1 * math.exp(-1/3))
    assert proj.syn_weight[1].item() == 1.
    tick(rule)
    assert proj.syn_weight[1].item() == pytest.approx(1. - .05 * math.exp(-1/7))
    assert proj.syn_weight[2].item() == 1.


def test_simultaneous_arrival_and_post_clip_ltp_before_applying_ltd(network):
    brain, proj = network
    proj.syn_weight[0] = 1.99
    rule = ArrivalPairSTDP(brain)
    tick(rule, pre=[0])
    tick(rule, post=[0])
    assert proj.syn_weight[0].item() == pytest.approx(2. - .05)


def test_rest_records_arrivals_and_emissions_without_updating_weights(network):
    brain, proj = network
    rule = ArrivalPairSTDP(brain)
    tick(rule, pre=[0], post=[0])
    tick(rule, pre=[1], learn=False)
    assert proj.syn_weight[:3].tolist() == [1., 1., 1.]
    tick(rule, post=[0, 1])
    assert proj.syn_weight[:3].tolist() == pytest.approx([1. + .1 * math.exp(-1/3), 1., 1.05])


@pytest.mark.parametrize("indexed", [False, True])
def test_long_replay_matches_scalar_arrivals_across_ring_wraps(network, monkeypatch, indexed):
    brain, proj = network
    monkeypatch.setattr(SynapseEventIndex, "min_synapses", 1 if indexed else 2048)
    brain.dt = .5
    brain.stdp.stdp_window = 2.5
    proj.syn_delay[1] = MAX_DELAY_STEPS - 1
    proj.syn_alive[2] = False
    proj.syn_weight[1] = .01
    rule = ArrivalPairSTDP(brain)
    expected = [1., .01, 1.]
    spikes, posts = [], []
    rng = np.random.default_rng(42)
    for t in range(120):
        pre = np.flatnonzero(rng.random(2) < .35).tolist()
        post = np.flatnonzero(rng.random(2) < .3).tolist()
        spikes.append(pre)
        posts.append(post)
        learn = t % 12 < 8
        proj.plasticity_enabled = t % 5 != 0
        tick(rule, pre=pre, post=post, learn=learn)
        if learn and proj.plasticity_enabled:
            for j, delay in enumerate((1, MAX_DELAY_STEPS - 1)):
                arrivals = [s + delay for s in range(t + 1 - delay) if 0 in spikes[s]]
                past_posts = [s for s in range(t + 1) if j in posts[s]]
                if j in post and arrivals and (t - arrivals[-1]) * brain.dt < brain.stdp.stdp_window:
                    dt = (t - arrivals[-1]) * brain.dt
                    expected[j] = min(2., expected[j] + .1 * math.exp(-dt/3))
                if t in arrivals and past_posts and (t - past_posts[-1]) * brain.dt < brain.stdp.stdp_window:
                    dt = (t - past_posts[-1]) * brain.dt
                    expected[j] = max(0., expected[j] - .05 * math.exp(-dt/7))
        assert proj.syn_weight[:3].tolist() == pytest.approx(expected, abs=1e-6)


def test_arrival_matches_real_current_delivery_and_changes_only_weights(network, monkeypatch):
    import src.region as region_module
    brain, proj = network
    brain.regions["input"].v[0] = 35.
    brain.regions["cortex"].v[1] = 35.
    proj.syn_alive[0] = False
    captured = []
    integrate = region_module.integrate

    def observe(v, u, current, *args, **kwargs):
        if len(v) == brain.regions["cortex"].n_neurons:
            captured.append(float(current[1]))
        return integrate(v, u, current, *args, **kwargs)

    monkeypatch.setattr(region_module, "integrate", observe)
    rule = ArrivalPairSTDP(brain)
    for t in range(1, 5):
        brain.step()
        before = simulation_digest(brain)
        rule.step(learn=True)
        assert proj.syn_weight[1].item() == pytest.approx(
            1. if t < 4 else 1. - .05 * math.exp(-3/7))
        proj.syn_weight[1] = 1.
        assert simulation_digest(brain) == before
    # The negative adaptive-threshold current decays after the forced spike.
    assert all(value <= 0. for value in captured[:3])
    assert captured[3] > 0.


def test_checkpoint_continues_pending_and_previous_arrivals_exactly(network, tmp_path):
    brain, proj = network
    rule = ArrivalPairSTDP(brain)
    brain.regions["input"].v[0] = 35.
    mn.present_sample(brain, np.zeros(3), 1, learn=True,
                      learning_rule="pair_arrival", arrival_rule=rule)
    mn.reset_brain_state(brain, rest_steps=1, arrival_rule=rule)
    # Delay 1 arrived during rest. Delay 3 is still queued in both systems.
    state = rule.state_dict()
    assert json.loads(json.dumps(state, allow_nan=False)) == state
    save_training_checkpoint(brain, tmp_path / "ckpt", {"protocol": {}, "arrival_state": state})
    restored, progress = load_training_checkpoint(tmp_path / "ckpt", {})
    resumed = ArrivalPairSTDP(restored, state=progress["arrival_state"])
    for model, active in ((brain, rule), (restored, resumed)):
        model.regions["cortex"].v[:2] = 35.
        mn.present_sample(model, np.ones(3), 20, learn=True,
                          learning_rule="pair_arrival", arrival_rule=active)
        mn.reset_brain_state(model, rest_steps=3, arrival_rule=active)
    assert proj.syn_weight[0].item() > 1. and proj.syn_weight[1].item() < 1.
    assert simulation_digest(restored) == simulation_digest(brain)
    assert rule.state_dict() == resumed.state_dict()


def test_no_silent_restart_step_skipping_or_double_application(network):
    brain, _ = network
    rule = ArrivalPairSTDP(brain)
    with pytest.raises(ValueError, match="every brain step"):
        rule.step(learn=True)
    brain.step()
    with pytest.raises(ValueError, match="unprocessed"):
        rule.state_dict()
    with pytest.raises(ValueError, match="ongoing brain"):
        ArrivalPairSTDP(brain)
    brain.step()
    with pytest.raises(ValueError, match="every brain step"):
        rule.step(learn=False)


@pytest.mark.parametrize("field", ["syn_pre", "syn_post", "syn_delay"])
def test_fixed_topology_even_with_in_place_edits(network, field):
    brain, proj = network
    rule = ArrivalPairSTDP(brain)
    state = rule.state_dict()
    getattr(proj, field)[0] += 1
    with pytest.raises(ValueError, match="topology"):
        ArrivalPairSTDP(brain, state=state)
    with pytest.raises(ValueError, match="fixed topology"):
        tick(rule)


@pytest.mark.parametrize("delay", [-1, 0, MAX_DELAY_STEPS])
def test_invalid_delays_fail_before_simulation(network, delay):
    brain, proj = network
    proj.syn_delay[1] = delay
    with pytest.raises(ValueError, match="synaptic delays"):
        ArrivalPairSTDP(brain)
    assert brain.step_count == 0


def test_stale_malformed_or_corrupted_checkpoint_is_rejected(network):
    brain, _ = network
    rule = ArrivalPairSTDP(brain)
    tick(rule, pre=[0])
    state = rule.state_dict()
    for changes in ({"version": 2}, {"time": 5.}, {"step_count": 0}, {"dt": 2.},
                    {"pending": [-1]}, {"pending": []}, {"last_arrival": []}):
        with pytest.raises(ValueError, match="(?i)arrival"):
            ArrivalPairSTDP(brain, state=state | changes)
    corrupted = copy.deepcopy(state)
    corrupted["last_arrival"][0] = .5
    with pytest.raises(ValueError, match="history"):
        ArrivalPairSTDP(brain, state=corrupted)


def test_empty_projection_has_no_events(network):
    brain, proj = network
    proj.n_synapses = 0
    rule = ArrivalPairSTDP(brain)
    assert tick(rule, pre=[0], post=[0]) == 0
    assert ArrivalPairSTDP(brain, state=rule.state_dict()).state_dict() == rule.state_dict()
