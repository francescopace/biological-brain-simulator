# Izhikevich simulator guide

I use the [`Brain` API](../src/brain.py) to connect populations of spiking neurons into regions. You can change the wiring, apply rewards to individual pathways and inspect what happens at each simulation step. The [MNIST growth pilot](../BENCHMARKS.md#starting-with-100-excitatory-neurons) uses a separate conductance-based leaky integrate-and-fire (LIF) model with its own recruitment rule.

[Installation](../README.md#quickstart) · [Experiments and tests](experiments.md) · [Benchmark results](../BENCHMARKS.md)

## Build and run a network

Run the Python blocks in order from the repository root. This example connects a sensory region to a motor region through an association region. Each call to `brain.step()` advances the simulation by `dt` milliseconds and returns the indices of the neurons that fired in each region.

```python
from src.brain import Brain
from src.region import RegionType
from src.persistence import save_brain, load_brain

brain = Brain(dt=1.0, seed=42)
brain.add_region("input", RegionType.SENSORY, n_neurons=50)
brain.add_region("cortex", RegionType.ASSOCIATION, n_neurons=200)
brain.add_region("output", RegionType.MOTOR, n_neurons=10)
brain.connect_regions("input", "cortex", density=0.1)
brain.connect_regions("cortex", "output", density=0.1)
brain.regions["cortex"].enable_morphology()

input_spikes = 0
for step in range(1000):
    brain.stimulate("input", [0.8, 0.3, 0.5])
    if step == 500:
        brain.reward(2.0, target=Brain.projection_target("input", "cortex"))
    if step == 700:
        brain.punish(1.0, target=Brain.projection_target("cortex", "output"))
    fired = brain.step()
    input_spikes += len(fired["input"])

print("Sensory spikes", input_spikes)
print(brain.summary())
print(brain.growth.history)
```

The two pulses illustrate how to target a projection. For a task with feedback, calculate the reward from the network's response. Use `Brain.region_target("cortex")` to target the connections within a region.

## Save and resume

Choose a new directory for the first save. Saving again to the same checkpoint replaces it.

```python
save_brain(brain, "results/three-regions")
brain = load_brain("results/three-regions")
for step in range(500):
    brain.stimulate("input", [0.2, 0.9, 0.4])
    brain.step()
print(brain.summary())
```

[Checkpoints](../src/persistence.py) include the simulation clock, weights, neural state, plasticity settings and random generator states. A save stages the new directory and attempts to restore the previous one if an exception interrupts replacement. There can be a gap between renames. A process crash or power failure can interrupt the replacement.

## Isolate a learning mechanism

The default simulation uses reward-modulated spike-timing-dependent plasticity (R-STDP). The relative timing of spikes leaves a temporary record at each synapse, called an eligibility trace. A dopamine signal changes eligible weights on the targeted pathway. The signal and the traces decay over time.

To study one projection, freeze the other pathways and the mechanisms that can change the wiring or rescale weights. Here the output cells also inhibit one another.

```python
brain.freeze_plasticity()
brain.freeze_structural_plasticity()
brain.freeze_homeostatic_scaling()
brain.enable_projection_plasticity("cortex", "output", A_plus=0.01, A_minus=0.012)
brain.regions["output"].add_lateral_inhibition(weight=5.0)
```

Use the following controls independently to choose which mechanisms can change during an experiment.

| Method on `brain` | Effect |
|---|---|
| `reset_traces()` | Clears synaptic eligibility traces and dopamine for every target. |
| `freeze_plasticity()` | Disables STDP and reward-driven updates on existing regions and projections, clears traces and dopamine, and prevents metaplasticity from reactivating them. |
| `freeze_structural_plasticity()` | Suspends growth, pruning and metaplasticity. |
| `freeze_homeostatic_scaling()` | Stops synaptic scaling while preserving the current setting for adaptive thresholds. |
| `freeze_adaptive_thresholds()` | Stops changes to neuronal excitability thresholds. |
| `disable_memory()`, `disable_oscillations()` | Turn off memory capture and replay, or oscillatory background currents. |
| `disable_reward_modulated_plasticity()` | Disables reward-modulated updates and resets traces and dopamine. |
| `get_projection("cortex", "output")` | Returns the requested projection or raises `KeyError` if it is absent. |

Freezing plasticity leaves the learned weights in place, so spikes can still travel along the projection. In the [Iris pathway check](../BENCHMARKS.md#which-connections-drove-the-predictions), I also set one projection's weights to zero on a copy of the trained network. This lets me measure how much the predictions depend on that connection during inference. The [evaluation code](../examples/iris_compact_score.py) restores the weights after each check.

### Reward a single output

Keep the restriction active throughout the reward pulse. This example stimulates the two cells of the first synapse in sequence to build an eligibility trace, then rewards the connected output. Compare the weight before and after the reward.

```python
target = Brain.projection_target("cortex", "output")
projection = brain.get_projection("cortex", "output")
source = int(projection.syn_pre[0])
chosen_output = int(projection.syn_post[0])
brain.inject_current("cortex", [source], current=100.0)
brain.step()
brain.inject_current("output", [chosen_output], current=100.0)
brain.step()
before = float(projection.syn_weight[0])
with brain.reward_stdp.restrict_to_posts(target, [chosen_output]):
    brain.reward(0.1, target)
    for _ in range(10):
        brain.step()
print("Weight change", float(projection.syn_weight[0]) - before)
```

Each update clears eligibility for the other postsynaptic cells on that pathway and excludes them from new updates. Dopamine for that target resets on entry and exit. Restrictions on the same target cannot overlap. Save checkpoints after leaving the context.

## Modeling scope

| Mechanism | Implementation |
|---|---|
| [Neurons](../src/neuron.py) and [regions](../src/region.py) | Seven Izhikevich firing presets include regular spiking, bursting and fast spiking. Sensory, association, memory, motor and reward regions have different default combinations. |
| [Stimuli](../src/stimulus.py) | The encoder converts input values to current using rate, temporal or population coding. |
| [Synapses](../src/synapse.py) | Delayed transmission with variable weights, resource depletion and facilitation. Glutamate, GABA, dopamine, serotonin and acetylcholine have distinct sign and modulation parameters. |
| [Plasticity](../src/plasticity.py) | Spike events drive STDP. Homeostasis regulates firing through scaling and adaptive thresholds. Metaplasticity adjusts the strength of potentiation and depression according to recent activity. |
| [Growth](../src/growth.py) | By default, every 500 steps the controller prunes weak, unused connections, retires chronically inactive cells, connects coactive cells and adds neurons in active regions up to their capacity. |
| [Memory](../src/memory.py) | The simulator records active groups, replays traces through current injection and supports pattern completion from partial cues. |
| [Oscillations](../src/oscillator.py) | Region-specific currents include theta, alpha, beta and gamma rhythms. Memory regions couple theta and gamma. |
| [Morphology](../src/morphology.py) | Dendritic compartments assign static attenuation factors to incoming signals. The soma carries the membrane voltage. Compartments have no independent voltage dynamics. |

## Computational performance

**Integration.** New networks use [second-order Heun integration](../src/integration.py) with internal steps capped at 0.1 ms by default. The external timestep still controls spike timestamps, delays and plasticity. Each neuron can emit at most one spike per external step. Version 6 checkpoints record the method and step cap per region. Versions 4 and 5 default to legacy Euler dynamics when this information is absent.

**Memory and event handling.** Regions store neuron state in parallel PyTorch tensors sized to `max_neurons`. Synapse arrays grow by doubling capacity as needed. The `neuron_alive` and `syn_alive` flags allow removal without moving other entries. A ring buffer accumulates delayed currents with `index_add_`. On large, sparsely active CPU pathways, a [checked adjacency index](../BENCHMARKS.md#checked-cpu-synapse-indices) selects live synapses in storage order. Validating endpoints still scans the connection arrays. Growth also needs temporary space proportional to the square of the region size to score coactivity with `torch.outer`.

**Backend choice.** CPU is the default. The [Apple M2 comparison](../BENCHMARKS.md#cpu-versus-mps-after-the-fixes) favored CPU on the tested MNIST workload. Set `BRAIN_DEVICE=mps` before starting Python to profile another workload. Compatible CPU tensors use NumPy for Heun integration. An optional C kernel handles aligned, contiguous float32 inputs. GPU tensors, gradients, scalars and mixed types use PyTorch.

I measured each speedup in a separate experiment. The ratios depend on the workload and host load.

| Change | Measured speedup |
|---|---|
| [NumPy vs. PyTorch Heun](../BENCHMARKS.md#cpu-loop-for-the-corrected-integrator) | 1.44× training and 1.56× inference on compact MNIST networks |
| [C vs. NumPy Heun](../BENCHMARKS.md#cpu-kernels-and-frozen-inference) | 1.67× training and 1.44× inference with one CPU thread |
| [Reuse Iris responses](../BENCHMARKS.md#iris-classification) | 6.03× evaluation, from 10.27 to 1.70 seconds |
| [Reuse grid navigation responses](../BENCHMARKS.md#grid-navigation) | 3.96× evaluation, from 11.56 to 2.92 seconds |
