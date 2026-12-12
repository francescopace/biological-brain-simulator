# Biological Brain Simulator

An open-source simulator for studying how spiking neural networks learn through local changes in their connections. It supports synaptic plasticity, structural growth, memory replay, oscillations and full-state checkpoints.

## MNIST preview

**87.33% mean accuracy on 5,000 held-out images** across three spiking networks. Each network learned from 20,000 images using power-law STDP. We then used 5,000 labels from those training images to associate neurons with digits. Classification uses spike counts alone.

![Input weights of ten neurons in the same network after 1,000, 5,000, 10,000 and 20,000 training images. Digit shapes emerge as learning progresses.](docs/mnist-weights.png)

Each column follows one neuron in network 301. Brighter pixels indicate stronger input connections. The digit above each column is the neuron's assignment after the first 1,000 images.

With the weights frozen, increasing calibration from 1,000 to 5,000 labels raised accuracy from **86.40% to 87.33%** on the same images. The 95% interval for the gain was **+0.53 to +1.32 percentage points**. The evaluation images came from the MNIST training partition. This experiment has not used the official test set.

**Next experiment** — Continue the same three networks to 30,000 images with the same 5,000 calibration labels. The target is 90% mean validation accuracy.

[Results and limitations](BENCHMARKS.md#mnist-results) · [Plan for 30,000 images](BENCHMARKS.md#plan-for-30000-training-images) · [Quickstart](#quickstart)

## Modeling scope

| Biological mechanism | Implementation |
|---|---|
| **Neurons** | Izhikevich model — reproduces 7 real firing patterns (regular spiking, bursting, chattering, fast spiking, ...) |
| **Synapses** | Variable-weight connections with axonal delay, neurotransmitters (glutamate, GABA, dopamine, serotonin, acetylcholine), short-term plasticity (vesicle depletion + facilitation) |
| **STDP** | Event-driven Spike-Timing Dependent Plasticity — neurons that fire together wire together, computed only at spike events |
| **R-STDP** | Reward-Modulated STDP — three-factor learning rule (STDP × dopamine) with per-synapse eligibility traces and per-target dopamine |
| **Homeostatic plasticity** | Synaptic scaling to keep firing rates in a healthy range |
| **Metaplasticity** | The plasticity of plasticity itself adapts (BCM theory) |
| **Neurogenesis** | Birth of new neurons in active regions |
| **Synaptogenesis** | New connections between co-active neurons |
| **Pruning** | Elimination of weak/unused synapses |
| **Apoptosis** | Programmed death of chronically inactive neurons |
| **Memory** | Activity traces, consolidation via replay (like during sleep), pattern completion |
| **Oscillations** | Theta/alpha/beta/gamma rhythms with theta-gamma cross-frequency coupling |
| **Morphology** | Multi-compartment neurons (dendrites/soma/axon) with distance-based synaptic attenuation |
| **Persistence** | Full save/restore of the entire brain state to disk |

Morphology templates assign synapses to dendritic compartments and apply a static attenuation factor based on distance from the soma. Compartments do not maintain independent voltage states; Izhikevich membrane dynamics are integrated at the soma.

## Research positioning

| Mainstream ML pipeline | This simulator |
|---|---|
| Distinct training and inference phases | Continuous adaptation during interaction |
| Fixed size | Grows organically (neurogenesis) |
| Backpropagation | Local plasticity rules (STDP, R-STDP, homeostasis) |
| Abstract activations | Spiking membrane dynamics |
| Minimal internal structure | Regions, projections, neurotransmitters, oscillations |

## Status

This is an experimental research codebase, not a polished general-purpose framework. It supports controlled benchmarks and experiments with biologically inspired learning mechanisms. The benchmark scripts are the canonical reference for exact experimental settings.

The repository contains supervised R-STDP, reward-modulated navigation, and unsupervised MNIST protocols. Current validation results and their limits are documented in `BENCHMARKS.md`. Historical scores should not be compared directly with runs made after the protocol and dynamics corrections.

## Quickstart

Use Python 3.10 or later. Run the commands from the repository root in an activated virtual environment.

```bash
python -m pip install -r requirements.txt

# Pick one example
python examples/association_demo.py
python examples/growth_demo.py
python examples/iris_benchmark.py      # classification benchmark
python examples/grid_nav_benchmark.py  # grid navigation benchmark
```

### MNIST with spike-only classification

The conductance-LIF v2 experiment compares power-law STDP, triplet STDP and a fixed-weight control. It uses 400 excitatory and 400 inhibitory cells. Digit labels are used after training to assign neurons to classes. Classification uses only the mean spike count within each assigned class.

The first run downloads MNIST from OpenML and caches it in `.sklearn_data/`. To try one seed with the optional C11 backend on macOS or Linux, run the following from the repository root.

```bash
python -m examples.build_lif
export BRAIN_NATIVE_LIF=1
python -m examples.mnist_power_law plan --output results/lif-one --seeds 301 --power-eta 0.001
python -m examples.mnist_power_law run --output results/lif-one --seed 301
python -m examples.mnist_power_law summarize --output results/lif-one
```

For NumPy, skip the build and leave `BRAIN_NATIVE_LIF` unset for all stages. The default plan trains on 1,000 images and scores 800 separate validation images from the training partition. The three label budgets reuse the same frozen responses. An interrupted worker can resume from its last complete training checkpoint with `run --output results/lif-one --seed 301 --resume`. Use the same backend, source files and NumPy version.

This example uses the learning rate that reached **63.67%** in the [three-seed pilot](BENCHMARKS.md#results-on-800-validation-images). Here the lower rate determines training retries. For the exact comparison with identical training inputs and retries across rates, follow the [reproduction steps](BENCHMARKS.md#reproduction) starting at the default rate of 0.01.

To reproduce the preview, follow the [three-seed protocol](BENCHMARKS.md#reproduction) through [20,000 training images](BENCHMARKS.md#extending-training-to-20000-images), then [compare calibration budgets](BENCHMARKS.md#calibrating-the-frozen-models-with-5000-labels) and [evaluate the held-out images](BENCHMARKS.md#checking-the-two-assignments-on-unused-images). The single-seed example above is a smaller run.

### MNIST with the main Izhikevich simulator

Start with a small paired study. This study uses 100 training images, 50 labels from those images and 100 separate validation images. All 200 images come from the canonical training partition.

```bash
BRAIN_DEVICE=cpu python -m examples.mnist_learning_check --output results/screen \
  --seeds 301 302 303 --split-seed 20261212 \
  --train-per-class 10 --readout-per-class 5 --validation-per-class 10 \
  --compare-pair-timing --tune-readout
```

Open `results/screen/summary.json` and check that `complete` is true. Under `timing_comparison.paired_effects`, `stdp_normalized_minus_normalization_only` gives the change in spike-only accuracy in percentage points. A positive value favors STDP. Check the [paired intervals and controls](BENCHMARKS.md#paired-arrival-and-emission-check) before interpreting a gain.

Use a new output directory for each study. To continue after an interruption, repeat the same command with `--resume`. Keep the code, device, kernel, dependencies and data unchanged. The study skips completed conditions and continues training from the last saved image boundary. Set `--checkpoint-every 25` at the start for more frequent checkpoints. The default is 100 images.

| What you want to measure | Command or option |
|---|---|
| Effect of STDP timing | Add `--compare-pair-timing` to the learning check to include the emission-timed control. |
| Accuracy at a fixed label budget | Add `--tune-readout` to compare a ridge classifier selected with training labels against the fixed decoders and pixel controls. |
| Sensitivity to readout settings | Run `python -m examples.mnist_diagnosis --experiment readout` on a training-only split. |
| Generalization after choosing a protocol | Run the full benchmark once using the reserved test cohort. |

#### Full MNIST benchmark

The full benchmark trains on **50,000 images**, fits a readout on 5,000 of them, then evaluates 500 canonical test images. Reserve this run for a final evaluation. The new test cohort skips the 50 previously sampled images per digit, including the old diagnostic subset.

```bash
python -m examples.mnist_benchmark
```

The defaults are arrival-timed feedforward STDP, matched excitatory-to-inhibitory weight 64 and a ridge classifier selected by cross-validation on training labels. Use `--decoder template` for the centered 70/30 spike and voltage classifier. For a historical comparison, use `--learning-rule pair --exc-to-inh-weight 8 --decoder legacy_template --test-cohort historical`. The historical cohort was used in earlier parameter selection.

#### Optional CPU acceleration

On macOS or Linux with a C11 compiler available as `cc`, build the optional float32 Heun kernel once and rebuild it after any kernel source change. The example below repeats seed 301 of the small study using the same images and label budget.

```bash
python -m examples.build_heun
BRAIN_DEVICE=cpu BRAIN_NATIVE_HEUN=1 python -m examples.mnist_learning_check \
  --output results/native-screen --seeds 301 --split-seed 20261212 \
  --train-per-class 10 --readout-per-class 5 --validation-per-class 10 \
  --compare-pair-timing --tune-readout
```

Leave `BRAIN_NATIVE_HEUN` unset for the standard NumPy path. If the requested library cannot load, Python warns and falls back to NumPy. Check `signature.native_heun` in the summary to see whether it loaded. See the [CPU timing and parity checks](BENCHMARKS.md#cpu-kernels-and-frozen-inference).

### Running the tests

```bash
python -m pip install pytest
BRAIN_DEVICE=cpu python -m pytest -q -rs
# Optional native LIF tests
python -m examples.build_lif
python -m examples.lif_frozen
BRAIN_DEVICE=cpu BRAIN_NATIVE_LIF=1 python -m pytest -q -rs
# After building the optional Heun kernel
BRAIN_DEVICE=cpu BRAIN_NATIVE_HEUN=1 python -m pytest -q -rs
```

Tests that require the compiled kernel, CUDA or MPS skip when the corresponding backend is unavailable. The dataset cache, compiled library and experiment outputs under `results/` are excluded from Git. Keep a copy of the complete study directory to preserve checkpoints, predictions, row IDs and source snapshots.


## Usage

```python
from src.brain import Brain
from src.region import RegionType
from src.persistence import save_brain, load_brain

brain = Brain(dt=1.0, seed=42)

# Available region types: SENSORY, ASSOCIATION, MEMORY, MOTOR, REWARD
brain.add_region("input", RegionType.SENSORY, n_neurons=50)
brain.add_region("cortex", RegionType.ASSOCIATION, n_neurons=200)
brain.add_region("output", RegionType.MOTOR, n_neurons=10)
brain.connect_regions("input", "cortex", density=0.1)
brain.connect_regions("cortex", "output", density=0.1)

# Enable multi-compartment neuron morphology (optional)
brain.regions["cortex"].enable_morphology()

# Stimulate and let it learn
for step in range(10000):
    brain.stimulate("input", [0.8, 0.3, 0.5])
    if step == 5000:
        brain.reward(2.0, target="proj:input->cortex")
    if step == 7000:
        brain.punish(1.0, target="proj:cortex->output")
    brain.step()

# The brain has grown
print(brain.summary())

# Save to disk — full state, down to individual synapse weights
save_brain(brain, "my_brain")

# Load and continue from where it left off
brain = load_brain("my_brain")
for step in range(5000):
    brain.stimulate("input", [0.2, 0.9, 0.4])
    brain.step()
```

### Convenience helpers

The core simulator provides helpers for benchmarks and structured training loops:

- `brain.reset_traces()` clears all synaptic eligibility traces and per-target dopamine
- `brain.freeze_structural_plasticity()` disables growth and metaplasticity for stable experiments
- `brain.freeze_homeostatic_scaling()` freezes synaptic scaling while leaving adaptive thresholds active
- `brain.freeze_adaptive_thresholds()` freezes adaptive thresholds independently
- `brain.freeze_plasticity()` freezes STDP/R-STDP on existing regions and projections, clears pending eligibility/dopamine, and keeps metaplasticity from re-enabling them; synaptic scaling and growth have separate controls
- `brain.enable_projection_plasticity("input", "output")` re-enables STDP on one projection
- `brain.disable_memory()`, `brain.disable_oscillations()`, and `brain.disable_reward_modulated_plasticity()` isolate experimental subsystems without monkey-patching methods
- `brain.get_projection("input", "output")` fetches an inter-region projection safely
- `brain.regions["output"].add_lateral_inhibition(weight=5.0)` creates all-to-all lateral inhibition

Example:

```python
brain.freeze_plasticity()
brain.enable_projection_plasticity("input", "output", A_plus=0.01, A_minus=0.012)
brain.freeze_structural_plasticity()
brain.regions["output"].add_lateral_inhibition(weight=5.0)
```

To reinforce only one output, restrict credit for the entire dopamine pulse:

```python
target = Brain.projection_target("input", "output")
with brain.reward_stdp.restrict_to_posts(target, [chosen_output]):
    brain.reward(0.1, target)
    for _ in range(10):
        brain.step()
```

The restriction applies to both existing eligibility and new spikes. Dopamine for that target is cleared on entry and exit; overlapping restrictions on the same target are rejected. Save checkpoints after leaving the context. Saves preserve plasticity flags and restore the previous checkpoint if a handled error or interruption prevents replacement. They do not guarantee atomic replacement across process crashes or power loss.

## Experimental results

The benchmarks below use different datasets and validation protocols.

| Benchmark | Script | Main question | Current status |
|---|---|---|---|
| Iris classification | `examples/iris_benchmark.py` | Can reward-modulated local plasticity solve a standard supervised classification task? | Revalidated at 90% spike-only test accuracy (27/30), one seed; epoch selected on separate validation data |
| Grid navigation | `examples/grid_nav_benchmark.py` | Can the simulator learn a usable control policy with reward-modulated spiking dynamics? | Calibrated readout solves all 24 starts entirely through spikes on three seeds; mean 4.25 steps across seeds in the fixed 5×5 world |
| MNIST, Izhikevich | `examples/mnist_benchmark.py` | Can unsupervised plasticity improve digit recognition? | The decoder improves on frozen networks. Two short paired studies show no consistent spike-only gain from STDP. Full test evaluation pending. |
| MNIST, conductance-LIF v2 | `examples/mnist_power_law.py`, `examples/mnist_power_batch.py`, `examples/mnist_power_labels.py` | Can power-law STDP improve classification from spikes alone? | At 1,000 training images, [63.97% versus 40.37% for fixed weights](BENCHMARKS.md#frozen-evaluation-on-1000-additional-images). At 20,000, [87.33% on 5,000 held-out images with 5,000 calibration labels](BENCHMARKS.md#checking-the-two-assignments-on-unused-images). |

On three frozen Izhikevich networks trained in September, the updated decoder raised mean validation accuracy from **51.42% to 69.88%** with the same 100 labels. The matched control without STDP reached **70.71%**. In two new, disjoint training/validation splits, arrival-timed STDP changed spike-only accuracy by **+1.67** and **−2.00** percentage points relative to normalization alone. Both paired intervals include zero. See the [current protocol and measurements](BENCHMARKS.md#december-mnist-protocol).

### Earlier MNIST studies

The [voltage-centering study](BENCHMARKS.md#decoder-only-voltage-centering-screen) and [label-budget study](BENCHMARKS.md#readout-sensitivity-at-a-fixed-100-label-budget) varied the decoder on frozen networks. Both used 100 labels and 800 validation images. Each study has its own validation split.

The [conductance-LIF pilot](BENCHMARKS.md#isolated-conductance-lif-reference-pilot) used a separate simulator with triplet STDP. Its v1 networks showed a consistent gain with a spike-based classifier. [Train-only decoder selection](BENCHMARKS.md#train-only-spikevoltage-decoder-selection) improved the combined readout, which reached **69.27%** on [1,000 additional validation images](BENCHMARKS.md#frozen-decoder-evaluation-on-fresh-mnist-images). The advantage over the initial network was small and uncertain.

The [timing audit](BENCHMARKS.md#deterministic-spike-timing-and-refractory-audit) led to [v2 dynamics](BENCHMARKS.md#corrected-reference-dynamics-v2), which use integer refractory deadlines and finer internal steps. [Matched training](BENCHMARKS.md#matched-v1v2-early-training-check) remains sensitive to timestep size. The [20-image v2 check](BENCHMARKS.md#cpu-kernels-and-frozen-inference) verified the classifiers before the [power-law pilot](BENCHMARKS.md#power-law-stdp-on-conductance-lif-v2).

## Computational performance

The simulator is implemented as a vectorized research codebase rather than a neuron-by-neuron object model. All neuron and synapse state lives in dense PyTorch tensors (structure-of-arrays layout), so a single `Region.step()` call can advance thousands of neurons in parallel.

Key techniques:

- **PyTorch tensors** on CPU: profiling through 3200 neurons and 2.9M synapses showed CPU outperforming MPS. GPU kernel launch overhead dominates the tested conditional operations, `torch.compile` falls back because of dynamic shapes, and masked full-tensor approaches process the roughly 95-99% of inactive synapses. See [BENCHMARKS.md](BENCHMARKS.md) for measurements. Use `BRAIN_DEVICE=mps` to profile other network sizes or densities.
- **Vectorized Izhikevich integration**: new networks use second-order Heun integration with stability-limited internal steps, capped at `0.1ms` by default. The external timestep still controls synapses, plasticity and spike timestamps. Version 4/5 checkpoints retain their legacy Euler dynamics; version 6 saves the method and step cap for each region. See [BENCHMARKS.md](BENCHMARKS.md) for the numerical checks and remaining validation work.
- **CPU Heun loop** uses NumPy by default for compatible float32 and float64 CPU inputs. The optional C kernel handles aligned, contiguous float32 inputs. GPU, autograd, scalar and mixed-dtype inputs use PyTorch. In a [one-thread MNIST check](BENCHMARKS.md#cpu-kernels-and-frozen-inference), C was 1.67× faster than NumPy for training and 1.44× faster for inference.
- **Ring buffer** for spike delays: `index_add_` deposits postsynaptic currents into future slots; each timestep reads and clears the current slot
- **Event-driven STDP** updates synapses indexed by presynaptic or postsynaptic events. The MNIST feedforward rule groups presynaptic events by source and delay to match arrival times. Other pathways keep their own event timing. Indexed updates preserve synapse order and apply potentiation before depression.
- **Sparse scatter/gather propagation**: synapses remain in COO-style parallel arrays. CPU adjacency lookup avoids gathering every connection's firing flag, while comparing endpoint arrays with a cached snapshot to detect topology edits. This validity check still scans all endpoints; transmission updates only the selected live synapses. Small pathways, dense activity and non-CPU devices use `fired[syn_pre]` filtering.
- **Vectorized stimulus encoding**: rate, temporal, and population coding run in a single tensor operation instead of per-neuron Python loops
- **Vectorized synaptogenesis**: co-activity scoring uses `torch.outer` instead of nested Python loops
- **Pre-allocated neuron arrays** up to `max_neurons`; synapse arrays grow via capacity-doubling when needed
- **Dead flags** (`syn_alive`, `neuron_alive`) for pruning and apoptosis without array compaction

Reusing responses in independent evaluation reduced median Iris evaluation time from 10.27 to 1.70 seconds (6.03x) and Grid evaluation time from 11.56 to 2.92 seconds (3.96x). The checks reproduced the reference outputs and preserved the source model and random number generator state. In a separate compact MNIST comparison, the CPU Heun loop was 1.44x faster for training and 1.56x faster for inference than the PyTorch Heun loop. These measurements depend on the workload and host load; their ratios do not estimate a combined speedup. [BENCHMARKS.md](BENCHMARKS.md) documents the timing protocols and subsequent CPU optimizations.

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Francesco Pace**  
Email: [francesco.pace@gmail.com](mailto:francesco.pace@gmail.com)  
LinkedIn: [linkedin.com/in/francescopace](https://www.linkedin.com/in/francescopace/)
