# Running the experiments

[Install the dependencies](../README.md#quickstart) and run commands from the repository root in an activated Python environment. Use a new output directory for each study. Keep the same backend when resuming.

| Goal | Start here |
|---|---|
| Vary the order of MNIST images and the random input spikes | [Training sequence study](mnist-streams.md#reproduction) |
| Repeat the MNIST comparison with new initial weights and delays | [Initialization study](mnist-initialization.md#reproduction) |
| Reproduce the [spike timing and plasticity experiments](spike-information.md) | [Read spike timing and calibrate delays](#read-spike-timing-and-calibrate-delays) |
| Reproduce the [previous six experiments](roadmap.md) | [Iris pathways and MNIST comparisons](#iris-pathways-and-mnist-comparisons) |
| Learn how neurons and connections grow | [Simulator guide](simulator.md) |
| Recognize digits from spike counts | [Conductance-based leaky integrate-and-fire (LIF) experiments](#mnist-with-spike-only-classification) |
| Evaluate the main simulator on digits | [Izhikevich experiments](#mnist-with-the-main-izhikevich-simulator) |
| Reproduce the 96% Iris result | [Compact Iris classifiers](#compact-iris-classifiers) |
| Check which pathways drive the predictions | [Switch off paths after training](#rebuild-the-iris-figures) or [train them separately](#iris-training-with-selected-pathways) |
| Train a navigation policy or reproduce the earlier Iris runs | [Iris and grid navigation](#iris-and-grid-navigation) |
| Test when to add cortical neurons | [Cortical growth on Iris](#cortical-growth-on-iris) |
| Test what new cortical neurons learn | [Iris specialization](#iris-specialization) |
| Verify the installation | [Tests and optional backends](#running-the-tests) |

## MNIST with spike-only classification

In the original conductance-LIF v2 experiment I compared power-law STDP, triplet STDP and a fixed-weight control with 400 excitatory and 400 inhibitory cells. I used digit labels after training to assign neurons to classes. I later [tested a weighted vote](roadmap.md#1-weighting-the-mnist-votes) and [halved the population](roadmap.md#4-training-200-pairs-on-30000-images). All these classifiers use spike counts alone.

The first run downloads MNIST from OpenML and caches it in `.sklearn_data/`. To try one seed with the optional C11 backend on macOS or Linux, run the following from the repository root.

```bash
python -m examples.build_lif
export BRAIN_NATIVE_LIF=1
python -m examples.mnist_power_law plan --output results/lif-one --seeds 301 --power-eta 0.001
python -m examples.mnist_power_law run --output results/lif-one --seed 301
python -m examples.mnist_power_law summarize --output results/lif-one
```

For NumPy, skip the build and leave `BRAIN_NATIVE_LIF` unset for all stages. The default plan trains on 1,000 images and scores 800 separate validation images from the training partition. The three label budgets reuse the same frozen responses. An interrupted worker can resume from its last complete training checkpoint with `run --output results/lif-one --seed 301 --resume`. Use the same backend, source files and NumPy version.

This example uses the learning rate that reached **63.67%** in the [three-seed pilot](../BENCHMARKS.md#results-on-800-validation-images). Here the lower rate determines training retries. For the exact comparison with identical training inputs and retries across rates, follow the [reproduction steps](../BENCHMARKS.md#reproduction) starting at the default rate of 0.01.

### Reading the benchmark comparisons

The [README table](../README.md#mnist-benchmarks) compares two sizes of fixed network. [Diehl and Cook (2015), sections 2.6 and 3](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2015.00099/full) used a pass over the training set for neuron assignment and averaged accuracies over ten presentations of the official test set to the same trained network. The 400-pair result followed three passes over 60,000 training images. The 100-pair result followed 40,000 examples. Here, training counts exclude retries.

For the [short growth pilot](../BENCHMARKS.md#starting-with-100-excitatory-neurons), I used 1,000 calibration labels and 1,000 validation images. For the [longer comparison](roadmap.md#4-training-200-pairs-on-30000-images), I used 5,000 of each and a second 5,000-image sample to confirm the vote on 400 pairs. All came from the training partition. For the [official test](roadmap.md#6-official-mnist-test) I average accuracy over three separately trained networks, evaluating each once on all 10,000 images. These differences in training, label budget and averaging limit comparisons with the paper.

For a comparison under the same conditions, see the [frozen evaluation](../BENCHMARKS.md#frozen-evaluation-on-1000-additional-images). With 400 pairs and identical training inputs, lower-rate power-law STDP gained 23.60 percentage points over fixed weights (paired 95% image interval +21.40 to +25.87). The [literature review](mnist-recruitment-literature.md) explains how competition and neuron growth differ across models.

### Inside the digit classifier

In the [fixed network](../examples/mnist_paper_reference.py), a brighter pixel generates more spikes on average. Each excitatory cell receives all 784 inputs. Its inhibitory partner suppresses the other excitatory cells, making them compete for each image. Each pair adds one cell of each type.

```mermaid
flowchart TD
    P["28 × 28 pixels"] --> S["Input spikes"]
    S --> W["Input connections"]
    W --> E["Excitatory neurons"]
    E --> I["Inhibitory partners"]
    I -->|Suppress competing cells| E
    E -->|STDP during learning| W
    E -->|Frozen evaluation| D["Average spike counts by digit"]
    S -.-> G["Optional growth experiment"]
    E -.->|Which cells fired| G
    G -.->|Recurring poorly represented inputs| N["Add a pair between blocks"]
```

The [growth rule](../examples/lif_recruitment.py) runs outside the circuit. It compares the input spike counts with the weights of cells that fired. It keeps poorly represented inputs and looks for groups of at least three similar examples. Each new excitatory neuron starts with 35% of the group's mean pattern and 65% random weights. The paired inhibitory neuron joins the circuit at the same time. Digit labels play no part in these decisions.

For classification, freeze the network and assign each responsive neuron to the digit that elicited its highest mean spike count on the labeled calibration images. On a new image, average the spike counts of the neurons assigned to each digit. The highest mean wins. The classifier abstains if all scores are zero.

With **equal votes** every neuron in a digit group has the same influence. With **purity weighting** I give a neuron more influence when it responds selectively. If 80 of its 100 calibration spikes came from its preferred digit, its weight is 0.8. For each digit I divide the weighted sum of spike counts by the sum of weights in that group. Both methods use the same neuron assignments and responses.

### Reproduce the README figures

For the [Iris pathway comparison](../README.md#what-did-the-cortex-contribute), use [Iris training with selected pathways](#iris-training-with-selected-pathways). For the MNIST vote chart, see [Final MNIST comparison](#final-mnist-comparison).

To reproduce the [30,000-image preview](../README.md#mnist-preview), follow the [three-seed protocol](../BENCHMARKS.md#reproduction) through [20,000 training images](../BENCHMARKS.md#extending-training-to-20000-images), [compare calibration budgets](../BENCHMARKS.md#calibrating-the-frozen-models-with-5000-labels), [evaluate the held-out images](../BENCHMARKS.md#checking-the-two-assignments-on-unused-images) and [continue to 30,000](../BENCHMARKS.md#extending-training-to-30000-images). The single-seed example above is a smaller run.

For the smaller networks, use the [5,000-image plan](../BENCHMARKS.md#learning-curve-through-5000-images) from the three-seed protocol, then run the [growth pilot](../BENCHMARKS.md#starting-with-100-excitatory-neurons) and its [controls](../BENCHMARKS.md#recruitment-controls-at-5000-images).

### Learning, calibration and growth

![Validation accuracy rises from 63.97% to 86.80% with 1,000 labels. A separate cohort shows the effects of adding labels and continuing training.](mnist-learning.png)

The two panels use **different validation cohorts**. For the left panel, I evaluated the same 1,000 images at each checkpoint, using a fixed set of 1,000 training labels. The right panel shows results on a separate set of 5,000 images. At 20,000 training images, increasing the label budget from 1,000 to 5,000 added 0.93 percentage points. Keeping the larger label set and training through 30,000 added 0.38 points (paired 95% interval −0.03 to +0.77). [Scores by seed and limitations](../BENCHMARKS.md#mnist-results)

In the [growth pilot](../BENCHMARKS.md#starting-with-100-excitatory-neurons), each run added 25 pairs at the first opportunity. Across the three runs, that accounted for 75 of the 103 new pairs. The cap was 25 per block, and growth was disabled after the fourth decision. The final sizes reflect those design choices.

[Population over time](mnist-population.png) · [Accuracy and simulated pairs](mnist-growth.png) · [Initialization controls](mnist-controls.png) · [Related work](mnist-recruitment-literature.md)

After the corresponding runs, rebuild the figures from their saved data. The defaults use the paths in the [benchmark instructions](../BENCHMARKS.md#reproduction).

```bash
# After the 30,000-image study
python docs/mnist_preview.py --continued results/lif-30k
python docs/mnist_trajectories.py learning

# After the separate 5,000-image growth pilot
python docs/mnist_growth_preview.py
python docs/mnist_trajectories.py population

# After the recruitment controls
python docs/mnist_controls_preview.py
```

## MNIST with the main Izhikevich simulator

Start with a small paired study. This study uses 100 training images, 50 labels from those images and 100 separate validation images. All 200 images come from the canonical training partition.

```bash
BRAIN_DEVICE=cpu python -m examples.mnist_learning_check --output results/screen \
  --seeds 301 302 303 --split-seed 20261212 \
  --train-per-class 10 --readout-per-class 5 --validation-per-class 10 \
  --compare-pair-timing --tune-readout
```

Open `results/screen/summary.json` and check that `complete` is true. Under `timing_comparison.paired_effects`, `stdp_normalized_minus_normalization_only` gives the change in spike-only accuracy in percentage points. A positive value favors STDP. Check the [paired intervals and controls](../BENCHMARKS.md#paired-arrival-and-emission-check) before interpreting a gain.

Use a new output directory for each study. To continue after an interruption, repeat the same command with `--resume`. Keep the code, device, kernel, dependencies and data unchanged. The study skips completed conditions and continues training from the last saved image boundary. Set `--checkpoint-every 25` at the start for more frequent checkpoints. The default is 100 images.

| What you want to measure | Command or option |
|---|---|
| Effect of STDP timing | Add `--compare-pair-timing` to the learning check to include the emission-timed control. |
| Accuracy at a fixed label budget | Add `--tune-readout` to compare a ridge classifier selected with training labels against the fixed decoders and pixel controls. |
| Sensitivity to readout settings | Run `python -m examples.mnist_diagnosis --experiment readout` on a training-only split. |
| Generalization after choosing a protocol | Run the full benchmark once using the reserved test cohort. |

### Full MNIST benchmark

The full benchmark trains on **50,000 images**, fits a readout on 5,000 of them, then evaluates 500 canonical test images. Reserve this run for a final evaluation. The new test cohort skips the 50 previously sampled images per digit, including the old diagnostic subset.

```bash
python -m examples.mnist_benchmark
```

The defaults are arrival-timed feedforward STDP, matched excitatory-to-inhibitory weight 64 and a ridge classifier selected by cross-validation on training labels. Use `--decoder template` for the centered 70/30 spike and voltage classifier. For a historical comparison, use `--learning-rule pair --exc-to-inh-weight 8 --decoder legacy_template --test-cohort historical`. The historical cohort was used in earlier parameter selection.

### Optional CPU acceleration

On macOS or Linux with a C11 compiler available as `cc`, build the optional float32 Heun kernel once and rebuild it after any kernel source change. The example below repeats seed 301 of the small study using the same images and label budget.

```bash
python -m examples.build_heun
BRAIN_DEVICE=cpu BRAIN_NATIVE_HEUN=1 python -m examples.mnist_learning_check \
  --output results/native-screen --seeds 301 --split-seed 20261212 \
  --train-per-class 10 --readout-per-class 5 --validation-per-class 10 \
  --compare-pair-timing --tune-readout
```

Leave `BRAIN_NATIVE_HEUN` unset for the standard NumPy path. If the requested library cannot load, Python warns and falls back to NumPy. Check `signature.native_heun` in the summary to see whether it loaded. See the [CPU timing and parity checks](../BENCHMARKS.md#cpu-kernels-and-frozen-inference).

### Interpreting the results

On three frozen Izhikevich networks trained in September, the updated decoder raised mean validation accuracy from **51.42% to 69.88%** with the same 100 labels. The matched control without STDP reached **70.71%**. In two new, disjoint training/validation splits, arrival-timed STDP changed spike-only accuracy by **+1.67** and **−2.00** percentage points relative to normalization alone. Both paired intervals include zero. See the [current protocol and measurements](../BENCHMARKS.md#december-mnist-protocol).

### Earlier MNIST studies

The [voltage-centering study](../BENCHMARKS.md#decoder-only-voltage-centering-screen) and [label-budget study](../BENCHMARKS.md#readout-sensitivity-at-a-fixed-100-label-budget) varied the decoder on frozen networks. Both used 100 labels and 800 validation images. Each study has its own validation split.

The [conductance-LIF pilot](../BENCHMARKS.md#isolated-conductance-lif-reference-pilot) used a separate simulator with triplet STDP. Its v1 networks showed a consistent gain with a spike-based classifier. [Train-only decoder selection](../BENCHMARKS.md#train-only-spikevoltage-decoder-selection) improved the combined readout, which reached **69.27%** on [1,000 additional validation images](../BENCHMARKS.md#frozen-decoder-evaluation-on-fresh-mnist-images). The advantage over the initial network was small and uncertain.

The [timing audit](../BENCHMARKS.md#deterministic-spike-timing-and-refractory-audit) led to [v2 dynamics](../BENCHMARKS.md#corrected-reference-dynamics-v2), which use integer refractory deadlines and finer internal steps. [Matched training](../BENCHMARKS.md#matched-v1v2-early-training-check) remains sensitive to timestep size. The [20-image v2 check](../BENCHMARKS.md#cpu-kernels-and-frozen-inference) verified the classifiers before the [power-law pilot](../BENCHMARKS.md#power-law-stdp-on-conductance-lif-v2).

## Other experiments

| Run from the repository root | What to look for |
|---|---|
| `python examples/growth_demo.py` | Compare the starting and final populations under varied stimulation. The demo uses accelerated growth settings. |
| `python examples/association_demo.py` | Examine responses to paired stimuli. This demo writes `brain_state.json` in the working directory and can overwrite an earlier run. |

### Iris and grid navigation

I ran both benchmarks with reward-modulated STDP in the [Izhikevich simulator](simulator.md). Iris uses a teacher signal to reward the correct class. The grid agent chooses its own actions and receives feedback based on the change in distance to the goal.

#### CPU setup for Iris and grid navigation

I used Python 3.14.7, NumPy 2.4.4, scikit-learn 1.8.0 and PyTorch 2.12.0. The optional native Heun kernel used here requires a C11 compiler on macOS or Linux.

```bash
export BRAIN_DEVICE=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m examples.build_heun
export BRAIN_NATIVE_HEUN=1
```

For the Iris results in the README, see [Compact Iris classifiers](#compact-iris-classifiers) and [Iris training with selected pathways](#iris-training-with-selected-pathways).

#### Grid navigation and earlier Iris runs

These curves and commands cover my [earlier Iris runs](../BENCHMARKS.md#iris-results-from-12-december-2026) and the grid benchmark.

![Spike-only Iris validation accuracy by epoch and grid success on selection starts by training episode. Rings identify the chosen models for seeds 301, 302 and 303.](reward-learning.png)

The curves show the scores I used to select checkpoints. For example, on Iris, seed 302 classified all 24 validation flowers correctly at epoch 9 and then recognized 25 of the 30 test flowers. The grid selection rule rewards success using spikes alone and penalizes long routes.

```bash
out=results/iris-grid
for seed in 301 302 303
do
  python -m examples.iris_benchmark --seed "$seed" --output "$out/iris-$seed"
  python -m examples.grid_nav_benchmark --seed "$seed" --output "$out/grid-$seed"
done
python -m examples.grid_replication_summary --verify-defaults \
  --studies "$out/grid-301" "$out/grid-302" "$out/grid-303" \
  --output "$out/grid-summary.json"
python docs/reward_preview.py --root "$out"
```

- **[Iris](../BENCHMARKS.md#iris-results-from-12-december-2026)** — Each seed changes the stratified split, initial network and training order. In each run's `summary.json`, check `best_epoch` and compare `final.spike_accuracy` with `baseline_final_accuracy` on the same test flowers. The optional `--validation-only` flag reserves test scoring for a later step.
- **[Grid navigation](../BENCHMARKS.md#grid-navigation)** — Each seed changes training and the sampled starts. Read `exhaustive_policy` for the 24 distinct starts. Compare `final_policy` with `random_baseline` on the separate list of 100 sampled starts. The summary command checks the archived states from these runs and repeats the final and exhaustive evaluations.

Both programs default to seed 42 when run without `--seed`. Only compare completed runs with the same configuration. Use the same environment for training and verification.

### Compact Iris classifiers

Use the [CPU setup](#cpu-setup-for-iris-and-grid-navigation) and a fresh output directory to reproduce the [five comparisons](../BENCHMARKS.md#compact-iris-classifiers). If you already have the completed evaluation, [rebuild both figures](#rebuild-the-iris-figures) without retraining.

```bash
out=results/iris-compact
for fold in 0 1 2 3 4
do
  for start in 10 20
  do
    python -m examples.iris_compact --fold "$fold" --start "$start" --root "$out"
  done
done
python -m examples.iris_compact_score --root "$out" --workers 2
```

The training command saves the conditions that start at the requested size in `fold-N/START`. In `training.json`, the probe indices refer to positions in the training subset. For a start of 10, the upper triangle of `evidence` counts difficult flowers for each pair of species. The first seven epochs are shared within a starting size.

The scoring command audits all ten training records, fits the feature gains and selects checkpoints on validation data. I use a [batched CPU evaluator](../examples/iris_batch.py) for weighted validation. Each flower has its own copy of the active circuit. The program writes the selected epochs and gains to `evaluation/selection.json` before scoring any test fold. It replays every selected validation response one flower at a time and requires exact agreement before evaluating that model on test flowers.

#### Rebuild the Iris figures

Keep `selection.json` and `summary.json` together in the same `evaluation/` directory. Set `out` to the directory you used for training.

```bash
out=results/iris-compact
python docs/iris_compact_preview.py --summary "$out/evaluation/summary.json" --output "$out/iris-compact.png"
python docs/iris_pathways.py --summary "$out/evaluation/summary.json" --output "$out/iris-pathways.png"
```

- **[Test accuracy and training cost](iris-compact.png)**. In `summary.json`, each condition has one prediction per Iris row in dataset order. The `cost` fields cover all 15 training epochs plus any growth probe. The uncalibrated (`plain`) and calibrated (`weighted`) models share training. Their selected epochs can differ. To compare them at one epoch, use the paired validation responses in `selection.json`.
- **[Pathways at inference](iris-pathways.png)**. The diagram uses the calibrated adaptive network. The script checks the hash of `selection.json` and reads the validation responses for each selected epoch. It compares those with `scores[].adaptive.weighted.muted_validation` in `summary.json`. These counts cover five sets of 24 validation trials, separate from the test scores above.

Each key names the connections I temporarily silenced. With `cortex` muted, only the direct path reaches the motor neurons. With `input` muted, only the cortical path reaches them. The separate `added` check silences the new cells' motor connections in the four folds where the network grew. I restore the weights after each check. See [what changed](../BENCHMARKS.md#which-connections-drove-the-predictions) and [what happened when I disabled the paths before training](roadmap.md#2-training-each-iris-pathway).

### Cortical growth on Iris

The standard Iris classifier learns a direct connection from the sensory neurons to the three class neurons. Its cortical output weights stay at zero. To test growth, I enabled reward-modulated STDP on the cortical output as well. I kept the original classifier as a separate reference and trained all five variants on the same splits.

Use the [CPU setup above](#cpu-setup-for-iris-and-grid-navigation) to reproduce my [growth comparison](../BENCHMARKS.md#cortical-growth-on-iris). Choose a fresh output directory. Each run saves its validation history, training probes where applicable, and model checkpoints.

```bash
out=results/iris-growth
for seed in 404 405 406
do
  for arm in off small large scheduled adaptive
  do
    python -m examples.iris_benchmark --cortex "$arm" --seed "$seed" --output "$out/$arm-$seed"
  done
done
python -m examples.iris_growth_summary --root "$out" --verify-checkpoints --output "$out/summary.json"
python docs/iris_growth_preview.py --summary "$out/summary.json" --output "$out/iris-growth.png"
```

In each epoch record, `cortex.size` is the population that produced the validation score. A change in `next_size` takes effect at the start of the next epoch. The first epoch with the best validation accuracy determines which model reaches the test set. That model can be smaller than the final population.

The summary checks that the runs share the same data and settings, reconstructs the growth decisions and recalculates predictions from the motor spike counts. With `--verify-checkpoints`, it also replays validation from each saved model and measures what changes when the extra cells in a growing network lose their direct connections to the output. This diagnostic leaves the saved models intact.

### Iris specialization

I used five stratified folds for the [specialization experiment](../BENCHMARKS.md#iris-specialization). Each fold trains a 20-cell cortex once through epoch 7 and copies its state into four branches. They share the same order of training flowers through epoch 15. Run all five folds in fresh directories using the [CPU setup](#cpu-setup-for-iris-and-grid-navigation).

```bash
out=results/iris-specialization
for fold in 0 1 2 3 4
do
  python -m examples.iris_specialization --root "$out" --fold "$fold"
done
python -m examples.iris_specialization_summary --root "$out" --verify-checkpoints --output "$out/summary.json"
python docs/iris_specialization_preview.py --summary "$out/summary.json" --output "$out/iris-specialization.png"
```

In `fold-N/summary.json`, `probe.pairs` records the target and rival for each eligible new neuron. Its indices refer to positions in `protocol.train_ids`. The two example-based branches use the same target and rival classes for each cell. The `focused` branch prioritizes mistakes and close calls, while `uniform` samples the target example uniformly within its class. The `random` branch keeps the original weights and `fixed` keeps the original 20 neurons.

The pooled summary reports paired changes on the same test rows. With `--verify-checkpoints`, it also replays validation. Each entry in `validation_spike_margins` is one neuron's mean spike count for its target species minus the mean for its rival species during an 80 ms presentation.

## Iris pathways and MNIST comparisons

The [experiment log](roadmap.md) records the protocols and decisions. The following commands run from the repository root. Experiment data and response files stay under the ignored `results/` directory.

### Iris training with selected pathways

Use the [Heun CPU setup](#cpu-setup-for-iris-and-grid-navigation). This comparison starts from scratch. It runs the three [pathway controls](roadmap.md#2-training-each-iris-pathway) and the [plastic sensory inputs](roadmap.md#3-learning-the-sensory-inputs-to-the-cortex) together.

```bash
python -m examples.iris_paths --root results/iris-paths --workers 3
python -m examples.iris_paths_score --root results/iris-paths --workers 3
python docs/iris_paths_preview.py --summary results/iris-paths/evaluation/summary.json --output results/iris-paths/iris-paths-trained.png
```

I save the decisions for all 20 models in `evaluation/selection.json` before scoring test rows. The saved checkpoints support frozen inference. They do not resume the local learning rule.

### MNIST vote selection and confirmation

Use the native CPU environment from the [three-seed protocol](../BENCHMARKS.md#reproduction), including the frozen kernel. Keep the same compiled libraries throughout. The following MNIST experiments depend on the [30,000-image checkpoints](../BENCHMARKS.md#extending-training-to-30000-images).

```bash
export BRAIN_NATIVE_LIF=1 BRAIN_DEVICE=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m examples.mnist_vote --source results/lif-30k --output results/lif-vote --workers 3
```

The program verifies the existing spike files, saves the [candidate comparison](roadmap.md#1-weighting-the-mnist-votes) in `selection.json`, then locks the new validation IDs in `plan.json`. The `adopted` field in `summary.json` determines which vote to use in the final comparison. Rerunning the command checks the stored responses and results.

### Continue the 200-pair networks

Start with the three fixed 200-pair runs from the [growth pilot](../BENCHMARKS.md#starting-with-100-excitatory-neurons). Keep the 5,000, 10,000, 20,000 and 30,000-image study directories so the planner can reconstruct each training block. To continue an interrupted seed, add `--resume` to its training command.

```bash
python -m examples.mnist_compact plan --first results/lif-curve --growth-root results/lif-growth \
  --ten results/lif-10k --twenty results/lif-20k --reference results/lif-30k --output results/lif-200
for seed in 301 302 303
do
  python -m examples.mnist_compact train --seed "$seed" --output results/lif-200
done
python -m examples.mnist_power_fast score --output results/lif-200 --workers 3
python -m examples.mnist_compact_summary --output results/lif-200 --reference results/lif-30k
```

### Test growth on a changing digit stream

The [stream experiment](roadmap.md#5-growing-as-new-digits-appear) uses the 30,000-image study to identify prior rows. The 15 training runs start from new initial states. Each seed has its own change time. The `no_change` control keeps familiar digits and distractors throughout.

```bash
out=results/lif-stream
python -m examples.mnist_continual plan --source results/lif-30k --output "$out"
for seed in 701 702 703
do
  for arm in adaptive preset fixed100 fixed120 no_change
  do
    python -m examples.mnist_continual run --output "$out" --seed "$seed" --arm "$arm"
  done
done
python -m examples.mnist_continual_score --output "$out" --workers 2
python -m examples.mnist_continual_score --output "$out" --workers 2 --verify
```

### Final MNIST comparison

Use the completed 200-pair, 400-pair and vote studies. Run `plan` first to check the validation reports and fix the six networks and voting rules. The separate `test` command evaluates all 10,000 official test rows. Repeating it checks the saved responses against the same plan. The [figure](mnist-votes.png) requires purity to have passed the confirmation step.

```bash
python -m examples.mnist_official plan --reference results/lif-30k --compact results/lif-200 \
  --votes results/lif-vote --output results/lif-official
python -m examples.mnist_official test --reference results/lif-30k --compact results/lif-200 \
  --votes results/lif-vote --output results/lif-official --workers 6
python docs/mnist_vote_preview.py --votes results/lif-vote/summary.json \
  --official results/lif-official/summary.json --output results/lif-official/mnist-votes.png
```

In `summary.json`, `models` groups predictions by population and voting rule. Each row of `predictions` follows the official image order for one seed. The last column of each confusion matrix counts abstentions. `smaller_minus_larger` gives the paired differences in percentage points for 200 minus 400 pairs. I report those alongside the [official scores](roadmap.md#6-official-mnist-test).

## Read spike timing and calibrate delays

The [MNIST error analysis](mnist-errors.md#reproduce-the-analysis) reads the saved spike counts. To reconstruct firing times, start from the same [200-pair](#continue-the-200-pair-networks) and [400-pair](../BENCHMARKS.md#extending-training-to-30000-images) networks. I used the original native LIF and frozen CPU libraries. The commands below require those checkpoints and their response files. The [official test](#final-mnist-comparison) is independent of this study.

```bash
export BRAIN_NATIVE_LIF=1 BRAIN_DEVICE=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m examples.mnist_timing_cache --compact results/lif-200 \
  --reference results/lif-30k --output results/lif-timing --workers 4
python -m examples.mnist_temporal_study screen --compact results/lif-200 \
  --reference results/lif-30k --output results/lif-timing
```

The recorder checks calibration and validation counts and retries against the original files. The screen selects one temporal rule using repeated validation and writes `selection.json`. Complete the [specialization and plasticity comparison](mnist-refine.md) in `results/lif-refine` before locking the plan.

```bash
python -m examples.mnist_temporal_study lock --compact results/lif-200 \
  --reference results/lif-30k --output results/lif-timing --refinement-root results/lif-refine
python -m examples.mnist_temporal_study confirm --compact results/lif-200 \
  --reference results/lif-30k --output results/lif-timing --refinement-root results/lif-refine --workers 6
python docs/mnist_timing_preview.py --summary results/lif-timing/fresh/summary.json \
  --output results/lif-timing/mnist-timing.png
```

I save the decisions in `plan.json` before simulation on new rows. In `fresh/summary.json`, `models` groups the scores by population. Each method includes the three prediction arrays in seed order. The `minus_*` entries give paired changes in percentage points. Repeating the commands checks the saved files against the same sources and model states.

The [validation results](spike-information.md#fresh-validation) include the shuffled control and every seed. The [chart](mnist-timing.png) shows mean accuracy and the intervals over images. I used this report as the reference for the [initialization study](mnist-initialization.md).

For Iris, use the [trained cortical pathways](#iris-training-with-selected-pathways) and follow the [delay calibration and evaluation commands](iris-recovery.md#reproduction). This experiment uses the Heun backend.

## Running the tests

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
