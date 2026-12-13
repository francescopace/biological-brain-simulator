# Benchmark Notes

[MNIST](#mnist-results) · [Iris](#compact-iris-classifiers) · [Grid navigation](#grid-navigation) · [Research plans](#next-research-measurements)

I track the [original six experiments](docs/roadmap.md) and the [follow-up on spike timing and plasticity](docs/spike-information.md) separately.

## MNIST results

I scored all six frozen conductance-LIF networks on the [10,000 official MNIST test images](docs/roadmap.md#6-official-mnist-test). With 30,000 training images, 5,000 calibration labels and purity weighting, I reached **88.60% with 400 pairs** and **85.84% with 200**. Halving the population cost 2.76 percentage points on average (paired 95% image interval for 200 minus 400, −3.10 to −2.39). The [training work count](docs/roadmap.md#4-training-200-pairs-on-30000-images) fell by 48.57%.

With equal votes, those networks scored 88.03% and 84.64% respectively. Weighting helped all six networks. I selected the rule on validation before testing either population. The [full results](docs/roadmap.md#6-official-mnist-test) include every seed, paired differences, retry counts and the limits of the comparison.

### Subsequent validation

I let each neuron contribute evidence for all ten digits by fitting a multinomial naive Bayes classifier to its spike counts and those of the other excitatory neurons. I used the same six frozen networks and the same 5,000 calibration labels. I locked my choices before evaluating 5,000 new images from the training partition.

| Network | Previous purity vote | All digits, counts | Paired gain in points (95% interval) | Separate logistic regression |
|---|---:|---:|---:|---:|
| 400 pairs | 87.74% | **89.59%** | +1.85 (+1.50 to +2.19) | 90.01% |
| 200 pairs | 84.81% | **86.98%** | +2.17 (+1.77 to +2.57) | 88.03% |

The new count rule improved all six networks. Splitting spikes into two time windows showed no clear advantage over counts alone. I report the separate logistic regression as a supervised comparison using square roots of the same spike counts. Its 400-pair mean exceeded 90% by one correct decision across three seeds. [Scores, intervals and controls](docs/spike-information.md#fresh-validation) · [Chart](docs/mnist-timing.png)

### New initial weights and delays

I [trained six more networks from scratch](docs/mnist-initialization.md) with initialization seeds 304–306. For each size I matched the three original image orders and random input streams. I reused the same 5,000 validation images and kept the readouts fixed.

| Network | Previous purity vote | All digits, counts | Paired gain in points (95% interval) | Separate logistic regression |
|---|---:|---:|---:|---:|
| 400 pairs | 87.47% | **89.11%** | +1.65 (+1.29 to +2.01) | 89.92% |
| 200 pairs | 84.91% | **86.91%** | +2.01 (+1.63 to +2.39) | 87.81% |

The count rule improved every new network. Its mean fell 0.48 points with 400 pairs and 0.07 points with 200 relative to the original initializations. Across all six initializations per size I reached 89.35% and 86.95% respectively. [Per-network comparison](docs/mnist-initialization.png)

### Image order and training spikes

I kept initial weights and delays fixed for seeds 304–306. I trained 18 more networks and compared them with the six matched originals on the same 5,000 validation images. I kept the original random draws during evaluation.

| Network | Original | New order | New spikes | Both changed | Average across all four |
|---|---:|---:|---:|---:|---:|
| 400 pairs | 89.11% | 89.55% | 89.74% | 89.48% | **89.47%** |
| 200 pairs | 86.91% | 86.93% | 87.24% | 87.40% | **87.12%** |

I used the all-digit count rule throughout this table. It beat the purity vote in all 18 new runs. With 400 pairs, changing the order added 0.44 percentage points with the original input spikes and cost 0.26 points with the new spikes. Only one of the 12 larger networks reached 90%, at 90.08%. The separate logistic classifier averaged 90.27% with 400 pairs and 87.92% with 200. [Per-seed results and paired intervals](docs/mnist-streams.md) · [Chart](docs/mnist-streams.png)

### Validation before the official test

With the same three frozen 400-pair networks and 5,000 labels, I [weighted each neuron's vote by its selectivity](docs/roadmap.md#1-weighting-the-mnist-votes). On 5,000 additional validation images, mean accuracy increased from **87.83% to 88.51%**. The gain was positive in every seed.

In the earlier [30,000-image study](#extending-training-to-30000-images), the three 400-pair networks reached **87.71% mean validation accuracy** (95% interval 86.93% to 88.45%). I used power-law STDP, 5,000 calibration labels and equal votes. The same 5,000 evaluation images gave **87.33%** at 20,000 training images, when I first used them in this study.

- **Smaller networks.** In a separate [5,000-image growth pilot](#starting-with-100-excitatory-neurons), fixed networks with 200 excitatory cells scored 81.33% versus 80.37% with 400. Starting with 100 and growing to 133–136 reached 79.10%. Guided initialization gained 2.23 percentage points over random weights but only 0.07 points over [grouping spikes from uniformly sampled images](#recruitment-controls-at-5000-images).
- **Research direction.** I put larger runs of the coverage filter on hold. A [separate timing pilot](#when-should-the-network-grow) found no clear benefit from letting activity determine when to add neurons.
- **More training.** With the same 1,000 calibration labels and 1,000 validation images, mean accuracy rose from [63.97% at 1,000 training images](#learning-curve-through-5000-images) to [85.47% at 10,000](#extending-training-to-10000-images) and [86.80% at 20,000](#extending-training-to-20000-images).
- **More calibration labels.** At 20,000 images, I froze the networks and assigned neurons to digits using either 1,000 or 5,000 labels from the same training history. All three networks improved on every evaluation cohort. The table shows this comparison at 20,000 images.

| Evaluation cohort | Images | 1,000 labels | 5,000 labels | Paired gain in percentage points (95% interval) |
|---|---:|---:|---:|---:|
| [Main validation](#calibrating-the-frozen-models-with-5000-labels) | 1,000 | 86.80% | 88.47% | +1.67 (+0.90 to +2.47) |
| [Reused confirmation](#calibrating-the-frozen-models-with-5000-labels) | 1,000 | 85.93% | 86.80% | +0.87 (−0.03 to +1.77) |
| [Previously unused images](#checking-the-two-assignments-on-unused-images) | 5,000 | 86.40% | **87.33%** | **+0.93 (+0.53 to +1.32)** |

These are balanced samples from the MNIST training partition. The intervals reflect uncertainty over images for the three fixed networks and calibration sets. I used the official partition only for the [final LIF comparison](docs/roadmap.md#6-official-mnist-test). The [published 87% result](#power-law-stdp-on-conductance-lif-v2) used a different protocol.

The [optional frozen CPU kernel](#extending-training-to-20000-images) reduced inference time by a factor of 2.43 in a small Apple M2 comparison. A complete validation replay at 15,000 training images matched all 1.2 million spike counts. Training used the general kernel throughout.

### Plan for 30,000 training images

I tested whether 10,000 more images could raise mean accuracy from **87.33% to 90%** with the label budget and network size fixed. The primary comparison was the paired change from 20,000 to 30,000. I treated 25,000 as an intermediate measurement. The previously held-out 5,000 images became repeated validation. The [measured gain](#extending-training-to-30000-images) was 0.38 percentage points, with uncertainty spanning zero.

## Power-law STDP on conductance-LIF v2

The target is the 400-excitatory-cell experiment in [Diehl and Cook, 2015, sections 2.3–3](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2015.00099/full). Their 87.0% result used three passes over 60,000 training images, a pass over all training labels for neuron assignment, and ten presentations of the 10,000 test images. The pilot here is a **short training-only comparison**. It uses no test images, voltage features or supervised classifier.

### Learning rule

`PowerLawConfig` selects [equation 3 on page 4](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2015.00099/pdf). Each delayed input arrival increments its synapse's pre-trace by one. The trace decays exponentially between events. Only a postsynaptic spike updates the incoming weights.

```text
Δw = η (x_pre − x_target) (w_max − w)^μ
w  = clip(w + Δw, 0, w_max)
```

The starting values are η = 0.01, x_target = 0.4, μ = 0.2, w_max = 1 and a 20 ms trace decay. The [authors' demo](https://github.com/peter-u-diehl/stdp-mnist/blob/master/Diehl%26Cook_spiking_MNIST.py#L288-L296) declares these constants but implements [triplet updates](https://github.com/peter-u-diehl/stdp-mnist/blob/master/Diehl%26Cook_spiking_MNIST.py#L330-L335). Mapping its offset and exponent to equation 3 is an experimental choice. These values have not been verified as the hyperparameters behind 87%. At the upper bound the power factor vanishes, so the primary run also tracks saturation. `ReferenceConfig` still selects triplet learning and retains the historical checkpoint schema.

### Controlled comparison

The experiment uses raw MNIST pixel rates, 784 inputs, 400 excitatory and 400 inhibitory cells, a 0.5 ms input grid, eight integration substeps, a 350 ms presentation and 150 ms of rest. Within each seed, all networks start with identical weights normalized to a sum of 78 per excitatory neuron and identical delays. Adaptive thresholds and input history persist through rest. The primary power-law arm gets no further normalization. The fixed-weight control keeps threshold adaptation. Triplet STDP normalizes before each attempt.

Power-law determines the training retries for all three networks. A presentation with fewer than five excitatory spikes triggers a higher-intensity retry, with a ten-attempt limit. Control responses below five spikes are retained to preserve identical exposure. At evaluation each frozen network uses its own retry count with shared random draws keyed by seed, row and attempt. State resets between evaluation images. The input split seed is 20261214. Network seeds 301–303 share 1,000 training and 800 separate validation images.

Readout calibration uses nested balanced training subsets of 100, 500 and 1,000 labels. A neuron takes the label with its highest average spike count. Silent neurons remain unassigned. The class with the highest mean count over its assigned neurons wins. All-zero scores abstain and count as errors. The primary measure is power-law minus the fixed-weight control at 1,000 labels. Intervals use 5,000 digit-stratified paired image resamples, keeping all seeds together within each image. They condition on these trained networks.

### Reproduction

Run from the repository root with the [project dependencies](README.md#quickstart) installed. The reported run used Python 3.14.7, NumPy 2.4.4 and scikit-learn 1.8.0. The optional C11 backend uses float64 arithmetic, disables fast math and floating-point contraction, and preserves the internal v2 clock. It requires a local compiler on macOS or Linux. For a NumPy pilot, omit the build and unset `BRAIN_NATIVE_LIF`. The later label and holdout commands require the frozen C kernel. The separate `BRAIN_NATIVE_HEUN` setting applies only to the Izhikevich simulator.

```bash
python -m examples.build_lif
export BRAIN_NATIVE_LIF=1 BRAIN_DEVICE=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m examples.mnist_power_law plan --output results/lif-power
for seed in 301 302 303
do
  python -m examples.mnist_power_law run --output results/lif-power --seed "$seed"
done
python -m examples.mnist_power_law summarize --output results/lif-power
```

The plan pins the input arrays, row IDs, NumPy version, source snapshot and selected backend, including the native library hash when enabled. Each worker saves all three models together every 250 completed training images. Add `--resume` to an interrupted `run` command to continue from the last published group. Each complete readout cache can be reused. Summarization reloads the final checkpoints, checks cache hashes and recomputes predictions from the stored spikes. Inspect `summary.json` for the mean accuracy and paired differences and `seed_<n>/summary.json` for activity, assignments, weight statistics and retries.

The follow-up below repeats the source power-law training, compares its final state hash against the saved checkpoint and gives a fourth network the same input events and retries. The only intervention is normalization before every training attempt. This exploratory comparison was prompted by weight concentration in the first checkpoints. Using `--normalize-power` in a new plan would let the normalized network determine retries and could change exposure.

```bash
for seed in 301 302 303
do
  python -m examples.mnist_power_normalization run --source results/lif-power \
    --output results/lif-power-normalized --seed "$seed"
done
python -m examples.mnist_power_normalization summarize --source results/lif-power \
  --output results/lif-power-normalized
```

To check whether learning was too fast, I screened four lower rates using **training activity only**. After 250 training images with seed 301, 286 triplet neurons had fired at least once. Rates 0.002, 0.001, 0.0005 and 0.00025 recruited 250, 310, 328 and 347 neurons respectively. I chose the largest rate that recruited at least 90% as many cells as triplet, η = 0.001. The replay uses the original Poisson inputs and retry counts saved by the normalization experiment. It normalizes weights only at initialization.

```bash
python -m examples.mnist_power_rate --source results/lif-power \
  --normalized results/lif-power-normalized --seed 301 --screen
for seed in 301 302 303
do
  python -m examples.mnist_power_rate --source results/lif-power \
    --normalized results/lif-power-normalized --output results/lif-power-slow \
    --seed "$seed" --eta 0.001
done
```

Each replay writes a checkpoint, spike responses and `seed_<n>/summary.json`. Using `--power-eta 0.001` directly in a new `mnist_power_law plan` gives the lower rate control of retries. That is a separate experiment. The default remains 0.01 for reproducing the original comparison.

### Results on 800 validation images

The three workers completed 1,013, 1,019 and 1,019 training attempts respectively, including retries. The primary condition used η = 0.01 and applied normalization only at initialization. A neuron counts as active if it fired at least once during training, including rest. Accuracy is averaged across three networks on the same 800 validation rows.

| Condition | 100 labels | 500 labels | 1,000 labels | Active cells out of 400 |
|---|---:|---:|---:|---:|
| Fixed weights, adaptive thresholds | 25.13% | 36.46% | 39.08% | 400 |
| Triplet, normalization before each attempt | 45.71% | 51.96% | 54.54% | 393–396 |
| Power-law, η = 0.01 | 36.38% | 36.17% | 34.88% | 99–127 |
| Power-law, η = 0.01, repeated normalization | 38.38% | 37.17% | 37.17% | 62–65 |
| Power-law, η = 0.001, matched retries | 52.46% | 63.08% | **63.67%** | 399 |

At 1,000 labels, the original power-law rule at η = 0.01 scored **−4.21 percentage points** relative to the fixed-weight control (conditional 95% interval −6.58 to −1.88). Triplet gained **15.46 points** (+12.83 to +17.96). Triplet and the primary power-law arm differ in both the plasticity rule and the normalization schedule. Replaying all training events with normalization added to power-law reproduced the baseline state hashes and still left most neurons silent.

Reducing η tenfold raised accuracy by 28.79 points under identical input exposure. The three networks reached 62.50%, 64.50% and 64.00%, gaining **24.58 points** over fixed weights (+21.92 to +27.17) and **9.13 points** over triplet (+7.00 to +11.38). These follow-ups reuse the pilot validation images and are exploratory.

### Frozen evaluation on 1,000 additional images

The second evaluation keeps the three lower-rate models and both controls per seed frozen, including their assignments from 1,000 labels. It samples 100 images per digit from the MNIST training partition with seed 20261215. It excludes all 1,800 pilot rows, exact pixel matches to those rows and duplicates within the new cohort. Earlier unrelated studies may have seen some of these images. The command verifies the saved assignments against the original spike responses before scoring the new images.

```bash
python -m examples.mnist_power_validation --source results/lif-power \
  --rates results/lif-power-slow --output results/lif-power-validation --workers 3
```

| Frozen network | Seed 301 | Seed 302 | Seed 303 | Mean |
|---|---:|---:|---:|---:|
| Fixed weights, adaptive thresholds | 37.9% | 40.8% | 42.4% | 40.37% |
| Triplet, normalization before each attempt | 56.5% | 59.6% | 45.1% | 53.73% |
| Power-law, η = 0.001, matched retries | **62.9%** | **64.3%** | **64.7%** | **63.97%** |

Power-law gained **23.60 percentage points** over fixed weights (conditional 95% interval +21.40 to +25.87) and **10.23 points** over triplet (+8.30 to +12.20). The intervals cover uncertainty across images for these particular networks. The three seeds share the same 1,000 images. All 9,000 predictions were independently reconstructed from saved spike counts and fixed neuron assignments.

Digit accuracy for power-law ranged from 36.7% for 5 and 42.7% for 4 to 94.7% for 0 and 96.3% for 1. The most frequent error was predicting 9 for 4, in 69 of 300 presentations of 4 across the three seeds.

### Learning curve through 5,000 images

The three power-law networks at η = 0.001 continue directly from the states used for the 63.97% result above. I retain their weights, thresholds, traces and simulator time. The first 1,000 images used the matched retries from the original η = 0.01 experiment. For the next 4,000 images, each continued network requests a retry when it emits fewer than five excitatory spikes. I keep the training parameters unchanged, with no further weight normalization.

The extension uses 400 additional training images per digit, sampled with seed 20261216. All three networks see the same set in independently shuffled orders. Selection excludes the original 1,000 training rows, both validation cohorts (800 and 1,000 rows), exact pixel duplicates of those images and duplicates within the new block. The intermediate blocks follow the random order. Only the full 4,000-image extension is balanced by design.

At each checkpoint I freeze a copy, recompute neuron assignments using the original 1,000 labelled examples and evaluate the same second validation cohort with the same per-row Poisson draws. The 4,000 new labels are used only for stratified sampling and split checks. The primary comparison is the paired change from 1,000 to 5,000 training images. Intermediate checkpoints describe the trajectory. The fixed-weight and triplet controls stop at 1,000.

Run after the three-seed pilot, rate replay and frozen evaluation above, with the same backend. The training loop can also run in separate terminals, one per seed.

```bash
python -m examples.mnist_power_curve plan --source results/lif-power \
  --rates results/lif-power-slow --validation results/lif-power-validation \
  --output results/lif-curve
for seed in 301 302 303
do
  python -m examples.mnist_power_curve train --output results/lif-curve --seed "$seed"
done
python -m examples.mnist_power_curve_report score --output results/lif-curve --workers 3
python -m examples.mnist_power_curve_report summarize --output results/lif-curve
```

Add `--resume` to an interrupted training command. Use `score --completed 2000` with the same output directory to evaluate a single completed checkpoint across all seeds. The summary checks the saved responses and reconstructs the predictions. It includes per-digit accuracy, paired image bootstrap intervals and confusion matrices with true classes in rows and an extra column for abstentions.

| Training images | Seed 301 | Seed 302 | Seed 303 | Mean accuracy | Change from previous block |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 62.9% | 64.3% | 64.7% | 63.97% | — |
| 2,000 | 73.1% | 70.8% | 73.6% | 72.50% | +8.53 pp |
| 3,000 | 76.6% | 74.7% | 77.6% | 76.30% | +3.80 pp |
| 4,000 | 79.8% | 77.1% | 79.1% | 78.67% | +2.37 pp |
| 5,000 | 80.2% | 78.6% | 81.9% | **80.23%** | +1.57 pp |

The paired gain from 1,000 to 5,000 was **16.27 percentage points** (conditional 95% interval +14.57 to +18.03). Differences use unrounded scores. All three networks improved at every checkpoint. The final training attempt counts, including retries, were 5,174, 5,185 and 5,201. All 400 excitatory neurons in each network fired during the final block. Across the five checkpoints, an independent calculation from the stored spikes reproduced all 15,000 predictions.

Accuracy on digit 5 rose from 36.7% to 68.7%. Digit 4 improved from 42.7% to 60.7% and remained the hardest. At 5,000 images the networks predicted 9 for 4 on 73 occasions and 4 for 9 on 48, together accounting for 121 of 593 errors (20.4%). These are pooled decisions across three seeds on the same images. The 80.23% score measures validation accuracy on a reused cohort. A direct comparison with the published 87% requires the full training and test protocol.

### Extending training to 10,000 images

This run starts at the three saved 5,000-image checkpoints. Each network keeps its simulator clock and complete state, including adaptive thresholds, synaptic traces, weights and delays. The learning rate stays at 0.001. The new block contains 500 images per digit from the MNIST training partition (split seed 20261217). Selection excludes all previous training and validation rows in this study and exact pixel duplicates. Each seed shuffles the block independently. Each network still controls its own higher-intensity retries.

The primary comparison is the change from 5,000 to 10,000 training images on the same 1,000 validation rows. At every checkpoint the frozen model assigns neurons to digits using exactly the original 1,000 labelled training images. The starting checkpoint size and the calibration budget now differ. The scoring code derives the budget from the calibration IDs.

Run after the 5,000-image curve. The planner verifies the saved endpoint predictions against the spike cache, then writes a new directory. It leaves the original study unchanged. Use the same backend throughout.

```bash
python -m examples.mnist_power_extend --source results/lif-curve --output results/lif-10k
for seed in 301 302 303
do
  python -m examples.mnist_power_curve train --output results/lif-10k --seed "$seed"
done
python -m examples.mnist_power_curve_report score --output results/lif-10k --workers 3
python -m examples.mnist_power_curve_report summarize --output results/lif-10k
python -m examples.mnist_power_confirmation --source results/lif-curve \
  --extension results/lif-10k --output results/lif-confirmation --workers 3
```

The last command checks both endpoints on another 1,000 images, 100 per digit (split seed 20261218). It excludes the 10,000 training images, both earlier validation cohorts and pixel duplicates. Each endpoint reuses its own frozen neuron assignments. The new labels are used only for stratified sampling and scoring. Intervals use paired image resampling across the same three seeds. Neither evaluation uses the canonical test split.

| Training images | Seed 301 | Seed 302 | Seed 303 | Mean accuracy | 4 → 9 | 9 → 4 |
|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 80.2% | 78.6% | 81.9% | 80.23% | 73 | 48 |
| 6,000 | 82.8% | 80.6% | 82.8% | 82.07% | 58 | 39 |
| 7,000 | 84.0% | 81.5% | 86.1% | 83.87% | 51 | 32 |
| 8,000 | 85.1% | 81.9% | 84.4% | 83.80% | 50 | 33 |
| 9,000 | 86.3% | 82.5% | 85.3% | 84.70% | 54 | 39 |
| 10,000 | 86.2% | 83.7% | 86.5% | **85.47%** | 51 | 34 |

On the main validation cohort, doubling training from 5,000 to 10,000 images gained **5.23 percentage points** (conditional 95% interval +4.03 to +6.40). Gains use unrounded scores. Each confusion column counts errors across 300 decisions on 100 distinct images of that digit. Accuracy on 4 rose from 60.7% to 73.0%, and accuracy on 9 rose from 72.7% to 80.3%. Confusion between the two digits still accounts for 85 of the final 436 errors (19.5%).

On the **separate confirmation cohort**, mean accuracy rose from 79.63% to **85.37%**, a gain of **5.73 points** (+4.40 to +7.03). The three final accuracies were 85.4%, 83.9% and 86.8%. Confusions between 4 and 9 fell from 119 to 81. The direction of the gain was consistent in all three networks on both cohorts. These estimates are conditional on the trained networks and calibration set. The published 87% result uses a different training and test protocol.

The three networks used 10,223, 10,235 and 10,255 training attempts in total. The last 1,000 images required just 3, 5 and 3 extra attempts. All 400 excitatory neurons in each network fired during that block. About 45% of input weights were zero at the end, up from about 22.5% at 5,000. No weight reached the upper bound. An independent check of the raw MNIST data found 12,800 distinct row IDs and pixel vectors across training, the two validation cohorts and the new confirmation cohort.

The confirmation sample is drawn after the extension plan is created. Its IDs are stored in the separate confirmation directory. If reusing that sample for future validation, exclude those IDs and their pixel duplicates from later training blocks. The extension planner automatically excludes the rows recorded in its parent training plan only.

### Extending training to 20,000 images

The three models resume at 10,000 images with their full state and the same learning rate of 0.001. The next block contains 1,000 images per digit (split seed 20261219). The planner reserves the separate confirmation cohort before selecting new training images. An independent comparison with the raw MNIST training partition verified that all 22,800 IDs and pixel vectors are distinct across training, the pilot validation set and the two evaluation cohorts.

Each network saves its state every 1,000 images. Only the 15,000 and 20,000 checkpoints run the primary evaluation. Each evaluation uses the original 1,000 calibration labels and the same 1,000 validation images. This schedule requires 4,000 frozen image evaluations per network, down from 20,000 for scoring all ten checkpoints, excluding retries and verification. The primary comparison is the paired change from 10,000 to 20,000 images.

Run after the 10,000-image study and its confirmation, with the same C backend and environment. The optional frozen kernel uses double precision, skips plasticity traces and keeps a circular buffer for delayed inputs. It leaves training unchanged. Add `--resume` to an interrupted training command. Use `--completed 15000` or `--completed 20000` with `score` to evaluate just one milestone as soon as all three states are saved.

```bash
python -m examples.lif_frozen
for seed in 301 302 303
do
  python -m examples.mnist_power_fast check --output results/lif-10k --seed "$seed"
done
python -m examples.mnist_power_batch plan --source results/lif-10k \
  --confirmation results/lif-confirmation --output results/lif-20k
for seed in 301 302 303
do
  python -m examples.mnist_power_batch train --output results/lif-20k --seed "$seed"
done
python -m examples.mnist_power_fast score --output results/lif-20k --workers 3
python -m examples.mnist_power_curve_report summarize --output results/lif-20k
```

On the M2, the preflight used 24 validation images per network, prioritizing retries. Each pass included 72 network–image pairs and 15 extra presentations. After warm-up, the general C and frozen C kernels ran in A/B/B/A order on the same inputs. Across networks, the sum of median thread CPU times fell from **4.51 s to 1.86 s** (2.43×). Elapsed times fell from 4.61 s to 1.90 s (2.42×). Spike counts, mean voltages and attempts matched exactly, and model hashes were unchanged. This measures inference on a small sample. It does not measure total training time.

The accelerated scorer checks the first image and the image with the most attempts in each split against the general kernel before publishing a new response cache. The standard scorer then recomputes assignments and predictions. A separate replay of all 1,000 validation rows on each 15,000-image model with the general C kernel matched all 1,200,000 spike counts and the attempt counts for all 3,000 predictions (3,002 presentations). To skip the optimized kernel, omit the frozen build and preflight and use `examples.mnist_power_curve_report score` in a fresh run.

| Training images | Seed 301 | Seed 302 | Seed 303 | Mean accuracy | 4 → 9 | 9 → 4 |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 86.2% | 83.7% | 86.5% | 85.47% | 51 | 34 |
| 15,000 | 86.0% | 85.6% | 86.8% | 86.13% | 38 | 44 |
| 20,000 | 87.5% | 85.9% | 87.0% | **86.80%** | 38 | 42 |

On the main validation cohort the three networks gained 1.3, 2.2 and 0.5 percentage points from 10,000 to 20,000. The mean gain was **1.33 points** (conditional paired 95% interval +0.17 to +2.47). The last 5,000 images alone gained 0.67 points (−0.23 to +1.53). Two networks reached 87%, while the mean remained 0.20 points below that reference. The paper's test protocol differs from this training-only validation.

On the **reused confirmation cohort**, the three final scores were 85.2%, 86.1% and 86.5%. The mean went from 85.37% to **85.93%**, a gain of **0.57 points** from unrounded scores (−0.50 to +1.67). Only seed 302 improved here. The intervals condition on the trained networks and calibration images. The evidence for a gain is weaker on this cohort. Confusions between 4 and 9 fell from 85 to 80 on the main cohort and rose from 81 to 96 on the confirmation cohort, each out of 600 decisions on these two digits.

The new training block required 22, 18 and 18 retries. All 400 excitatory neurons in each network fired during the final 1,000 images. Across the three networks, the share of zero input weights rose from 45.25% to 68.70%. At the end, 969 of 940,800 input weights had reached the upper bound (0.10%).

To render the first four rows of the [README preview](README.md#mnist-preview), run `python docs/mnist_preview.py` from the repository root after completing these steps. For each digit, the figure selects the assigned neuron with the most spikes on that digit's calibration images at 1,000 examples in seed 301. Each panel maps 784 incoming weights to a 28 × 28 grid on a common scale from 0 to 1.

For a secondary check at 20,000, reuse the confirmation sample from the 10,000-image study. Reconstruct it from the **parent** plan and verify the original IDs before evaluation. No new label enters calibration. The following reproduces the comparison with the frozen kernel.

```python
from pathlib import Path
import numpy as np
from examples import lif_frozen, mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_paper_fresh_evaluation import class_predictions
from examples.mnist_power_confirmation import cohort
from examples.mnist_power_curve_report import score_checkpoint
from examples.mnist_replication_summary import paired_effect

root, saved = Path("results/lif-20k"), Path("results/lif-confirmation")
plan, data, digest = curve.load_plan(root)
_, parent, previous = curve.load_plan(Path("results/lif-10k"))
manifest, baseline = (pilot.read(saved / name) for name in ("plan.json", "summary.json"))
assert plan["parent_sha256"] == previous == manifest["extension"]
assert plan["confirmation_sha256"] == pilot.sha(saved / "plan.json") == baseline["plan_sha256"]
x, y, ids = cohort(parent, per_class=manifest["per_class"], split_seed=manifest["split_seed"])
np.testing.assert_array_equal(ids, manifest["ids"])
assert np.isin(ids, data["excluded_ids"]).all() and plan["seeds"] == manifest["seeds"]
pred = []
for seed in plan["seeds"]:
    row = score_checkpoint(root, plan, data, digest, seed, 20000, verify=True)
    model, _ = curve.restore(root, plan, digest, seed, 20000)
    spikes, _, _ = lif_frozen.frozen_responses(model, x, ids, seed=seed + 100000)
    pred.append(class_predictions(spikes, row["results"]["budgets"]["1000"]["assignments"]))
hits = np.asarray(pred) == y
print(hits.mean(), hits.mean(axis=1))
print(paired_effect(hits.astype(int) - (np.asarray(baseline["predictions"][-1]) == y), y))
```

### Calibrating the frozen models with 5,000 labels

This comparison holds each 20,000-image model fixed and varies only the training labels used for neuron assignment. The smaller set contains the original 100 images per digit. The larger one includes the entire next block of 400 training images per digit from the first curve. This gives 500 examples per digit without taking any rows from validation, confirmation or the canonical test split.

Run after the 20,000-image study with the frozen C kernel built. The command checks the three study plans, reloads the original calibration and validation spikes, and measures the 4,000 additional calibration images using the **20,000-image weights**. It reconstructs the reserved confirmation sample from the 10,000-image plan. Both budgets share the same spike counts on every common image. The original assignments and primary predictions must reproduce exactly.

```bash
python -m examples.mnist_power_labels \
  --first results/lif-curve --second results/lif-10k --current results/lif-20k \
  --confirmation results/lif-confirmation --output results/lif-labels --workers 3
```

The output directory contains a plan, one response cache per network and `summary.json`. Rerunning the command verifies the saved results. The primary comparison is the difference in validation accuracy between the two budgets. Both 1,000-image evaluation cohorts have been used before. Paired 95% intervals resample images within digits, keeping the three networks together. They condition on these networks and the selected calibration images.

| Cohort | Labels | Seed 301 | Seed 302 | Seed 303 | Mean | 4 → 9 | 9 → 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 1,000 | 87.5% | 85.9% | 87.0% | 86.80% | 38 | 42 |
| Validation | 5,000 | 88.7% | 88.4% | 88.3% | **88.47%** | 35 | 31 |
| Confirmation | 1,000 | 85.2% | 86.1% | 86.5% | 85.93% | 40 | 56 |
| Confirmation | 5,000 | 86.5% | 86.6% | 87.3% | **86.80%** | 43 | 40 |

Assignments changed for 33, 33 and 36 of the 400 neurons in the three networks. Validation gained **1.67 percentage points** (+0.90 to +2.47). Of 3,000 decisions, 88 errors became correct and 38 correct answers became errors. Confirmation gained **0.87 points** (−0.03 to +1.77), with 90 errors corrected and 64 introduced. Each network improved on both cohorts. The confirmation interval includes zero. A separate calculation reproduced all assignments, predictions and intervals from cached spikes, and the original confirmation spikes and attempts matched exactly.

### Checking the two assignments on unused images

The two means with 5,000 labels fell on opposite sides of 87%, so I added a follow-up check. Before seeing any predictions for this check, I fixed a sample of 5,000 different images from the training partition (500 per digit, split seed 20261220). Sampling excludes all 22,800 rows already used by the power-law study and their pixel duplicates. This check uses the two previously saved assignments. Both share the same frozen response for each image and network.

```bash
python -m examples.mnist_power_holdout --current results/lif-20k \
  --labels results/lif-labels --output results/lif-labels/holdout --workers 3
```

The new IDs are in `results/lif-labels/holdout/plan.json`. Keep them and their pixel duplicates out of future training blocks when using this cohort for validation. The 20,000-image plan predates this check and does not include these additional exclusions.

| Calibration labels | Seed 301 | Seed 302 | Seed 303 | Mean accuracy | Conditional 95% interval |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 86.90% | 86.40% | 85.90% | 86.40% | 85.66% to 87.14% |
| 5,000 | 87.68% | 87.58% | 86.72% | **87.33%** | 86.57% to 88.07% |

The paired gain was **0.93 percentage points** (+0.53 to +1.32). Across 15,000 decisions on 5,000 images, the expanded calibration corrected 467 errors and introduced 328. Confusions of 9 with 4 fell from 205 to 132, while confusions of 4 with 9 fell from 203 to 199. Each direction has 1,500 decisions. An independent replay checked all 27,800 IDs and pixel vectors for uniqueness and reproduced the 30,000 predictions across both budgets.

The gain is positive throughout the paired interval. The 87.33% point estimate exceeds 87%, but its own interval includes 87%. The intervals account for shared images across networks and condition on the trained models and calibration set. I drew all images for this experiment from the training partition.

The holdout summary stores predictions for both budgets, the interval for the gain and the accuracy interval for 5,000 labels. To reproduce the accuracy intervals for both budgets from the saved predictions, run the following from the repository root.

```python
from pathlib import Path
import numpy as np
from examples import mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_power_confirmation import cohort
from examples.mnist_replication_summary import paired_effect

root = Path("results/lif-labels/holdout")
plan, result = (pilot.read(root / name) for name in ("plan.json", "summary.json"))
_, data, digest = curve.load_plan(Path("results/lif-20k"))
assert digest == plan["current_sha256"] and pilot.sha(root / "plan.json") == result["plan_sha256"]
_, y, ids = cohort(data, per_class=plan["per_class"], split_seed=plan["split_seed"])
np.testing.assert_array_equal(ids, plan["ids"])
for budget, pred in zip(result["budgets"], result["predictions"]):
    correct = np.asarray(pred) == y
    print(budget, 100 * correct.mean(), paired_effect(correct, y)["conditional_image_bootstrap_95_pp"])
```

### Extending training to 30,000 images

Start from the [5,000-label comparison](#calibrating-the-frozen-models-with-5000-labels) and its [5,000-image evaluation](#checking-the-two-assignments-on-unused-images). The original 20,000-image plan predates both. The continuation planner checks their provenance and reconstructs the baseline predictions from stored spikes. It uses the original 1,000 calibration rows followed by the additional 4,000 in their saved order. At each evaluation the scorer assigns neurons again using responses from that checkpoint. The validation rows and per-image Poisson seeds stay fixed.

The planner excludes all 27,800 previously used rows and their exact pixel duplicates before sampling 1,000 new training images per digit (split seed 20261221). An independent replay against the raw MNIST training partition confirmed that all 37,800 row IDs and pixel vectors are distinct. Seeds 301, 302 and 303 resume with the complete network state, 400 excitatory and 400 inhibitory cells, η = 0.001 and the same retry rule.

Run with the same environment and compiled libraries used for the parent study. Training saves the full state every 1,000 images. Add `--resume` to an interrupted training command. To score one milestone while training continues, use `--completed 25000` or `--completed 30000` once all three checkpoints exist.

```bash
python -m examples.mnist_power_continue --first results/lif-curve \
  --source results/lif-20k --labels results/lif-labels \
  --holdout results/lif-labels/holdout --output results/lif-30k
for seed in 301 302 303
do
  python -m examples.mnist_power_batch train --seed "$seed" --output results/lif-30k
done
python -m examples.mnist_power_fast score --output results/lif-30k --workers 3
python -m examples.mnist_power_curve_report summarize --output results/lif-30k
python docs/mnist_preview.py --continued results/lif-30k
```

The final command renders the same ten neurons at five stages, including the 30,000-image checkpoint. The maps show input weights. Classification uses only the spike counts.

| Training images | Seed 301 | Seed 302 | Seed 303 | Mean accuracy | 4 → 9 | 9 → 4 |
|---|---:|---:|---:|---:|---:|---:|
| 20,000 | 87.68% | 87.58% | 86.72% | 87.33% | 199 | 132 |
| 25,000 | 87.52% | 87.30% | 87.34% | 87.39% | 182 | 148 |
| 30,000 | 88.48% | 87.20% | 87.44% | **87.71%** | 158 | 156 |

The primary gain was **0.38 percentage points** (paired 95% interval −0.03 to +0.77). Seed 301 gained 0.80 points, 302 lost 0.38 and 303 gained 0.72. The mean fell 2.29 points short of 90%. The intermediate change from 20,000 to 25,000 was +0.06 points (−0.32 to +0.43). Intervals use 5,000 digit-stratified image resamples, keeping all three networks together per image. They condition on the trained networks and calibration sample.

Of the 15,000 decisions at 30,000 images, 496 corrected previous errors and 439 introduced new ones. Confusions between 4 and 9 fell from 331 to 314 out of 3,000 decisions on these digits. Accuracy on 4 rose from 81.20% to 83.93%, while accuracy on 9 fell from 79.93% to 78.33%. The weakest digit was 8, unchanged at 77.20%.

Across the additional 10,000 training images the three networks required 7, 11 and 9 retries. Every excitatory neuron fired during each 1,000-image block. I checked this by comparing its last spike time at the checkpoint with the simulator time at the previous checkpoint. Of 940,800 input weights, 15,084 (1.60%) reached the upper bound by 30,000, up from 969 (0.10%) at 20,000. The fraction at zero rose from 68.70% to 73.47%.

### Starting with 100 excitatory neurons

Can a small network use its spike activity to decide when to grow? I started this pilot with 100 excitatory cells and 100 paired inhibitory cells. I extended the conductance-LIF v2 benchmark with an experimental recruitment rule. The [literature review](docs/mnist-recruitment-literature.md) compares it with earlier work on spike-triggered growth and initialization from examples. The Izhikevich simulator in `src/` has a separate growth controller. The results here concern LIF only.

All five conditions start from scratch at η = 0.001. They use the [5,000-image split](#learning-curve-through-5000-images), the same image orders, the same per-attempt input draws and matching initial columns of weights and delays. Each network controls its own retries from image one. This matters because the earlier 80.23% run replayed another model's retries for its first 1,000 images. I trained a new fixed 400-pair control. The original 1,000 labels assign neurons to digits after training. The same 1,000 separate validation images are reused across three seeds.

**Recruitment.** My rule counts presynaptic spikes on the first attempt for each image. It keeps the unit-length count vector if no excitatory cell fired or if every firing cell's input weights have cosine similarity below 0.60 with that vector. After each of the first four blocks of 1,000 images, the rule selects the candidate with the most neighbors at cosine similarity ≥ 0.65. It removes that group and repeats, stopping when fewer than three examples support the next group, 25 pairs have been added or the network reaches 200 pairs. The candidate buffer resets between blocks. Neither the decision nor the initialization uses digit labels.

Each group supplies one new input column. I mix 35% of its mean pattern with 65% of a random column, matching their weight sums before mixing and clipping to the synaptic bound. A new cell starts with the median adaptive threshold of the existing population. Previously learned weights, traces, electrical state, delays and the simulator clock carry over. The random control follows the exact same birth schedule, thresholds and delays, using the random column alone. Comparing those two conditions isolates the effect of initializing from spike patterns under this schedule.

**Results.** Guided recruitment added 33, 34 and 36 pairs for seeds 301, 302 and 303. All three added 25 after the first block. The subsequent additions were 2, 5, 1 for seed 301, 2, 7, 0 for seed 302 and 3, 5, 3 for seed 303. Each pair consists of one excitatory cell and one inhibitory cell.

| Network | Final pairs | Seed 301 | Seed 302 | Seed 303 | Mean accuracy | Mean sum of pairs over training attempts |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 100 | 100 | 77.8% | 74.7% | 77.7% | 76.73% | 560,367 |
| Spike-guided growth | 133–136 | 78.4% | 78.3% | 80.6% | **79.10%** | 668,420 |
| Random growth | 133–136 | 78.1% | 76.4% | 76.1% | 76.87% | 689,545 |
| Fixed 200 | 200 | 80.9% | 81.7% | 81.4% | **81.33%** | 1,067,933 |
| Fixed 400 | 400 | 80.7% | 78.5% | 81.9% | 80.37% | 2,096,400 |

![Validation accuracy and number of pairs simulated, with the input weights of the first ten recruited cells at birth and after training.](docs/mnist-growth.png)

Fixed 200 scored **0.97 percentage points above fixed 400** on average (paired 95% interval −0.40 to +2.30). Two seeds improved and one declined. In the [longer run](docs/roadmap.md#4-training-200-pairs-on-30000-images), 200 pairs fell 3.15 points behind 400 on validation. The two studies used different calibration and validation samples. Guided growth finished 1.27 points below fixed 400 (−2.87 to +0.30).

The last column counts the E/I pairs present for each training attempt, including retries, then sums over attempts and averages over seeds. Relative to fixed 400, this count fell by 49.1% with fixed 200 and 68.1% with guided growth. The latter averaged 123.9 pairs over the 5,000 distinct inputs. The count excludes the cost of collecting and grouping patterns, initializing weights and allocating the temporary 400-column bank. It cannot establish a saving in runtime, peak memory or energy.

Guided initialization gained **2.23 percentage points** over matched random growth (paired 95% interval +0.83 to +3.63). All three seeds improved. The difference was +2.37 points against fixed 100 (+1.10 to +3.70) and −2.23 points against fixed 200 (−3.60 to −0.83). The intervals resample validation images within digits, keeping the three decisions per image together. They account for image sampling conditional on these models and calibration data. The pilot has only three seeds and reuses validation images.

All 103 recruited excitatory cells across the guided networks fired during validation, compared with 87 of 103 for random growth. Counting only the original cells' votes reduced guided accuracy to 75.67%. This diagnostic keeps the entire circuit active during inference. It measures the new cells' contribution to the vote, including the effects of competition during training and inference. Confusions between 4 and 9 fell from 154 with fixed 100 to 126 with guided growth across 600 decisions on these digits. Digit 4 remained the weakest at 60.0%.

**Follow-up.** The first window retained 86.6% of inputs and accounted for 75 of 103 births across seeds. The [recruitment controls](#recruitment-controls-at-5000-images) test whether selecting poorly represented inputs helped beyond initialization from ordinary training examples.

**Reproduction.** Start with the plan and data from `mnist_power_curve plan` and the same backend. The frozen CPU kernel is required for scoring. Complete the guided arm before its random control. Interrupted training can resume with `--resume` at a block boundary.

```bash
python -m examples.lif_frozen
for seed in 301 302 303
do
  for arm in fixed100 fixed200 fixed400 guided random
  do
    python -m examples.mnist_growth --source results/lif-curve \
      --output results/lif-growth --seed "$seed" --arm "$arm"
    python -m examples.mnist_growth_score --source results/lif-curve \
      --output results/lif-growth --seed "$seed" --arm "$arm"
  done
done
python -m examples.mnist_growth_score --source results/lif-curve --output results/lif-growth
python docs/mnist_growth_preview.py --root results/lif-growth
```

### Recruitment controls at 5,000 images

The [literature review](docs/mnist-recruitment-literature.md) identified a simpler explanation for the gain over random weights. Initializing a neuron from ordinary MNIST examples might already help it learn. To test this, I varied the selection rule while keeping the original recruitment schedule.

**Primary comparison.** For each seed and each block, I drew as many examples uniformly without replacement as the guided rule retained. I reconstructed their first-attempt spike counts from the original random seeds and grouped them in training order with the same cosine threshold and minimum support. The guided and uniform variants differ in which inputs are eligible for grouping. Before training the controls, I chose to pursue the coverage filter only if it gained at least one percentage point on average, improved all three seeds and had a positive lower bound on the paired 95% image interval. This was an exploratory decision rule on a reused validation cohort.

**Other controls.** I used the same uniform draw for two more controls. In one, I grouped normalized raw pixel vectors. In the other, I used one raw training image per new pair in draw order. The latter adapts [Cachi et al.'s sample-based initialization](https://pmc.ncbi.nlm.nih.gov/articles/PMC7274752/) to a growing network and my 35% mixture. Only the choice of initial weights changes. Learning and classification always use spikes. All growing variants branch from the same 100-pair checkpoint after the first 1,000 training images, before the first birth. They share the guided birth counts, thresholds at birth, random columns and delays. Each network controls its own subsequent retries. The uniform controls have access to the guided schedule and pool sizes, so this experiment cannot establish the value of the schedule.

I also trained fixed 134-pair networks and fixed networks matching each guided final size (133, 134, 136). Both started from the original random bank and saw all 5,000 images. I reused the same 134-pair network for seed 302 in both comparisons.

**Decision.** The filter missed all three criteria. Compared with grouping spike counts from uniformly sampled inputs, guided selection corrected 197 mistakes and introduced 195 across 3,000 decisions on the same 1,000 images. The net gain was **0.07 percentage points** (paired 95% interval −1.23 to +1.40). The individual changes were −0.3, +1.4 and −0.9 points. I stopped testing the filter at this point. The data are too imprecise to conclude that the methods are equivalent.

| Condition | Seed 301 | Seed 302 | Seed 303 | Mean accuracy | Guided minus control in points (95% interval) |
|---|---:|---:|---:|---:|---:|
| Guided spike groups | 78.4% | 78.3% | 80.6% | **79.10%** | — |
| Uniform sample, spike groups | 78.7% | 76.9% | 81.5% | **79.03%** | +0.07 (−1.23 to +1.40) |
| Uniform sample, pixel groups | 80.2% | 78.3% | 80.6% | 79.70% | −0.60 (−1.90 to +0.73) |
| One random image per pair | 77.5% | 77.1% | 79.1% | 77.90% | +1.20 (−0.20 to +2.57) |
| Random weights | 78.1% | 76.4% | 76.1% | 76.87% | +2.23 (+0.83 to +3.63) |
| Fixed at 133, 134, 136 pairs | 80.3% | 78.1% | 79.5% | 79.30% | −0.20 (−1.63 to +1.27) |
| Fixed at 134 pairs | 79.4% | 78.1% | 78.3% | 78.60% | +0.50 (−0.97 to +1.97) |

![Mean validation accuracy and paired differences for the recruitment controls, with matched examples of input spike patterns selected at the first growth step.](docs/mnist-controls.png)

**Initialization.** Uniform spike groups gained 2.17 points over random weights (+0.73 to +3.53). All 103 newborn excitatory cells responded during validation with each of the four example-based initializers, compared with 87 for random weights. Both grouping controls filled all 103 slots without falling back to individual inputs. Initializing from examples explains much of the observed gain under this schedule.

Grouping pixels gained 0.67 points over grouping spikes from the same images (−0.53 to +1.97). Compared with using a single random image per pair, grouping pixels gained **1.80 points** (+0.47 to +3.10), with gains of 2.7, 1.2 and 1.5 points across seeds. Grouping changes both which examples contribute and how their values are averaged. These secondary comparisons are exploratory, with no adjustment for multiple comparisons.

**Growth and cost.** Starting at the final size gave 79.30% versus 79.10% with guided growth. The guided networks averaged 403 retries versus 464 for the fixed networks. Summing the pairs present on each training attempt gave 668,420 versus 733,978 per seed, a reduction of 8.9%. This count excludes the work of selecting and grouping examples. Runtime and energy savings remain unmeasured.

**What might explain the small difference?** After scoring, I compared the first 25 newborns per seed. I removed the shared random component from their input weights at birth, verified that no weights had clipped, and normalized each pattern to unit length. Within each seed, I matched guided and uniform prototypes one to one to maximize total cosine similarity. The median similarity was 0.963 and 50 of 75 matches reached 0.90. The plot shows the first ten guided prototypes for seed 301 and their matches. This diagnostic deliberately reorders the second row to find similar patterns. It cannot establish why the networks made particular decisions.

**Reproduction.** Run after [the growth pilot](#starting-with-100-excitatory-neurons) using the same environment. Each uniform draw uses a permutation seeded with the network seed, the block's zero-based start and 912. If too few groups qualify, the code fills missing slots with single inputs from the draw and records the count. The original pilot files remain unchanged.

```bash
for seed in 301 302 303
do
  for arm in groups pixels single fixed134 matched
  do
    python -m examples.mnist_growth_controls --source results/lif-curve \
      --pilot results/lif-growth --output results/lif-controls --seed "$seed" --arm "$arm"
    python -m examples.mnist_growth_controls_score --source results/lif-curve \
      --pilot results/lif-growth --output results/lif-controls --seed "$seed" --arm "$arm"
  done
done
python -m examples.mnist_growth_controls_score --source results/lif-curve \
  --pilot results/lif-growth --output results/lif-controls
python docs/mnist_controls_preview.py --root results/lif-controls --pilot results/lif-growth
```

Add `--resume` to an interrupted training command. The report reloads the training states and spike caches, verifies the schedules and paired sample positions, and reconstructs the assignments and predictions. The paired intervals use 5,000 digit-stratified image resamples, keeping all three seeds together per image. They condition on these networks and calibration examples.

### When should the network grow?

I [tested the timing of growth](docs/roadmap.md#5-growing-as-new-digits-appear) on three streams that introduced digits 5–9 at different times. I compared adding 20 pairs when a group of recurring inputs was poorly represented with adding the same pairs after 900 inputs. I also trained fixed networks of 100 and 120 pairs and ran the detector on streams with no new classes.

The detector responded to two of three changes. It never fired in the 27 control windows. On seed 701, a deadline forced the addition after both evaluation points. At 100 and 300 new examples, adaptive growth averaged **45.33%** on new digits against **45.44%** for the preset schedule. This missed my threshold of a two-point gain with improvement on every seed. The two schedules coincided on one seed.

I am keeping preset growth as the reference. The [full results](docs/roadmap.md#results-on-the-changing-stream) cover adaptation, retention, workload and the limitations of this pilot. The [literature review](docs/mnist-recruitment-literature.md#closest-precedents) explains which parts of the approach have precedents.

### Native runtime check

In a short NumPy/C/C/NumPy check with seed 301 and the first five training images, median time for power-law training fell from 1.56 to 0.25 seconds (6.2×). Frozen evaluation of the same images fell from 1.14 to 0.20 seconds (5.8×). Each training image had one presentation and rest. Both rules reproduced the NumPy training state hashes, spike counts, voltage features and inference attempt counts exactly on this host. Timing includes Poisson generation. Different math libraries can round elementary functions differently. The short check does not establish a speedup or trajectory equivalence for long runs.

## December MNIST protocol

The following Izhikevich experiments and historical runs use different protocols. In particular, the batch in `results/20260911-190006` predates the independent-image evaluation patch.

As of 2026-12-12, `examples.mnist_benchmark` uses arrival-timed feedforward pair STDP, E→I weight 64, and a labelled ridge readout. The simulator's general plasticity rules are unchanged. The earlier studies below retain their original settings and scores.

**Data isolation.** Diagnosis sweeps and the paired learning study sample only from the first 60,000 MNIST rows. Both fit intensity equalization on their selected training images. The old diagnostic subset contained 200 of the 500 images in the original seed-42 test cohort. The full benchmark now skips those first 50 shuffled canonical test images per digit and uses the next 50. The training sample and its order stay unchanged. This excludes the known earlier subset without claiming that every historical use has been audited. Explicit archived replays preserve the old split and decoder.

**Circuit and timing.** On the first 20 seed-42 presentations under the old emission rule (200 ms stimulus, 50 ms rest), E→I weight 8 yielded 4,711 excitatory spikes and zero inhibitory spikes. At 64 the counts were 433 and 432. The new default enables competition. Its effect on accuracy still needs a controlled comparison. In the 64 condition, 58.3% of candidate potentiation events used a latest emission that was still in transit. `pair_arrival` tracks emissions by source and delay, pairs both potentiation and depression at delivery, and retains the original rule's time window, simultaneous-event behavior, update order and clipping. The arrival history advances through rest with learning off. The paired study saves it alongside the training cursor and checks topology and timing on resume. The low-level `present_sample` helper still supports emission timing for older single-image callers.

**Frozen-network replay.** September WTA64 replication, seeds 201–203, shared 1,000 training rows, 100 labels and 800 reused validation rows. The original template predictions were reproduced for all nine networks. Centering subtracts each image's mean excitatory voltage before fitting class templates and before scoring queries. The ridge search tests seven feature-weight pairs and seven penalties in stratified five-fold CV repeated three times. It fits each scaler inside the corresponding training fold and refits the selected model on the available labels. The grid includes spike-only and voltage-only candidates.

| Classifier | Initial | Normalization only | Emission STDP + normalization |
|---|---:|---:|---:|
| Original 70/30 template | 52.71% | 51.58% | 51.42% |
| Centered 70/30 template | 58.71% | 60.17% | 59.25% |
| Ridge with train-only selection | 69.42% | 70.71% | 69.88% |

The 18.46-point gain on the STDP networks came entirely from the readout. Mean accuracy on those same rows using class templates of equalized pixels was 73.13%. These exploratory results do not estimate canonical test accuracy.

### Paired arrival and emission check

Two new splits used disjoint canonical training row IDs. Each split contained 100 images for one epoch of unsupervised training, 50 balanced labels drawn from them, and 100 additional validation images. Network seeds 301–303 shared the same rows within a split. The four conditions used matched initialization. The three trained conditions shared the shuffled presentations, noise schedule, adaptive thresholds, normalization and E→I weight 64. Each presentation used 100 ms of stimulation and 25 ms of rest. Frozen inference used 50 ms. Every trained network recruited inhibitory neurons.

| Condition | A, spike ridge | B, spike ridge | A, selected ridge | B, selected ridge |
|---|---:|---:|---:|---:|
| Initial | 38.00% | 37.33% | 66.33% | 59.33% |
| Normalization only | 34.67% | 34.33% | 67.33% | 60.00% |
| Emission STDP + normalization | 34.67% | 33.33% | 68.00% | 59.67% |
| Arrival STDP + normalization | 36.33% | 32.33% | 68.00% | 59.00% |

The primary decoder was a standardized spike-only ridge with alpha 1. Arrival STDP minus normalization alone was **+1.67 pp** on A (95% interval −1.00 to +4.33) and **−2.00 pp** on B (−5.33 to +1.33). Arrival minus emission was +1.67 pp on A and −1.00 pp on B. Intervals use 5,000 digit-stratified paired image resamples, keeping all seeds together for each image. They are conditional on these seeds and datasets. Neither split establishes a positive STDP effect. Pixel templates scored 71% and 59% respectively. The selected ridge results are secondary. No canonical test images were classified.

The December runs used Python 3.14.7, NumPy 2.4.4, scikit-learn 1.8.0 and PyTorch 2.12.0. Follow the [setup instructions](README.md#quickstart) and use new output directories. To resume an interrupted split, repeat its command with `--resume` and the same environment.

```bash
export BRAIN_DEVICE=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
run_mnist_timing_check() {
  python -m examples.mnist_learning_check --compare-pair-timing --tune-readout \
    --train-per-class 10 --readout-per-class 5 --validation-per-class 10 \
    --train-steps 100 --inference-steps 50 --rest-steps 25 \
    --learning-rule pair_arrival --exc-to-inh-weight 64 --seeds 301 302 303 "$@"
}
run_mnist_timing_check --output results/split-a --split-seed 20261212
python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("results/split-a/summary.json").read_text())["dataset"]
Path("results/split-a/exclusions.json").write_text(json.dumps(sorted(data["train_ids"] + data["validation_ids"])))
PY
run_mnist_timing_check --output results/split-b --split-seed 20261213 \
  --exclude-rows results/split-a/exclusions.json
```

### Reading a paired study

Each split writes a separate `summary.json`. Check `complete` and `source_unchanged` before comparing results. Accuracy fields are fractions, while fields ending in `_pp` use percentage points.

| Field or file | What to check |
|---|---|
| `signature` and `dataset` | Seeds, settings, dependency versions, source hashes and row IDs. The readout IDs must be a subset of the training IDs. |
| `results[].training_cortical_spikes` | Excitatory and inhibitory counts include rest. Zero inhibitory spikes in a trained condition indicate that competition was inactive. |
| `results[].decoders.ridge_cv.selected` | Spike weight, voltage weight and ridge penalty chosen using training labels. Requires `--tune-readout`. |
| `timing_comparison.paired_effects` | Per-seed differences, mean gains and conditional 95% intervals for the three timing contrasts. Requires `--compare-pair-timing`. |
| `seed_<n>/<condition>/responses.npz` | Frozen readout and validation responses with labels and excitatory neuron IDs. |
| `seed_<n>/<condition>/checkpoints/` | Network state and training progress, including arrival history for the arrival-timed arm. |

In this comparison, `stdp_normalized` uses arrival timing and `emission_normalized` uses the older emission rule. The `normalization_only` control keeps threshold adaptation and normalization. The `initial` control has seen no training images.

### CPU kernels and frozen inference

The optional C11 Heun loop is enabled with `BRAIN_NATIVE_HEUN=1` after building it. Eligible inputs are aligned, contiguous CPU float32 arrays without gradients. Other inputs retain the NumPy or PyTorch implementation. The compiler disables fast math and floating-point contraction. Run the parity tests and a local timing check before using a new build.

```bash
python -m examples.build_heun
python -m pytest -q tests/test_heun_native.py
python -m examples.heun_kernel_check --native --seed 301 --training-samples 20 \
  --study results/split-a --output results/heun
```

On this host with one CPU thread, median elapsed time in NumPy/C/C/NumPy order fell from 3.08 to 1.84 seconds for 20 training images (1.67×) and from 7.19 to 4.99 seconds for 150 frozen responses (1.44×). The training state and RNG digest, response bytes and decoder predictions matched. The inference timing includes response caching. Repeating all four conditions for seed 301 of split A with the native kernel reproduced the standard run's final state digests, saved arrival history, response bytes and predictions. The small sample and host load limit extrapolation.

The separate conductance-LIF implementation now skips rest after an accepted independent image. Failed attempts retain their rest before retrying. Training is unchanged. An isolated 20-image v2 comparison reduced median CPU time from 9.95 to 7.33 seconds with identical spike counts, voltages and attempts. A classification smoke test used seed 201, four 50-image checkpoints and 20 previously examined probes. With fixed spike and centered-voltage ridge, STDP changed the correct count from 7 to 9 at a training step of 0.0625 ms and from 12 to 10 at 0.03125 ms. All probes used the same 0.03125 ms inference grid. Those counts cannot establish a ranking or numerical convergence.

### Rebuilding the LIF pilot

New v2 plans accept one multi-seed learning study or individual seed directories. Keep the study, pilot and subsequent evaluation directories together when moving them. New plans use relative paths and verify content hashes. Re-execution still requires the source versions recorded in the plan. These longer commands regenerate inputs without the original September logs.

```bash
python -m examples.mnist_learning_check --output results/learning --seeds 201 202 203 \
  --train-per-class 100 --readout-per-class 10 --validation-per-class 80 --exc-to-inh-weight 64
python -m examples.mnist_paper_check plan --source-root results/learning --output results/pilot
for seed in 201 202 203
do
  python -m examples.mnist_paper_check run --seed "$seed" --output results/pilot
done
python -m examples.mnist_paper_check summarize --output results/pilot
```

## Independent-image evaluation and controlled sleep

MNIST readout fitting and evaluation now reset membrane voltage, recovery state, delayed currents, spike history, activity and short-term synaptic resources before every simulated image presentation. The copies retain trained weights and theta values; topology, learning, theta adaptation, memory, encoder noise and oscillations are disabled during inference. Identical test repeats can reuse the first response under these conditions. Training still uses its existing presentation and rest schedule. Few-shot evaluation now uses the same frozen-copy helpers.

On the saved reduced checkpoint, reversing test order changed 129 of 200 predictions under the previous protocol. With independent images, none changed. The accuracy comparison on the same 300 readout and 200 test samples was:

| Evaluation intervention | Accuracy |
|---|---:|
| Previous sequential-state protocol | 28.0% |
| Zero theta only | 24.5% |
| Independent images, retained theta | 25.0% |
| Independent images, zero theta | 24.0% |
| 5,000 quiet steps, frozen theta and weights | 29.5% |
| 5,000 quiet steps, adapting theta and frozen weights | 22.5% |

These are diagnostic comparisons on reused test data, not held-out selection scores. They establish order invariance under the new policy, not recovery of historical accuracy. The six-condition diagnostic retains the old behavior locally through `INDEPENDENT_INFERENCE=False`, so its baseline remains reproducible. Raw results are in `results/20260911-230336-state-diagnosis/summary.json`.

The sleep weight audit found that the old no-replay phase changed 159,979 of 160,000 cortical weights through homeostatic scaling: mean inhibition moved from -10 to about -1.33. Freezing scaling prevented those changes. The updated sleep comparison therefore uses four arms, replay on/off crossed with manual feedforward STDP on/off. Every arm starts from an identical pre-sleep copy and uses one unchanged pre-sleep decoder. Scaling, theta adaptation, growth and R-STDP are disabled during sleep; stored traces can replay, but new traces are not captured. Training settings remain unchanged. The output records actual weight changes and replay counts, and rejects updates outside the allowed feedforward pathway. Single-seed differences do not establish statistical significance.

The `--compare-initial` option of `python -m examples.mnist_state_diagnosis` compares an initialized network with the saved trained checkpoint using the standard independent-image policy and the same labelled readout budget. This measures the training pipeline, including normalization and retained theta, rather than STDP alone. It does not retrain either network.

That comparison returned 22.5% for the initial network and 25.0% for the trained checkpoint: five additional correct predictions out of 200. The trained network again had zero prediction changes under reversed test order. The observed 2.5-point gain is small and comes from one seed on reused diagnostic data; it does not establish a reliable learning advantage. Results are in `results/20260911-230336-state-diagnosis/learning_check.json`. The updated four-arm sleep protocol has been checked with synthetic regression tests, but has not yet been rerun on MNIST.

## Simulation shortcuts with unchanged inference policy

The independent-image path collects readout responses once for both neuron labels and class templates, omits quiet steps before transient resets, and simulates each deterministic test image once. It retains the requested repeat count in score accumulation, including float32 addition order. `FAST_INDEPENDENT_INFERENCE=False` restores the unoptimized independent schedule for comparisons; historical state-diagnosis modes still retain their sequential schedule. Shortcuts require a frozen network with noise, oscillations and memory disabled.

For the reduced protocol's 300 readout and 200 test images, this removes 50,000 of 75,000 simulation steps. With the default 50-step rest, readout and evaluation use 75% fewer steps. Neither percentage applies to training or directly predicts total wall time. Inference-copy clocks, accumulated counters and RNG consumption differ because fewer steps are simulated; source networks and the response/decoder contract are preserved.

Training now converts each input to a float32 tensor once per presentation and skips unused response collection. The encoder still draws fresh noise at every timestep, and training retains normalization, STDP and rest steps. The simulator also avoids the auto-capture activity reduction when memory is disabled. Synthetic tests compare all neuron/synapse tensors and RNG state against the original training loop, and compare inference templates, scores and predictions exactly for 1, 2, 3 and 5 repeats.

`python -m examples.mnist_optimization_check` checks both paths on a saved network without replacing it. It requires `--checkpoint`, `--reference` and a new `--output` directory, and accepts `--learning-reference` to check predictions against an earlier diagnostic. Its output includes source hashes, thread count, simulated steps, separate inference/training timings and a short training profile. Timing runs made alongside a full benchmark share host load and are not isolated throughput measurements.

The saved reduced checkpoint passed exact comparisons of neuron labels, templates, scores and all 200 predictions. Accuracy remained 25%, matching the pre-optimization independent-image diagnostic. Readout plus evaluation fell from 116.5 to 42.1 seconds (2.77x) as simulated steps fell from 75,000 to 25,000. This check ran with four CPU threads alongside full MNIST, at reduced scheduling priority. The short ABBA training comparison returned a 0.99x timing ratio, so it does not demonstrate a training speedup; neuron/synapse state and RNG hashes matched in all four trials. Results and the training profile are in `results/20260912-optimization-check`.

A CPU thread check on 20-sample training copies tested 1, 2 and 4 threads in forward and reverse order, warming each thread pool first. Median times were 5.597, 5.060 and 5.044 seconds, respectively, with identical state/RNG hashes. Under this concurrent load, one thread was slower and two threads offered no useful advantage over four. No thread default was changed. Run this check with `--thread-sweep-only --training-samples 20`; its results are in `results/20260912-thread-check`.

## Checked CPU synapse indices

Propagation and STDP now use a checked adjacency index for CPU pathways with at least 2,048 synapses and sparse neuron activity. The index returns live synapse positions in their original storage order, preserving floating-point accumulation and LTP/LTD update order. Small pathways, dense activity and non-CPU devices retain the PyTorch scan. STDP converts only selected endpoint indices to int64 on the indexed path.

Endpoint contents are compared with the cached snapshot on every lookup. This remains an O(number of synapses) validity check, but avoids the more expensive gather/mask/nonzero sequence over all connections. It catches edits through PyTorch, NumPy views and `Tensor.data`; changes to the alive mask take effect without rebuilding adjacency. A shorter active-neuron view can reuse a table built for the region's full capacity. Derived indices are rebuilt after deepcopy and load, and are not saved as learned state.

On 800 recorded MNIST spike frames, the checked selector was 7.2x faster for cortical propagation, 9.4x for feedforward propagation/LTD and 5.6x for feedforward LTP. Every selected index and its order matched the scan. These are selector timings, not whole-simulator speedups; results are in `results/20260912-checked-synapse-kernels.json`. The tests also cover growth, pruning, direct endpoint edits, negative/invalid indices, weight clipping, reward restrictions and save/load continuation.

Use `python -m examples.mnist_optimization_check --event-index-check` with the checkpoint/reference/output arguments to compare indexed and dense events. Both arms use the same optimized independent-image schedule. The ABBA training trials include lazy index construction and compare all recorded neuron/synapse tensors, subsystem counters and RNG state exactly.

The final checked-index run reduced median time for 30 training samples from 7.461 to 4.425 seconds (1.69x). Readout plus evaluation fell from 40.159 to 29.211 seconds (1.37x), with 25,000 simulated steps in both arms. All four training-state/RNG hashes matched; neuron labels, templates, scores and the 200 predictions matched exactly, including the earlier independent-image diagnostic. Accuracy stayed at 25%. Results are in `results/20260912-event-index-final`; a preceding implementation returned similar gains in `results/20260912-event-index-check`. Both comparisons used four CPU threads alongside the original full benchmark at reduced scheduling priority. These checks establish a runtime improvement on this workload, not an accuracy improvement or a universal speedup across devices and network sizes.

## Train-only learning controls and numerical diagnosis

`python -m examples.mnist_learning_check --output results/NEW_RUN` compares initialization, normalization without STDP, and STDP plus normalization. The default screening protocol uses 200 training images, 100 labelled readout images drawn from that training set, and 200 separate validation images. All rows come from the canonical 60,000-image training partition; intensity equalization is fitted before validation is transformed. Seeds 101, 102 and 103 share the same split. Each paired condition starts from an identical initialized network and uses the same sample order, noise schedule and adaptive-threshold policy. No canonical test accuracy is computed.

The first run, in `results/20260912-learning-controls`, returned these mean validation accuracies:

| Condition | Templates | Ridge on spikes | Ridge on spikes + voltage |
|---|---:|---:|---:|
| Initial network | 19.50% | 20.83% | 31.00% |
| Normalization only | 19.17% | 19.50% | 30.50% |
| STDP + normalization | 20.17% | 20.67% | 31.50% |

The paired template gains from STDP were +2, +3 and -2 percentage points. Their mean is +1 point, a small and inconsistent gain on this screening split. Ridge uses a fixed alpha of 1.0; its feature scaler and classifier are fitted only on the same labelled readout rows. Ridge on the image pixels reached 64.5% with that label budget. The neural decoder improvement therefore does not demonstrate useful STDP learning, and neither decoder establishes a held-out test result.

The study saves per-image weight deltas before STDP, after STDP and after normalization, plus cached readout/validation responses. Checkpoints contain the brain, initial normalization target, sample cursor, protocol/data hashes and diagnostics. They are published in new directories at completed image boundaries and never replace an earlier checkpoint. `--resume` requires the original output directory and arguments, unchanged source/dependency versions and unchanged data; completed conditions are skipped. The source fingerprint includes the shared quiet-step helper and imported diagnostic helpers, which the earlier explicit file list omitted. A regression test rejects a simulated helper-source change without touching workspace files. Tests compare uninterrupted and resumed training exactly, including an interruption in the middle of a CLI condition. This resumable loop currently belongs to the learning-check script, not the older full MNIST process.

The learning results exposed a numerical problem in the former integrator. At `dt=1ms`, its two-half-step Euler integration produces 100 spikes in 100ms from a regular-spiking neuron under constant input of -300 or -1000. Running the same neuron at `dt=0.05ms` produces none. At input -200, the coarse solution also oscillates away from the finer solution despite emitting no spikes.

`examples.mnist_numerics_check` replayed eight validation images on the saved seed-101 initial network. It observed 7,923 excitatory spikes, of which 6,427 occurred with net input below -200. Reintegrating those individual steps from their recorded starting states with 0.02ms and 0.01ms reference steps failed to reproduce 6,045 spikes in both cases. These are one-step probes along the coarse trajectory, not a full higher-resolution accuracy comparison. The source checkpoint was unchanged. Results are in `results/20260912-inhibitory-numerics.json`.

The same diagnostic found a wiring discrepancy: the seed-101 model has 47,066 active input-to-inhibitory connections out of 94,343 feedforward synapses. Their plasticity is disabled, but they still transmit current. The benchmark describes a Diehl–Cook-style circuit, whose input projects to excitatory neurons and whose inhibition is driven through matched excitatory-to-inhibitory pairs. [Diehl and Cook, section 2.2](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2015.00099/full).

## Stable integration and excitatory-only input

New networks now use Heun integration, with internal steps capped at `0.1ms` and reduced further when the voltage dynamics require it. The bound uses the lower voltage equilibrium under the current input and an upper bound on recovery state. It prevents a strong inhibitory input from driving an unstable Euler excursion. The tests compare all seven firing patterns against an independent, high-accuracy DOP853 solution, check convergence as the step cap decreases, and verify the absence of inhibition-induced spikes across 100ms. The bound requires nonnegative `a` and `b`, as used by all built-in patterns; unsupported parameters and non-finite state fail explicitly.

This correction changes trajectories intentionally. It does not change the external network timestep or make other simulator mechanisms timestep-invariant. Each neuron emits at most one spike per external step. The integrator retains the first threshold crossing, estimates recovery at that crossing, and waits for the end-of-step reset; it does not resolve multiple spikes within a network step. The smaller internal steps add computation. Earlier exact-equivalence runtime measurements describe legacy dynamics, not the cost of this correction.

Version 6 checkpoints save `integration_method` and `integration_max_step` on the brain and each region. Loading version 4/5 files without those fields selects `legacy_euler`, preserving historical continuation. Loading a checkpoint does not migrate its dynamics or remove connections. New MNIST models instead allocate feedforward connections to living excitatory targets only, through `Brain.connect_regions(..., target_neuron_type=NeuronType.EXCITATORY)`. The general connection API retains its all-target default. Explicit `build_brain(integration_method="legacy_euler", feedforward_exc_only=False)` reconstructs the old MNIST circuit.

`python -m examples.mnist_dynamics_check --checkpoint PATH --study STUDY --output NEW_DIR --check-refinement` separates the integration and wiring changes on copies of one saved model. It retains identical excitatory weights, disables existing inhibitory-target connections only in the wiring arm, and fits each decoder on the same labelled rows. It uses the learning study's disjoint, train-only validation split and checks a halved step cap. No network is trained, no test partition is used, and the source checkpoint is hashed before and after. Disabled connections still occupy storage in this intervention, so its timings do not measure the compact new builder.

The seed-101 initial checkpoint produced the following results on the same 100 labelled readout and 200 validation images:

| Integrator | Input targets | Templates | Ridge on spikes | Ridge on spikes + voltage |
|---|---|---:|---:|---:|
| Legacy Euler | Excitatory and inhibitory | 21.5% | 18.5% | 32.5% |
| Heun, maximum 0.1ms | Excitatory and inhibitory | 44.0% | 25.5% | 42.5% |
| Legacy Euler | Excitatory only | 70.0% | 64.5% | 68.0% |
| Heun, maximum 0.1ms | Excitatory only | 69.0% | 71.5% | 72.5% |
| Heun, maximum 0.05ms | Excitatory only | 70.0% | 71.5% | 72.0% |

The legacy/all-target arm reproduced every earlier decoder prediction. The corrected integration removed the diagnosed inhibitory artifacts on the eight probed images even when the old wiring was retained: none of its excitatory spikes occurred at net input below -200, compared with 6,427 in the legacy arm. The excitatory-only arms also produced none in that current range. These counts address the identified failure mode, not every possible numerical error.

Halving the step cap changed 3 of 200 template predictions, 9 spike-ridge predictions and 10 spike-plus-voltage ridge predictions. Only 62 of 80,000 excitatory spike-count entries changed, each by one spike; the mean absolute change in average-voltage features was 0.027mV. Similar aggregate accuracies therefore do not mean identical trajectories or fully converged predictions. This is a single initialized network, with no STDP training in any arm. It supports correcting the dynamics and wiring, but does not establish a learning gain or held-out test accuracy. The new builder also draws a different compact topology, so these intervention scores must not be presented as its measured accuracy. Results are in `results/20260912-dynamics-check`.

## CPU loop for the corrected integrator

The Heun loop now uses NumPy for compatible float32/float64 CPU arrays, retaining the PyTorch reference for other inputs. Both paths enforce the same validation rules and share the stability-bound and substep-count calculations. The CPU loop keeps the same operation order without fused arithmetic. `src.integration.CPU_HEUN_ENABLED=False` selects the reference for comparisons. This switch changes execution only; it does not select different dynamics or require a checkpoint migration.

`python -m examples.heun_kernel_check --study STUDY --output NEW_DIR` compares the two implementations on newly built, compact excitatory-only MNIST networks. The final run used 20 training images in ABBA order and the study's 100 readout/200 validation images for inference. Median training time fell from 6.271 to 4.364 seconds (1.44x). Inference fell from 40.122 to 25.758 seconds (1.56x). All four complete training-state/RNG hashes matched, and every readout/validation spike count, voltage feature and decoder prediction matched. Source hashes were verified against the files at completion. The measurements ran at reduced priority alongside the original full benchmark, so they remain workload- and host-load-specific. Results are in `results/20260912-heun-kernel-final`; the preliminary run is in `results/20260912-heun-kernel-check`.

The newly constructed seed-101 network scored 71.0% with templates, 64.5% with spike ridge and 67.5% with spike-plus-voltage ridge before STDP training. These are separate from the retained-topology intervention scores above. They use the same small validation split; the paired multi-seed learning check follows below.

The CPU loop also skips threshold interpolation when no new neuron crosses, skips frozen-state masking before the first crossing, and stops internal integration when every neuron is already frozen. The external network step, spike counters, delays and plasticity still run normally. `python -m examples.heun_sparse_check --study STUDY --output NEW_DIR` retains the unconditional NumPy loop as its reference. In the final ABBA check, median time for 20 training images fell from 3.419 to 3.117 seconds (1.10x); response extraction for 40 validation images improved by 1.11x. Training-state/RNG hashes and all response bytes matched. Results are in `results/20260912-heun-sparse-final`. The old full benchmark finished during this stage, so compare the arms within each run rather than comparing their absolute times with earlier measurements.

`Region.step` now skips housekeeping for regions with no internal synapses and skips propagation when no live outgoing synapse is selected. Neuron integration, delayed delivery, counters and existing synapse recovery still advance; endpoint validation runs even when no neuron fires. The same ABBA command with `--region-step` compares this path against the retained pre-shortcut step. Median training time fell from 3.110 to 2.849 seconds (1.09x), with a 1.09x inference gain. All four training-state/RNG hashes and every response byte matched. Results are in `results/20260912-region-empty-check`; these gains are additional to the earlier Heun changes, not a new estimate of their combined speedup.

A repeat after extending normalization reproduced the same previously recorded training-state/RNG hash (`2811e313...adc35`) in all four arms and matched every response byte. Scalar normalization retains Python-scalar/Tensor division explicitly: substituting zero-dimensional Tensor/Tensor division changes rounding. This final equivalence check is in `results/20260912-region-empty-final`; its timings overlapped the test suite, so the preceding run remains the timing reference. The full suite passed with 460 tests and two device-dependent skips.

Synaptic recovery now uses one shared helper in regions and projections. Native PyTorch in-place operations avoid temporary arrays and redundant slice assignments. Its 33 targeted tests cover floating-point dtypes, strided views, shared arrays, unused capacity, integer-age overflow, non-finite values, custom rates and the original integer-resource/autograd fallback. The isolated prototype's ABBA kernel check improved by 1.21x on both 47,000- and 160,000-synapse arrays, with identical final bytes. Those measurements shared the host with the WTA replication and are not whole-simulator speedups; results are in `results/20260912-housekeeping-prototype.json`.

After the replication finished, `python -m examples.heun_sparse_check --housekeeping --study STUDY --output NEW_DIR` compared the integrated helper against the original updates. On the corrected weak-coupling network, median training time for 20 images fell from 2.906 to 2.806 seconds (1.036x), and inference improved by 1.033x. Every response byte and all four training-state/RNG hashes matched, including the previously recorded training hash. Results are in `results/20260912-housekeeping-end-to-end`.

With active inhibitory coupling at 64, the same check reduced median training time from 2.871 to 2.766 seconds (1.038x), with a 1.028x inference gain. All four training-state/RNG hashes and response bytes matched again. Results are in `results/20260912-housekeeping-wta64`. Both end-to-end checks ran after the learning jobs finished; the full test suite passed with 517 tests and two device-dependent skips.

### CPU integration preflight

For compatible nonempty CPU float32/float64 arrays without gradients, integration now checks finiteness and nonnegative `a`/`b` through read-only NumPy views. The CPU kernel already copies voltage and recovery, so the caller no longer makes a second pair of copies. Stability-bound arithmetic and internal steps are unchanged. Empty, scalar, mixed-dtype, autograd and device fallback cases retain the original checks. The retained entry point in `examples/heun_preflight_reference.py` supports an end-to-end comparison through `python -m examples.heun_sparse_check --preflight --study STUDY --output NEW_DIR`.

The new regression tests also exposed an existing backward-pass error: the PyTorch loop updated the spike mask in place after `torch.where` had saved it for differentiation. Assigning a fresh mask preserves forward values and allows backward to run. Finite-difference gradient checks cover a non-crossing case, a threshold-crossing case and a neuron already above threshold. This does not make discrete spike decisions differentiable at their boundaries or establish end-to-end differentiation through `Brain.step`.

The completed ABBA comparison at coupling 64 reduced median training time from 2.809 to 2.678 seconds (1.049x), with a 1.043x inference gain. The weak-coupling check, using the `results/20260912-learning-1000` study, reduced training from 2.827 to 2.694 seconds (1.049x), with a 1.049x inference gain. Both used 20 training images and 40 validation images for response extraction. Within each comparison, all four complete training-state/RNG hashes matched and every response byte was identical. Timing runs followed the learning jobs and test suite, without another benchmark launched by this task concurrently. These are incremental gains over the preceding CPU implementation, not a measured cumulative speedup. Results are in `results/20260912-preflight-wta64` and `results/20260912-preflight-default`.

The final suite passed with 590 tests and two device-dependent skips. It includes 46 preflight/gradient checks and 12 separate-arm audit checks.

## MPS regression checks

On the macOS 26.6.2 arm64 host with PyTorch 2.12.0, `torch.backends.mps.is_available()` returned false inside the sandbox and true outside it. Run GPU checks from a process with access to Metal:

```bash
BRAIN_DEVICE=mps python -m pytest -q -ra
```

The first full MPS-configured suite finished with 655 passed, 97 failed, four setup errors and one CUDA skip. Most failures came from restoring regional RNG state after moving it to MPS, requesting unsupported float64 tensors in diagnostics, or mixing CPU inputs with accelerator state. Some tests also assumed CPU-only event caches, NumPy views or exception classes.

Checkpoint loading restores generator state from a CPU ByteTensor. Diagnostic reductions use CPU float64 while retaining the original order of subtraction and conversion; simulation state stays on its configured device. Batched synapse creation moves input tensors to the region's device, and memory replay and apoptosis align indices and masks with the tensors they access. Tests check CPU event caches and the accelerator fallback separately, retaining exact-state and continuation checks. Three additional regressions cover CPU float64 synapse inputs, mixed-device memory traces and diagnostic precision without source mutation.

After these corrections, the full CPU-configured suite passed 758 tests in 36.57 seconds, with the two accelerator probes skipped inside the sandbox. The full MPS-configured suite passed 759 tests in 668.81 seconds outside it, skipping only CUDA. Neither run had failures or setup errors. Both collected the same 760 cases, including explicit CPU kernel reference tests. The 182 targeted MPS checks also passed. Reports are in `results/mps-validation.ZyNJLm/cpu-after-fixes.xml`, `mps-after-fixes.xml` and `targeted-after-fixes.xml`; `report.xml` records the original failures.

These are software regression checks. They do not establish equal trajectories between CPU and MPS, GPU speedups, or new benchmark accuracy results. Test-suite elapsed times are not paired performance measurements. CPU remains the default backend.

## CPU versus MPS after the fixes

The bounded comparison on an Apple M2 with 16 GiB RAM, macOS 26.6.2 and PyTorch 2.12.0 favors CPU for the current MNIST learning studies. It uses the corrected Heun dynamics from commit `c049515`, 1,584 neurons, 207,254 synapses and excitatory-to-inhibitory coupling 64. Each trial processes ten training images at 100 presentation steps plus 25 rest steps, then ten independent inference images at 50 steps. These are the reduced learning-study settings, not the full benchmark's 200-step training schedule.

All four processes ran outside the sandbox, sequentially in CPU/MPS/MPS/CPU order, with four CPU threads. Each warmed a disposable training and inference copy before timing. MPS was synchronized before and after each measured segment. Setup, model copies and diagnostics were excluded; training includes STDP, normalization and rest, while inference includes response transfer to CPU. Other applications were active, so the host was not isolated.

| Workload, ten images | CPU median (range) | MPS median (range) | MPS / CPU |
|---|---:|---:|---:|
| Training | 1.411 s (1.385–1.437) | 43.419 s (42.663–44.175) | 30.77x |
| Inference | 0.526 s (0.524–0.529) | 15.147 s (14.414–15.880) | 28.79x |

The fixture hashes verify identical initial neuron/synapse tensors and images. Training retains native backend noise at level 0.02, so equal seeds do not imply equal noise draws. Each inference trial instead starts from the common initialized network with learning and noise disabled, not from independently trained weights. All 4,000 excitatory spike-count entries matched across the four inference trials. The largest cross-backend mean-voltage difference was 0.0000458 mV. CPU state and response hashes repeated exactly; MPS hashes did not, including small voltage differences between its two trials. These checks do not establish long-run accuracy or bitwise backend equivalence.

Use `python -m examples.device_timing_check --prepare --output results/NEW_RUN` with `BRAIN_DEVICE=cpu` to create a local fixture. Then run `--trial NAME --output results/NEW_RUN` in separate processes with `BRAIN_DEVICE=cpu` or `BRAIN_DEVICE=mps`, following the same alternating order. Only load fixtures generated locally by this script. Three harness tests passed on each backend. Raw trials, input-row IDs, source hashes and the aggregate report are in `results/20260912-cpu-mps-timing-01/summary.json` and its sibling files.

Keep CPU for the next controlled learning runs. MPS now passes the software checks, but this workload gains no throughput from it. Larger networks, batched execution and trained-network inference would need separate measurements; this short comparison does not justify a full-run duration forecast.

## Learning controls after the dynamics correction

The three-seed study was repeated with Heun integration and newly generated excitatory-only feedforward wiring. It retained 200 training images, 100 labelled readout images and the same 200 train-only validation images. Mean accuracies were:

| Condition | Templates | Ridge on spikes | Ridge on spikes + voltage |
|---|---:|---:|---:|
| Initial network | 69.83% | 61.17% | 63.83% |
| Normalization only | 69.33% | 60.83% | 64.50% |
| STDP + normalization | 70.33% | 60.33% | 65.00% |

STDP added exactly two correct template predictions out of 200 for each seed: +1 percentage point over normalization alone. Spike-ridge gains were +2.5, -0.5 and -3.5 points; spike-plus-voltage gains were -1.5, +2 and +1 points. The large recovery relative to the old dynamics is already present at initialization. The additional learning contribution remains small and decoder-dependent. Seeds share the same validation images, so these are not 600 independent test examples. Results, image-boundary checkpoints and cached responses are in `results/20260912-corrected-learning-controls`.

An audit of the first 20 training presentations compared each observed STDP update with a one-step counterfactual that excluded timestamps from before the current image. Pre-image history affected 263 of 2,000 presentation steps. The summed L1 difference was 1.998, against 191.626 for the observed updates (about 1.04%). This difference is not an additive attribution or an accuracy effect. It confirms that the current rest/reset schedule permits cross-image pairing, but does not support treating it as the dominant cause of weak learning. The training boundary policy remains unchanged. Results are in `results/20260912-stdp-boundary-audit.json`; `examples.mnist_boundary_audit` reproduces the diagnostic without changing its source checkpoint.

The completed scale check used 1,000 training images, 100 labelled readout images and a new, disjoint 200-image validation set, with seed 101. Increasing the training count changes the split and fitted intensity target; compare its arms within this study, not directly against the percentages above.

| Condition, 1,000-image study | Templates | Ridge on spikes | Ridge on spikes + voltage |
|---|---:|---:|---:|
| Initial network | 66.5% | 65.5% | 65.5% |
| Normalization only | 61.5% | 62.5% | 60.5% |
| STDP + normalization | 59.0% | 59.5% | 62.5% |

STDP lost 2.5 template points and 3 spike-ridge points against normalization alone, while gaining 2 points with spike-plus-voltage ridge. Every trained condition remained below initialization for each decoder; none had silent validation samples. The labelled pixel-ridge baseline scored 59.5%. These one-seed results do not support scaling the current training rule to a long run. Training took 150.5 seconds for normalization alone and 159.1 seconds for STDP, excluding readout extraction. All source hashes matched at completion. Checkpoints every 100 images and cached responses are in `results/20260912-learning-1000`.

An evaluation-only factorial crossed feedforward weights and regional adaptive thresholds from those three checkpoints. All three diagonal cases reproduced the saved spike and voltage responses byte for byte. With thresholds reset to their initial zero values, templates scored 66.5% on initial weights, 62.0% on normalization-only weights and 60.0% on STDP weights. Keeping initial weights but using either trained threshold state scored 65.5%. This points primarily to weight changes for the template decline. The effect is decoder-dependent: spike ridge on initial weights fell from 65.5% to 60.0% or 59.5% under the two trained threshold states. Zeroing thresholds is therefore not a general cure. The nine cases neither retrained a network nor changed their source checkpoints; results are in `results/20260912-state-factorial-1000`.

The learning-check CLI also supports `--normalization-policy initial_per_neuron`. This experimental policy fits a separate incoming-weight budget from each neuron's initial weights, retaining their initial sums as targets instead of replacing them with the population mean. The existing weight bounds still apply. Budgets are checkpointed and restored without refitting on resume. The default remains `population_mean`.

The completed per-neuron-budget run used the same 1,000/100/200 split, initial state and seed 101; initial decoder predictions matched exactly. Normalization alone scored 65.0% with templates, 59.5% with spike ridge and 61.5% with spike-plus-voltage ridge. Adding STDP scored 63.5%, 61.0% and 60.5%, respectively. This recovers 4.5 template points versus the previous trained model, but STDP still loses 1.5 template points against its new matched control and every score remains below the corresponding initial-network score. The decoder trade-offs and one-seed scope do not justify changing the default. Source hashes matched at completion; results are in `results/20260912-learning-1000-per-neuron`.

### Activating the matched inhibitory circuit

An initial-network screen found that the intended competition circuit was inactive in the sampled presentations. Across the first eight training images of the 1,000-image split, independent 100ms presentations produced 284, 255, 139, 222, 131, 220, 211 and 187 excitatory spikes, but no inhibitory spikes. In an isolated regular-spiking/fast-spiking pair, one excitatory spike transmitted at the current weight of 8 did not trigger its inhibitory partner within 30ms.

`python -m examples.mnist_wta_check --study STUDY --output NEW_FILE` repeats the pulse and image-activity checks without training or accuracy-based selection. The saved seed-101 initial network produced:

| Matched coupling | Partner's spike step after source fires at step 1 | Mean exc spikes/image | Mean inh spikes/image |
|---|---:|---:|---:|
| 8 | No spike within 30 steps | 206.125 | 0 |
| 24 | 4 | 48.125 | 48.125 |
| 32 | 3 | 28.875 | 28.875 |
| 64 | 2 | 18.375 | 18.375 |

The pulse uses the real one-step delay and short-term synapse dynamics. Weight 64 also triggered the partner with half its initial synaptic resource, at step 3. Pulse timings matched with Heun step caps of 0.1ms and 0.05ms. A separate two-pair regression test verifies that recruited lateral inhibition suppresses a competing spike. These checks establish functional recruitment and competition, not a classification benefit. Results are in `results/20260912-wta-calibration.json`.

The builder accepts `exc_to_inh_weight`, and the learning-check CLI exposes `--exc-to-inh-weight`. Values above 10 explicitly raise the matched edges' upper bounds to avoid clipping. Feedforward weights, lateral inhibitory weights, topology, RNG state and other bounds remain unchanged. The September default was 8, and its initial-state/RNG hash matched the preceding study. Coupling 64 was chosen for prompt pulse recruitment before evaluating accuracy. The completed seed-101 run retained the previous 1,000 training images, 100 labelled readout images and 200 validation images.

| Condition, coupling 64 | Templates | Ridge on spikes | Ridge on spikes + voltage |
|---|---:|---:|---:|
| Initial network | 57.5% | 46.5% | 64.5% |
| Normalization only | 56.0% | 44.5% | 64.0% |
| STDP + normalization | 56.5% | 49.0% | 65.0% |

STDP gained 0.5, 4.5 and 1 percentage points over its matched normalization control. Compared with initialization, the changes were -1, +2.5 and +0.5 points. The active circuit therefore gives a positive but small one-seed STDP/control comparison, not a general accuracy gain: its template accuracy remains below the weak-coupling alternatives. The September benchmark still used weight 8 by default. Source hashes matched at completion, and the saved checkpoints/responses are in `results/20260912-learning-1000-wta64`.

The completed replication on seeds 102 and 103 used identical source hashes, image rows, preprocessing and readout budget. Means over all three seeds were:

| Condition, coupling 64, three seeds | Templates | Ridge on spikes | Ridge on spikes + voltage |
|---|---:|---:|---:|
| Initial network | 53.33% | 40.50% | 62.33% |
| Normalization only | 51.83% | 38.83% | 62.33% |
| STDP + normalization | 53.17% | 44.33% | 63.17% |

Paired STDP/control gains were +0.5/+1/+2.5 template points and +4.5/+6/+6 spike-ridge points. Spike-plus-voltage gains were +1/+2/-0.5 points. The respective mean gains are +1.33, +5.5 and +0.83 points. Templates still do not improve on mean initialization; spike ridge gains 3.83 points over initialization, and spike-plus-voltage ridge gains 0.83 points. These are repeated network initializations on the same 200 validation images, not 600 independent held-out observations. Replication checkpoints are in `results/20260912-learning-1000-wta64-replication`; the combined summary is `results/20260912-wta64-three-seed-summary.json`.

A subsequent seed-101 check used intermediate coupling 32 with the same image split, budgets and STDP scale 0.2. Initial scores were 56.0% / 48.5% / 64.0%; normalization-only scores were 59.0% / 49.5% / 60.5%; STDP scores were 58.0% / 49.0% / 60.0%, in template/spike-ridge/spike-plus-voltage order. STDP lost 1.0, 0.5 and 0.5 points against this matched control. Coupling 32 therefore does not establish a better learning configuration on this seed. No default changed. Source hashes matched at completion; results are in `results/20260912-learning-1000-wta32`.

### STDP amplitude calibration

After 1,000 training images with active coupling 64, the feedforward L1 distance between the STDP and normalization-only weights was 0.167% of the control's L1 weight sum for seed 101 and 0.161% for seed 102. This small change motivates testing a larger update amplitude; it does not predict the resulting accuracy.

The builder and learning-check CLI now accept `stdp_scale` and `--stdp-scale`, respectively. The default remains 0.2. A seed-101 experiment uses scale 2.0, increasing both LTP and LTD tenfold while preserving their ratio, the circuit, training order, image split and readout budget. The initial decoder predictions match the preceding run exactly. Results also record live-weight distributions and exact occupancy of the configured bounds; distances from initialization include normalization and must not be interpreted as pure STDP effects. Resume tests cover both amplitudes, and the default builder reproduces its previously recorded state/RNG hash.

A 20-image boundary audit at scale 2.0 measured a summed L1 update of 204.102. Censoring pre-image timestamps in one-step counterfactuals changed that by 4.600, about 2.25%, affecting 171 of 2,000 presentation steps. This is a difference along the observed trajectory, not an additive attribution or an accuracy effect. The image-boundary policy remains unchanged. Results are in `results/20260912-boundary-wta64-stdp2.json`; the amplitude experiment is in `results/20260912-learning-1000-wta64-stdp2`.

The scale-2.0 run completed with 55.0% template accuracy, 47.0% spike-ridge accuracy and 64.0% spike-plus-voltage accuracy. Its initial and normalization-only predictions reproduced the scale-0.2 controls. Compared with scale 0.2, the trained scores fell by 1.5, 2.0 and 1.0 points. Of 47,254 live feedforward weights, 114 reached zero and none reached the upper bound. This one-seed result does not support increasing the default amplitude; it also does not show widespread bound saturation. Recorded source hashes matched at completion.

`python -m examples.mnist_plasticity_audit --study STUDY --output NEW_JSON` separates the two arms on private weights, preserving the production order and checking the combined update against production at every step. On the first 20 scale-2.0 images, realized LTP and LTD magnitudes totaled 107.768 and 105.894; the signed weight-sum change before normalization was +1.874. The totals include clipping and do not predict which LTP/LTD ratio would classify better. They do not show aggregate depression dominating this short prefix. The audit uses training images only, leaves the saved model unchanged, and records source/checkpoint hashes. Results are in `results/20260912-plasticity-arms-wta64-stdp2.json`.

Extending the audit to 100 images gave LTP 574.245 and LTD 588.131, a signed pre-normalization total of -13.886. This longer prefix has slightly more depression, still not evidence that a changed ratio would improve accuracy. Every separated-arm update matched production byte for byte. The complete final training-state/RNG hash also matched the original study's 100-image checkpoint after the CPU preflight optimization. The original checkpoint remained unchanged; results are in `results/20260912-plasticity-arms-100-wta64-stdp2.json`.

### Post-triggered trace experiment

The September study compared `--learning-rule post_trace` with `pair`, the emission-timed default at the time. The current default is `pair_arrival`. The experimental rule keeps a decaying presynaptic arrival trace for each input-to-cortex synapse and updates weights only when the postsynaptic neuron fires. This takes the arrival-trace and post-triggered update ideas from [Diehl and Cook's learning rules](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2015.00099/full). It is an additive variant with the benchmark's existing normalization, not a reproduction of their weight-dependent rules, conductance-based neurons or Poisson inputs.

Each simulation step applies `x *= exp(-dt / trace_tau)` and adds one for each spike arriving after the synapse's actual delay. A postsynaptic spike then applies `dw = A_plus * learning_rate * (x - trace_target)`, clipped to the existing weight bounds. `A_minus` is unused. The initial settings are `trace_tau=20ms`, `trace_target=0.2` and the unchanged STDP scale 0.2. No labels or rewards enter this update.

Trace history starts empty for each image and is discarded before rest; queued neural currents and electrical state are not reset by the rule. The pair rule still retains last-spike timestamps across images. This experiment therefore compares both the update rule and its explicit trace-boundary policy. Fixed topology is required within a presentation; completed-image checkpoints need no additional trace state. Tests cover arrival timing against real delayed delivery, accumulated events, ring-buffer wrap, masking and bounds, exact pair-loop preservation, and exact checkpoint continuation for both rules.

The learning check also archives its source files and verifies their hashes, including the new rule helper, before marking a run complete. The separate-arm and timestamp-boundary audits reject trace-rule studies before loading a checkpoint or dataset: those diagnostics implement pair-STDP counterfactuals only. The seed-101 screening uses the existing 1,000 training / 100 labelled readout / 200 validation split:

```bash
python -m examples.mnist_learning_check \
  --output results/20260912-learning-1000-post-trace --seeds 101 \
  --train-per-class 100 --readout-per-class 10 --validation-per-class 20 \
  --train-steps 100 --inference-steps 50 --rest-steps 25 \
  --checkpoint-every 100 --exc-to-inh-weight 64 --stdp-scale .2 \
  --learning-rule post_trace
```

The completed scale-0.2 candidate scored 53.5% with templates, 41.0% with spike ridge and 63.0% with spike-plus-voltage ridge. These are 3, 8 and 2 percentage points below pair STDP on the same seed, and 2.5, 3.5 and 1 point below normalization alone. Both control conditions reproduced the earlier complete model/RNG state and response bytes exactly. No validation image was silent. Source and archived-source hashes matched; all six compared checkpoints passed integrity checks and remained unchanged. The comparison is in `results/20260912-post-trace-comparison.json`.

The new rule's weight distance from its normalization control was 1.640% of the control's L1 weight sum, versus 0.167% for pair STDP. Thus the same nominal amplitude produced roughly ten times the final displacement; this does not isolate the cause of the accuracy loss. A completed follow-up used `--stdp-scale .02` with the same trace rule and all other settings unchanged, writing to `results/20260912-learning-1000-post-trace-scale002`.

At scale 0.02, the trace rule scored 54.5% / 46.0% / 64.0%, still 2 / 3 / 1 points below pair STDP at scale 0.2. Weight distance fell to 0.162%, close to the pair rule's 0.167%. Reduced amplitude therefore helps this trace candidate but does not recover the pair rule's scores. Relative to normalization alone, it loses 1.5 template points, gains 1.5 spike-ridge points and ties spike-plus-voltage ridge. These runs retained the emission-timed pair rule at scale 0.2 as their baseline.

The two trace runs used identical source hashes, image rows and preprocessing. Their control response arrays and predictions matched byte for byte. Control model/RNG state also matched after restoring only the unused `A_plus` and `A_minus` arrays on private copies. Source and snapshot hashes matched at completion, and checkpoints passed integrity checks without modification. The follow-up comparison is in `results/20260912-post-trace-scale002-comparison.json`. Both studies reuse the same 200 validation images and do not evaluate the canonical test set.

### Dense input projection

The builder and learning check now accept `input_density` / `--input-density` and `input_weight_boost` / `--input-weight-boost`. Defaults remain 0.15 and 4.0. Values are checked before constructing a network; zero permits an explicit disconnected or zero-weight ablation. New checkpoint signatures include both parameters and reject incompatible resumes.

The dense candidate connects all 784 pixels to each of the 400 excitatory cortex neurons: 313,600 feedforward synapses instead of the sparse seed-101 network's 47,254. Its weight boost is 0.6 and pair-STDP scale is 0.03. Multiplying the old values by 0.15 preserves the expected incoming weight sum and the nominal update size relative to each initial weight. This is a calibrated topology comparison, not a change in density alone: weight distributions, projection RNG consumption, and instantaneous currents still differ. The inhibitory circuit and all neuron parameters are unchanged.

An eight-image training preflight measured mean initial incoming weight sums of 141.058 for sparse input and 140.907 for dense input, a difference of about 0.11%. Their across-neuron standard deviations were 15.896 and 5.115. Mean excitatory/inhibitory presentation counts were 16.375/16.250 spikes for sparse input and 13.5/13.5 for dense input. The source models were unchanged, and the sparse initialization reproduced the earlier complete state/RNG hash. This checks activity and budget calibration, not classification accuracy. Results are in `results/20260912-dense-input-preflight.json`.

The screening uses the same 1,000 training images, 100 labelled readout images and 200 train-only validation images as the preceding studies, with coupling 64:

```bash
python -m examples.mnist_learning_check \
  --output results/20260912-learning-1000-dense --seeds 101 \
  --train-per-class 100 --readout-per-class 10 --validation-per-class 20 \
  --train-steps 100 --inference-steps 50 --rest-steps 25 \
  --checkpoint-every 100 --exc-to-inh-weight 64 --stdp-scale .03 \
  --learning-rule pair --input-density 1 --input-weight-boost .6
```

The completed dense study scored 52.5% / 34.0% / 48.5% at initialization, 58.0% / 41.0% / 50.5% with normalization alone, and 58.0% / 39.5% / 52.0% with STDP, in template/spike-ridge/spike-plus-voltage order. STDP therefore adds no template points, loses 1.5 spike-ridge points and gains 1.5 spike-plus-voltage points against its own control. Compared with the trained sparse network, dense templates gain 1.5 points but the two ridge decoders lose 9.5 and 13 points. The template gain is already present without STDP.

Dense inference also has silent validation images: 22 at initialization and 27 after either training condition, versus zero for all three sparse conditions. Average spike counts alone hid this difference: dense STDP averaged 24.805 spikes per image, versus 15.025 for sparse STDP. The candidate is not promoted. All six compared checkpoints passed integrity/state checks and remained unchanged; dense source and snapshot hashes matched at completion. The comparison is in `results/20260912-dense-input-comparison.json`.

### Decoder-only voltage centering screen

A separate probe reused the saved sparse-circuit responses for seeds 101, 102 and 103, without simulating or training an SNN. It fitted the same standardized ridge classifier on the same 100 labelled readout images. Two per-image transforms were compared with the original concatenated spike/voltage features: subtracting that image's mean voltage across excitatory neurons, and adding normalization of its spike counts by their total. Both transforms use float64 arithmetic and no validation labels or cross-image statistics.

| Mean ridge accuracy, three seeds | Original features | Centered voltage | Centered voltage + spike fractions |
|---|---:|---:|---:|
| Initial network | 62.33% | 64.17% | 66.67% |
| Normalization only | 62.33% | 64.00% | 63.50% |
| STDP + normalization | 63.17% | 64.50% | 63.50% |

Voltage centering gained 1, 2 and 1 points on the three trained networks. Every original-feature prediction reproduced the saved decoder, and all response caches were unchanged. This small gain was exploratory: the same 200 validation images had been reused for several experiments. It motivated the additional-image check below, without changing the SNN or template defaults. Results and input hashes are in `results/20260912-readout-centering-screen.json`.

`examples.mnist_readout_check` verifies this candidate on additional images without retraining the SNN. It fixes the comparison to original features and centered voltages, keeps ridge alpha and the 100 labelled readout samples unchanged, and selects 80 additional canonical-training images per class with seed 20260913. These 800 rows exclude the source studies' 1,000 training and 200 prior validation rows; the fitted intensity target is reused. “Additional” refers to these source studies, not every historical MNIST experiment. The canonical test split remains untouched.

Before scoring new images, the check re-extracts each model's original readout and validation responses and requires identical array bytes and original ridge predictions. It then extracts the new responses on frozen independent copies, scores the two fixed classifiers, and verifies source-model/RNG, checkpoint and cache preservation. Source files are archived and checked again before completion. Tests cover disjoint balanced selection, fixed preprocessing, per-image transforms, label-independent prediction, complete-source preservation and rejection of inconsistent caches or changed code.

```bash
python -m examples.mnist_readout_check \
  --studies results/20260912-learning-1000-wta64 \
            results/20260912-learning-1000-wta64-replication \
  --output results/20260912-readout-centering-fresh \
  --fresh-per-class 80 --fresh-seed 20260913
```

The completed check reproduced all original response bytes before evaluating the additional images:

| Network seed | Original ridge | Centered-voltage ridge | Gain |
|---|---:|---:|---:|
| 101 | 61.500% | 63.250% | +1.750 pp |
| 102 | 63.125% | 63.250% | +0.125 pp |
| 103 | 60.000% | 62.625% | +2.625 pp |

Mean accuracy rose from 61.54% to 63.04%, a gain of 1.50 points. Paired wins/losses were 23/9, 14/13 and 28/7. The same 800 additional images were used for each model, not 2,400 independent images. A 5,000-replicate bootstrap resampled images within each digit class after averaging the three model-specific correctness differences per image. Its 95% interval was +0.71 to +2.33 points, conditional on these three fixed models; it does not estimate variation across a population of network seeds. Results are in `results/20260912-readout-centering-fresh`, with integrity and uncertainty checks in `results/20260912-readout-centering-fresh-verification.json`.

In September the learning check added `ridge_spikes_centered_voltage` alongside its original three decoders. The shared transform in `examples/mnist_readout_features.py` is read-only and uses the same float64 arithmetic as the verified candidate. No SNN training rule, coupling, template classifier or existing decoder was replaced. An integration check preserved every original prediction and accuracy across all nine cached source conditions and reproduced both raw and centered predictions on all additional images. It required no further SNN simulation; results are in `results/20260912-readout-integration-verification.json`.

### Fresh-split STDP replication

The CPU replication uses new network seeds 201, 202 and 203 with coupling 64, pair STDP at scale 0.2, input density 0.15 and weight boost 4. Each seed has matched initial, normalization-only and STDP-plus-normalization conditions. The common split has 1,000 training images, a 100-image labelled readout subset and 800 validation images, balanced across digits. Presentation/rest settings remain 100/25 steps for training and 50 steps for independent inference. The intensity target is fitted only on the new training images.

`--exclude-rows PATH` accepts a JSON list of canonical-training row IDs to exclude from both splits. The normalized exclusion set is recorded in the run signature and dataset manifest; changing it rejects a resume. This replication excludes the 2,000 distinct rows used by the listed preceding controlled studies and the additional-image voltage-centering check. The exclusions do not cover every historical experiment. All three workers use split seed 20260914, and none selects a canonical test row.

Before execution, `results/20260912-wta64-fresh-replication/plan.json` fixed the configuration, excluded-source hashes and primary endpoint: the paired STDP-minus-normalization accuracy gain with spike-only ridge. A positive result requires a positive gain for each seed and a positive lower bound of a 95% stratified-image bootstrap interval. The bootstrap averages the three correctness differences within each shared image before 5,000 class-stratified resamples, using seed 20260915. Its interval is conditional on these fixed networks and this training split; 800 shared validation images are not 2,400 independent observations. Initialization comparisons and the other three decoders are secondary. The protocol does not select a replacement primary decoder, change defaults or increase the training budget after seeing these results.

The workers use separate single-threaded CPU processes and save checkpoints every 100 training images. `examples.mnist_replication_summary` verifies source hashes, exclusion and split identities, all nine final checkpoints, response-cache identities and recomputed decoder predictions before aggregating the paired results.

All nine conditions completed. Mean accuracies over the three new seeds were:

| Condition | Templates | Ridge on spikes | Ridge on spikes + voltage | Ridge with centered voltage |
|---|---:|---:|---:|---:|
| Initial network | 52.71% | 38.13% | 61.54% | 64.29% |
| Normalization only | 51.58% | 37.63% | 63.00% | 65.17% |
| STDP + normalization | 51.42% | 37.17% | 62.33% | 65.13% |

The primary STDP/control gains were -1.00, -0.50 and +0.125 percentage points for seeds 201, 202 and 203. Their mean was **-0.46 points**, with a conditional 95% interval of **-1.92 to +1.08 points**. Against initialization, the mean spike-ridge difference was -0.96 points, with an interval of -3.29 to +1.33. Neither comparison met the previously fixed positive-result criterion. The centered-voltage decoder was also effectively tied with its normalization control: -0.04 points on average, with a conditional interval of -1.125 to +0.958. These intervals include zero; the study does not establish either a reliable STDP benefit or a definite harmful effect.

There were no silent validation images in any condition. All nine checkpoint integrity and round-trip state checks passed, cached decoder predictions reproduced exactly, and source/checkpoint contents were unchanged. The final CPU suite passed 776 tests with two accelerator probes skipped. Per-seed studies, the fixed plan and `verification.json` are in `results/20260912-wta64-fresh-replication`; `tests.xml` contains the test report. The raw scores should not be compared directly with the earlier split, since the training, labelled readout and validation images all changed. The earlier positive spike-ridge result did not replicate here, so this candidate does not yet justify a larger training run or a default change.

### Diagnosing the failed replication without retraining

The follow-up fixes the old seeds 101–103, their normalization-only and STDP checkpoints, their respective fitted decoders and their original training-fitted intensity target. It changes only the evaluation rows, using the same 800 validation IDs as the new replication. Before scoring those rows, all six source networks reproduced the original readout and validation response bytes exactly under the current simulator. This is a post-hoc diagnostic on reused validation data, not another independent confirmation.

| Fixed old pipelines, mean spike-ridge accuracy | Original 200 validation images | New 800 validation images |
|---|---:|---:|
| Normalization only | 38.83% | 39.63% |
| STDP + normalization | 44.33% | 38.71% |
| Paired STDP gain | +5.50 pp | -0.92 pp |

The transferred per-seed gains were -2.125, -0.875 and +0.25 points. Their conditional image-bootstrap 95% interval was -2.46 to +0.67 points. The centered-voltage decoder's STDP/control difference also changed from +0.50 to -1.33 points, with a conditional interval of -2.42 to -0.29. Thus new network seeds are not required for the earlier benefit to disappear: it already fails to generalize to these rows with the old pipelines held fixed. This does not identify a specific image-distribution mechanism or establish that STDP is generally harmful. The new-model comparison still changes network seeds, training data and readout data together.

A separate cache-only intervention fits decoders on either condition's 100 labelled responses and evaluates them on either condition's validation responses, preserving neuron-column identities. On the old split, keeping the normalization decoder fixed while switching validation responses to STDP adds only 0.33 points. Refitting that decoder on the STDP readout responses adds another 5.17 points, summing to the original 5.50. These are components along one chosen intervention order, not a unique attribution of the gain. On the new split the corresponding components are -0.04 and -0.42 points. The old gain depends strongly on the fitted readout; that alone does not make it spurious.

To test a small readout perturbation, 100 fixed resamples omit one labelled example per digit and refit the two decoders on the same remaining 90 images. The old spike-ridge mean gain falls from +5.50 to +2.39 points; the 5th–95th percentile range of the three-seed mean is +0.50 to +4.01. The new cohort averages -0.27 points, with a range of -1.34 to +0.54. These are sensitivity ranges over smaller readout subsets, not confidence intervals or independent replications with 100 new labels. No subset was selected as a replacement protocol.

The state audit found similar STDP/control feedforward differences in both cohorts: 0.155–0.167% of the control's L1 weight sum in the old seeds and 0.160–0.161% in the new seeds. The new models had 11–15 weights at the lower bound and at most one at the upper bound, out of roughly 47,000 live feedforward synapses. Only 0.18–0.21% of validation spike-count entries changed, but those entries affected 33.5–36% of images. The stored per-image updates do not show total cancellation by normalization: excluding the first image, median net/raw L1 ratios are 1.22–1.24 and median update/normalization cosines are about -0.15. These diagnostics neither prove useful learning nor rule out an interaction with normalization or adaptive thresholds.

These diagnostics motivated the fixed-100-label check below, which separates readout-selection sensitivity from the 90-label budget change above. Increasing training length or STDP amplitude is not supported by these results; the earlier tenfold-amplitude test also failed to improve the source study. No training rule, decoder default or source checkpoint was changed here.

`examples.mnist_readout_transfer_check` reproduces the fixed-pipeline transfer, and `examples.mnist_cached_diagnosis` reproduces the state, cross-readout and label-deletion checks. Their outputs are in `results/20260912-stdp-generalization-analysis`, including `transfer-summary.json` and `cached-diagnosis.json`. Source models, checkpoints and input caches passed preservation checks. The 12 new diagnostic tests passed; the full CPU suite finished with 788 passed and two accelerator probes skipped.

### Readout sensitivity at a fixed 100-label budget

The follow-up keeps the nine fresh-replication networks frozen: initial, normalization-only and STDP-plus-normalization for seeds 201–203. Before extracting or scoring new responses, `plan.json` fixes 100 balanced random subsets of the existing 1,000 training images, using subset seed 20260917. Every fit uses 100 distinct labels, ten per digit. The subsets are identical across seeds and conditions; they can overlap between fits and collectively cover all 1,000 training rows. This is a 100-label budget per decoder, not a study that uses only 100 labels in total.

Each network supplies one frozen response extraction for the full training pool. Selecting the original 100 readout rows from that pool reproduces their saved spike and voltage bytes exactly, including row and neuron order. The corresponding original decoder predictions also reproduce exactly in all nine conditions. Evaluation reuses the existing 800-image validation caches; source preprocessing parameters remain unchanged, and the SNN is never trained. Each new decoder fits its own `StandardScaler` and ridge classifier on its selected 100 rows, with alpha fixed at 1. Spike-only ridge remains primary; centered-voltage ridge is secondary. No subset is chosen by validation accuracy, and no canonical test rows are used.

Mean validation accuracies over the 100 subsets and three seeds were:

| Frozen network | Ridge on spikes | Ridge with centered voltage |
|---|---:|---:|
| Initial | 36.87% | 62.72% |
| Normalization only | 35.91% | 62.57% |
| STDP + normalization | 36.02% | 62.54% |

For spike ridge, the mean paired STDP/control difference is **+0.105 points**. The 5th–95th percentile range of the three-seed mean across subsets is **-1.21 to +1.38 points**: 47 subsets favor STDP, 51 favor the control and two tie. Only 13 subsets favor STDP in all three seeds. The per-seed mean gains are +0.055, +0.573 and -0.311 points. Against initialization, STDP averages -0.858 points, with a subset range of -3.60 to +1.71.

The centered-voltage STDP/control difference is **-0.030 points**, with a subset range of **-1.00 to +0.96**; 49 subsets favor STDP, 47 favor the control and four tie. Against initialization its mean difference is -0.182 points. The original 100-label subset's STDP/control differences, reproduced here, were -0.458 points for spike ridge and -0.042 for centered-voltage ridge.

Changing the readout rows at the same budget can change the sign of the spike-ridge comparison, but it does not reveal a consistent STDP advantage in this cohort. These ranges describe sensitivity to the chosen subsets, not confidence intervals. All fits share the same validation images and fixed networks, and overlapping subsets are not independent replications. The validation data have already informed earlier diagnostics; any subsequent confirmation needs separate data and a fixed protocol. These results do not justify a larger training run or a default change.

The runner saves pool responses, all 1,800 new decoder prediction arrays, per-seed results and source snapshots in `results/20260912-fixed100-readout-sensitivity`. Its summary verifies source, checkpoint and input-cache preservation. All nine original-response and original-prediction checks passed. The 14 new unit tests passed, and the full CPU suite finished with **802 passed and two accelerator probes skipped**; its report is `tests.xml` in that directory.

To reproduce the check, choose a new output directory, create its plan, run each planned seed with one CPU thread, then aggregate after all workers finish:

```bash
BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_readout_subset_check plan --study-root results/20260912-wta64-fresh-replication --output results/fixed100-repeat
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_readout_subset_check run --output results/fixed100-repeat --seed 201
# Repeat the run command for seeds 202 and 203.
BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_readout_subset_check summarize --output results/fixed100-repeat
```

### Isolated conductance-LIF reference pilot

The reference pilot, decoder studies and grid diagnostics below report historical v1 dynamics. New reference networks now default to [v2](#corrected-reference-dynamics-v2); none of these MNIST scores or training timings validates that version. Old checkpoint state remains loadable as v1, but source-pinned historical CLI plans require their archived source tree. Creating a new pilot plan with current code selects v2 and is a new experiment, not an exact rerun of this pilot.

`examples.mnist_paper_reference` implements a separate NumPy conductance-LIF network using the equations and parameters of the [authors' released MNIST code](https://github.com/peter-u-diehl/stdp-mnist/blob/master/Diehl%26Cook_spiking_MNIST.py) and [connection generator](https://github.com/peter-u-diehl/stdp-mnist/blob/master/Diehl%26Cook_MNIST_random_conn_generator.py). That code uses triplet STDP. It is not the power-law variant associated with the paper's 87.0% result, and this implementation has not established trajectory equivalence with Brian 1. No production `src/` file, Iris setting or existing MNIST default is changed.

The reference has 784 independent pixel-rate Poisson inputs, 400 excitatory and 400 inhibitory LIF cells, dense input connectivity, matched E→I connections and lateral inhibition excluding each matched excitatory cell. It uses the released demo's 0.5 ms grid, 350 ms presentations, 150 ms quiet periods, 100/10 ms excitatory/inhibitory membrane constants and a 10,000-second adaptive-threshold decay. Raw pixel values set the input rates; there is no L1 image equalization. Arrival and postsynaptic traces implement the demo's bounded triplet updates. Input columns are normalized before each training attempt, including the initial state used for comparison.

This is an equation-level reconstruction with explicit implementation differences. Voltage uses exponential-midpoint integration with exact conductance decay. Input delays are floored to the grid, refractory voltage is clamped, and divisive normalization enforces weight bounds. The low-activity intensity retry has a ten-attempt limit; exhaustion fails the run instead of dropping an image. Frozen evaluation resets transient state before each image and uses per-row keyed Poisson draws. Unlike the demo's default assignment, neurons silent on the readout set remain unassigned; a silent class response abstains. These choices are recorded in the plan and prevent treating the pilot as reproduction of the published accuracy.

Before scoring, 31 new unit tests checked passive dynamics, convergence against an independent DOP853 integration, input-rate statistics, delayed-event scheduling, triplet traces and bounds, inhibitory recruitment, refractoriness, frozen evaluation, source preservation and exact checkpoint continuation with pending events. The full CPU suite passed 833 tests with two accelerator probes skipped (`results/20260912-paper-triplet-tests.xml`). An eight-training-image normalized preflight produced 117 excitatory spikes at 0.5 ms and 109 at 0.25 ms with matched input events. Individual neuron counts changed, so network-level grid convergence is not established. The earlier unnormalized-initialization preflight also remains archived. Neither preflight fitted a decoder or selected parameters by validation accuracy.

`examples.mnist_paper_check` fixes seeds 201–203 and reuses the preceding study's 1,000 training, 100 labelled readout and 800 validation row IDs. Its reference conditions are initialization, normalization plus theta adaptation without STDP, and the same mechanisms with triplet STDP. The no-STDP arm receives the identical training spike tapes and every retry selected by the STDP arm. Both keep state and traces during rest. Class-average spike decoding is primary; spike-only ridge and centered-voltage ridge, both with alpha 1, are secondary. All classifiers fit only the 100 readout labels.

The existing Izhikevich response caches are scored with those same classifiers and rows. This matches data and readout budgets, not preprocessing, input randomness, synaptic dynamics or simulated presentation time: the old protocol uses L1 equalization, sparse current-based input, 100/25 ms training/rest and 50 ms inference. Any difference between architectures therefore does not identify one causal mechanism. The 800 validation rows have already been used for diagnostics, and no canonical test evaluation or long training run is part of this pilot.

The immutable plan and source snapshots are in `results/20260912-paper-triplet-pilot/plan.json`; the normalized preflight is `results/20260912-paper-triplet-normalized-preflight.json`. Workers publish separate checkpoints every 250 training images and preserve their source studies and caches. Use `python -m examples.mnist_paper_check plan --output NEW_DIR`, then `run --output NEW_DIR --seed SEED` for each planned seed, then `summarize --output NEW_DIR`. Prefix commands with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu` for the measured single-threaded CPU setup. The archived v1 plan requires the source studies and recorded preflight locally. The [v2 pilot instructions](#rebuilding-the-lif-pilot) use a new study without that preflight. The pilot saves model checkpoints but its CLI cannot resume an interrupted training loop.

All three seeds completed. The primary result is **51.88% class-average accuracy with triplet STDP versus 30.63% without STDP**, a mean gain of **21.25 percentage points**. Each seed improved: +18.875, +22.250 and +22.625 points. These are validation results after 1,000 training images, not canonical MNIST test accuracy.

| Model and condition | Class-average spikes (primary) | Spike ridge | Spikes + centered-voltage ridge |
| --- | ---: | ---: | ---: |
| Conductance-LIF, initial | 27.67% | 25.08% | 59.04% |
| Conductance-LIF, normalization + theta, no STDP | 30.63% | 27.92% | 54.33% |
| Conductance-LIF, normalization + theta + triplet STDP | **51.88%** | **45.63%** | 62.79% |
| Cached Izhikevich, initial | 32.88% | 38.13% | 64.29% |
| Cached Izhikevich, normalization only | 35.21% | 37.63% | 65.17% |
| Cached Izhikevich, normalized STDP | 35.42% | 37.17% | 65.13% |

Each cell averages seeds 201–203 with the same original 100 readout rows and 800 validation rows. The Izhikevich centered-voltage figure is 65.13% here because this comparison uses one fixed readout set. The preceding 62.54% result averages 100 alternative readout sets; it is a different experiment, not a later regression or an improvement measured by this pilot.

Adding triplet STDP also improved the reference's two secondary decoders over its no-STDP control in every seed: mean gains were +17.71 points for spike ridge and +8.46 points for centered-voltage ridge. The cached Izhikevich gains against its own normalization control were +0.21, −0.46 and −0.04 points for the three respective decoders. This establishes an STDP benefit within the reference pilot's paired protocol. It does not establish which difference from the Izhikevich model caused the benefit, or an overall accuracy win: the old model scores higher with these fixed centered-voltage decoder settings.

Reference weights changed by 5.81–6.11% in relative L1 distance from the no-STDP control. No weights reached zero or the upper bound. Mean column cosine and weight entropy increased slightly, so these summaries do not establish sharply differentiated digit receptive fields. After STDP, 58–66 of 400 neurons remained silent on the 100-row readout set, versus 60–71 in the no-STDP control. The gain therefore is not accompanied by a large difference in the number of readout-active neurons.

Training needed 1,056–1,062 presentations per arm, including retries. Three concurrent single-threaded CPU workers finished in about 22.1 minutes wall time; each spent 14.4–14.5 minutes training its paired arms and 7.6–7.7 minutes extracting all three conditions. These are timings under concurrent load, not isolated performance benchmarks. All workers exited successfully. The aggregate replayed all 27 reference decoder outputs and verified source, checkpoint and cache preservation; an independent class-average calculation also reproduced all 7,200 primary predictions and checked their labels. The complete aggregate is `results/20260912-paper-triplet-pilot/summary.json`.

This pilot supports continuing work on the isolated reference. Numerical equivalence and grid sensitivity still need checking before a paper-replication claim or long training run. The shared validation set, one small readout set and three initialization seeds also limit generalization. No production default or Iris behavior was changed, and the 180,000-presentation paper schedule was not launched.

### Train-only spike/voltage decoder selection

On the frozen triplet-reference caches, selecting the relative feature weight and ridge regularization raised the STDP condition from **62.79% to 70.38% mean validation accuracy**, a gain of **7.58 percentage points**. No network was retrained and no new responses or labelled examples were collected. Seeds 201, 202 and 203 reached 68.00%, 70.63% and 72.50%, improving over their respective fixed decoders by 6.75, 8.75 and 7.25 points.

`examples.mnist_paper_readout_tuning` records its grid and folds before selection. Each network uses the same 100 labelled readout rows, ten per digit, with five-fold stratified cross-validation repeated three times. Each fold fits on 80 rows and predicts 20; the scaler is fitted only on its 80 training rows. Voltage features are centered within each image. The relative block weights are applied after standardization so the scaler cannot undo them.

The fixed grid contains 49 candidates: voltage/spike feature multipliers of 0, 0.25, 0.5, 1, 2 and 4, plus voltage-only, crossed with ridge alpha values 0.01, 0.1, 1, 10, 100, 1,000 and 10,000. Exact CV-count ties prefer stronger regularization, then weights closest to equal balance, then the recorded candidate order. Initial, no-STDP and STDP conditions receive identical folds and search budgets. Each chooses its own parameters; these are not new universal defaults.

The selection command loads only the readout arrays and saves all nine selections before the evaluation command accesses validation features or labels. It also fixes three diagnostic choices using the same CV scores: equal weights with alpha selection, spike-only with alpha selection, and voltage-only with alpha selection. Each chosen decoder is then refitted on all 100 readout rows and evaluated once on the existing 800 validation rows. Validation accuracy never chooses a candidate, diagnostic method or seed. The reported CV scores are selection scores, not unbiased estimates of generalization.

| Decoder | Initial network | Normalization + theta, no STDP | Normalization + theta + STDP |
| --- | ---: | ---: | ---: |
| Fixed equal weights, alpha 1 | 59.04% | 54.33% | 62.79% |
| Equal weights, CV-selected alpha | 66.13% | 61.25% | 67.96% |
| Spike-only, CV-selected alpha | 30.79% | 30.75% | 46.58% |
| Voltage-only, CV-selected alpha | 70.00% | 67.17% | 69.83% |
| Joint CV selection of weight and alpha | 69.83% | 67.17% | **70.38%** |

For STDP seed 201, joint selection chose voltage multiplier 2 and alpha 1,000; seeds 202 and 203 chose multiplier 4 and alpha 10,000. Spike weight remains 1. Changing alpha alone reaches 67.96%, so much of the gain over the old 62.79% decoder does not require a different balance between the signals.

Combining the signals adds only 0.54 points on average over the voltage-only diagnostic. Its per-seed differences are −0.75, −0.50 and +2.875 points, so this pilot does not establish a consistent advantage from adding spikes to a tuned voltage decoder. The jointly selected STDP decoder also exceeds the jointly selected initial network by only 0.54 points, and its no-STDP control by 3.21 points. Thus the larger spike-only STDP effect in the preceding pilot should not be confused with the source of the roughly 70% combined accuracy. The old Izhikevich model was not retuned in this experiment; its earlier 65.13% fixed-decoder result is not an equal-search architecture comparison.

Selection took 12.9 seconds and evaluation 2.0 seconds with one CPU thread, while the test suite also ran. These are decoder-only timings, excluding process startup and initial provenance checks. The output directory `results/20260912-paper-readout-tuning` contains `plan.json`, `selection.json`, the complete `summary.json`, fold predictions, source snapshots and pickle-free fitted decoder states. Each state includes the scaler, feature-block weights, linear coefficients, intercept and classes, together with its source-network identity. All nine original baseline prediction arrays reproduced exactly, and all 45 exported decoders reproduced their saved predictions after reload. Independent scikit-learn refits verified 36,000 validation predictions and 465 selected-candidate CV folds. Source, response-cache and checkpoint hashes were preserved.

All 22 new tests passed, including fold-local scaling, train-only selection without validation arrays, endpoint weights, deterministic ties, baseline equivalence and decoder-state replay. The full CPU suite passed **855 tests with two accelerator probes skipped**; the report is `results/20260912-paper-readout-tuning-tests.xml`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_readout_tuning plan --output results/paper-readout-repeat
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_readout_tuning select --output results/paper-readout-repeat
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_readout_tuning evaluate --output results/paper-readout-repeat
```

Each stage refuses to overwrite an existing result. The source pilot must be available locally. This remains an exploratory analysis of a repeatedly inspected validation set, one small readout set and three fixed networks. The following fresh-image evaluation checks this improvement without refitting. No canonical test run, production change or Iris modification was made.

### Frozen-decoder evaluation on fresh MNIST images

The frozen combined STDP decoder reached **69.27% mean accuracy on 1,000 new images**, compared with 70.38% on the preceding 800-row validation set. On the same new images, its old fixed decoder scored 61.10%: the paired gain from decoder tuning is **8.17 percentage points**, positive in all three seeds. Their combined accuracies were 66.90%, 70.50% and 70.40%, with respective fixed-decoder gains of 6.60, 8.80 and 9.10 points. These are fresh validation measurements, not canonical MNIST test scores.

| Frozen decoder | Initial network | Normalization + theta, no STDP | Normalization + theta + STDP |
| --- | ---: | ---: | ---: |
| Fixed equal weights, alpha 1 | 56.53% | 54.30% | 61.10% |
| Equal weights, previously selected alpha | 64.07% | 61.80% | 67.33% |
| Spike-only, previously selected alpha | 30.90% | 29.53% | 45.27% |
| Voltage-only, previously selected alpha | 68.63% | 66.37% | 68.80% |
| Previously selected joint weight and alpha | 68.23% | 66.37% | **69.27%** |
| Original class-average spikes | 27.00% | 29.20% | 51.23% |

Each entry averages the same three fixed seeds on the same 1,000 images; this is not a set of 3,000 independent images. The planned conditional image-bootstrap 95% interval is 66.90–71.63% for the combined STDP accuracy and +6.67 to +9.77 points for its gain over the fixed decoder. The earlier 70.38% falls within the new accuracy interval, while the decoder gain remains positive on the new cohort.

The combined STDP decoder exceeds its no-STDP control by 2.90 points on average (conditional interval +1.67 to +4.10), but loses 0.30 points for seed 201. Its gain over initialization is only 1.03 points (−0.03 to +2.10), and adding spikes to the tuned voltage-only decoder gives 0.47 points (−0.37 to +1.27). The latter two intervals include zero. This supports the decoder improvement without establishing a consistent benefit from the combined readout over voltage alone or from STDP over initialization on that combined metric. The separate class-average spike readout retains its larger STDP effect: 51.23% versus 29.20% without STDP, a gain of 22.03 points.

`examples.mnist_paper_fresh_evaluation` evaluates the existing three reference seeds and their initial, no-STDP and STDP checkpoints on 1,000 new images, 100 per digit. Networks, adaptive thresholds, neuron assignments, scaler statistics, feature weights and linear decoder coefficients remain frozen. No network training, decoder fitting or parameter selection is performed. The five exported ridge decoders and the original class-average assignment are all fixed before the new responses are extracted.

The cohort is sampled from the canonical training partition with selection seed 20260913. It excludes the source lineage's 3,800 used or reserved IDs and the historic seed-42 run's 50,000 training IDs, for a union of 50,593 exclusions. The historical split is reconstructed from its archived Git revision `e26adf97`, completed-run log and empty working-tree patch; the loader's syntax tree still matches the current implementation. Reconstruction includes the interleaved test-array shuffles, which affect the random generator state for later classes. The canonical test partition is not evaluated.

Selection also excludes exact pixel duplicates of those excluded rows and duplicate images within the new cohort. Every selected ID is disjoint from the exclusions and the new set remains class-balanced. These checks cover the recorded source lineage and reconstructed historical run, not undocumented historical experiments. `plan.json` and the image snapshot are saved before scoring, with the exclusions, selected rows, source hashes, decoder identities and planned comparisons.

Evaluation retains the previous independent-image protocol: 350 ms presentation, 150 ms rest, transient reset per image, frozen weights and theta, and Poisson seeds keyed by network seed, canonical row ID and retry. Before processing new images, each worker reproduces the old 800-row predictions for all six decoders and exactly replays five old readout responses. Workers then extract the same 1,000 new rows in batches of 100. The summarizer replays predictions from the saved new responses and checks source, decoder, cache and checkpoint hashes.

The primary measurements are the STDP network's jointly selected decoder accuracy and its paired gain over the fixed equal-weight, alpha-1 decoder. Planned secondary comparisons measure STDP versus the initial and no-STDP networks, and joint versus voltage-only decoding. Bootstrap intervals resample image IDs within digit 5,000 times while keeping the three seeds paired. They describe image-sampling uncertainty conditional on these fixed networks, decoders and 100 readout labels; they do not measure variation across new training runs. Secondary intervals are not adjusted for multiple comparisons.

All three workers completed successfully in 378.9–380.5 seconds each, about 6.3 minutes, while running concurrently with one CPU thread per worker. These are timings under concurrent load, not isolated speed comparisons. All 43,200 previous predictions and all 45 selected old response replays matched exactly. The aggregate replayed all 54,000 new predictions, and an independent NumPy calculation reproduced them from the exported coefficients and saved responses. Source, decoder and checkpoint hashes remained unchanged.

The artifacts are in `results/20260913-paper-fresh-evaluation`, including the complete `summary.json`. The 17 new tests cover historical split reconstruction, row exclusion, pixel deduplication, balanced sampling, frozen decoder identity and replay, fitting-free evaluation, aggregation and paired bootstrap behavior. The full CPU suite passed **872 tests with two accelerator probes skipped**, recorded in `results/20260913-paper-fresh-evaluation-tests.xml`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_fresh_evaluation plan --output results/paper-fresh-repeat
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_fresh_evaluation run --output results/paper-fresh-repeat --seed 201
# Repeat the run command for seeds 202 and 203, then summarize.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_fresh_evaluation summarize --output results/paper-fresh-repeat
```

These v1 commands require the source pilot, exported decoder artifacts, archived historical logs and the original Git revision. A new v2 plan reconstructs the historical training exclusions from the dataset without the old logs. Repeating the fixed plan reproduces the same cohort; it does not create another independent fresh evaluation. Results and checkpoints remain local under the ignored `/results/` directory. Iris, production defaults and the reference's timestep/integrator are unchanged, so this experiment does not resolve the numerical-equivalence questions identified above.

### Frozen-inference timestep sensitivity

On the 100-image diagnostic subset, the frozen combined STDP decoder scored 65.67%, 65.00% and 65.33% at 0.5, 0.25 and 0.125 ms respectively, with input exposure held fixed. This small net accuracy change does not imply unchanged responses: 8.67% of paired predictions differ between the coarsest and finest grids. The paired accuracy change is −0.33 percentage points, with a conditional 95% interval of −2.67 to +2.00. These subset scores do not replace the preceding 69.27% measurement on all 1,000 images.

| Frozen decoder and network | 0.5 ms | 0.25 ms | 0.125 ms |
| --- | ---: | ---: | ---: |
| Joint, initial | 62.67% | 64.67% | 64.00% |
| Joint, no STDP | 60.33% | 61.67% | 62.33% |
| Joint, STDP | 65.67% | 65.00% | 65.33% |
| Class-average spikes, no STDP | 29.67% | 29.00% | 32.67% |
| Class-average spikes, STDP | 53.00% | 48.00% | 49.67% |

The table uses `fixed_exposure` and averages three seeds on the same 100 images. STDP's combined-readout margin over the no-STDP control decreases from 5.33 to 3.00 points; the finest-grid interval is 0.00 to +6.33. Its margin over initialization is 1.33 points at the finest grid, with an interval of −1.67 to +4.67. The class-average spike benefit survives refinement: +17.00 points over no STDP at 0.125 ms, interval +11.00 to +23.00, positive in each seed. The combined-readout evidence remains much weaker than the spike-based learning effect.

Spike responses remain sensitive to timestep. In the STDP condition, the mean total excitatory spikes per scored presentation decreases from 16.61 to 13.95 to 12.64, a 23.92% reduction from the coarsest to finest grid. Adjacent-grid spike-count L1 differences decrease from 74.78% to 58.09%, normalized by the source grid's total spike count; this measures count redistribution across neurons, not a percentage of missing spikes. Centered-voltage RMSE decreases from 0.331 to 0.219 mV. Despite these smaller differences, 29.67% of class-average predictions still change between 0.25 and 0.125 ms. The aggregate combined score is less sensitive than the underlying spike patterns; numerical convergence has not been established.

Retry changes have a smaller effect on the combined decoder. At 0.125 ms, eight of the 300 STDP seed-image pairs produce fewer than five spikes under fixed exposure. The adaptive policy accepts a different attempt on ten pairs, with no exhausted budgets, and scores 65.00% rather than 65.33%. Total extra attempts increase from 14 at 0.5 ms to 20 at 0.125 ms. No condition or grid exhausts the retry cap.

`examples.mnist_paper_grid_check` compares 0.5, 0.25 and 0.125 ms timesteps on the existing reference networks and frozen decoders. It uses 100 images, ten per digit, selected from the preceding 1,000-row cohort using seed 20260914. Selection depends only on labels and the declared random seed, not predictions. These are reused diagnostic images, not another fresh accuracy evaluation. All three network seeds and their initial, no-STDP and STDP conditions share the selected rows.

The diagnostic generates the original 0.5 ms Bernoulli-Poisson tape for each image and attempt, then inserts empty timesteps to replay those events at identical physical times on finer grids. Integer input-delay indices are multiplied by the refinement factor, keeping physical delays unchanged. Presentation and rest durations, weights, theta, neuron assignments and every fitted decoder parameter stay fixed. No learning, theta adaptation, decoder refitting or hyperparameter selection occurs.

Two retry policies distinguish changes in the neural response from changes in input exposure. The primary `fixed_exposure` policy runs the same number of attempts used by the original 0.5 ms evaluation and scores that final presentation on every grid, even if it produces fewer than five excitatory spikes. The secondary `adaptive_retry` policy scores each grid's first presentation with at least five spikes, retaining state between attempts as before. Both policies share the same trajectory until their scoring points differ. An exhausted adaptive retry budget is recorded as an abstention and counted as an error; the image is never dropped. The original runner would raise on such exhaustion.

Before accepting results, both policies at 0.5 ms must reproduce the selected cached spike counts, mean voltages, attempt counts and all six decoder predictions exactly. The study pins the source cohort, prior summaries, response caches, checkpoints, decoder artifacts and source files in its plan. The summarizer checks hashes and replays predictions from each saved response. It reports paired accuracy changes, prediction disagreement, spike-count L1 differences, centered-voltage RMSE and retry effects. Conditional intervals use 5,000 within-digit image-bootstrap samples, keeping network seeds paired; they do not describe uncertainty across new training runs.

All nine network/condition combinations completed; the three concurrent CPU workers took 150.8–151.9 seconds each. These are whole-diagnostic timings under concurrent load, with part of the test suite overlapping the run, not per-grid speed comparisons. All 900 coarse-grid responses and their 5,400 decoder predictions reproduce the earlier caches exactly under both retry policies. An independent NumPy calculation reproduced all 32,400 saved predictions across grids and policies. Source, checkpoint and decoder hashes remained unchanged. The 22 new tests cover coupled event timing, physical delays, frozen-state preservation, exact coarse replay, retry-policy separation, exhaustion, balanced selection, response metrics and worker/summary integration. The full CPU suite passed **894 tests with two accelerator probes skipped** in 46.59 seconds, recorded in `results/20260913-paper-grid-check-tests.xml`.

The experiment directory is `results/20260913-paper-grid-check`, including the complete `summary.json`. To reproduce the protocol in a new directory:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_grid_check plan --output results/paper-grid-repeat
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_grid_check run --output results/paper-grid-repeat --seed 201
# Repeat the run command for seeds 202 and 203, then summarize.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_grid_check summarize --output results/paper-grid-repeat
```

The commands require the preceding fresh-evaluation artifacts and their source lineage locally. Plans and worker directories cannot be overwritten, and an interrupted worker has no resume support. Raw artifacts remain under the ignored `/results/` directory.

This tests the timestep sensitivity of frozen inference, including threshold, refractory, recurrent-event and voltage-sampling discretization. The networks and decoder coefficients were fitted at 0.5 ms; the study does not test numerical convergence of STDP training, independent continuous-time Poisson input or equivalence to Brian or the published model. The finest grid is not ground truth, and no convergence tolerance is asserted. The following diagnostic examines timestep sensitivity during the first 50 training images; longer-training convergence remains untested. Iris, the production simulator and reference defaults remain unchanged.

### Early-training timestep sensitivity

After 50 training images, changing timestep alters the learned weight changes by an amount comparable to the learning signal itself. The STDP-minus-control weight L1 difference averages 0.399%, 0.349% and 0.327% of control weight at 0.5, 0.25 and 0.125 ms respectively. Between the two finest grids, the trained weights differ by 0.432% of source-grid weight, while their STDP-minus-control components differ by 124.13% of the source-grid learning component. The absolute weight difference is small, but it is not small relative to the early STDP effect. This does not measure an accuracy loss or improvement.

| Training-grid comparison | Trained-weight L1 difference | Difference relative to learning component | Trained-theta RMSE |
| --- | ---: | ---: | ---: |
| 0.5 → 0.25 ms | 0.526% | 131.70% | 0.259 mV |
| 0.25 → 0.125 ms | 0.432% | 124.13% | 0.223 mV |
| 0.5 → 0.125 ms | 0.480% | 121.24% | 0.219 mV |

Entries are arithmetic means of the three per-seed metrics after 50 images, not independent replications of each individual synapse. For the 0.25 → 0.125 ms comparison, the learning-component difference is 121.96%, 128.12% and 122.32% for seeds 201, 202 and 203. The adjacent-grid weight differences decrease with refinement, but remain large relative to the early learned component. These measurements do not establish convergence or identify the finest grid as correct.

The common-grid probes also expose a contribution from adaptive thresholds. No-STDP weights, physical input delays and probe configurations match exactly across training grids; after transient reset, theta is the only differing parameter used by the probe. Nevertheless, the 0.25 → 0.125 ms training comparison gives a mean centered-voltage RMSE of 0.256 mV and a normalized spike-count L1 difference of 87.69% in that control. Threshold history alone therefore changes these responses. In the STDP arm, where both weights and theta differ, the corresponding measurements are 0.338 mV and 92.58%. This comparison does not separate the relative contributions of weights and theta within the STDP arm; the following frozen-swap experiment tests those response changes separately.

`examples.mnist_paper_training_grid` compares early learning at 0.5, 0.25 and 0.125 ms, using the first 50 images of each original seed's 1,000-image training permutation. Seeds 201, 202 and 203 retain their original initialization and image order. Each timestep has a matched no-STDP arm, with normalization and adaptive theta active in both arms. The six arms within a seed receive identical input events and physical delays, including the original coarse STDP arm's retry count and intensity for every image. Fine grids do not choose extra attempts when their responses fall below the acceptance threshold.

Training preserves electrical and trace state between presentations, through rest and across images. The initial checkpoint's below-rest membrane voltages are preserved when refining the grid; the transient reset used for independent inference would change the training protocol. Each arm normalizes weights before every attempt. The STDP arm learns during presentation and rest, while the control has learning disabled throughout. Both retain theta adaptation. The coarse pair must exactly reproduce the original run's accepted excitatory/inhibitory spike counts, control spike counts and retry decisions on all 50 images.

The study records weight and theta differences after 10, 25 and 50 images. Weight L1 differences between trained grids are normalized by the source grid's total absolute weight. A separate ratio compares the difference between grids' STDP-minus-control weight changes with the size of that learning component on the source grid. This ratio can exceed 100%; it is not an error rate or an accuracy score. No-STDP weights must remain exactly equal across grids because they undergo the same normalization operations. Their theta values may differ because spiking activity differs.

After training, the initial network and all six learned states respond to the same 20 probe images on a common 0.125 ms inference grid. The probe set contains two images per digit, selected with seed 20260915 from the preceding 100-image diagnostic subset; it is disjoint from the 1,000-row training pool but has already been inspected in earlier evaluations. Each probe uses the same coarse-grid Poisson events, one 350 ms presentation and 150 ms rest, frozen weights and theta, and transient reset per image. There are no retries or omitted low-activity images. The common inference grid separates the effect of learned weights and theta from a change in inference timestep. No classifier is fitted and no accuracy is calculated.

The plan pins source files, original training records and checkpoints, input snapshots and probe IDs before execution. Final checkpoints contain the complete network state. The summarizer verifies checkpoint and probe-cache hashes and recomputes final weight/theta and probe metrics from the saved arrays. All 18 trained/control checkpoints completed, along with 420 probe responses. The coarse training pair exactly reproduced the original records for all 150 seed-image pairs. Seeds 201, 202 and 203 used 56, 58 and 54 presentation attempts respectively, with identical physical exposure in every arm of each seed. Two of the 150 fine-grid STDP final presentations fell below five spikes; both remained in the matched-exposure experiment.

The three concurrent CPU workers completed in 87.4–90.4 seconds each, including probes and checkpoint verification. The test suite overlapped training, so these are diagnostic completion times, not isolated performance comparisons. A separate check reloaded every final checkpoint, verified physical exposure and delays, checked all coarse records, and exactly replayed two probes per state: 42 response replays including the initial networks. Source hashes and initial checkpoints stayed unchanged. The 14 new tests cover preservation of initial voltages, full-state coarse-training replay, zero-rate controls, fixed exposure, rejection of mismatched records, common-grid probes, retained silent rows and saved-artifact aggregation. The full CPU suite passed **908 tests with two accelerator probes skipped** in 43.39 seconds; its report is `results/20260913-paper-training-grid-tests.xml`.

Artifacts, including the complete `summary.json`, remain local in `results/20260913-paper-training-grid` under the ignored `/results/` directory.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_training_grid plan --output results/paper-training-grid-repeat
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_training_grid run --output results/paper-training-grid-repeat --seed 201
# Repeat the run command for seeds 202 and 203, then summarize.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_training_grid summarize --output results/paper-training-grid-repeat
```

These commands require the preceding inference diagnostic and its source lineage locally. Existing plans and worker directories cannot be overwritten; interrupted workers have no resume support. Fifty training images test only an early prefix, not convergence over 1,000 or 50,000 images. All grids retain coarse-quantized input events and delays, and the common 0.125 ms probe grid is not ground truth. The experiment does not establish equivalence to Brian or the paper, select a production timestep, change Iris or alter simulator defaults.

### Frozen weight and threshold swaps

Holding theta fixed does not remove response differences between the STDP training grids. In the primary 0.25 → 0.125 ms comparison, changing only the weights gives a mean normalized spike-count L1 difference of 134.82% and centered-voltage RMSE of 0.362 mV. Changing both weights and theta gives 92.58% and 0.338 mV. Thus the learned weight differences still affect responses when the theta vector at inference is held constant; theta at inference is not their sole cause. This does not exclude theta's earlier influence on weight learning.

| STDP response change, 0.25 → 0.125 ms training grids | Spike-count L1 / baseline count | Centered-voltage RMSE |
| --- | ---: | ---: |
| Weights only, theta held at the 0.25 ms checkpoint | 134.82% | 0.362 mV |
| Theta only, weights held at the 0.25 ms checkpoint | 131.71% | 0.279 mV |
| Weights and theta together | 92.58% | 0.338 mV |
| Factorial interaction | 223.36% | 0.436 mV |

Entries are arithmetic means of the three per-seed response norms on the same 20 images. The spike percentages measure summed changes in per-neuron counts relative to the original response count, not accuracy loss, the fraction of erroneous spikes or shares of a causal effect. The weight-only spike differences exceed the joint differences in all three seeds. Holding theta at the other endpoint also leaves a large weight effect: 148.31% spike L1 and 0.344 mV voltage RMSE, using the same baseline denominator. The interaction is substantial; individual swaps do not predict the jointly changed response by simple addition. These results do not support fixing theta as a numerical remedy for the STDP network.

The no-STDP control behaves differently. At fixed theta, all three weight sources produce exactly identical spikes and mean voltages for every probe and seed. Weight-only terms and interactions are exactly zero. Its joint 0.25 → 0.125 ms difference is fully reproduced by changing theta alone: 87.69% spike L1 and 0.256 mV voltage RMSE. This verifies the earlier inference that theta is the only differing probe parameter in that control, without extending that conclusion to the trained STDP weights.

`examples.mnist_paper_theta_swap` separates the effects of weights and adaptive thresholds in the completed 50-image training diagnostic. For each seed and each STDP/no-STDP condition, it evaluates all nine combinations of weights and theta from the three training grids. Swaps stay within the same seed and condition. Theta is fixed to an existing learned vector during each probe, not removed or set to a newly selected value. No network is retrained and no classifier is fitted.

The experiment reuses the same 20 balanced probe images, Poisson events, physical delays, 0.125 ms inference grid, single-presentation exposure and transient reset. Weights and theta remain frozen during inference, with no retries or omitted silent images. Every original weight/theta pairing must exactly replay its saved response. The no-STDP weights are identical across training grids, so every pairing with the same theta must also produce identical responses; this is checked on spike counts and mean voltages, not only summary norms.

The primary comparison uses the 0.25 and 0.125 ms training checkpoints. Comparisons involving 0.5 ms are secondary. For each pair, let A be the source checkpoint's response, B the response after replacing only its weights, C the response after replacing only its theta, and D the response after replacing both. The report measures B−A, C−A and D−A, plus the interaction D−B−C+A. It also measures D−C and D−B, which test the weight and theta changes at the opposite endpoint. These signed response changes have an exact additive decomposition; their norms do not add and are not unique percentage shares of the joint effect.

All spike L1 changes within a comparison use A's total spike count as the denominator. If A is entirely silent, that relative metric is undefined and the absolute change is retained. Centered-voltage RMSE removes the mean across neurons within each image. Results describe response sensitivity on these fixed, previously inspected images, not accuracy, independent training replications or evidence that a swapped network is better.

The plan pins the 18 source checkpoints, original probes, images and source code before execution. The summarizer checks cache hashes, exact diagonal replay and fixed-theta control equality, then recomputes the factorial metrics from saved responses. All 54 parameter combinations completed, producing 1,080 responses; all 360 original-pairing responses exactly match their source caches. A separate check reconstructed the swaps from the saved checkpoints and replayed one image for each off-diagonal pairing, reproducing all 36 responses exactly. An independent contrast-matrix calculation verified all 108 spike-L1/voltage-RMSE contrast pairs. Source files and checkpoints remained unchanged.

The three concurrent CPU workers took 78.6–79.4 seconds each, with the test suite overlapping the run; these are completion times, not isolated performance comparisons. The 12 new tests cover donor compatibility, source-state preservation, fixed-theta equality, signed factorial interactions, endpoint anchors, silent baselines, voltage centering, diagonal replay and worker/summary verification. The full CPU suite passed **920 tests with two accelerator probes skipped** in 41.14 seconds, recorded in `results/20260913-paper-theta-swap-tests.xml`. Artifacts, including the complete `summary.json`, remain under the ignored `/results/` directory in `results/20260913-paper-theta-swap`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_theta_swap plan --output results/paper-theta-swap-repeat
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_theta_swap run --output results/paper-theta-swap-repeat --seed 201
# Repeat the run command for seeds 202 and 203, then summarize.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_theta_swap summarize --output results/paper-theta-swap-repeat
```

The source training diagnostic and its earlier artifacts must be available locally. Existing plans and workers cannot be overwritten, and interrupted workers have no resume support. Swapping theta after training does not undo its influence on the weights learned during training, nor does it test training with theta adaptation disabled. The common probe grid is finite and the training prefix is short. This diagnostic does not establish convergence, identify a faulty equation or change Iris, the production simulator or any default.

### Deterministic spike-timing and refractory audit

`examples.mnist_paper_timing_check` distinguishes a refractory implementation defect from the reference's finite-grid timing errors. It explicitly selects historical v1 dynamics and uses isolated cells and a two-excitatory/two-inhibitory circuit with initial conductance pulses, no image dataset, no learning and frozen theta. The original audit made no model changes. The independent comparison integrates the frozen conductance equations with DOP853, locates threshold crossings as events, clamps voltage during the absolute refractory interval and delivers recurrence at each spike's timestamp.

The recurrent test exposes a concrete route from timing error to a changed spike count. With initial excitatory conductances 80 and 35, the event-located solution fires the first excitatory cell at 0.327742 ms and its inhibitory partner at 0.843001 ms; the second excitatory cell is suppressed. The grid implementation produces:

| Timing method | First inhibitory spike | Competing excitatory cell fires? |
| --- | ---: | --- |
| Event-located ODE | 0.843001 ms | No |
| 0.5 ms grid | 1.5000 ms | Yes, at 1.5000 ms |
| 0.25 ms grid | 1.2500 ms | Yes, at 1.2500 ms |
| 0.125 ms grid | 1.0000 ms | No |
| 0.0625 ms grid | 0.9375 ms | No |

The first excitatory spike and its partner's inhibitory spike each acquire grid-timing error. At 0.25 ms, inhibition is delivered at the 1.25 ms boundary, after the competing cell has crossed threshold during the preceding interval. Step-by-step conductance checks confirm that recurrent delivery occurs at the boundary matching the emitted spike timestamp: there is no additional hidden transmission step. Agreement of spike counts at 0.125 ms in this example does not establish timing convergence; the first inhibitory spike remains about 0.157 ms later than the event-located result.

Voltage integration error also matters near threshold. An isolated excitatory cell with initial conductance 25 crosses threshold at 2.393269 ms in the event-located solution, but first spikes at 3.0 ms on the 0.5 ms grid. This exceeds simple upward timestamp rounding, which would give 2.5 ms. In a separate unreset-voltage check at 2.5 ms, the high-accuracy solution is −51.893863 mV, above the −52 mV threshold; the 0.5 ms integration gives −52.011939 mV, still below it. Refining to 0.25, 0.125 and 0.0625 ms gives −51.923514, −51.901284 and −51.895718 mV. The smooth integration error decreases, but threshold detection turns a small voltage bias into a whole-step timing difference.

There is also a reproducible decimal-grid refractory defect. The reference compares floating-point elapsed times with the refractory duration. Under a strong drive that forces a spike in the first unblocked interval, the expected inter-spike spacing is the refractory grid budget plus one integration interval. The dyadic 0.5, 0.25, 0.125 and 0.0625 ms grids meet that check exactly. At 0.2, 0.1 and 0.05 ms, rounding sometimes delays release by one extra step. For example, at 0.1 ms the release check subtracts a stored spike time of 20.500000000000004 ms from 25.5 ms and obtains 4.9999999999999964 ms, incorrectly retaining a 5 ms refractory block. Over the 40 ms test, excitatory/inhibitory interval mismatches number 1/1, 1/4 and 2/5 respectively. This defect does not explain the preceding MNIST differences, which used dyadic grids.

The audit proposed integer grid accounting for refractory release and finer integration and threshold/event timing throughout the recurrent circuit. Relabelling an already-computed spike with an interpolated timestamp would not repair its downstream inhibition or learning history. These corrections were subsequently implemented in [reference v2](#corrected-reference-dynamics-v2), with separate checkpoint versions.

The audit covers eleven deterministic pulse/circuit cases at four grids and seven strong-drive refractory grids. Each event-located case is repeated with tighter tolerances and a smaller integration step cap; per-cell counts match and the largest timestamp difference is below 2.1×10⁻¹⁴ ms. The oracle is also tested against the closed-form constant-conductance firing times and refractory intervals. Whole-chunk and one-step observation produce identical reference states. These checks support the toy comparison, not equivalence to Brian or a quantified explanation of the MNIST accuracy gap.

The completed audit took 3.16 seconds on CPU. Its plan, source snapshots and results are in `results/20260913-paper-timing-check`, including `summary.json`. At that revision, the timing tests included 13 passing cases and three strict expected failures for the decimal-grid defect. The full CPU suite reported **933 passed, two accelerator probes skipped and three expected failures** in 38.97 seconds, recorded in `results/20260913-paper-timing-check-tests.xml`. A separate lineage check confirmed that the earlier experiment source files and all 18 learned checkpoints remained unchanged at audit completion.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_timing_check --output results/paper-timing-repeat
```

The command uses the project's Python environment with SciPy but needs no MNIST cache or prior experiment artifacts. It refuses to overwrite an existing directory. Results remain under the ignored `/results/` directory. Running it still audits v1 without changing any checkpoint; no training, readout fitting or accuracy measurement is performed.

### Corrected reference dynamics v2

New `ReferenceConfig()` instances select `dynamics_version=2` and `integration_substeps=8`. The input grid remains `dt=0.5` ms: Poisson draws, initial weights, delay indices and physical input-arrival times are unchanged for a given seed. Each input interval now contains eight complete 0.0625 ms updates. Conductance and voltage integration, threshold detection, recurrent transmission, presynaptic and postsynaptic STDP, theta decay and spike-triggered adaptation all use that internal clock. External arrivals still occur only at their prescribed input-grid boundaries. This is finer fixed-step integration, not an event-root solver or a claim of Brian equivalence.

Refractory release uses integer internal-tick deadlines for both populations, independently of the millisecond timestamps retained for STDP. Release occurs after exactly the configured refractory budget, without subtracting decimal floating-point spike times. Under the strong-drive test, the next spike occurs one integration interval after release. Tests cover seven input grids with both one and eight substeps: all fourteen configurations have zero incorrect refractory intervals.

The deterministic v2 check compares eleven initial-pulse cases with v1 and the independent event-located ODE solution. V2 agrees with the oracle's per-cell spike counts in all eleven cases; its largest spike-time error is 0.099691 ms. In the 80/35 competition case, the extra excitatory spike disappears and the first inhibitory spike moves from 1.5 to 0.9375 ms, versus 0.843001 ms for the oracle. For isolated excitatory conductance 25, the first spike moves from 3.0 to 2.4375 ms, versus 2.393269 ms. The unreset voltage error at 2.5 ms falls from about 0.1181 to 0.00186 mV. These measurements verify the reproduced numerical problems; they do not establish convergence on MNIST.

Substep tests also compare v2 bit-for-bit with an explicitly lifted fine-grid simulation, preserving every input event and physical delay. Both dyadic and decimal grids are checked, with learning and theta adaptation independently enabled and disabled. Counts, voltage features, weights, traces, conductances and integer release deadlines match. Checkpoint/resume and split-call tests retain queued arrivals and refractory state exactly, including recurrent events across call boundaries. Multiple spikes within a single outer input interval are counted separately.

Checkpoint envelope version 2 stores the new configuration and release arrays. Loading an unversioned configuration through `ReferenceConfig.from_dict`, or loading a version-1 checkpoint, explicitly selects v1 with one substep; its original state hashes and dynamics are preserved, including the known historical refractory defect. Golden-state tests cover a legacy decimal-grid trajectory with delays and learning. An additional read-only comparison loaded seed 201's initial, no-STDP and 1,000-image STDP checkpoints with both the archived implementation and current loader, then reproduced a short continuation exactly. No existing checkpoint was rewritten or automatically converted.

Old source-pinned experiment plans intentionally reject the modified source files. Replaying those plans requires their archived sources, not replacing their recorded hashes. The historical grid-study runners reject v2 inputs because their integration-grid labels assume one update per input step. A new v2 grid study needs an explicit substep-aware protocol. New pilot plans do record v2; previous decoder parameters and response caches must not be presented as v2 measurements. Mean-voltage features now average all internal endpoint samples, so that readout input has changed too.

The completed deterministic check took 3.23 seconds on CPU; its plan, source snapshots and results are in `results/20260913-paper-dynamics-v2-check`. The final full CPU suite passed **972 tests**, with two accelerator probes skipped and no expected failures, in 42.43 seconds (`results/20260913-paper-dynamics-v2-final-tests.xml`). The former expected failures now explicitly characterize v1's retained defect; separate v2 tests require exact release. Run the deterministic comparison without MNIST data or training:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_dynamics_check --output results/paper-dynamics-v2-repeat
```

The 69.27% fresh-validation result remains a historical v1 score. This deterministic validation launched no MNIST training, readout fitting or accuracy evaluation. Eight internal steps increase simulation work. The following short study measures their cost and early-training sensitivity; Iris and the production `src/` simulator are unchanged.

### Matched v1/v2 early-training check

The 50-image comparison completed for all three seeds. V1 exactly reproduced both historical final checkpoint states per seed, but halving v2's internal step still changed its learned state and neuron-level responses substantially. The similar total spike counts at the two v2 resolutions do not establish stable activity patterns or an accuracy improvement. The 1,000-image pilot was not launched.

`examples.mnist_paper_version_check` compares historical v1 with corrected v2 at 0.0625 ms and half-step v2 at 0.03125 ms. The input grid remains 0.5 ms in every condition. Each seed, 201–203, starts from its original normalized checkpoint, including the below-rest initial voltages, and replays its first 50 training images. The original v1 STDP arm fixes every retry: 56, 58 and 54 presentations respectively. All versions and no-STDP controls receive the same input events, physical delays, normalization operations and simulated duration. Theta adapts in both arms, and STDP remains active during rest in the trained arm. The finer versions do not choose their own exposure.

The primary numerical comparison is v2 against half-step v2. Weight and theta diagnostics are saved at 10, 25 and 50 images. Training responses retain each neuron's spike count and mean voltage on the final prescribed attempt, including attempts below the usual minimum spike count. These voltage features use each version's own internal sampling grid. After training, the six learned states per seed are probed on the same 20 reused, class-balanced images at one common v2 0.03125 ms grid. Weights and theta are frozen; transient state resets before each image; there are no retries or omitted silent rows. The common-grid responses compare learned weights and theta without also changing the inference integrator. No classifier or accuracy metric is computed.

The plan verifies historical code against archived source snapshots while separately pinning the current runner and reference. It does not replace old hashes or require historical source files to match the modified working tree. V1 must reproduce every original retry decision and accepted spike count, then match both complete 50-image checkpoint state hashes. Summarization reloads all new checkpoints and response caches and recomputes the final metrics. Existing inputs and checkpoints remain read-only; new output directories cannot be overwritten, and interrupted workers do not support CLI resume.

Each worker records elapsed and process CPU time separately for every version/learning arm. The measured region includes normalization, presentation and rest, but excludes tape generation, diagnostics and checkpoint writes. Versions are interleaved within each image and the three seed workers may run concurrently. These measurements describe this short comparison, not isolated throughput or the cost of a 1,000-image run.

The following metrics average the three seeds in the STDP arm. Spike distance is the L1 difference between per-neuron counts divided by the source model's total spike count, not a percentage of wrong classifications. The learning-component distance compares `W_STDP − W_control` between versions and divides by the source component's L1 norm.

| Change after 50 training images | V1 → v2 | V2 → half-step v2 (primary) |
| --- | ---: | ---: |
| Weight L1 / source total weight | 0.4550% | 0.3194% |
| Learning-component relative L1 | 114.57% | 102.80% |
| Theta RMSE | 0.222 mV | 0.133 mV |
| Common-probe spike distance | 98.42% | 78.40% |
| Common-probe centered-voltage RMSE | 0.301 mV | 0.253 mV |
| Exactly matching common-probe spike vectors | 0/60 | 5/60 |

The v2-to-half-step weight distance is small compared with all incoming weights, but similar in size to the STDP-induced change itself: the trained/control weight distance averages 0.3093% for v2 and 0.3099% for half-step v2. The primary learning-component distance ranges from 87.45% to 112.97% across seeds; common-probe spike distance ranges from 70.98% to 84.72%. Meanwhile, total common-probe activity averages 11.533 and 11.517 excitatory spikes per image. Thus a nearly unchanged population count hides a redistribution across neurons.

No-STDP weights are exactly identical across all versions. Its primary common-probe spike distance is still 78.92%, with centered-voltage RMSE 0.216 mV; with the electrical state reset and inference dynamics matched, those control differences come from learned theta. This does not assign a causal share to theta in the STDP arm, where weights and theta both change and interact.

On the final prescribed training attempts, STDP activity averages 15.33 spikes per image in v1, 11.82 in v2 and 11.47 in half-step v2. V2 and half-step v2 finish below the usual five-spike minimum on 4/150 and 5/150 image/seed cases, respectively. Those responses are retained without extra retries so exposure remains matched; they are not discarded as failed samples.

| Version | Internal step | Mean process CPU time for both training arms, 50 images/seed | Relative to v1 |
| --- | ---: | ---: | ---: |
| V1 | 0.5 ms | 11.47 s | 1.00× |
| V2 | 0.0625 ms | 36.64 s | 3.19× |
| Half-step v2 | 0.03125 ms | 65.56 s | 5.72× |

Halving the v2 step costs another 1.79× in this measurement. Each worker's full training comparison took 112.5–118.8 seconds elapsed; probes took another 51.4–52.4 seconds. The three workers ran concurrently and completed in 166.2–171.5 seconds each, including checkpointing and verification. No long-run timing extrapolation was tested.

The run produced 18 final checkpoints, 900 final-attempt training responses and 360 common-grid probe responses. Summarization reloaded the checkpoints and recomputed the metrics from saved arrays. An additional check independently recomputed all 36 response-contrast metric sets and exactly replayed one probe from each of the 18 checkpoints. Source and input hashes were unchanged. The full CPU suite passed **988 tests**, with two accelerator probes skipped, in 43.50 seconds before the workers started (`results/20260913-paper-version-tests.xml`).

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_version_check plan --output results/paper-version-repeat
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_version_check run --output results/paper-version-repeat --seed 201
# Repeat run for seeds 202 and 203, then summarize.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BRAIN_DEVICE=cpu .venv/bin/python -m examples.mnist_paper_version_check summarize --output results/paper-version-repeat
```

The default source is `results/20260913-paper-training-grid`, whose local image cache and checkpoint lineage must be available. The completed run is `results/20260913-paper-version-check`, including `plan.json`, `summary.json`, source snapshots and `verification.json`. The September study measured early-training sensitivity and left classification accuracy open. The later [20-image check](#cpu-kernels-and-frozen-inference) covers only one seed. A next diagnostic should locate the first divergence on matched MNIST input and distinguish residual event-timing error from sensitivity of recurrent competition and theta. The study has no accuracy-based selection or declared numerical pass threshold; the half-step grid is finite, not ground truth. It does not trigger the 1,000-image pilot automatically.

## Completed pre-correction full MNIST run

The original process in `results/20260911-190006` completed successfully with 48.8% accuracy on 500 canonical test images, after training on 50,000 images and fitting its readout on 5,000 labelled training images. It reported 17,651.1 seconds for training, 1,192.3 seconds for readout construction and 101.4 seconds for evaluation; total wall time was 18,953 seconds, about 5h16m. The process was not interrupted or restarted.

That run used the integrator, wiring and sequential-image evaluation code loaded before the corrections. Its result does not validate the current model and is not directly comparable to the corrected small validation studies. The runner and all jobs in that batch are terminal, with return code zero. The final log is `results/20260911-190006/09_mnist_full.log`.

## Earlier corrections and measurements

The stopped diagnostic session that motivated the latest fixes found:

- Iris completed at **80.0% spike-only held-out accuracy**, with **4/30** silent samples. The voltage fallback is now reported separately instead of being folded into the primary metric.
- Grid was stopped at episode **275/500**. Deterministic evaluations fluctuated between roughly **12.5% and 40%** success and replay sometimes reduced performance; this did not establish learning above the measured **29% random baseline**.
- The reduced MNIST baseline completed at **23.0%**, well below the historical **48.0%** reduced result. Inspection found all `159,600` lateral GABA synapses at `-10`, while excitatory internal weights had collapsed from about `8` to a mean near `1.83`.

Those observations led to the following protocol/dynamics corrections:

1. Homeostatic scaling now converts the raw decayed activity count to Hz before comparing it with `target_rate`; the previous comparison was off by about `200x` at `dt=1ms` and decay `0.995`.
2. Synaptic scaling and adaptive theta can be enabled independently. MNIST freezes only scaling, preserving theta, while Grid freezes scaling for a stable minimal baseline.
3. Initial synaptic weights are clamped to their declared bounds. The current MNIST WTA therefore uses inhibition `10.0`, not the out-of-range historical `12.0`.
4. MNIST uses the canonical `60,000/10,000` split, fits intensity equalization on training data only, and requests `5,000` training examples per class. Grid now isolates direct one-hot state-to-action R-STDP and disables replay/oscillations until the minimal policy learns.
5. Validation/readout/test ran on copies with adaptive thresholds frozen and encoder noise disabled. Membrane state and short-term synaptic dynamics still evolved between images in that version; the independent-image patch above changes MNIST inference only.

The follow-up review added these corrections, verified with unit tests and synthetic networks only:

- Grid now uses 25 excitatory sensory neurons, providing all 100 state/action connections. Grid and Iris restrict credit for the full reward or punishment pulse, including newly generated spikes, and clear residual dopamine at the end.
- MNIST diagnosis resolves rest duration at call time: the reduced protocol now actually uses its configured 25 ms. The competition sweep uses only 6, 8 and 10, avoiding a duplicate run caused by clipping 12 to 10. Historical reduced results should not be assumed to have used the declared rest duration.
- MNIST readout and evaluation freeze topology and synaptic adaptation on copies, keeping neuron indices consistent even for growth experiments. The degradation benchmark's missing import has been restored. The forgetting test reuses task A's original decoder after training B; both SNN and MLP are evaluated with the task's candidate classes.
- STDP/R-STDP freeze state survives simulation steps and save/load. Eligibility decay uses elapsed milliseconds via `exp(-dt/tau)`; this does not make every simulator mechanism invariant to the integration timestep.
- Memory admits new patterns by evicting the oldest stored trace when full, including consolidated traces. Consecutive identical patterns within a region refresh the activity snapshot instead of occupying additional slots. Strength still weights replay sampling.

The subsequent batch and checkpoint diagnosis are recorded in the result directories above. Their measurements do not establish recovery of the historical accuracy.

For exact hyperparameters, read the benchmark scripts:

- `examples/iris_benchmark.py`
- `examples/grid_nav_benchmark.py`
- `examples/mnist_benchmark.py`

## Iris classification

### Compact Iris classifiers

13 December 2026

I classified **144 of 150 flowers (96.00%)** with 20 cortical neurons from the start and with a preset increase from 10 to 20 after seven epochs. Adaptive growth averaged **16.8 cortical neurons** and scored **95.33% (143/150)**. One flower separates these results. I see no clear advantage for adaptive growth here.

I retrained all five networks and logistic regression on the [same five folds as the specialization study](#iris-specialization). I used 96 training, 24 validation and 30 test rows per fold. Each network also has 80 sensory and three motor neurons. With 20 cortical neurons, that makes **103 neurons in total**.

I trained the connections to the motor neurons with reward-modulated spike-timing-dependent plasticity (R-STDP). I then compared the learned weights with a supervised calibration of the direct sensory connections. Both columns report **test results** from motor spikes alone.

![Iris accuracy before and after supervised calibration, alongside training updates relative to the network that grows from 20 to 40 cortical cells.](docs/iris-compact.png)

| Cortical neurons | Correct with learned weights | Correct after calibration | Silent after calibration | Neuron updates |
|---|---:|---:|---:|---:|
| Fixed 10 | 136/150 | 142/150 | 1 | 47,560,200 |
| Adaptive 10–20 | 137/150 | 143/150 | 1 | 50,549,640 |
| Preset 10 → 20 | 137/150 | **144/150** | 1 | 51,425,040 |
| Fixed 20 | 140/150 | **144/150** | 0 | 52,653,600 |
| Preset 20 → 40 | **142/150** | 140/150 | 0 | 62,122,280 |

Logistic regression on the same encoded inputs scored **94.67% (142/150)**. The calibrated 10-cell network matched that score and the uncalibrated 20 → 40 reference with **23.4% fewer simulated neuron updates** than the reference. The 10 → 20 schedule used 17.2% fewer updates than the reference and 2.3% fewer than starting at 20. The fixed 20-cell model gave a spike response to every test flower.

**What changed with growth?** With calibration, the three branches starting at 10 selected the same epochs in each fold (8, 8, 14, 10, 8). Adaptive growth changed just one of the fixed network's 150 decisions, correcting a versicolor error in fold 2 at a cost of 6.3% more updates. The preset schedule corrected that error and one more, a virginica in fold 4. In that fold, three ties triggered the addition of six cells. The resulting 16-cell network made the same test predictions as the 10-cell network. I see little evidence here for deciding how much to grow from ties.

**Growth decision.** After seven epochs I presented 30 training flowers, ten per species, to a frozen copy of the 10-cell model. A flower counted toward a species pair when the strongest rival produced at least as many spikes as the correct class. I excluded silent trials. For each pair with at least two such flowers I added two cells per flower, up to 20 cortical neurons in total. I made this decision once and used the uniform initialization from the [previous experiment](#iris-specialization). The preset branch always added ten cells using the same probe and order of incoming cells.

| Fold | Wrong winner | Tied with rival | Silent | Adaptive cortex |
|---|---:|---:|---:|---:|
| 0 | 0 | 1 | 0 | 10 |
| 1 | 1 | 3 | 0 | 18 |
| 2 | 6 | 0 | 1 | 20 |
| 3 | 2 | 3 | 0 | 20 |
| 4 | 0 | 3 | 1 | 16 |

Only the versicolor and virginica pair triggered growth. The adaptive cortex averaged 16.8 cells after recruitment. I kept an unchanged 10-cell branch as a control. From a separate 20-cell starting point I trained a fixed network and repeated the previous reference experiment, which adds 20 cells using all 96 training flowers.

**Readout.** I evaluated each trained network with its learned weights and with a supervised adjustment to its direct sensory-to-motor synapses. For each of the four measurements I divided the variation between species by the variation within species using only the 96 training flowers. I normalized the four ratios to average one. I then multiplied the outgoing motor weights of each measurement's 20 sensory neurons by its ratio, respecting the synaptic bounds. Petal length and width received the two largest weights in every fold. This leaves the cortical pathways unchanged. In both cases the motor neuron with the highest spike count wins. A silent response counts as an error.

**Selection and test.** I fitted feature ranges and gains within each fold. For each readout I chose the earliest epoch with the best accuracy on 24 validation flowers among epochs 8–15. The difference between columns therefore includes the effect of selecting the epoch again. For the adaptive network, calibration and selection corrected nine test errors and introduced three. The scoring program saved all choices before evaluating any test fold. The five test folds cover 150 rows once per condition, with both copies of the repeated measurement in the same partition. The training sets overlap and I have studied Iris before. These results are exploratory.

**Cost.** I counted active neurons at each simulation step during all 15 training epochs, including the probes used to decide or initialize growth. I charged each branch for its full shared training history. The calculation excludes validation, testing, feature calibration and the work of choosing and wiring new cells. The implementation allocates an 80-cell cortical template for matching branches. These counts measure simulated updates. I did not measure speed, energy or memory savings.

#### Which connections drove the predictions?

I froze the adaptive network at the epoch I selected for the calibrated model in each fold. At those same epochs I counted **116/120** correct validation responses with the learned weights and **120/120** after calibration. These are the 24 validation trials per fold that I used to select checkpoints. They cover **80 distinct dataset rows** because some flowers appear in multiple validation folds.

![After training, blocking the cortical output cost one correct prediction. Blocking the direct sensory path silenced the motor neurons on every validation trial.](docs/iris-pathways.png)

I temporarily set one group of connections to the motor neurons to zero, then restored the weights before the next check.

- **All cortical outputs.** One prediction changed, in fold 3. The direct sensory path alone still classified 119/120 trials correctly.
- **Direct sensory outputs.** The cortex still received sensory spikes, but the motor neurons never fired. All 120 trials counted as errors.
- **Only the new cells' outputs.** In the four folds where the network grew, all 96 predictions stayed the same. The new cells could still affect other cortical neurons.

This told me which signals the trained classifier relied on. In a [follow-up with 20 cortical neurons](docs/roadmap.md#2-training-each-iris-pathway), I removed the direct path before training. The motor neurons stayed silent on all 150 test trials, yet a separate classifier identified 134 flowers correctly from cortical spikes.

[Train and score the models](docs/experiments.md#compact-iris-classifiers) · [Rebuild the figures](docs/experiments.md#rebuild-the-iris-figures) · [Training without the direct path](#can-the-cortex-learn-without-the-direct-path)

### Iris specialization

13 December 2026

I tested whether a new neuron benefits from seeing a flower the network finds difficult. **Uniform sampling within each target species scored 94.67%**, tying logistic regression. Prioritizing difficult flowers scored **91.33%**. I kept the timing, number of cells, connectivity and training order identical across the three growing networks.

| Classifier | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Test accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 20 cortical neurons | 27 | 28 | 27 | 29 | 29 | 140/150 (93.33%) |
| Grow to 40, original weights | 28 | 28 | 28 | 27 | 27 | 138/150 (92.00%) |
| Grow to 40, uniform examples | 28 | 28 | 28 | 29 | 29 | **142/150 (94.67%)** |
| Grow to 40, low-margin examples | 23 | 28 | 28 | 29 | 29 | 137/150 (91.33%) |
| Logistic regression | 27 | 30 | 28 | 28 | 29 | 142/150 (94.67%) |

Each fold column counts correct classifications out of 30. The networks also had 80 sensory and three motor neurons. All test flowers elicited motor spikes. All four networks classified every setosa correctly. The remaining errors were confusions between versicolor and virginica.

![On validation flowers, uniform examples produced the strongest average preference for the target species. The same initialization classified 142 of 150 held-out rows correctly.](docs/iris-specialization.png)

**How consistent was the result?** The low-margin rule lost five correct decisions on fold 0 and gained none on any fold. Two of those five losses were the duplicate measurements at rows 101 and 142. Counting the repeated measurement once gives 141/149 for uniform sampling and 137/149 for low margins. On fold 0, validation selected epoch 8 for low margins and epoch 10 for uniform sampling. The comparison includes that selection effect.

Uniform sampling corrected four errors relative to the original weights and two relative to the fixed 20-cell model, with no new errors in either comparison. Compared with logistic regression it corrected five mistakes and introduced five. I carried uniform sampling into the [compact network comparison](#compact-iris-classifiers).

**Did the neurons specialize?** I replayed validation from all 20 selected checkpoints and reproduced every motor spike count. For each eligible new cell I compared its mean spikes per 80 ms presentation on its target species and on its rival. With the original weights, 30 of 76 cells fired more for the target. With uniform examples, 63 did. With low-margin examples, 50 did. The corresponding mean differences were +0.008, +0.590 and +0.365 spikes. I used the same validation flowers for checkpoint selection, so this is a diagnostic of the selected models.

**Matched training.** I trained a cortex of 20 neurons for seven epochs. I then copied the same state into four branches. One kept 20 cells. The other three added the same 20 cells with identical synapses and delays. The first kept its original random weights. For the other two I rearranged the sensory weights of each new cell that had a connection to a motor neuron. All four branches continued learning through reward-modulated STDP.

**Choosing examples.** I presented all 96 training flowers without the teacher on a frozen copy. For each flower I subtracted the strongest rival's spike count from the correct motor neuron's count. I gave priority to low margins among non-silent responses. Each target had to be a species the new cell could reach through an existing motor connection. The uniform control drew a flower of the same target species without replacement. Both rules used the same rival species per cell and chose its closest example by Euclidean distance between sensory spike counts.

For each sensory connection I subtracted the rival flower's spike count from the target flower's. I assigned the largest existing weights to the largest differences, preserving the previous weight order within ties. Each cell kept its exact set of incoming weights. This supervised initialization uses training labels. The class prediction still uses only motor spikes.

Across five folds, 76 newly recruited cells had motor connections. Of the 76 low-margin examples, 30 had a stronger rival response, 31 tied and 15 had a stronger correct response. In 74 cases the target and rival were versicolor and virginica. I did not specify those species in the rule.

**Evaluation.** I used five stratified test folds of 30 flowers. Each of the 150 rows appeared in test once per method. There are 149 distinct feature vectors. I chose split seed 501 to keep the duplicate measurements together in each partition. Within each fold I used 96 training rows and 24 validation rows, with feature ranges fitted only on training data. For each branch I selected the first highest validation score in epochs 8–15, then evaluated the saved model once on the test fold. Silence counted as an error. I refitted logistic regression on the same encoded training data in every fold.

This pilot reuses the Iris dataset from earlier experiments. Its folds share training examples. I compare methods within this experiment because the earlier [growth study](#cortical-growth-on-iris) used different splits, growth schedules and selection windows.

[Code](examples/iris_specialization.py) · [Reproduction and checkpoint checks](docs/experiments.md#iris-specialization)

### Cortical growth on Iris

13 December 2026

I tested whether errors can tell a spiking classifier **when to add neurons**. On the same 90 test presentations, growing on a preset schedule gave **90.00%** accuracy and adjusting the timing from training errors gave **86.67%**. The adaptive rule corrected two mistakes and introduced five. With three overlapping splits, I see no evidence here for preferring this rule.

| Classifier | Seed 404 | Seed 405 | Seed 406 | Mean test accuracy |
|---|---:|---:|---:|---:|
| Original direct readout | 27/30 | 26/30 | 28/30 | **90.00%** |
| Fixed 20 cortical neurons | 26/30 | 27/30 | 25/30 | 86.67% |
| Fixed 80 cortical neurons | 27/30 | 27/30 | 21/30 | 83.33% |
| Preset growth | 28/30 | 27/30 | 26/30 | **90.00%** |
| Adaptive growth | 26/30 | 27/30 | 25/30 | 86.67% |
| Logistic regression on the same inputs | 28/30 | 28/30 | 27/30 | 92.22% |

Preset growth tied the original model overall, correcting three mistakes and introducing three. Two of the five regressions with adaptive versus preset growth were silent responses on seed 404. On seed 405 both schedules made identical predictions. On seed 406 all five disagreements were between versicolor and virginica.

![Both schedules grew from 20 to 80 cortical neurons. All six models selected on validation had 40 or 60 cortical neurons.](docs/iris-growth.png)

**What changed.** In the original classifier only the direct sensory-to-motor pathway learns. The 80 cortical neurons have zero output weights. In all four experimental conditions I kept the direct pathway and enabled reward-modulated STDP on the cortical output too. I applied the same dopamine pulse to the selected class on both pathways. The 80 sensory and three motor neurons were present throughout.

**Growth rule.** For each seed I drew one bank of 80 cortical cells and their connections. The two growing networks started with the same 20 cells and recruited the same three groups of 20 in order. Only active cells and connections entered the simulation. I kept existing state and weights at each addition. This tests a bounded recruitment rule, separate from the simulator's general growth controller.

- **Preset.** I added cells after epochs 3, 7 and 11.
- **Adaptive.** I allowed each addition to move one epoch earlier or later. I checked the first eight training flowers of each class on a frozen copy, without the teacher. The trigger required at least 12 responses out of 24 and at least two wrong responses. Silence counted separately. At the end of each window I added the cells even if the trigger had not fired.

All three adaptive runs waited until the first deadline. Errors triggered the next two additions in each run. I verified that the small and both growing networks had identical saved states through epoch 3 for each seed. The validation-selected models all used fewer than 80 cortical neurons, so the last addition had no effect on their test results.

**Did the new cells influence the decisions?** I reproduced the validation responses from all 15 selected checkpoints. On a copy of each growing network, I then set the direct motor output weights of the added cells to zero. This changed motor spike counts on 32 of 72 validation presentations for preset growth and 21 of 72 for adaptive growth. The predicted class changed on **six** and **one** respectively. This diagnostic leaves recurrent connections and all effects of earlier learning in place.

**Computational cost.** For each epoch I multiplied the active cortical population by its training steps and summed over 15 epochs. I measured 34.65% fewer cortical neuron updates with preset growth and 33.53% fewer with adaptive growth compared with the fixed 80-cell cortex. This count excludes the sensory and motor regions, synaptic work and the adaptive probes. I still allocated the full template. Actual time, memory and energy savings remain unmeasured.

**Evaluation.** I trained each model from scratch for 15 epochs on 96 flowers. I used the first highest spike-only score on 24 validation flowers to select a checkpoint and tested it once on 30 flowers. Silence on evaluation counts as an error. For each seed I held the split, training order and initial network bank constant. I fitted feature ranges on training data alone. Seeds 404, 405 and 406 keep both identical feature vectors (rows 101 and 142, zero-based) in training. Each model condition saw 72 distinct test flowers across its three runs.

[Reproduce the 15 runs and verify the checkpoints](docs/experiments.md#cortical-growth-on-iris)

### Iris results from 12 December 2026

I trained three new [Izhikevich networks](examples/iris_benchmark.py) from scratch with supervised reward-modulated STDP. Each seed determines a new stratified split, network initialization and training order. Each run used 96 training flowers, 24 validation flowers and 30 test flowers. I fitted the feature ranges on the training rows alone and used the same 80 encoded inputs for the network and logistic regression.

The network trained for 15 epochs. I selected the first epoch with the highest spike-only validation accuracy, froze that network and scored the test partition once. Silent outputs count as errors.

| Seed | Selected epoch | Validation | Spike-only test | Logistic regression test |
|---|---:|---:|---:|---:|
| 301 | 14 | 24/24 | 29/30 (96.67%) | 29/30 (96.67%) |
| 302 | 9 | 24/24 | 25/30 (83.33%) | 27/30 (90.00%) |
| 303 | 11 | 23/24 | 28/30 (93.33%) | 30/30 (100.00%) |
| **Mean accuracy** | | | **91.11%** | **95.56%** |

Across the three splits the network classified 82 of 90 test presentations correctly, compared with 86 for logistic regression. Every presentation produced motor spikes. All 30 setosa presentations were correct. The network classified five versicolor examples as virginica and three virginica examples as versicolor.

The 90 test presentations covered **74 distinct flowers**. Each split kept its own test rows separate, but the splits overlap. The range from 83.33% to 96.67% reflects changes in both the data split and training seed. I verified the split IDs, training-only normalization, validation selection and all test predictions from the recorded spike counts. See [commands and learning curves](docs/experiments.md#iris-and-grid-navigation).

I later found that seeds 301 and 302 each put one of the two identical feature vectors in training and the other in test. For the [growth comparison](#cortical-growth-on-iris) I reran the original model on the same new splits as the four cortical variants.

### Earlier Iris protocols

Historical pre-fix result: **86.7%** final test accuracy, with a **90.0%** checkpoint selected using the test set. This number is retained for provenance, not as a valid held-out estimate.

Research setup:


- Place-field encoding expands the 4 Iris features into `80` excitatory sensory neurons.
- The useful readout is the direct `input->motor` pathway trained with R-STDP.
- Training rewards the teacher-selected class and also punishes the strongest wrong pre-teacher response.
- Evaluation uses independent, frozen, noiseless presentations. The six identical responses are computed once and reused in the vote.
- The corrected protocol fits normalization on training data, selects checkpoints on validation data, and evaluates the test set once.

### September 12 revalidation

The builder audit found that the generic sensory region made 16 of its 80 neurons inhibitory at seed 42. Since inter-region connections use excitatory sources, those 16 encoded bins had no outgoing pathway: the direct readout contained 192 edges instead of 240. Iris now creates all 80 sensory neurons explicitly as excitatory. The same audit found 39 input-to-cortex weights above their declared maximum after the benchmark's weight boost; projection weights are now clamped after initialization. Cortex-to-motor remains zero and frozen. These are architecture/bounds corrections, not execution-only speedups.

The previous sequential evaluation retained electrical history and oscillations between samples. In a three-sample check on the untrained model, reversing sample order changed two voltage-fallback predictions; all spike-only predictions were silent in that check. Standard Iris evaluation now freezes plasticity, growth, thresholds, memory and oscillations on copies and resets transient state before each sample. `evaluate(..., independent=False)` retains the former protocol for explicit diagnostics. `evaluate(..., fast=False)` retains all repetitions within the new independent protocol. Training keeps its original rest schedule, memory replay, oscillations and fresh encoder noise at every step. Its deterministic input conversion happens once per sample.

The frozen-copy and reset helpers are shared with MNIST in `examples/_utils.py`. MNIST's wrappers preserve its existing policy switches. Tests check source-state/RNG preservation, sample-order independence, raw repeated responses, and exact fast/slow counts and predictions. A saved-state check also reproduced ten previous MNIST validation responses byte for byte after this refactor.

`python -m examples.iris_benchmark --output NEW_DIR --validation-only` records the configuration, source hashes, exact split IDs, normalization bounds, epoch metrics and immutable initial/per-epoch/selected checkpoints. The checkpoints include the shuffle RNG state after each epoch, but there is no CLI resume support. Omitting `--validation-only` retains final test scoring. Existing output directories are rejected.

The completed run retained the original 96/24/30 train/validation/test split and 15-epoch budget. It selected epoch 13 by spike-only validation accuracy: 24/24 correct, with no silent samples. Initialization was silent on all 24 validation samples. Training plus validation and recording completed in 133.64 seconds. Results and checkpoints are in `results/20260912-iris-corrected-validation`.

`python -m examples.iris_inference_check --study STUDY --output NEW_JSON --evaluate-test` reproduced the selected validation results and evaluated that checkpoint on the held-out test partition without further tuning. It classified 27/30 test samples correctly (90.0%), with no silent samples; voltage fallback therefore also scored 90.0%. Logistic regression, fitted on the same 96 training rows, scored 29/30 (96.67%). This is one seed and a small test set. It revalidates this corrected configuration; it does not isolate the accuracy effect of each correction or establish a general advantage over the baseline.

The same check timed slow/fast/fast/slow evaluation on the 24 validation samples. Median time fell from 10.270 to 1.702 seconds (6.03x), with identical spike counts and both prediction vectors. The saved checkpoint and complete source model/RNG state were unchanged. This speedup compares two implementations of the independent protocol, not independent versus historical sequential evaluation. The timing run followed training with no other benchmark launched concurrently by this task. Results and the one final test evaluation are in `results/20260912-iris-inference-and-test.json`.

A later read-only CPU replay after the MPS compatibility changes reproduced the full saved validation and test responses and predictions exactly: 24/24 validation and 27/30 test, with no silent samples. The source model, checkpoint and input files were unchanged. This checks the existing trained checkpoint under the newer code; it is not a new training run or an independent test sample.

The final test suite passed with 601 tests and two device-dependent skips. Source hashes matched at the end of both Iris runs.

Remaining checks:

- Replicate the result across network seeds and data splits.
- Separate the contributions of targeted reward, teacher timing and memory replay with matched controls.

Interpretation notes:

- Reward updates depend on the eligibility present during the pulse, so teacher and input spike timing must be measured together.
- No-response predictions count as wrong in the primary spike-only metric.

## Grid navigation

### Grid results from 12 December 2026

I trained three new [navigation policies](examples/grid_nav_benchmark.py) from scratch in the same 5 × 5 world. Each network uses 25 position neurons, four motor neurons and reward-modulated STDP. The goal is the bottom-right corner. Training rewards progress toward it and penalizes moving away or hitting a wall.

I scored the policy every 50 episodes throughout the 500-episode run, using the same 40 sampled starts for that seed. Selection maximizes 100 times the fraction of routes completed using spikes alone minus the mean number of steps. I then evaluated the selected checkpoint from each of the 24 non-goal cells, with a limit of 20 moves. If the motor neurons are silent, the highest mean voltage determines the action. Any route requiring that fallback counts separately.

| Seed | Selected episode | Spike-only successes | Successes with fallback | Mean steps, all routes | Shortest routes |
|---|---:|---:|---:|---:|---:|
| 301 | 450 | 19/24 | 5/24 | 4.958 | 17/24 |
| 302 | 350 | 23/24 | 1/24 | 4.292 | 23/24 |
| 303 | 200 | 24/24 | 0/24 | 4.500 | 20/24 |
| **All runs** | | **66/72 (91.67%)** | **6/72 (8.33%)** | **4.583** | **60/72** |

All 72 routes reached the goal. Replaying all 330 decisions from the selected checkpoints confirmed six silent steps. The shortest possible paths from the 24 starts sum to 100 moves per run, or 4.167 on average. The three seeds repeat the same grid, so these results cannot predict performance on a new layout.

**Random policy comparison.** On a separate list of 100 sampled starts per seed, the trained policies completed 280 of 300 routes using spikes alone (93.33%). A random policy reached the goal in 82 of 300 attempts (27.33%) on the same starts. These lists contain repeated cells. I report this comparison separately from the exhaustive evaluation above.

**Training stability.** Seed 303 completed all 40 selection routes using spikes at episode 200, but only 11 at episode 500. The selected policy and the last policy can behave quite differently. See [learning curves and reproduction commands](docs/experiments.md#iris-and-grid-navigation).

### Earlier grid protocols

Historical pre-fix result: **100.0%** success rate and **4.38** mean steps-to-goal. The old training loop replaced non-optimal actions with an environment-derived teacher action, and evaluation preferred a direct weight decoder; the result therefore did not measure autonomous spike-based reinforcement learning.

Research setup:
- The task is a `5x5` grid with one-hot state encoding.
- A single plastic `input->motor` projection maps `25` states to `4` actions.
- Learning uses spiking R-STDP with shaped reward/punishment, a per-state reward baseline, and no optimal-action teacher.
- Replay and oscillations are disabled in the minimal baseline and belong in later controlled ablations.

Corrected action selection:

- Exploration samples a random action.
- Exploitation uses motor spike counts, with membrane voltage only as a fallback when no motor neuron spikes.

### Independent-episode revalidation — 2026-09-12

Evaluation now freezes plasticity, thresholds, scaling, reward, memory and oscillations on a noiseless copy. Transient state resets between episodes; neural history remains intact within each path. Starting positions are drawn before any rollout, so path length cannot alter later starts. Every checkpoint uses the same 40 selection starts. Initial, random and selected policies share a separate list of 100 final starts. These lists sample the same finite world: this is not unseen-state generalization, and repeated starts are not independent tests of a deterministic policy.

Silence is divided by the number of actions actually executed, rather than the maximum episode length. Training also counts silent responses during exploration. Training's reward rule, action marking, noise, rest and continuous neural state remain unchanged. `independent=False` is available for explicit diagnostics of the former sequential evaluation.

The 500-episode run selected episode 250 using only the selection starts:

| Policy | Success on 100 final starts | Mean steps, all paths | Mean final distance |
|---|---:|---:|---:|
| Initial | 0% | 20.00 | 5.48 |
| Random | 27% | 16.79 | 2.92 |
| Selected episode 250 | 41% | 15.19 | 2.01 |

The selected policy solved **9 of all 24 non-goal starts (37.5%)**. Successful exhaustive paths averaged 6.89 steps; all paths averaged 15.08. This one-seed result does not establish a reliable controller. Selection success fluctuated from 45% at episode 250 to 10% at 300, 2.5% at 400 and 40% at 450. Continuing training did not yield steady improvement.

The recorded run is `results/20260912-grid-corrected`. It contains immutable initial, 50-episode and selected checkpoints, the exact starting positions, training RNG state at checkpoints and source hashes. Total wall time was 522.36 seconds; this is not a controlled training-speed comparison. CLI resume is not implemented.

Within the corrected deterministic protocol, repeated starts can reuse complete episode metrics. An ABBA comparison on the selected checkpoint and the same 100 final starts measured median evaluation time of **42.067 seconds without reuse and 10.036 seconds with reuse (4.192×)**. Every aggregate metric matched the original final result. The saved model, RNG, checkpoint and source files were unchanged. This measures evaluation reuse only, not an end-to-end training speedup or a comparison with the former sequential protocol.

`results/20260912-grid-policy-check.json` also records every action from all 24 starts. Of 362 decisions, 76 had tied maximum spike counts, 43 hit a wall and 138 increased distance to the goal. The first response was `[0, 0, 0, 4]` motor spikes at every starting cell, always choosing right despite different learned state-action weights. This motivates separating state-dependent input from motor excitability and within-path history before changing the learning rule.

Reproduce with new output paths:

```bash
python -m examples.grid_nav_benchmark --output results/grid-study
python -m examples.grid_policy_check --study results/grid-study --output results/grid-policy.json
```

`examples/grid_state_check.py` provides separate saved-state interventions for readout weights, motor thresholds, tonic drive and spike-tie handling. Its outputs are diagnostic model/protocol changes, not alternative training results or execution-only optimizations.

The saved-state checks reproduced the 9/24 baseline, then tested the following interventions without changing the checkpoint:

| Intervention | Successful starts / 24 | Silent decisions |
|---|---:|---:|
| Baseline | 9 | 1.38% |
| Restore initial readout weights; retain learned theta | 7 | 0% |
| Equalize motor theta at its saved mean | 7 | 9.30% |
| Multiply readout weights by 16, within existing bounds | 8 | 1.89% |
| Gain 16 and equal motor theta | 11 | 0.86% |
| Voltage breaks tied maximum spike counts | 6 | 0.67% |
| Equal theta and 100 ms rest | 3 | 0% |
| Equal theta and 200 ms rest | 4 | 0% |
| Equal theta and no tonic motor current | 24 | 100% |

The last arm solved every start in the minimum total of 100 actions (mean 4.17), but emitted no motor spikes: every decision used the voltage fallback. Gain 16 with no tonic current also solved all 24 starts entirely through fallback, with either saved or equalized motor theta. These results show useful state-dependent information in the learned projection, but do not solve the spike-based readout problem. All nine baseline successes used spikes throughout their paths.

Equalizing motor theta made the first action distance-reducing at all 24 starts, yet most complete paths still failed. Merely extending rest to 100 or 200 ms made performance worse. These interventions do not justify promoting theta equalization, a tie rule or longer rest as a standalone fix. The next learning experiment needs to test a motor readout that preserves this state information across decisions, with spike-driven successes reported separately from fallback-assisted ones.

Artifacts are `results/20260912-grid-state-check.json`, `results/20260912-grid-drive-interactions.json` and `results/20260912-grid-recovery-check.json`. Each check verified unchanged source model/RNG, source files and saved checkpoint at completion. `--cases` can restrict the diagnostic; it always reproduces the baseline first. No training or default-parameter change resulted from these checks.

### Motor transmission calibration

A second saved-state check removed tonic motor current and multiplied `input->motor` transmission modulation by a fixed gain. It retained the learned weights, their bounds, adaptive theta and the spike-count action rule. This changes the effective synaptic current; it is not an execution optimization or a biologically validated conductance calibration.

| Transmission gain, tonic current 0 | Successful starts / 24 | Successes without fallback / 24 | Silent decisions |
|---|---:|---:|---:|
| 32 | 24 | 0 | 82.00% |
| 64 | 22 | 1 | 58.33% |
| 128 | 24 | 14 | 31.29% |
| 256 | 15 | 15 | 34.91% |
| 512 | 21 | 19 | 15.56% |

The results are in `results/20260912-grid-transmission-check.json` and `results/20260912-grid-transmission-high-check.json`. The gain-512 intervention raised fully spike-driven successes from 9 to 19, but still failed three starts and used fallback on two successful paths. This diagnostic selected a candidate for new training; it does not establish that training with gain 512 will learn a better policy.

The benchmark exposes `--transmission-gain`, `--motor-baseline-current`, `--episodes`, `--seed` and `--selection-metric`. `spike_only_success_rate` counts successful episodes with no silent motor decision anywhere in the path. `fallback_assisted_success_rate` counts successful episodes that used voltage at least once. Their sum is the existing `success_rate`; silent or failed episodes are not removed from the denominator. Checkpoint scoring is `100 * selected_rate - mean_steps`.

The gain-one builder reproduced the full state/RNG of the original saved initialization exactly. New runs also save the source bytes used for the study in `source_snapshot`, alongside the hashes. The gain-512 training used the same 500-episode reward protocol, with spike-only checkpoint selection:

```bash
python -m examples.grid_nav_benchmark --output results/grid-gain512 \
  --transmission-gain 512 --motor-baseline-current 0 \
  --selection-metric spike_only_success_rate --episodes 500 --seed 42
```

Three completed runs used identical settings except for the network/training seed:

| Seed | Selected episode | Initial total success on final starts | Final spike-only success | Exhaustive spike-only starts | Exhaustive mean steps |
|---|---:|---:|---:|---:|---:|
| 42 | 400 | 4% | 100% | 24/24 | 4.333 |
| 43 | 500 | 0% | 100% | 24/24 | 4.167 |
| 44 | 450 | 7% | 100% | 24/24 | 4.250 |

All selected policies had zero silent decisions in both final and exhaustive evaluation. Across seeds, exhaustive paths averaged **4.25 steps**; the minimum possible average over these starts is 4.167. These are three trained networks on the same 24-state evaluation set, not 72 independent held-out environments. The separate final-start lists and random baselines differ by seed. Gain 512, zero tonic motor current and spike-only checkpoint selection are now the Grid defaults; this is a benchmark-specific calibration, not a change to core simulator defaults or a claim about larger worlds.

The former baseline remains available explicitly:

```bash
python -m examples.grid_nav_benchmark --output results/grid-former-baseline \
  --transmission-gain 1 --motor-baseline-current 4 --selection-metric success_rate
```

For seed 42, restoring only the selected checkpoint's readout weights to their initial values reduced exhaustive success from 24/24 to 1/24, with learned theta and transmission gain retained. This saved-state control supports a contribution from learned weights; it is not a separate on-policy training ablation. The artifact is `results/20260912-grid-gain512-weight-control.json`.

`results/20260912-grid-gain512-policy-check.json` reproduced every final and exhaustive metric from the saved seed-42 checkpoint. All 104 traced actions used spikes, with no wall moves; two left moves account for four extra steps above the shortest-path total. The independent-protocol ABBA check measured median evaluation time of 11.564 seconds without reuse and 2.920 seconds with reuse, **3.960×**, with all metrics equal and the source model/RNG unchanged. Seed-42 training and evaluation took 209.31 seconds end to end. Its shorter paths reduce simulation work, so this is not a kernel-speed comparison with the earlier 522.36-second run. The other seeds ran concurrently; their wall times are not used for performance claims.

The studies are `results/20260912-grid-gain512-training`, `results/20260912-grid-gain512-seed43` and `results/20260912-grid-gain512-seed44`. `results/20260912-grid-gain512-replication-summary.json` checks matched configurations, archived source bytes, checkpoint integrity and completed episode histories. Current-default verification additionally compares the full saved initialization/RNG and reproduces both final and exhaustive metrics for every seed:

```bash
python -m examples.grid_replication_summary --studies \
  results/20260912-grid-gain512-training results/20260912-grid-gain512-seed43 \
  results/20260912-grid-gain512-seed44 --output results/grid-defaults-check.json \
  --verify-defaults
```

## MNIST

Full benchmark after the [December corrections](#december-mnist-protocol), pending final evaluation

- `5,000` canonical training samples per class and `50` canonical test samples per class
- `400` excitatory + `400` inhibitory cortex neurons
- matched E→I weight `64`, arrival-timed pair STDP and ridge CV on `500` training labels per digit
- lateral inhibition `10.0`, matching the declared `[-10, 0]` inhibitory weight bounds
- homeostatic synaptic scaling frozen; adaptive theta retained
- memory and oscillations disabled to isolate feedforward STDP + WTA
- L1 equalization target fitted on the selected training set only

Historical results pending revalidation:

| Run | Neurons | Train/class | Present (ms) | Epochs | Total timesteps | Accuracy | Notes |
|-----|---------|-------------|-------------|--------|-----------------|----------|-------|
| v1 | 400 exc | 300 | 25 | 3 | 225k | **62.2%** | Baseline |
| v2 | 1600 exc | 300 | 25 | 3 | 225k | **51.8%** | More neurons hurt with insufficient data |
| v3 | 400 exc | 6000 | 200 | 1 | 15M | **64.6%** | Full MNIST, near-paper regime |
| v4 | 400 exc | 6000 | 200 | 1 | 15M | **66.0%** | Same as v3 + `INH_LATERAL_WEIGHT=12.0` |
| Paper | 400 exc | 6000 | 350 | 3 | — | **87%** | Diehl & Cook 2015, power-law STDP; different model and readout |

The paper's [Results section](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2015.00099/full) specifies three passes over the 60,000 training examples for the 400-neuron result: 180,000 presentations before low-activity retries. The earlier one-epoch/21M entry was incorrect. No directly comparable timestep count is given here; the small current studies and the historical full runs also differ in data, dynamics and classification protocol.

The v1→v2 regression (62%→52%) occurred when the network grew from 400 to 1600 excitatory neurons without additional training data. That comparison does not isolate network size from data exposure per neuron. The v3 run also changed several variables at once, including data volume and presentation time, and reached 64.6%. Relative to v3, the v4 inhibition change raised accuracy to 66.0% and produced a more balanced neuron-label distribution. These runs identify competition and plasticity calibration as variables for controlled follow-up experiments; they do not isolate the remaining error source.

Timesteps alone do not provide a meaningful learning-efficiency comparison across these runs because network size, training data, and presentation length also changed. Accuracy, total timesteps, and wall time are therefore reported separately.

v3 neuron label distribution: 384/400 neurons labeled. Digit 1 accounts for 179 neurons, or 47% of the labeled population, while classes 3, 5, and 8 each have fewer than 10 neurons. This imbalance coincides with strong per-class accuracy on easy digits and near-chance accuracy on harder ones, but the run does not establish it as the sole cause.

v4 neuron label distribution: 398/400 neurons labeled, with a more even class spread:

- `0:58`, `1:41`, `2:39`, `3:41`, `4:32`
- `5:25`, `6:34`, `7:56`, `8:32`, `9:40`

Compared with v3, v4 reduced the concentration on digit 1 and improved accuracy by 1.4 percentage points. The result supports keeping the revised inhibition setting while testing plasticity calibration, but it does not identify a single residual bottleneck.

Partial diagnosis: readout-only stress test (reduced protocol: `100/class` train, `20/class` test, `100ms` train, `25ms` rest):

| Variant | Accuracy | Label entropy | Max class share | Takeaway |
|---------|----------|---------------|-----------------|----------|
| `baseline_50x2_blend` | **48.0%** | `0.972` | `0.192` | Baseline diagnostic run |
| `matched_100x2_blend` | **47.0%** | `0.963` | `0.199` | Matching readout window to training does not help |
| `matched_100x5_blend` | **48.5%** | `0.963` | `0.199` | More test repeats add little |

Interpretation: readout changes moved accuracy by only ±1.5 points on the reduced protocol, while neuron-label balance stayed similar. Within this protocol, the result gives more reason to test competition strength, STDP calibration, and adaptive-threshold behavior than to expand `build_response_templates()` or `predict_sample()`.

Partial diagnosis: competition sweep (same reduced protocol):

| `INH_LATERAL_WEIGHT` | Accuracy | Label entropy | Max class share | Takeaway |
|----------------------|----------|---------------|-----------------|----------|
| `6.0` | **54.5%** | `0.957` | `0.185` | Clear gain over the readout baseline |
| `8.0` | **52.0%** | `0.958` | `0.225` | Worse than both `6.0` and `10.0+` |
| `10.0` | **53.0%** | `0.982` | `0.155` | Best balance, moderate accuracy |
| `12.0` | **59.0%** | `0.971` | `0.157` | Best overall short-run result so far |

Interpretation: `INH_LATERAL_WEIGHT=12.0` improved reduced-protocol accuracy from **48.0%** to **59.0%** without changing the decoder or STDP rule. In this experiment, competition dynamics had a larger measured effect than the tested readout variants.

Follow-up validation: larger reduced protocol (`300/class` train, `30/class` test, `100ms` train, `25ms` rest):

| Variant | Accuracy | Label entropy | Max class share | Takeaway |
|---------|----------|---------------|-----------------|----------|
| `inh_lateral=10.0_bigger` | **63.0%** | `0.888` | `0.280` | Better than the small-protocol baseline, but class balance degrades |
| `inh_lateral=12.0_bigger` | **64.3%** | `0.928` | `0.213` | Best larger-protocol point so far; wins on both accuracy and balance |

Interpretation: on the larger reduced protocol, `INH_LATERAL_WEIGHT=12.0` improved accuracy and neuron-label balance relative to `10.0`. It was therefore selected for the next full-MNIST run.

Partial diagnosis: STDP scale sweep (interrupted after first point):

| `STDP_SCALE` | Accuracy | Label entropy | Max class share | Takeaway |
|--------------|----------|---------------|-----------------|----------|
| `0.10` | **47.5%** | `0.959` | `0.206` | Lower than the readout baseline; not promising |

Interpretation: the only completed point, `STDP_SCALE=0.10`, reached **47.5%** and did not recover accuracy. No conclusion can yet be drawn about the untested `0.2-0.4` range.

Partial diagnosis: theta / homeostasis sweep (on top of `INH_LATERAL_WEIGHT=12.0`, larger reduced protocol):

| Variant | Accuracy | Label entropy | Max class share | Takeaway |
|---------|----------|---------------|-----------------|----------|
| `theta_default_12` | **67.0%** | `0.882` | `0.269` | Best accuracy overall |
| `theta_low_plus_12` | **65.7%** | `0.927` | `0.221` | Better balance, but lower accuracy |
| `theta_high_plus_12` | **56.0%** | `0.924` | `0.251` | Clearly harmful |
| `theta_fast_leak_12` | **57.3%** | `0.974` | `0.171` | Very balanced, but too much accuracy loss |

Historical interpretation: with inhibition set to `12.0`, the default theta regime produced the highest test accuracy among the tested variants. Some alternatives improved class balance but reduced accuracy. That pre-fix selection was:

- `INH_LATERAL_WEIGHT = 12.0`
- `THETA_PLUS = 0.10`
- `THETA_LEAK = 0.005`
- `STDP_SCALE = 0.2` (still provisional; only `0.10` has been tested and it underperformed)

Full-MNIST confirmation run (same `6000/class`, `200ms`, `1 epoch`, but with `INH_LATERAL_WEIGHT=12.0`):

- **Accuracy:** `66.0%`
- **Training time:** `49346.6s` (~`13.7h`)
- **Readout build:** `1140.2s`
- **Eval time:** `111.9s`
- **Total wall time:** `50607s`

Interpretation: the full benchmark moved from **64.6%** to **66.0%** after changing `INH_LATERAL_WEIGHT` to `12.0`. This 1.4-point gain leaves the result below the 75-85% target. The next experiments keep readout and competition fixed while varying plasticity.

Architecture (Diehl & Cook 2015):
- `784` input neurons (one per pixel, rate coded)
- excitatory + inhibitory cortex neurons with 1:1 matched WTA microcircuit
- Unsupervised STDP on feedforward `input->cortex` pathway
- Adaptive thresholds (leaky theta), per-neuron weight normalization, blended spike/voltage readout

Observed runtimes (MacBook Air M2, CPU):
- **400 exc, 25ms**: `3000` train, `3` epochs, ~70 ms/sample, **17 min** total
- **1600 exc, 25ms**: `3000` train, `3` epochs, ~250 ms/sample, **63 min** total
- **400 exc, 200ms** (v3): `60000` train, `1` epoch, ~357 ms/sample, **5.95h** total (incl. readout + eval)

GPU and compilation experiments:

Several approaches to GPU acceleration were tested and none improved over CPU scatter/gather:

| Approach | Result | Why |
|----------|--------|-----|
| MPS direct (400 exc) | **16x slower** than CPU | Kernel launch overhead dominates small tensor ops |
| MPS direct (1600 exc) | **2.4x slower** than CPU | Gap narrows with scale but still loses |
| `torch.compile` | No speedup, falls back to eager | `torch.where` returns variable-length outputs (graph breaks); ring buffer slot indexing triggers recompilation every step |
| Masked full-tensor (no `torch.where`) | **6.7x slower** on CPU, **2.1x slower** on MPS | Multiplying all 2.9M synapses when only 1-5% are active wastes compute; the "zero work" is not free |

The tested workloads favor CPU execution because activity is sparse. The current scatter/gather path (`torch.where` → gather active → `index_add_`) touches O(active) elements per step, roughly 30-150k out of 2.9M. The full-tensor alternatives tested above process every element and were slower at these scales.

Approaches not yet tested and their trade-offs:
- **Sparse matrix-vector multiply** (`W_sparse @ fired`): this would replace the propagation block with one operation, but STP modifies effective weights every step and may require rebuilding the matrix each time.
- **Batched sample presentation**: processing B images on `(B, N)` state tensors could improve GPU utilization, but it changes STDP semantics and requires batch-aware homeostasis, theta, STDP, and memory implementations. This refactor is more relevant to hyperparameter sweeps than to a single accuracy run.

CPU with sparse scatter/gather remains the default for the tested scales.

Observations from completed runs:
- Feedforward weights saturated within 1 epoch (`mean=1.20, max=10.0` after every epoch) for both 400- and 1600-neuron configurations. Additional epochs over the same data did not improve the result.
- The 1600-neuron run scored 51.8%, compared with 62.2% for 400 neurons. Of the 1157 labeled neurons, 480 (41%) were assigned to digit 1, while classes 4 and 8 received 52 neurons each. The observation is consistent with too little data per neuron, but the run did not isolate that factor.
- The leaky theta update kept the adaptive-threshold regime usable in the completed runs. A dedicated ablation is still needed to measure its effect.

Changes applied for v3 run (all simultaneously):

| Change | From | To | Rationale |
|--------|------|----|-----------|
| `TRAIN_PER_CLASS` | 300 | 6000 (full MNIST) | Data diversity is the primary learning driver |
| `TRAIN_PRESENT_STEPS` | 25 | 200 | More time for spike-pair coincidences to accumulate |
| `EPOCHS` | 3 | 1 | Extra epochs add nothing (weights saturate in one pass) |
| `REST_STEPS` | 5 | 50 | Longer rest between samples lets theta decay properly |
| `A_minus/A_plus` | 1.20 | 1.05 | Paper value; 1.2 over-prunes weak classes |
| `STDP_SCALE` | 0.8 | 0.2 | Compensates 8x more STDP events per sample at 200ms |

Corrections applied before the next benchmark run:

| Priority | Change | Reason |
|----------|--------|--------|
| 1 | Fix activity-rate units in homeostatic scaling | Prevents the WTA circuit from being driven toward weight bounds by a `~200x` unit mismatch |
| 2 | Freeze scaling independently from adaptive theta | Keeps the intended competition circuit fixed without removing neuron-level adaptation |
| 3 | Enforce weight bounds at creation | Removes the invalid `-12` initialization under a `-10` minimum |
| 4 | Restore canonical data isolation | Prevents test leakage and train/test-dependent preprocessing |

After revalidation, any STDP, inhibition, replay, or longer-presentation sweep should change one variable at a time and use the same fixed evaluation set.

Target: 75-85% with 400 exc neurons at 200ms (paper: 87% at 350ms). Historical best: **66.0%**; current corrected result pending.

## Literature pointers

These papers cover mechanisms represented in the current MNIST experiments:

- **Zhuang et al., 2023** — [An unsupervised STDP-based spiking neural network inspired by biologically plausible learning rules and connections](https://www.sciencedirect.com/science/article/pii/S0893608023003301): combines adaptive synaptic filtering, adaptive threshold balancing, adaptive lateral inhibition, and temporal-batch STDP. The article reports **97.9% on MNIST** and **87.0% on CIFAR-10**. For this repository, the relevant design difference is the combination of adaptive inhibition, thresholding, filtering, and STDP rather than any single component.
- **Xin Liu, 2024** — [Inhibition SNN](https://link.springer.com/article/10.1007/s42452-024-06332-z) compares separate inhibitory cells with lateral inhibition within the excitatory layer. Liu reports **86% on MNIST** with an unsupervised `784-100` SNN.
- **Arefnadia et al., 2025** — [Unsupervised post-training learning in spiking neural networks](https://www.nature.com/articles/s41598-025-01749-x): argues that a trained SNN should not necessarily be frozen after the main STDP phase. They combine **triplet STDP** during training with **post-training STP** to improve recognition without changing long-term weights.
- **Khan et al., 2025 review** — [Modulated spike-time dependent plasticity (STDP)-based learning for spiking neural network (SNN): A review](https://www.sciencedirect.com/science/article/abs/pii/S0925231224019416): emphasizes recurring practical bottlenecks in SNN classification, especially **threshold regulation, competition control, parameter optimization, and scalability**.
- **Zhang et al., 2025** — [Biologically plausible unsupervised learning for self-organizing spiking neural networks with dendritic computation](https://www.sciencedirect.com/science/article/pii/S0925231225003790): combines a multi-compartment neuron model, adaptive self-organizing inhibition, and partially shared connections. The inhibition strategy groups neurons that encode similar features.

## Next research measurements

### Can the cortex learn without the direct path?

I [trained the pathways separately](docs/roadmap.md#2-training-each-iris-pathway) with 20 cortical neurons and no sensory calibration. With both paths the motor neurons classified 140/150 flowers correctly, versus 138/150 with only the direct path. When I removed the direct path from the start, every test trial was silent. A separate logistic regression on those same networks' cortical spikes classified **134/150** correctly.

I also [enabled local STDP on sensory inputs to the cortex](docs/roadmap.md#3-learning-the-sensory-inputs-to-the-cortex). It changed nearly every input weight. The motor neurons still failed to fire. At epoch 15 the separate decoder improved from 134 to 139 correct predictions with all cortical neurons, but fell from 129 to 125 when I used only neurons connected to the output. I treat both comparisons as exploratory.

I [measured motor current and voltage without the teacher](docs/iris-recovery.md#what-reached-the-motor-neurons). Current reached the motor neurons on every training trial. Median peak voltage stayed below −67 mV. With the direct path disabled and fixed sensory inputs, quadrupling the trained output weights classified 72/150 correctly. After supervised calibration of the cortical weights and delays, the motor neurons classified **111/150** correctly. The same weights with 9 ms delays gave 67/150. I chose the weight sum for the aligned delays. I would next tune the controls independently and test a local rule for learning delays. [Results and controls](docs/iris-recovery.md#test-results)

### MNIST growth and retention

I [tested when to add neurons as new digits appear](docs/roadmap.md#5-growing-as-new-digits-appear). I am pausing this trigger rule. The pilot showed no reliable gain in learning new digits sooner.

### MNIST accuracy improvements

- **Conductance-LIF v2** — The all-digit count rule improved every network across [changes in initialization](docs/mnist-initialization.md) and [training inputs](docs/mnist-streams.md). I plan to [vary only the input spikes at inference](docs/mnist-streams.md#next-experiment) and measure how often predictions change.
- **Izhikevich simulator** — repeat the paired spike-only comparison with more training images and disjoint validation rows before committing to the full evaluation. Report the labelled decoder and pixel controls separately.

### Qualitative advantages over conventional ML

These tests compare online adaptation, retention, structural plasticity, and damage tolerance against explicit baselines. Their outcomes should be reported as measurements rather than treated as advantages in advance.

| Test | What it measures | Protocol sketch | What a positive result looks like |
|------|-----------------|-----------------|-----------------------------------|
| **Few-shot learning curves** | How quickly the network learns from limited data | Train on 1, 5, 10, 50 samples/class; compare accuracy vs a simple MLP baseline with the same data budget | SNN reaches usable accuracy with fewer samples than the MLP, suggesting local plasticity extracts more from each example |
| **Forgetting** | How much old-digit accuracy changes as new digits appear | Evaluate the same old digits with the original assignments before and after the change | Smaller losses at comparable new-digit accuracy and workload |
| **Sleep / replay benefit** | Whether offline consolidation improves retention | Compare test accuracy with and without a silent replay phase between training blocks | Post-replay accuracy is measurably higher than without replay, validating the consolidation machinery |
| **Timing of growth** | Whether activity helps determine when to add cells | [Compare adaptive and preset births](#when-should-the-network-grow) with fixed populations as references | Faster adaptation at comparable cost, within the prespecified retention limit |
| **Graceful degradation** | Whether the network tolerates damage better than conventional models | After training, randomly kill 5%, 10%, 20% of neurons; measure accuracy drop vs an MLP with the same fraction of weights zeroed | SNN degrades more gracefully (smaller accuracy drop per % of damage) |
| **Temporal pattern recognition** | Whether native spike timing gives an advantage on time-domain tasks | Classify simple temporal patterns (e.g. spike sequences, rhythmic signals) where input order matters, not just content | SNN outperforms a rate-based MLP that receives the same inputs as static vectors |
| **Online adaptation** | Whether the network adapts to distribution shift without retraining | Train on one distribution, then shift (e.g. rotated MNIST digits); measure how quickly accuracy recovers with continued exposure | SNN recovers accuracy through ongoing plasticity while a frozen MLP cannot adapt |
