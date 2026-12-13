# How sensitive is MNIST accuracy to image order and input spikes?

13 December 2026

**Letting each neuron contribute to all ten digits improved accuracy in all 18 new runs.** I used the [same spike counts and calibration labels](spike-information.md#protocol-before-fresh-validation) for both voting rules. Across four training conditions, including the six original runs, I averaged **87.12% with 200 pairs** and **89.47% with 400** on the same 5,000 validation images. Seven of the 12 smaller networks reached 87%. One of the 12 larger networks reached 90%.

I kept the same initial weights and synaptic delays as in the [initialization study](mnist-initialization.md). I changed the order of the training images, the random draws that generate the input spikes, or both. Each point below compares the all-digit count rule with its result on the original training run.

![Changing both factors raised validation accuracy by 0.49 percentage points at 200 pairs and 0.37 at 400. The largest gain with 400 pairs came from changing only the input spikes.](mnist-streams.png)

## Changing both factors

The three smaller networks all cleared 87% with the all-digit count rule. The three larger networks stayed below 90%. The table shows the same 5,000 validation images for each seed. The last column compares the count rule with its result on the matched original networks, in percentage points with a paired 95% interval.

| Pairs | Seed 304 | Seed 305 | Seed 306 | New mean | Original mean | Change in points |
|---|---:|---:|---:|---:|---:|---:|
| 200 | 87.90% | 87.06% | 87.24% | **87.40%** | 86.91% | +0.49 (+0.06 to +0.92) |
| 400 | 89.50% | 89.42% | 89.52% | **89.48%** | 89.11% | +0.37 (−0.02 to +0.74) |

With 200 pairs, 1,415 predictions changed across the three seeds. The net gain was 73 correct decisions out of 15,000. With 400 pairs, 1,040 predictions changed and the net gain was 55. The 400-pair interval includes zero. For these fixed networks the 95% intervals for mean accuracy were 86.61–88.13% and 88.75–90.21%, respectively. Both intervals include the respective target.

The separate supervised logistic regression reached 87.82% with 200 pairs and 90.45% with 400. Two of the three larger models passed 90% under this classifier. I used the same calibration labels for every method.

## Separating order from input randomness

| Pairs | Change during training | Seed 304 | Seed 305 | Seed 306 | Mean | Change from original in points (95% interval) |
|---:|---|---:|---:|---:|---:|---:|
| 200 | Order only | 86.80% | 87.20% | 86.80% | **86.93%** | +0.02 (−0.41 to +0.45) |
| 200 | Spikes only | 87.36% | 86.98% | 87.38% | **87.24%** | +0.33 (−0.09 to +0.75) |
| 400 | Order only | 89.46% | 89.74% | 89.46% | **89.55%** | +0.44 (+0.07 to +0.83) |
| 400 | Spikes only | 90.08% | 89.18% | 89.96% | **89.74%** | +0.63 (+0.22 to +1.01) |

With 400 pairs, changing the order gained 0.44 points under the original spike draws and lost 0.26 points under the new draws. That difference of −0.70 points is the interaction between the two changes. It was negative for each initialization. This explains why adding the two separate gains would overstate the result of changing both factors.

The table below gives the average effect of each change across the two settings of the other factor. I computed each contrast on matched predictions before rounding.

| Effect on count accuracy in points (95% interval) | 200 pairs | 400 pairs |
|---|---:|---:|
| Order | +0.09 (−0.21 to +0.39) | +0.09 (−0.17 to +0.36) |
| Spike draws | +0.40 (+0.09 to +0.71) | +0.28 (+0.01 to +0.55) |
| Interaction | +0.14 (−0.45 to +0.73) | −0.70 (−1.24 to −0.15) |

In these runs, changing the spike draws shifted mean accuracy more than changing the order. I tested only two sets of draws per initialization, and the 400-pair lower bound is close to zero. These results give me little basis for predicting which random draws will work best on another network.

## Does the readout gain hold up?

I compared the two voting rules on the exact same spikes from each trained network. The last column gives a separate supervised comparison. Each row averages three initializations.

| Pairs | Training change | Purity | All digits, counts | Gain in points (95% interval) | Logistic regression |
|---:|---|---:|---:|---:|---:|
| 200 | Original | 84.91% | 86.91% | +2.01 (+1.63 to +2.39) | 87.81% |
| 200 | Order | 84.68% | 86.93% | +2.25 (+1.85 to +2.63) | 87.92% |
| 200 | Spikes | 85.03% | 87.24% | +2.21 (+1.84 to +2.57) | 88.13% |
| 200 | Both | 85.29% | 87.40% | +2.11 (+1.70 to +2.51) | 87.82% |
| 400 | Original | 87.47% | 89.11% | +1.65 (+1.29 to +2.01) | 89.92% |
| 400 | Order | 87.95% | 89.55% | +1.61 (+1.26 to +1.95) | 90.42% |
| 400 | Spikes | 88.31% | 89.74% | +1.43 (+1.09 to +1.79) | 90.30% |
| 400 | Both | 88.01% | 89.48% | +1.47 (+1.10 to +1.82) | 90.45% |

The all-digit count rule passed my replication criterion in every condition. The average gain over purity was 2.15 points with 200 pairs and 1.54 with 400. Splitting spikes into two time windows never passed the [timing criterion](spike-information.md#protocol-before-fresh-validation). Logistic regression reached the targets in 12 of 12 smaller networks and 8 of 12 larger networks. Its means across all four conditions were 87.92% and 90.27%.

## What I held fixed

For each of three initializations I used four conditions at both 200 and 400 excitatory/inhibitory pairs. I verified the archived models and predictions for the original condition. I trained the other 18 networks from scratch on the same 30,000 images with power-law STDP at a rate of 0.001. I froze the networks after one pass. Each readout used the same 5,000 calibration labels and the same 5,000 validation images from the training partition. I left the [official MNIST test](roadmap.md#6-official-mnist-test) untouched.

| Initialization | Original order and spike seed | New order seed | New spike seed | Inference seed |
|---:|---:|---:|---:|---:|
| 304 | 301 | 401 | 501 | 100301 |
| 305 | 302 | 402 | 502 | 100302 |
| 306 | 303 | 403 | 503 | 100303 |

**Image order.** I reshuffled each of the five original blocks separately. They end after 1,000, 5,000, 10,000, 20,000 and 30,000 images. This kept the calibration images in the first 5,000 presentations. The new orders moved 29,993, 29,996 and 29,998 images respectively.

**Input spikes.** I kept the original pixel rates, 0.5 ms input grid and presentation duration. For each attempt I generated the spike train from the selected spike seed, the image's position in the original sequence and the attempt index. Using the original position keeps the random draws attached to the image when it moves. Thus the order-only comparison replays exactly the same input spikes for every matching attempt. The two conditions with new draws also share the same spikes for matching attempts.

**Retries.** For the first 1,000 images the 400-pair models inherited the archived attempt count for each image, including when it moved. That gave 1,013, 1,019 and 1,019 attempts respectively in every condition. The 200-pair models throughout and the 400-pair models after the first block controlled their own retries. A change in the learned response can therefore change total exposure.

**Evaluation.** I kept the random draws during calibration and validation fixed by image and attempt. I fitted the [same five readouts and controls](spike-information.md#fresh-validation) to each network without selecting any new settings. Each prediction uses only the accepted presentation. The shuffled control uses the same permutation seed across conditions for a given initialization.

**Verification.** Training took 552,673 attempts for 540,000 image presentations. I checked the schedules and replayed the saved report. I also reconstructed all 450,000 new predictions independently from 2,932,599 recorded spikes, using scikit-learn for the multinomial naive Bayes calculations. I verified the paired changes and bootstrap intervals against the report.

## Comparisons

My primary measurement is the change in accuracy of the all-digit count rule when I change both factors, relative to the original training run at the same size and initialization. I also compare each factor alone against the original. I compute the average effect of each factor across both settings of the other. The interaction measures how much the effect of changing order differs between the new and original spike draws.

I check the advantage of the count rule over the purity vote **within each network** separately. My criterion for replication at a given size and condition is a positive gain on all three seeds and a positive lower bound on the paired 95% interval. I report the targets of 87% and 90% separately.

I use 5,000 bootstrap samples within digits. I keep all predictions for a given image together across models and conditions. The intervals describe uncertainty over images conditional on the fitted networks. They do not measure variation across arbitrary new seeds. I report unadjusted intervals for the individual comparisons. My local plan has SHA-256 digest `ab3a456425ba6c371cf963bdd9ca0584070b167e0a9079f1b3081f9336737341`.

## Next experiment

I held the random input spikes fixed during evaluation, so these runs cannot tell me how often the same trained network would give a different answer on a second presentation. I plan to freeze the weights, delays and calibrated readout, then repeat the same validation images with different input spikes. I will measure how often predictions change and whether combining repeated presentations improves accuracy enough to justify the extra computation. I will keep the official test separate.

## Reproduction

I start with the [completed initialization study](mnist-initialization.md#reproduction) in the same native CPU environment. The plan checks the original checkpoints, initial states, source files, data and readout settings.

```bash
export BRAIN_NATIVE_LIF=1 BRAIN_DEVICE=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m examples.mnist_streams plan --source results/lif-init --output results/lif-streams
python -m examples.mnist_streams train --output results/lif-streams --workers 6
python -m examples.mnist_streams_score --source results/lif-init --output results/lif-streams
python -m examples.mnist_streams_score --source results/lif-init --output results/lif-streams --verify
python docs/mnist_streams_preview.py --summary results/lif-streams/summary.json \
  --output results/lif-streams/mnist-streams.png
```

Training saves a checkpoint every 1,000 images. Use `--resume` after an interruption. The training command also accepts `--arm both`, `--arm order` or `--arm spikes`. To score one completed group, pass its arm and `--width 200` or `--width 400` to the scoring command. The full command reuses those recordings. In the final `summary.json`, `groups` contains per-seed predictions, readout comparisons and differences from the matched original. The `effects` section contains the average effects and the interaction.
