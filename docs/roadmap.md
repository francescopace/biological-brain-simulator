# Iris and MNIST experiment log

13 December 2026

**Follow-up on MNIST.** I [improved all six networks on new validation images](spike-information.md#fresh-validation) by letting each neuron contribute to all ten digits. The gain held up with [new initial weights and delays](mnist-initialization.md) and in [18 more runs with different training inputs](mnist-streams.md). My [next experiment](mnist-streams.md#next-experiment) will measure how often a frozen network changes its prediction when I present the same image again.

**Follow-up on Iris.** I [restored motor responses](iris-recovery.md) by calibrating the weights and delays of the connections from the cortex.

I completed all six experiments. **Weighting the votes improved all six fixed networks on the official MNIST test.** I reached 88.60% with 400 pairs and 85.84% with 200. On Iris, cortical spikes distinguished the species even when they failed to drive the motor neurons. I kept all MNIST comparisons through step 5 within the training partition. [Reproduction commands](experiments.md#iris-pathways-and-mnist-comparisons)

| Step | Question | Status |
|---|---|---|
| [1](#1-weighting-the-mnist-votes) | Can I improve the vote without training the network again? | **Confirmed** on 5,000 new images |
| [2](#2-training-each-iris-pathway) | Can the cortex drive the output on its own? | **Complete**. All 150 motor responses were silent |
| [3](#3-learning-the-sensory-inputs-to-the-cortex) | Does changing the inputs to cortical cells help? | **Complete**. Cortical spikes distinguish species, motor neurons stay silent |
| [4](#4-training-200-pairs-on-30000-images) | What do I lose by halving the MNIST population? | **Complete**. 3.15 points less on validation with equal votes |
| [5](#5-growing-as-new-digits-appear) | Can the network detect when to grow? | **Complete**. Two detections in three streams, no accuracy gain |
| [6](#6-official-mnist-test) | Do the fixed models generalize to the official test set? | **Complete**. 88.60% with 400 pairs and 85.84% with 200 |

## 1. Weighting the MNIST votes

I start from the three [400-pair checkpoints at 30,000 images](../BENCHMARKS.md#extending-training-to-30000-images). Each neuron keeps its preferred digit. I compare equal votes with two weighted averages within each digit, using the same 5,000 calibration labels. **Purity** is the fraction of a neuron's spikes elicited by its preferred digit. **Fisher weighting** divides the variation in spike counts between digits by the variation within digits. I use no voltage features.

I chose the stronger weighted rule by mean accuracy on the existing 5,000 validation images, with purity as the tiebreaker. For confirmation I drew 5,000 new images, 500 per digit, using split seed 20261222. I excluded all 37,800 rows from the earlier study and their exact pixel duplicates. My rule for adopting weighting required improvement for every seed and a positive lower bound on the paired 95% image interval. The interval resamples images within digits, keeping the three models together.

| Reused validation set | Seed 301 | Seed 302 | Seed 303 | Mean |
|---|---:|---:|---:|---:|
| Equal votes | 88.48% | 87.20% | 87.44% | 87.71% |
| Purity | 89.00% | 87.70% | 88.08% | **88.26%** |
| Fisher weighting | 89.12% | 87.44% | 87.82% | 88.13% |

I selected purity before simulating the new images. All three methods used the same saved spike counts and digit assignments.

| Fresh validation set | Seed 301 | Seed 302 | Seed 303 | Mean |
|---|---:|---:|---:|---:|
| Equal votes | 88.54% | 87.28% | 87.68% | 87.83% |
| Purity | 88.96% | 88.16% | 88.40% | **88.51%** |
| Difference in percentage points | +0.42 | +0.88 | +0.72 | **+0.67** |

**Decision.** I adopted purity for the final comparison. It corrected 199 mistakes and introduced 98 across 15,000 predictions. The paired 95% interval was **+0.45 to +0.91 percentage points** for these models and calibration labels. I computed differences before rounding. Confusions between 4 and 9 rose from 363 to 367 despite the overall gain. The network weights and the label budget stayed fixed. The improvement came from how I counted the votes.

**Prior work.** [Hazan et al. (2018, p. 3)](https://arxiv.org/pdf/1807.09374#page=3) already used the proportion of spikes elicited by each class to weight votes. In my implementation each cell votes only for its preferred digit and I normalize the weights within that digit. My experiment measures the gain over equal votes on identical responses. I make no claim of priority for weighted voting.

[Reproduce the selection and confirmation](experiments.md#mnist-vote-selection-and-confirmation)

## 2. Training each Iris pathway

In the [earlier diagnostic](../BENCHMARKS.md#which-connections-drove-the-predictions), I muted connections after training. This time I disable unused connections from the first flower. I compare both paths, the direct sensory path alone and the cortical path alone with 20 cortical neurons and no extra sensory calibration. I keep the same five folds, initial weights on shared connections, teacher and 15-epoch budget. The earliest best validation score in epochs 8–15 determines the test checkpoint. A silent trial counts as an error.

**Control check.** I retrained the network with both paths active. All 960 validation responses matched the earlier uncalibrated 20-cell model, including the spike counts for each motor neuron across five folds, eight epochs and 24 trials.

The best validation scores totaled 117/120 with both paths and 119/120 with only the direct path. With only the cortical path and fixed sensory inputs, every motor neuron stayed silent in all eight validation epochs of all five folds.

**Test results.** Both paths together classified **140/150** flowers correctly (93.33%), reproducing every prediction of the earlier uncalibrated model. The direct path alone scored **138/150** (92.00%). Both conditions produced motor spikes on every trial. Adding the cortical path corrected seven mistakes and introduced five, including the effect of choosing the epoch separately. With the cortical path alone the motor neurons stayed silent on **150/150** test trials.

![On the same selected checkpoints, cortical spikes classified 134 of 150 flowers through a separate decoder even when none of the motor neurons fired.](iris-paths-trained.png)

## 3. Learning the sensory inputs to the cortex

With only the cortical path to the output, I compare fixed sensory weights with local STDP on those connections. The local rule changes weights on spike events without waiting for a dopamine pulse. I use amplitudes of 0.01 for potentiation and 0.012 for depression, a 20 ms time constant and a 50 ms window. The motor synapses still learn by reward-modulated STDP.

To check whether the spikes distinguish species, I fit a separate logistic regression on cortical spike counts from the 96 training rows in each fold. I report this diagnostic separately from the motor predictions. I have studied these folds before, so both Iris comparisons are exploratory. After seeing the initial validation responses, I added a secondary check restricted to neurons with an anatomical connection to the output. I use epoch 15 for that check in every network.

At epoch 15, **3,915 of 3,919** sensory-to-cortical weights differed from initialization across the five plastic networks. All 3,919 stayed fixed in the matched control. Both conditions produced 960 silent validation trials across epochs 8–15. The first eligible epoch, 8, therefore won every tie in those two conditions.

| Cortex-only network | Motor decisions at epoch 8 | Decoder at epoch 8 | Decoder at epoch 15 | Decoder on projecting cells at epoch 15 |
|---|---:|---:|---:|---:|
| Fixed sensory inputs | 0/150, all silent | 134/150 | 134/150 | 129/150 |
| Plastic sensory inputs | 0/150, all silent | 134/150 | 139/150 | 125/150 |

**What I learned.** With all 20 cells available to the decoder, local STDP corrected eight errors and introduced three at epoch 15. Accuracy rose from 89.33% to 92.67%. Restricting the decoder to the 15–18 cells per fold with connections to the motor neurons reversed the direction of the difference. These are exploratory measurements on the same 150 rows. The higher score belongs to the separate decoder. I saw no recovery of the network's motor response.

At epoch 15 all 192 cortical connections to the motor neurons across the five folds had changed weight and transmitted during a teacher-free replay of the training flowers in each cortex-only condition. I would next measure the voltage and incoming current of each motor neuron before changing the wiring. This would help distinguish insufficient excitation from poorly timed or poorly targeted activity.

[Train the four conditions and reproduce the diagnostic](experiments.md#iris-training-with-selected-pathways)

## 4. Training 200 pairs on 30,000 images

I continued the [fixed 200-pair pilot](../BENCHMARKS.md#starting-with-100-excitatory-neurons) using the same image order as the 400-pair networks. I kept seeds 301–303, the 5,000 calibration labels and the 5,000 validation images. Each pair has one excitatory cell and one inhibitory cell. The smaller networks used 31,126, 31,112 and 31,151 attempts respectively to train on 30,000 images.

In the first 1,000 images the 400-pair study inherited retries from another training condition. The 200-pair networks always chose their own retries. This limits how much of a difference I can attribute to population size alone.

| Equal votes on repeated validation | Seed 301 | Seed 302 | Seed 303 | Mean | Total pairs × attempts |
|---|---:|---:|---:|---:|---:|
| 200 pairs | 84.88% | 84.92% | 83.88% | **84.56%** | 18,677,800 |
| 400 pairs | 88.48% | 87.20% | 87.44% | **87.71%** | 36,319,200 |

The apparent lead for 200 pairs in the shorter pilot disappeared. On these 5,000 validation images, the smaller networks scored **3.15 percentage points lower** (paired 95% interval for 200 minus 400, −3.71 to −2.61). They corrected 589 mistakes and introduced 1,061 across 15,000 predictions. The largest drop was on digit 9, from 78.33% to 69.00%. Every excitatory neuron received a digit assignment and every image received a prediction.

Summing the pairs present on each training attempt across all three seeds, including retries, gave a reduction of **48.57%**. I use this count to describe simulated work. I did not measure a corresponding reduction in time or energy. I kept both populations for the [official comparison](#6-official-mnist-test).

[Reproduce the 200-pair continuation](experiments.md#continue-the-200-pair-networks)

## 5. Growing as new digits appear

I start with digits 0–4 and introduce digits 5–9 after 600, 800 or 1,000 inputs for seeds 701, 702 and 703 respectively. Each stream has 1,600 inputs and two isolated distractors per 100. After the change, each block contains 50 new and 48 familiar examples. The growth rule sees neither labels nor change times.

I built the streams from the first 5,000 training images of the longer MNIST study. For calibration and validation, I excluded all 37,800 rows from that study and the 5,000 confirmation rows from step 1, including exact pixel duplicates. I then drew 20 calibration and 30 validation images per digit.

I compare fixed populations of 100 and 120 pairs with two ways of adding the same 20 pairs. The preset schedule adds them after 900 inputs. The adaptive rule checks every 100 inputs starting at 500. It requires a drop of at least 0.02 in mean coverage against the preceding 200 inputs and a group of at least three recurring weak matches. I count forced additions at 1,300 separately. A control stream keeps the distractors and familiar digits without introducing new classes.

I measure coverage by the largest cosine similarity between the first input spike pattern and the weights of any excitatory neuron that fired. Silence gives zero coverage. A match below 0.60 is weak. I count weak patterns with cosine similarity of at least 0.65 to a common example, including that example.

Before training, I set four conditions for pursuing this rule.

- New-digit accuracy averaged at 100 and 300 new examples beats preset growth by at least two percentage points and improves in every seed.
- The extra loss on familiar digits at 300 new examples is at most two points with the original assignments held fixed.
- No spontaneous growth occurs before the change or in the control streams.
- Mean cumulative pairs across attempts stay within 10% of preset growth.

| Seed | Change after input | Adaptive addition after input | Trigger |
|---|---:|---:|---|
| 701 | 600 | 1,300 | Deadline, after both evaluation points |
| 702 | 800 | 900 | First check after 50 new examples |
| 703 | 1,000 | 1,100 | First check after 50 new examples |

On seed 702 the two schedules coincided. I verified that both networks had identical saved states. That rules out a strictly positive gain on every seed for this pilot.

### Results on the changing stream

I scored the same 150 new-digit validation images twice per network. I reassigned neurons to all ten digits at each checkpoint using the separate calibration sample. The 100 and 300 columns count new training examples seen since the change. The mean gives each checkpoint equal weight.

| Population | New at 100 | New at 300 | Mean | Change on familiar digits | Mean pairs × attempts |
|---|---:|---:|---:|---:|---:|
| Adaptive 100 → 120 | 42.00% | 48.67% | 45.33% | +2.89 points | 193,293 |
| Preset 100 → 120 | 42.22% | 48.67% | 45.44% | +4.22 points | 197,233 |
| Fixed 100 | 39.11% | 47.11% | 43.11% | +2.89 points | 182,333 |
| Fixed 120 | 43.78% | 46.00% | 44.89% | +1.33 points | 216,640 |

**Adaptation.** Adaptive growth produced 408 correct decisions and preset growth 409 across the same 900 predictions. The paired difference was **−0.11 points** (95% image interval −2.44 to +2.11). The three differences were −1.33, 0 and +1.00 points. The interval keeps both checkpoints and all three networks together per image. Each seed has a different change time, so this pilot cannot separate those effects.

**Retention.** For the familiar digits I kept the original neurons' five-class assignments fixed, then compared accuracy before the change and after 300 new examples. Familiar digits remained in the training stream. Both growing networks improved, with a relative change of −1.33 points for adaptive growth (95% interval −4.00 to +1.33). The separate ten-class readout after recalibration scored 74.00% and 69.56% respectively on familiar digits.

**Detection and cost.** I saw no spontaneous births in the 27 control windows without new digits. They include the 12 pre-change windows shared with the main streams. Adaptive growth used 2.00% fewer pairs summed over attempts, including retries. Mean training CPU time was 54.04 seconds for adaptive and 54.01 for preset growth. Wall times were 124.46 and 84.56 seconds under varying machine load. Mean process peak memory was 283.51 and 283.85 MiB. The work count excludes the controller, while the times include it and exclude checkpoint I/O.

**Decision.** I am keeping preset growth as the reference. The adaptive rule met the limits for false alarms, mean retention and work. It missed both accuracy requirements. Only seed 703 produced a spontaneous addition at a time different from the preset schedule. A larger study would need several seeds at each change time.

[Train and verify all 15 runs](experiments.md#test-growth-on-a-changing-digit-stream)

## 6. Official MNIST test

After the first five steps I froze the six networks at 30,000 training images, the 5,000 calibration labels, the two voting rules and the comparison. My primary measurement is the paired difference in accuracy for **200 minus 400 pairs with purity weighting**. Equal votes are the reference. I used the confirmation in step 1 to choose the rule for both populations.

I saved the protocol and the hashes of the models and calibration responses in `plan.json` before predicting any official test labels with these networks. My plan's SHA-256 digest is `4ebadd2d545027e5240ecc2738865af7095544543167ab1c4236df3600a663fe`. An [older study with the Izhikevich simulator](../BENCHMARKS.md#december-mnist-protocol) used a subset of the official test images.

I kept all 10,000 official test rows in their original order and checked their digit counts. No test image matched a training image pixel for pixel. Each network produces one response per image, retrying weak responses under the same policy as in validation. Both voting rules read the same spikes.

| Pairs | Vote | Seed 301 | Seed 302 | Seed 303 | Mean accuracy | 95% image interval |
|---:|---|---:|---:|---:|---:|---:|
| 400 | Equal | 88.78% | 87.43% | 87.87% | 88.03% | 87.52–88.54% |
| 400 | Purity | 89.18% | 88.17% | 88.45% | **88.60%** | 88.08–89.12% |
| 200 | Equal | 84.93% | 83.81% | 85.19% | 84.64% | 84.09–85.22% |
| 200 | Purity | 86.19% | 85.13% | 86.21% | **85.84%** | 85.29–86.41% |

**Population size.** With purity weighting, the smaller networks scored **2.76 percentage points lower** (paired 95% interval −3.10 to −2.39). They trailed by 2.99, 3.04 and 2.24 points across the three seeds. The gap with equal votes was 3.38 points (−3.77 to −3.01). In total, the 200-pair networks needed 31,410 attempts to classify the 30,000 image and seed combinations, compared with 30,027 attempts for 400 pairs. Neither population abstained.

**Voting rule.** Purity improved both populations in every seed. With 400 pairs it corrected 352 mistakes and introduced 180, a gain of **0.57 points** (+0.42 to +0.72). With 200 pairs it corrected 571 and introduced 211, a gain of **1.20 points** (+1.02 to +1.39). I computed all differences before rounding and independently reproduced all 120,000 predictions from the saved spikes.

![Purity gained 0.67 points on fresh validation with 400 pairs. On the official test it gained 0.57 points with 400 pairs and 1.20 with 200.](mnist-votes.png)

Each mean averages three separately trained networks. I used 5,000 bootstrap samples, resampling images within each digit and keeping all predictions for a given image together. The intervals describe uncertainty over images conditional on the fitted networks and calibration labels. They do not measure variation across new training runs.

**My decision.** I kept the 400-pair model and purity weighting as my reference. It fell 1.40 points short of my 90% target. With purity weighting, the smaller models made 827 more errors in total. Confusions between 4 and 9 alone accounted for 411 of that difference (1,038 versus 627). I then [checked how often cells assigned to 4 also responded to 9](mnist-errors.md#why-4-and-9) on calibration images. I kept the official result fixed.

[Reproduce the final comparison](experiments.md#final-mnist-comparison)
