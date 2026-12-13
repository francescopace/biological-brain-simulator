# Can cortical spikes drive the Iris output?

13 December 2026

I restored motor firing on **136 of 150** test flowers with fixed sensory inputs and classified **111 correctly (74.00%)**. I used the timing of the first cortical spikes to calibrate the weights and delays of the connections to the motor neurons. Increasing the original weights alone produced more responses but only 72 correct classifications.

![At identical calibrated weights, aligning synaptic delays raised the number of correct test decisions from 36 to 111 with fixed inputs and from 31 to 104 with plastic inputs.](iris-recovery.png)

I followed up on the [silent motor neurons](roadmap.md#2-training-each-iris-pathway) in the two cortex-only conditions. Each network has 80 sensory cells, 20 cortical cells and three motor cells. I keep the direct sensory-to-motor pathway off. I use the same five folds, with 96 training, 24 validation and 30 test flowers per fold. I reuse previously studied folds, so this is an exploratory comparison.

## What I tested

I start from the epoch selected in the [pathway study](roadmap.md#3-learning-the-sensory-inputs-to-the-cortex), epoch 8 for both fixed and plastic sensory inputs. I present each training flower for 80 ms without a teacher. I record cortical spikes, current arriving at the motor neurons and motor voltage at the end of each 1 ms step. I compare the first positive current with the end of the 13 ms window before the teacher acts in training.

In a first check on training flowers from folds 0 and 1, quadrupling the cortical output weights restored firing on nearly every trial. The winning neuron still often represented the wrong species. I also explored common delays and different weight scales on those training flowers. These checks informed the settings below.

## Calibrating the cortical outputs

I use the training labels to adjust the existing synapses from cortex to motor neurons. This is a supervised calibration after reward learning. I keep the original wiring, thresholds, recurrent connections and lateral inhibition. I add no current at inference.

For each connection I try integer delays from 3 to 15 ms. I score the first spike from the presynaptic cell by how close it would arrive to 24 ms. I use a Gaussian with a 1.5 ms standard deviation and give silence zero. I subtract the average score for the two other species from the mean for the motor neuron's own species. I keep the delay with the largest difference, breaking ties in favor of the smaller delay.

I use that difference as the synaptic weight, with a floor of 0.01. I scale the incoming weights of each motor neuron to the same sum and then enforce the original bounds. For each network, I choose the sum from 35, 40, 45 and 50 by the most correct validation decisions, then the fewest silent trials, then the smallest sum. I record all ten choices before evaluating any test fold.

I compare the learned weights and delays, fourfold gain alone, the calibrated weights with original delays, the same weights with a common delay of 9 ms and the full calibration. The last three conditions use identical weights so I can isolate the effect of the delays for these weights. The primary metric is motor spike-count accuracy. The lowest index wins positive ties, as before. Silence counts as an error. I also count ties and silence separately.

## What reached the motor neurons

I measured each quantity on 480 training presentations per condition across the five folds. The folds share training flowers. For peak current and voltage I took the maximum across all three motor cells and 80 steps on each presentation, then the median across presentations.

| Sensory inputs to cortex | Median cortical spikes | Median peak current (model units) | Median peak voltage | First positive current after 13 ms |
|---|---:|---:|---:|---:|
| Fixed | 20 | 4.63 | −67.14 mV | 371/480 |
| Plastic | 20 | 4.49 | −67.54 mV | 418/480 |

Every presentation delivered positive current to at least one motor neuron. The first current arrived at a median of 15 ms in both conditions. No motor neuron fired. Even the largest sampled motor voltage was −61.78 mV. The spike threshold is +30 mV. The comparison with 13 ms concerns teacher-free replays of frozen models. I did not measure the arrival times during the original training runs.

## Selection on validation

I saved all calibration choices in `plan.json` before scoring test flowers. With fixed inputs I selected sums of 40, 40, 50, 40 and 50 in fold order, with 101/120 correct and six silent trials on validation. With plastic inputs I chose 45, 40, 50, 45 and 50, with 92/120 correct and six silent trials. These validation scores informed selection.

## Test results

I scored each flower once per condition using motor spikes alone. The cortical spike trains were identical across all five settings on every test presentation. I verified the motor spike counts for all 1,500 trials by replaying each flower separately with the original simulator.

| Cortex → motor | Fixed inputs, correct | Silent | Positive ties | Plastic inputs, correct | Silent | Positive ties |
|---|---:|---:|---:|---:|---:|---:|
| As trained | 0/150 | 150 | 0 | 0/150 | 150 | 0 |
| Trained weights ×4 | 72/150 | 2 | 40 | 75/150 | 3 | 34 |
| Calibrated weights, original delays | 36/150 | 81 | 8 | 31/150 | 78 | 7 |
| Calibrated weights, 9 ms delays | 67/150 | 36 | 37 | 62/150 | 35 | 44 |
| Calibrated weights, aligned delays | **111/150** | 14 | 12 | **104/150** | 9 | 21 |

With fixed inputs, replacing the shared 9 ms delay by the individually fitted delays corrected 55 mistakes and introduced 11. With plastic inputs it corrected 54 and introduced 12. I selected the weight sum for the aligned condition, then reused it for the two delay controls. The comparison measures sensitivity to delays at those weights. Tuning each control separately could change the difference.

**What I learned.** The motor neurons received current on every baseline training presentation. Increasing the weights made firing reliable but often produced ties. In this experiment, fitting the delays helped the motor neurons distinguish species. The calibrated system still missed 39 flowers with fixed inputs, including 14 silent trials. The [separate logistic regression](roadmap.md#3-learning-the-sensory-inputs-to-the-cortex) classified 134/150 correctly from all 20 cortical cells at epoch 8. It could read cells without motor connections. The [96% Iris result](../BENCHMARKS.md#compact-iris-classifiers) used the direct pathway.

I would next compare the same alternatives with independent validation of their weight sums and test whether a local learning rule can adjust delays during training. The current procedure fits the delays offline with species labels.

## Reproduction

I used the [same CPU environment and trained models](experiments.md#iris-training-with-selected-pathways) as the pathway study. The input directory must contain the completed folds and `evaluation/selection.json`. Run from the repository root with a new output directory.

```bash
python -m examples.iris_recovery plan --root results/iris-paths --output results/iris-recovery
python -m examples.iris_recovery test --root results/iris-paths --output results/iris-recovery
python docs/iris_recovery_preview.py --summary results/iris-recovery/summary.json \
  --output results/iris-recovery/iris-recovery.png
```

The `plan` stage records the baseline measurements, fitted connections, validation spike counts and choices. The `test` stage reproduces the plan before evaluating the held-out flowers. Running `test` again checks the entire result against the saved `summary.json`. Each fold stores raw spike counts for one deterministic 80 ms presentation. Repeating that response six times as in the original benchmark gives the same decisions.
