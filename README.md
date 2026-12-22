# Surgical Robot Skill Segmentation

I used [SutureBot2](https://huggingface.co/datasets/jhaworth/SutureBot2) demonstrations to study how a robot policy should use motion segments during suturing. My first implementation switched between two independently trained policies. It reduced action prediction error on one demonstrator’s recordings and increased it on the other.

That split led me to try a different use for the same segments. Both policies now predict at every step, and the estimated motion state determines how much each prediction contributes.

[![HMM20 segmentation of a suturing demonstration. Blue marks coarse motion and yellow marks fine manipulation.](assets/hmm20-preview.gif)](assets/hmm20-demo.mp4)

*Recorded demonstration `b2_000002` with HMM20 predictions overlaid. The bar at the bottom shows the full demonstration. Blue and yellow indicate the two inferred states.* [Watch the 22-second excerpt](assets/hmm20-demo.mp4)

## Results

I trained on 72 demonstrations from Jesse and reserved four for development. The two test sets contain 11 additional demonstrations from Jesse and 21 from Fausto. Each demonstration belongs to a single split.

The metric is **normalized mean absolute error (MAE) on the first action of each predicted chunk**. Lower is better. The evaluation covers 49,323 prediction points for Jesse and 84,905 for Fausto.

| Policy | Jesse | Fausto |
|---|---:|---:|
| Single ACT policy (A) | 0.047781 | 0.245936 |
| Two ACT policies trained separately, hard switching (C) | 0.050199 | 0.228636 |
| Single ACT policy with additional training (E) | 0.044200 | 0.233765 |
| **State-dependent pose fusion with separate gripper prediction (K3)** | **0.041896** | **0.233665** |

Compared with the original ACT baseline, K3 reduced MAE by **12.32% on Jesse** and **4.99% on Fausto**. Continuing to train the single policy closed most of the gap on Fausto. Against that stronger baseline, K3 reduced error by 5.21% on Jesse and just 0.04% on Fausto.

The lowest test error came from a different configuration on each split. I kept K3 as the reference implementation because it had the lowest pooled development error in the smoothing experiment.

<details>
<summary>All 11 configurations and their test scores</summary>

| ID | Configuration | Jesse | Fausto |
|---|---|---:|---:|
| A | ACT trained on all training samples | 0.047781 | 0.245936 |
| B | HMM7, experts trained from scratch | 0.049448 | 0.257834 |
| C | HMM20, experts trained from scratch | 0.050199 | **0.228636** |
| D | HMM20, experts initialized from A | 0.044374 | 0.236053 |
| E | A continued on all training samples | 0.044200 | 0.233765 |
| F | HMM7, experts initialized from A | 0.044492 | 0.237019 |
| G | D with smoothed HMM posterior probabilities | 0.043493 | 0.235585 |
| H | D with weights fitted separately for each state | 0.041727 | 0.235241 |
| I | H for pose, E for gripper commands | 0.041898 | 0.233688 |
| J | Separate fusion weights for position, rotation and grippers | **0.041674** | 0.234410 |
| K3 | I with temporal smoothing of the fusion weight | 0.041896 | 0.233665 |

[Download the scores as CSV](results/mae.csv)

</details>

## How the policy uses motion states

### Estimating the state

A two-state Gaussian hidden Markov model (HMM) segments each demonstration. I compared two input representations. **HMM7** uses seven kinematic features per arm. **HMM20** adds thirteen features per arm describing the geometry and motion of the instrument relative to its target.

The visual pipeline estimates gripper tips and bases, the needle tip and a nearby point on the needle, and thread targets such as a tail or loop. These landmarks make it possible to measure how close the gripper is to the target, how their axes align and how their relative positions change over time.

The HMM learns without manual phase boundaries. The visual detectors use annotated keypoints. I use *coarse* and *fine* as working names for the two states. The evaluation measures how well they support action prediction, without assuming that each switch corresponds to a surgical phase boundary.

### Training the experts

The [Action Chunking Transformer (ACT)](experiments/02_hmm_act/act.py) takes camera images and the current robot state as input. It predicts 60 consecutive actions for both arms. Each arm contributes three position values, a six-dimensional rotation representation and one gripper command.

A new chunk starts every three recorded frames. The HMM state at the first frame assigns the entire chunk to an expert. A chunk can therefore span a state transition.

Training the experts independently gave each one access to only part of the training set. To let both learn from all demonstrations, I trained a single ACT policy first, copied its weights into two experts and fine-tuned each on its own subset. I also continued training a single policy on the full set to measure the benefit of extra training alone.

<details>
<summary>Training settings and checkpoint selection</summary>

| Setting | Initial training | Fine-tuning |
|---|---:|---:|
| Optimizer | AdamW | AdamW |
| Learning rate | 0.0001 | 0.00001 |
| Epochs | 6 | Up to 3 |
| Batch size | 24 | 24 |
| Chunk length | 60 | 60 |

The transformer uses a hidden dimension of 96, four attention heads, two encoder layers and two decoder layers. The latent dimension is 16 and the KL loss weight is 10.

I selected checkpoints by first-action MAE on the development set. Each expert was scored on samples assigned to its state. The original ACT checkpoint remained eligible as epoch 0. For HMM20, the selected checkpoints were epoch 1 for expert 0 and epoch 3 for expert 1. The single-policy control used epoch 1.

</details>

### Combining the predictions

For each HMM state, I fitted a single mixing weight on the development set by minimizing absolute action error. Both states gave more weight to expert 1, including the state used to fine-tune expert 0.

| HMM state | Expert 0 | Expert 1 |
|---|---:|---:|
| 0 · Coarse | 9.21% | 90.79% |
| 1 · Fine | 27.19% | 72.81% |

This explains why a state label alone can be a poor rule for selecting one expert. With hard switching, state 0 gives expert 1 no influence at all. With calibrated fusion, the same state gives expert 1 its largest weight.

K3 smooths the weight once per prediction point. At the start of each demonstration, the smoothed weight equals the weight for the first state. Subsequent updates use

$$
\bar{w}_t = 0.85\,\bar{w}_{t-1} + 0.15\,w_{s_t}.
$$

For the position and rotation channels, the output is

$$
\hat{p}_t = (1-\bar{w}_t)\hat{p}^{(0)}_t + \bar{w}_t\hat{p}^{(1)}_t.
$$

The single policy E supplies both gripper commands. The smoothing coefficient of 0.15 gave the lowest pooled development MAE among six smoothing settings and the unsmoothed variant I. The change in test MAE from I to K3 was less than 0.01% on either split.

## Run the fusion example

From the repository root, run

```sh
python -m pip install -r requirements.txt
python demo_k.py
```

The [example](demo_k.py) calls the same [fusion function](experiments/02_hmm_act/ema_I_72.py) used in the evaluation. It uses synthetic predictions so that the first pose channel directly shows the weight assigned to expert 1. NumPy is the only dependency.

```text
anchor state   I_raw  K3_ema  jaw_L  jaw_R
     0     0  0.9079  0.9079   0.20   0.40
     1     0  0.9079  0.9079   0.20   0.40
     2     1  0.7281  0.8809   0.20   0.40
     3     1  0.7281  0.8580   0.20   0.40
```

At anchor 2, the state changes. The raw weight drops immediately to 0.7281, while the smoothed weight moves to 0.8809. The gripper values stay at the values supplied by the single policy. The script checks both calculations and prints `PASS` if they agree.

## Research code

The scripts share local imports and live in [experiments/02_hmm_act](experiments/02_hmm_act/).

| Task | Entry points |
|---|---|
| Prepare demonstrations | [prepare.py](experiments/02_hmm_act/prepare.py) |
| Estimate motion states | [hmm.py](experiments/02_hmm_act/hmm.py), [run_hmm20_full.py](experiments/02_hmm_act/run_hmm20_full.py) |
| Train the ACT baselines | [act.py](experiments/02_hmm_act/act.py), [compare_act_subset.py](experiments/02_hmm_act/compare_act_subset.py) |
| Fine-tune experts and controls | [finetune_hmm20_72.py](experiments/02_hmm_act/finetune_hmm20_72.py), [compare_ef_72.py](experiments/02_hmm_act/compare_ef_72.py) |
| Compare routing rules and fit weights | [audit_routes_72.py](experiments/02_hmm_act/audit_routes_72.py), [calibrate_routes_72.py](experiments/02_hmm_act/calibrate_routes_72.py) |
| Evaluate action groups and smoothing | [diagnose_b5_72.py](experiments/02_hmm_act/diagnose_b5_72.py), [ema_I_72.py](experiments/02_hmm_act/ema_I_72.py) |

The demo checks the fusion arithmetic. Reproducing the scores requires the original data layout, annotations, trained checkpoints and prediction caches. These are excluded from the repository. [Research dependencies](requirements-research.txt) lists packages identified from the scripts.

I compared several variants on the same two test splits during development. The scores are exploratory offline results. I have not evaluated closed-loop suturing success on a robot.

## Data and references

- [SutureBot2: A Framework for Autonomous Ex Vivo Suturing](https://huggingface.co/datasets/jhaworth/SutureBot2), 2026. The GIF and MP4 are cropped in time from episode `b2_000002` of the dataset published by **jhaworth** under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I added the predicted state, frame range and timeline, then resized the GIF for this page.
- Tony Z. Zhao, Vikash Kumar, Sergey Levine and Chelsea Finn. [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://www.roboticsproceedings.org/rss19/p016.html). Robotics: Science and Systems, 2023.
