# Did checkpoint selection explain the difference between heads?

**Full SVS · frozen V-JEPA 2.1 · 64 seconds · three seeds per configuration**

All 69 runs completed 50 epochs and 800 optimizer updates. The training loop had no early stopping or validation-loss criterion. At epoch 1 and every fifth epoch, it ranked predicted events on full validation videos and retained the checkpoint with the highest event AP at temporal IoU 0.25. Ties favored the earlier checkpoint. Each run had its own selection. No test metric entered the selection rule.

[Epoch logs](epochs.csv) · [Selected checkpoints and test scores](runs.csv) · [Validation replay](validation_replay.csv) · [Checkpoint comparison](selection_sensitivity.csv) · [Check the logs](check_logs.py)

![Training loss and validation event AP by epoch for three matched comparisons](curves.svg)

## Which checkpoint was used?

The three epoch numbers follow seed order 0, 1, 2. The other columns are means of the individual seed results. “Peak” and “last” use the original selection decoder on validation. The final two columns use the report decoder at the originally selected epoch. The highest point on a plot of mean curves need not equal the mean of per-seed peaks.

| Head | Selected epochs | Peak val AP25 | Last val AP25 | Report val AP25 | Report test AP25 |
|---|---|---:|---:|---:|---:|
| `gate` | 35 / 45 / 35 | 0.0602 | 0.0545 | 0.0524 | 0.1683 |
| `tcn` | 30 / 45 / 35 | 0.0951 | 0.0795 | 0.1030 | 0.1080 |
| `local` | 35 / 45 / 35 | 0.0600 | 0.0543 | 0.0561 | 0.1770 |
| `rope` | 35 / 45 / 35 | 0.0993 | 0.0719 | 0.1052 | 0.0994 |
| `biRoPE` | 45 / 50 / 40 | 0.0833 | 0.0782 | 0.0939 | 0.1251 |
| `localSec` | 35 / 50 / 35 | 0.0600 | 0.0553 | 0.0562 | 0.1736 |
| `biRoPESec` | 45 / 45 / 40 | 0.0803 | 0.0706 | 0.0781 | 0.1351 |

## Does changing the selection rule change test AP?

Seven heads were replayed on the same planned windows for three seeds. Three policies were fixed before replay test scoring. Each uses the same report decoder at test time. The replay preserves the original results separately.

* **Original** selects the highest validation AP25 using 50% peak boundaries and hard NMS.
* **Aligned** selects the highest validation AP25 using 70% peak boundaries and Gaussian Soft-NMS.
* **Last** always uses epoch 50.

| Head | Aligned epochs | Original test AP25 | Aligned test AP25 | Last test AP25 |
|---|---|---:|---:|---:|
| `gate` | 20 / 50 / 45 | 0.1683 | 0.1561 | 0.1695 |
| `tcn` | 20 / 30 / 35 | 0.1080 | 0.0901 | 0.0999 |
| `local` | 35 / 35 / 30 | 0.1770 | 0.1815 | 0.1752 |
| `rope` | 35 / 35 / 30 | 0.0994 | 0.0980 | 0.0737 |
| `biRoPE` | 45 / 50 / 40 | 0.1251 | 0.1251 | 0.1209 |
| `localSec` | 35 / 50 / 30 | 0.1736 | 0.1678 | 0.1657 |
| `biRoPESec` | 45 / 35 / 40 | 0.1351 | 0.1276 | 0.1140 |

Gate led TCN on test under all three policies. With the original checkpoints and the report decoder, TCN led Gate on validation (0.1030 vs 0.0524). The same reversal occurred for the per-second Transformer and its Local control. The comparisons do not identify why the split rankings differ. The maximum absolute deviation between replayed and archived validation AP25 at the original checks was below 0.00000004, and every original selection epoch matched.

### What to compare

* **Gate vs TCN.** The [gated heads](../../svs_decoders/gated.py) use the same spatial projection, learned region weights, dropout and per-second supervision. Gate feeds its pooled vector to LayerNorm and a linear classifier. TCN inserts four residual convolutions with dilations 1, 2, 4 and 8. The poolers are trained separately. The `center` control retains these blocks and restricts their kernels to the current step.
* **Local vs biRoPE.** Both use [Local spatial attention and a residual MLP](../../svs_decoders/attention.py) at each step and one target per two seconds. The temporal model adds a six-layer bidirectional Transformer with temporal RoPE on self-attention queries and keys. It uses 384 hidden units, eight heads, a 1,536-unit feed-forward layer and 0.1 dropout. The `localSec` and `biRoPESec` pair uses separate class logits and labels for each second in the pair.
* **Original RoPE.** The corrected `rope` model places rotary encoding inside causal cross-time pooling and uses a causal Transformer with learned absolute positions. Comparing this model to Gate changes several factors. This study has no Gate plus Transformer arm.

### Training and evaluation

Each batch has 16 event windows and 16 matched background windows. Positive windows are drawn from 16 cases with four short events of one or two seconds. Window positions are randomized on a 16-second grid. Half the background windows are sampled near events. All heads use the same batch plan within each seed. The training loss is the mean of 16 minibatches per epoch.

* Gate, TCN and AF use AdamW, cosine learning rate decay from 0.0003 to 0.00003, weight decay 0.01, mixed precision and gradient clipping at 1. The sigmoid focal loss has gamma 2 and positive weight 5. AF also has multiscale boundary supervision and uses its regressed intervals for original selection.
* Local and the attention-based Transformer heads use AdamW, constant learning rate 0.0001, weight decay 0.001, FP32 and two-class softmax focal loss with gamma 2 and inverse square-root frequency weights. Loss scales differ across families.
* Validation and test use consecutive windows across all scorable video time, with no class balancing. The evaluator matches each ranked detection to at most one unmatched event within the same video. AP uses a precision envelope over distinct score cutoffs. Full validation contains 126 events and full test contains 99 events.
* Original selection smooths scores with weights [0.25, 0.50, 0.25], grows intervals around peaks at 50% of peak height and applies hard NMS at tIoU 0.40. The [report decoder](../../svs_decoders/events.py) handles each uninterrupted scorable interval separately, smooths scores, uses 70% of peak height and Gaussian Soft-NMS with sigma 0.5. The change of decoder can move the best validation epoch.
* AP25 and AP50 use the ranked events. For recall, F1 and FP/h, each evaluated checkpoint has a validation threshold maximizing recall under one false positive per hour at tIoU 0.25, favoring the highest threshold on ties. That threshold is fixed on test. Test FP/h can exceed one.
* The encoder processes 16-frame clips bidirectionally. Decoder masks apply to those features. These are offline experiments.

### File guide

| File | Unit of observation |
|---|---|
| [epochs.csv](epochs.csv) | 3,450 original head × seed × epoch records. Empty validation cells mean no validation that epoch. When `val_reject_all=1`, no threshold reached positive recall within budget, so the threshold field is empty. The loss is training loss. |
| [runs.csv](runs.csv) | 69 original runs. Selection and last validation AP use the original rule. Report metrics use the selected weights and the report decoder. Recall and F1 are event metrics. Frame metrics are labeled separately. |
| [validation_replay.csv](validation_replay.csv) | 231 validation checks from 21 replays using both decoders at all 11 scheduled epochs. |
| [selection_sensitivity.csv](selection_sensitivity.csv) | 63 evaluations of fixed checkpoint policies. Policies can select the same weights. There is no per-epoch test sweep. |

Other identifiers in the logs include the [nine decoder controls](../../README.md#model-files-and-controls). The original pooler variants `ropeB`, `ropeC` and `ropeD` respectively remove absolute positions, remove both absolute and rotary positions, or use bidirectional attention in both stages with only pooler RoPE. The Local-based variants `biNone`, `biAbs` and `causalRoPE` use no temporal encoding, learned absolute embeddings or causal temporal RoPE, respectively. These experiment labels include variants beyond the packaged factory.

Run the following from the repository root with Python 3.9 or later. The script checks the selected epochs and compares the archived and replayed metrics using the CSVs alone.

```bash
python3 experiments/full_svs_64s/check_logs.py
```

The three-seed comparisons are exploratory. The same test cohort has been reviewed before. Keep the selection rule fixed for a confirmatory experiment. Only aggregate metrics are included. No individual predictions, patient identifiers, video paths or weights are needed for this audit.
