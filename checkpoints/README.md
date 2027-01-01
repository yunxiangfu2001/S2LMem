# Supported checkpoints

Use the full run ID with `--run`. All models use seed 1993. The names preserve the original PIN experiment IDs. The loader checks every inference tensor against [models.json](models.json) and uses the saved [class labels](labels/).

## Weight files

Use one of the following formats with `--checkpoint`.

- **Analytical models** accept the original flat state dictionary (`Last_check_point.pth` or `checkpoint.pth`). The loader checks the shapes and data types of the training matrices `R` and `normal_fc.weight` before excluding them from inference.
- **CARE models** use the flat weights from `latest_model.pth`. A nested training snapshot with optimizer state is unsupported.
- **Inference exports** can be a single flat state dictionary or a pair of files with disjoint tensor names. For a pair, supply the shared file and the run-specific file together.

The loader requires an exact fingerprint match for the selected run. Renaming a file does not change its fingerprint.

## Analytical classifiers

The independent banks read the inputs to all twelve transformer blocks. The shared bank is queried at zero-based blocks 3, 7 and 11. The `pin_min` entry has per-block learned scales and no task-specific MiN branches. All other entries in this group use a fixed residual scale.

| Run ID | Dataset | Tasks | Memory |
| --- | --- | ---: | --- |
| `pin_min/omnibenchmarkv2_b100inc3_s1993` | OmniBenchmark-1K | 301 | Shared, block output |
| `pure_pin/12bank_ina4_ham_s1993` | ImageNet-A | 50 | 12 independent banks |
| `pure_pin/12bank_inr4_ham_s1993` | ImageNet-R | 50 | 12 independent banks |
| `pure_pin/12bank_obj4_ham_s1993` | ObjectNet | 50 | 12 independent banks |
| `pure_pin/obv2_b100inc3_freeze_s1993` | OmniBenchmark-1K | 301 | Shared, block input |
| `pure_pin/obv2_b100inc3_uniform_a01_s1993` | OmniBenchmark-1K | 301 | Shared, block input |
| `pure_pin/obv2_b100inc3_uniform_a025_s1993` | OmniBenchmark-1K | 301 | Shared, block input |
| `pure_pin/obv2_b100inc3_uniform_a05_s1993` | OmniBenchmark-1K | 301 | Shared, block input |
| `pure_pin/obv2_b100inc3_uniform_a075_s1993` | OmniBenchmark-1K | 301 | Shared, block input |
| `pure_pin/obv2_b100inc3_unrestricted_s1993` | OmniBenchmark-1K | 301 | Shared, block input |
| `pure_pin/obv2_inc10_freeze_s1993` | OmniBenchmark-1K | 100 | Shared, block input |
| `pure_pin/obv2_inc10_ham_s1993` | OmniBenchmark-1K | 100 | Shared, block input |
| `pure_pin/obv2_inc10_uniform_a05_s1993` | OmniBenchmark-1K | 100 | Shared, block input |
| `pure_pin/obv2_inc10_unrestricted_s1993` | OmniBenchmark-1K | 100 | Shared, block input |

The `freeze`, `uniform` and `unrestricted` variants are controls for the memory update rule. Within each task schedule they share the same inference architecture.

## CARE

At blocks 3, 7 and 11, the shared memory reads tokens after self-attention. The other nine blocks use task-specific experts. Iterative prediction combines the initial scores with the lowest-entropy task-conditioned prediction for each image.

| Run ID | Dataset | Tasks | Prediction |
| --- | --- | ---: | --- |
| `pin_care/cifar100_inc10_s1993` | CIFAR-100 | 10 | Iterative |
| `pin_care/cifar100_inc5_s1993` | CIFAR-100 | 20 | Iterative |
| `pin_care/imageneta_inc20_s1993` | ImageNet-A | 10 | Iterative |
| `pin_care/imageneta_inc4_s1993` | ImageNet-A | 50 | Iterative |
| `pin_care/imagenetr_inc10_s1993` | ImageNet-R | 20 | Iterative |
| `pin_care/imagenetr_inc20_s1993` | ImageNet-R | 10 | Iterative |
| `pin_care/imagenetr_inc4_s1993` | ImageNet-R | 50 | Iterative |
| `pin_care/objectnet_inc10_s1993` | ObjectNet | 20 | Iterative |
| `pin_care/objectnet_inc4_s1993` | ObjectNet | 50 | Iterative |
| `pin_care/omnibenchmark_inc5_s1993` | OmniBenchmark (300 classes) | 60 | Iterative |
| `pin_care/omnibenchmarkv2_b100inc6_s1993` | OmniBenchmark-1K | 151 | Single pass |
| `pin_care/omnibenchmarkv2_inc10_s1993` | OmniBenchmark-1K | 100 | Single pass |
| `pin_care/omnibenchmarkv2_inc5_s1993` | OmniBenchmark-1K | 200 | Single pass |
| `pin_care/t301_suite/t301_ablate_keys32_s1993` | OmniBenchmark-1K | 301 | Single pass |
| `pin_care/t301_suite/t301_ablate_unrestricted_noHAM_s1993` | OmniBenchmark-1K | 301 | Single pass |
| `pin_care/t301_suite/t301_control_pin_off_s1993` | OmniBenchmark-1K | 301 | Single pass |

The three 301-task CARE entries are controls. `ablate_keys32` uses a 32 × 32 table, `ablate_unrestricted_noHAM` uses unrestricted updates and `control_pin_off` has neither adapters nor memory at the three selected blocks.

## Inspecting memory

```shell
python inference.py --run pin_min/omnibenchmarkv2_b100inc3_s1993 --checkpoint /path/to/model.pth --check
```

For this checkpoint the saved mask marks nine rows and nine columns in a 64 × 64 table. Counting their union gives 1,071 associated values and 3,025 unrestricted values. The command checks the value mask against the row and column masks for each active bank. The checkpoint stores the accumulated masks after the final task.

### Replaying the protected set

The [replay command](../README.md#checking-stable-long-term-consolidation) accepts a local directory of per-task files or a training log. Each update selects two half-keys. A repeated selection leaves that half-key protected. Selecting row *i* protects all values in that row. Selecting column *j* protects all values in that column. Their intersection counts once. The [update function](../s2lmem/protection.py) returns a new pair of masks and preserves the previous state.

| Source | Runs | Bank updates | What the verifier reads |
| --- | ---: | ---: | --- |
| `--records` for CARE and `pin_min` | 15 | 1,353 | `task0.pt`, `task1.pt`, … with row and column retrieval counts |
| `--records` for `pure_pin` | 4 | 1,900 | `selection_t0000.pt` or one file per bank, such as `selection_t0000_p0.pt` |
| `--log` for the same runs | 19 | 3,253 | Selected row and column indices from the training log |

For a run with counts, the two highest counts across both axes determine the selected half-keys. Both can be rows, both can be columns, or one can come from each axis. The [count fingerprints](retrieval.json) cover compact JSON arrays of `[task, row_counts, column_counts]` with integer counts in task order. The verifier rejects ties at either selected rank. None occurred in these runs.

The [selection index](protection.json) covers 14 CARE runs and five analytical runs with complete selection histories. Each SHA-256 digest covers a compact JSON array of `[task, bank, rows, columns]` records with zero-based indices in log order. Both paths check the selections and both final masks for every active bank. The log path also checks intermediate counts where recorded. The output field `last_value_growth_task` counts tasks starting at one.

For `pin_min/omnibenchmarkv2_b100inc3_s1993`, the last increase occurred at task 161. The mask still covered 1,071 values after task 301. The logs and weights remain local.

[Back to the inference instructions](../README.md#inference)
