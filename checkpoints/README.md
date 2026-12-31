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

`verify_protection.py` reads the original training log locally. Each update adds two half-keys to the current set. Selecting row *i* protects all values in that row. Selecting column *j* protects all values in that column. Their intersection counts once. The [update function](../s2lmem/protection.py) returns a new pair of masks and preserves the previous state.

The [selection index](protection.json) covers 14 CARE runs and five analytical runs with complete selection histories. Each SHA-256 digest covers a compact JSON array of `[task, bank, rows, columns]` records with zero-based indices in log order. The replay checks those selections, the intermediate counts where recorded, and both final masks for every active bank. The output field `last_value_growth_task` counts tasks starting at one.

For `pin_min/omnibenchmarkv2_b100inc3_s1993`, the last increase occurred at task 161. The mask still covered 1,071 values after task 301. The logs and weights remain local.

[Back to the inference instructions](../README.md#inference)
