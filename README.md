# [AAAI 2027] S2LMem: Brain-Inspired Short- and Long-Term Memory for Continual Learning over Long Task Sequences

**Yunxiang Fu, Meng Lou, Yizhou Yu**<br>
The University of Hong Kong

S2LMem uses short-term memory to learn new classes and long-term memory to retain earlier knowledge. A product-key lookup retrieves a fixed number of values for each token as the number of tasks grows.

![S2LMem insertion, product-key retrieval and stable long-term consolidation](assets/method.png)

## Checkpoint-backed inference

This initial PyTorch release supports **11 archived inference checkpoints**. The experiments used the earlier project name **PIN** and retrieved 32 values per token. The paper's main experiments use 16. The diagram shows the full method, including training. This release covers inference only.

| Dataset | Tasks | Memory layout | Example run ID |
| --- | ---: | --- | --- |
| ImageNet-A | 50 | 12 independent banks | `pure_pin/12bank_ina4_ham_s1993` |
| ImageNet-R | 50 | 12 independent banks | `pure_pin/12bank_inr4_ham_s1993` |
| ObjectNet | 50 | 12 independent banks | `pure_pin/12bank_obj4_ham_s1993` |
| OmniBenchmark-1K | 100 | One shared bank, three input reads | `pure_pin/obv2_inc10_ham_s1993` |
| OmniBenchmark-1K | 301 | One shared bank, three input reads | `pure_pin/obv2_b100inc3_freeze_s1993` |
| OmniBenchmark-1K | 301 | One shared bank, three output reads | `pin_min/omnibenchmarkv2_b100inc3_s1993` |

The [model index](checkpoints/models.json) includes every supported run and its tensor fingerprint. The three-read models use zero-based blocks 3, 7 and 11. The archived `pin_min` model uses the analytical classifier without MiN task-specific adapters.

## Installation

Use Python 3.10–3.12. For CPU inference on Linux or Windows, run the following commands from the repository root.

```shell
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Inference

Weights are not included. Replace `/path/to/model.pth` with the matching inference export. For split exports, pass both local files after `--checkpoint`, for example `--checkpoint /path/to/shared.pth /path/to/run.pth`.

**Check a model** without downloading a backbone or dataset.

```shell
python inference.py --run pure_pin/obv2_inc10_ham_s1993 --checkpoint /path/to/model.pth --check
```

**Classify an image** and print the five highest scores in the saved class order.

```shell
python inference.py --run pure_pin/obv2_inc10_ham_s1993 --checkpoint /path/to/model.pth --image /path/to/image.jpg
```

The loader checks the model fingerprint and class order, restores every parameter strictly and rejects mismatched files. The `--check` command also runs one synthetic input and checks the shape and finiteness of the scores. It does not measure benchmark accuracy.

## Acknowledgements

See [third-party credits and licenses](THIRD_PARTY.md) for the projects behind the implementation.
