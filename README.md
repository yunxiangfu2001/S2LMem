# [AAAI 2027] S2LMem: Brain-Inspired Short- and Long-Term Memory for Continual Learning over Long Task Sequences

**Yunxiang Fu, Meng Lou, Yizhou Yu**<br>
The University of Hong Kong

[Paper](https://arxiv.org/abs/2612.48083)

[Citation](#citation) · [BibTeX](S2LMem.bib)

S2LMem uses short-term memory to learn new classes and long-term memory to retain earlier knowledge. A product-key lookup retrieves a fixed number of values for each token as the number of tasks grows.

![S2LMem insertion, product-key retrieval and stable long-term consolidation](assets/method.png)

## Checkpoint-backed inference

This release supports **30 archived checkpoints** from the earlier PIN experiments. Of these, 29 retrieve 32 values per token and one is a memory-disabled control. The paper's main experiments use 16. The diagram shows the complete method, including training. The code covers inference, evaluation and replay of protected key selections.

| Model family | Datasets | Tasks | Checkpoints |
| --- | --- | --- | ---: |
| CARE with shared memory | CIFAR-100, ImageNet-A, ImageNet-R, ObjectNet, OmniBenchmark, OmniBenchmark-1K | 10–301 | 15 |
| CARE control without memory | OmniBenchmark-1K | 301 | 1 |
| Analytical classifier with independent banks | ImageNet-A, ImageNet-R, ObjectNet | 50 | 3 |
| Analytical classifier with a shared bank | OmniBenchmark-1K | 100, 301 | 11 |

See the [run list](checkpoints/README.md) for the exact model IDs, memory layouts and full test results. The [model index](checkpoints/models.json) contains the tensor fingerprints and class-order checksums.

## Installation

Use Python 3.10–3.12. For CPU inference on Linux or Windows, run the following commands from the repository root.

```shell
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Run the offline tests with `python -m unittest discover -s tests`. They use synthetic inputs and do not require checkpoints.

## Inference

Weights are not included. Replace `/path/to/model.pth` with a [matching local checkpoint](checkpoints/README.md#weight-files). For split exports, pass both files together as `--checkpoint /path/to/shared.pth /path/to/run.pth`.

**Check a model** without downloading a backbone or dataset.

```shell
python inference.py --run pure_pin/obv2_inc10_ham_s1993 --checkpoint /path/to/model.pth --check
```

**Classify an image** and print the five highest scores in the saved class order.

```shell
python inference.py --run pure_pin/obv2_inc10_ham_s1993 --checkpoint /path/to/model.pth --image /path/to/image.jpg
```

The loader checks tensor contents and the class order before strictly restoring the network. `--check` runs a synthetic input, checks for finite scores and reports the stored protection masks for each active bank. The five scores from `--image` are ranking scores and may exceed one.

## ImageFolder evaluation

Use [evaluate_folder.py](evaluate_folder.py) for the 28 checkpoints on ImageNet-A, ImageNet-R, ObjectNet, OmniBenchmark and OmniBenchmark-1K. Point `--test-root` at the archived test split with one folder per class. For example, to evaluate the 100-task analytical model on OmniBenchmark-1K, run

```shell
python evaluate_folder.py --run pure_pin/obv2_inc10_ham_s1993 --checkpoint /path/to/model.pth --test-root /path/to/test --batch-size 128 --device cuda:0
```

This example requires a CUDA build of PyTorch. For CPU evaluation, omit `--device cuda:0` and use a smaller batch if needed. The [run list](checkpoints/README.md) gives the batch size, number correct and measured final top-1 accuracy for each model.

The evaluator checks the class folders, image counts and relative filenames, then maps the targets to the checkpoint’s class order. This check cannot detect changes to the pixels inside a file. The reported accuracy is the fraction of test images classified correctly after the final task.

## CIFAR-100 evaluation

These archived CARE models use a shared bank at zero-based blocks 3, 7 and 11 and task-specific adapters in the other nine blocks. We evaluated each checkpoint on all 10,000 test images. Overall top-1, top-5 and all 30 per-task top-1 scores matched the reference evaluation.

| Run ID | Tasks | Correct | Top-1 | Top-5 |
| --- | ---: | ---: | ---: | ---: |
| `pin_care/cifar100_inc10_s1993` | 10 | 9,255 | 92.55% | 99.24% |
| `pin_care/cifar100_inc5_s1993` | 20 | 9,210 | 92.10% | 99.23% |

Use a local CIFAR-100 Python distribution with `cifar-100-python/` under the data root. The evaluator checks the saved class order, runs an initial prediction and one additional pass per task, and reports final top-1 and top-5 accuracy. With a CUDA build of PyTorch, add `--device cuda:0` to use the GPU.

```shell
python evaluate_cifar.py --run pin_care/cifar100_inc10_s1993 --checkpoint /path/to/10-task-model.pth --data-root /path/to/data
python evaluate_cifar.py --run pin_care/cifar100_inc5_s1993 --checkpoint /path/to/20-task-model.pth --data-root /path/to/data
```

## Checking stable long-term consolidation

After each task, S2LMem protects two frequently retrieved half-keys per bank and the values they address. For [19 archived runs](checkpoints/protection.json), you can reconstruct this set from the original per-task files or a training log.

```shell
python verify_protection.py --run pin_min/omnibenchmarkv2_b100inc3_s1993 --checkpoint /path/to/model.pth --records /path/to/halfkey_protection
```

For 15 runs, the [replay](verify_protection.py) recomputes both selections from the row and column retrieval counts. Four pure models saved only the selected indices. To use a log instead, replace `--records /path/to/halfkey_protection` with `--log /path/to/training.log`.

Both sources reproduced the final key and value masks in all 52 active banks across 3,253 updates. This check covers the [selection rule and protected set](checkpoints/README.md#replaying-the-protected-set). It does not verify the numerical updates to the weights.

## Verification

For every model in the index, we checked the tensor fingerprint, loaded all weights strictly and compared the output scores with the reference implementation on the same generated image. All 30 comparisons matched exactly on CPU. The 11 analytical runs from the initial export also gave identical scores when loaded directly from their original checkpoints.

For both CIFAR-100 models we checked all labels and input batches in the saved class order, compared GPU scores on one image per class and ran the full evaluation above.

Across all six datasets, **29 of 30** measured final top-1 scores matched the archived training logs. The exception was `pin_min/omnibenchmarkv2_b100inc3_s1993`. The original evaluator and this release produced identical scores for every image on a paired run, with 13,211 of 19,849 correct (66.56%). The historical log reports 66.55%. The reason for the difference is unknown.

## Acknowledgements

We thank the authors of [CaRE](https://github.com/LMMMEng/CaRE), [TUNA](https://github.com/LAMDA-CL/ICCV2025-TUNA), [MiN](https://github.com/ASCIIJK/MiN-NeurIPS2025), [Memory Layers at Scale](https://github.com/facebookresearch/memory), [timm](https://github.com/huggingface/pytorch-image-models), [PyCIL](https://github.com/LAMDA-CL/PyCIL), and [PILOT](https://github.com/LAMDA-CL/LAMDA-PILOT) for sharing their work.

See [third-party credits and licenses](THIRD_PARTY.md) for the projects behind the implementation.

## Citation

If you use S2LMem in your research, please cite our AAAI 2027 paper.

```bibtex
@inproceedings{S2LMem2027,
  title     = {S2LMem: Brain-Inspired Short- and Long-Term Memory for Continual Learning over Long Task Sequences},
  author    = {Yunxiang Fu and Meng Lou and Yizhou Yu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

[Download BibTeX](S2LMem.bib) · [Citation metadata](CITATION.cff)
