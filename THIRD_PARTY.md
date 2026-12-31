# Credits and license notices

This repository contains inference code derived from the PIN research implementation. The [original PIN notice](LICENSES/PIN-MIT.txt) and the following component notices apply.

- [CaRE](https://github.com/LMMMEng/CaRE) provided the transformer and task-specific expert routing. The [inference implementation](s2lmem/care.py) adapts these components to the archived state dictionaries, including the blocks that use shared memory. See the [Apache 2.0 license](LICENSES/Apache-2.0.txt).
- The CARE models follow [TUNA](https://github.com/LAMDA-CL/ICCV2025-TUNA) for the per-task cosine classifier and iterative prediction.
- [MiN](https://github.com/ASCIIJK/MiN-NeurIPS2025) provided the analytical classifier and image preprocessing. The inference code restores the frozen projection and classifier from local state dictionaries. See the [MiN license](LICENSES/MiN-MIT.txt).
- [Memory Layers at Scale](https://github.com/facebookresearch/memory) informed the product-key memory implementation. Copyright (c) Meta Platforms, Inc. and affiliates. The PIN adaptation uses a single query head and PyTorch weighted embedding bags. See the [CC BY-NC 4.0 license](LICENSES/Meta-memory-CC-BY-NC-4.0.txt).
- [timm](https://github.com/huggingface/pytorch-image-models) supplies ViT-B/16. See the [Apache 2.0 license](LICENSES/timm-Apache-2.0.txt).
- The original continual learning code builds on [PyCIL](https://github.com/LAMDA-CL/PyCIL) and [PILOT](https://github.com/LAMDA-CL/LAMDA-PILOT). See the [PyCIL](LICENSES/PyCIL-MIT.txt) and [PILOT](LICENSES/PILOT-MIT.txt) notices.

Third-party components retain their own terms, including the noncommercial terms above.
