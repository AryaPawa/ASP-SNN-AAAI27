# Computing Environment

This document answers the AAAI reproducibility checklist item:

> *Specifies the computing infrastructure used for running experiments (hardware
> and software), including GPU/CPU models; amount of memory; operating system;
> names and versions of relevant software libraries and frameworks.*

**Status: skeleton.** The paper's runs were on external H100/H200 clusters; the
exact hardware and library versions are not yet transcribed here. Every field
below is either a `[paper]` value taken from the manuscript, or a `TODO(owner)`
with the exact command that produces it. Do **not** guess these — fill them from
the cluster and the `PROVENANCE.txt` files retrieved via
`docs/CLUSTER_RETRIEVAL_CHECKLIST.md`.

## Hardware

| Field | Value | How to fill |
|---|---|---|
| Cluster / partition | `[paper]` "DGX H100 and H200 clusters" | TODO(owner): name the exact cluster/partition per experiment |
| GPU model + VRAM | H100 (80 GB) / H200 (141 GB) `[paper]` | TODO(owner): confirm per run; `nvidia-smi --query-gpu=name,memory.total --format=csv` |
| GPU driver version | TODO(owner) | `nvidia-smi --query-gpu=driver_version --format=csv` |
| CPU model | TODO(owner) | `lscpu \| grep 'Model name'` |
| System RAM | TODO(owner) | `free -h` |
| Peak GPU memory (ModelNet) | 4.82 GB on a single H100 `[paper, §J.9]` | confirm from run log |
| Peak GPU memory (S3DIS / ShapeNet / Foveated) | TODO(owner) | `torch.cuda.max_memory_allocated()` per run |

## Software

| Field | Value | How to fill |
|---|---|---|
| Operating system + kernel | TODO(owner) | `cat /etc/os-release; uname -r` |
| CUDA runtime | TODO(owner) | `nvcc --version` / `torch.version.cuda` |
| cuDNN | TODO(owner) | `torch.backends.cudnn.version()` |
| Python | TODO(owner) | `python --version` |
| PyTorch | TODO(owner) | `python -c "import torch; print(torch.__version__)"` |
| Full pinned list | see `requirements-lock.txt` | `pip freeze > requirements-lock.txt` on the cluster env |

## Per-experiment wall-clock

| Experiment | Config | GPU | Epochs | Wall-clock | Source |
|---|---|---|---|---|---|
| Foveated ImageNet-100 | `imagenet_foveater.yaml` | H100 | 300 | ~74 s/epoch `[paper, F.1]` | confirm from log |
| ModelNet40 | `modelnet40_paper.yaml` | H100/H200 | 300 | TODO(owner) | run log |
| S3DIS A3 | `s3dis_A3.yaml` | H100/H200 | TODO(owner) | TODO(owner) | run log |
| ShapeNetPart | `shapenet_seg.yaml` | H100/H200 | TODO(owner) | TODO(owner) | run log |

## Local development environment (for orientation only)

The maintainer's local box used for CPU smoke tests and the validators is a
separate, smaller environment and is **not** where the reported numbers were
produced. It is recorded here only so a reviewer can distinguish "ran the
validators locally" from "reproduced a table on the cluster". TODO(owner): if
useful, record the local OS/GPU/torch version; otherwise leave blank.
