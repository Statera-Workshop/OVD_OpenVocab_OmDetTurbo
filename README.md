# OVD_OpenVocab_OmDetTurbo

**PAI-SG Phase 11 `OmDet-Turbo` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

> The images are KITTI data (CC BY-NC-SA 3.0, non-commercial) and are not included. The weights belong to their authors and are not redistributed; check their licence before use.

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| OmDet-Turbo | `perception.detection` | supervised / pre-trained by the authors (nothing trained here) | not_applicable (public weights, inference only) | pass | 0.742 | 1 / 1 |

## Method

Public weights `omlab/omdet-turbo-swin-tiny-hf` (Hugging Face), text queries car / person, no fine-tuning. Minimum 0.10; random boxes give about 0.

Paper: Zhao et al., Real-time transformer-based open-vocabulary detection with efficient fusion head, 2024

## Results

Data: 200 KITTI Object images (seeded choice), 2D boxes; heavily occluded or < 25 px boxes and other classes are ignored.

Value: mean AP50 (11-point) of car and person.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `ov_omdetturbo_v2` | 0.742 | - | 0.100 | - | pass |

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| transformers | 4.57.6 |
| weights | omlab/omdet-turbo-swin-tiny-hf |
| params_m | 115.4068 |
| ap50_car | 0.8782 |
| ap50_person | 0.6062 |
| images | 200 |
| gt_car | 558 |
| gt_person | 97 |
| repeat_diff | 0.0 |
| peak_vram_gb | 0.57 |

</details>

S rule: completed, finite output, the repeated run gives the same result, value >= minimum (fixed before the run). Nothing is trained.

## Weights

Public file `model.safetensors` (downloaded at run time, not redistributed), SHA-256 `439d1575d7e237ad565ed6969ea2a2dfcedf2086155e9ca3ac96cd6180a48cfd`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_hub.py --model omdetturbo --name ov_omdetturbo_v2
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
