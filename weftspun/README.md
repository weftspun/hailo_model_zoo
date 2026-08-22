# The zoo as a USD layer

`hailo_model_zoo_inventory.usda` is this repository's `cfg/networks` read into an OpenUSD
layer: 233 models, what each one is for, what it was trained on, and what it is licensed
under. `build_inventory.py` writes it and checks it.

Nothing upstream is modified. This directory is additive, and the layer is regenerated
rather than edited:

    python weftspun/build_inventory.py . weftspun/hailo_model_zoo_inventory.usda
    python weftspun/build_inventory.py . weftspun/hailo_model_zoo_inventory.usda --check
    usdcat weftspun/hailo_model_zoo_inventory.usda | less

## Why the shape is what it is

Of 233 configs, every one carries an `info` block and almost nothing in it is total:
`task` 199, `framework` 189, `license_name` 160, `eval_metric` 174. The workspace's normal
form forbids nullable columns, so each attribute is a satellite relation carrying only the
models that have it.
A model absent from `ModelTask` has no declared task, and there is no row saying so.

Vocabularies are interned: `object detection` occurs 54 times and is stored once.

## What the layer says about licences

| declared licence | models |
| ---------------- | ------ |
| Apache-2.0       | 52     |
| MIT              | 51     |
| GPL-3.0          | 26     |
| AGPL-3.0         | 26     |
| YOLO             | 3      |
| BSD3-Clause      | 1      |
| NVIDIA           | 1      |
| **none declared**| **73** |

73 of 233 carry no `license_name` at all, and 52 of those that do are share-alike. Two of
the names, `YOLO` and `NVIDIA`, are not SPDX identifiers and resolve to whatever the URL
beside them says on the day it is read.
