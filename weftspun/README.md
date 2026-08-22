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

## The tree is pruned; the layer is not

`cfg/networks` holds 104 models. The other 129 were deleted because their terms do not
permit commercial use and derivatives, or because they have no readable terms at all, and
the only remaining trace of them is their rows in the layer: name, task, licence, metrics,
and the reason each went.

    python weftspun/build_inventory.py <unpruned checkout> weftspun/hailo_model_zoo_inventory.usda
    python weftspun/build_inventory.py <unpruned checkout> weftspun/hailo_model_zoo_inventory.usda --prune .

Regenerating needs an unpruned checkout, because this one no longer holds the excluded
configs. That is the trade: the tree answers "what may we use", the layer answers "what
exists and what happened to it", and neither answers both.

| kept | models |
| ---- | ------ |
| Apache-2.0 | 52 |
| MIT | 51 |
| BSD3-Clause | 1 |

| removed | models |
| ------- | ------ |
| share-alike | 53 |
| no licence declared, and no upstream named | 45 |
| name identifies no licence (YOLO, NVIDIA) | 4 |
| no licence declared, and the upstream states none | 3 |
| upstream terms not clearly permissive | 1 |

23 models came back after `licences_resolved.yaml` was written: the zoo leaves their
`license_name` blank, their `source` field names an upstream, and the upstream states
Apache-2.0 or MIT. The layer records which of the two said so, in `ModelLicence.origin_id`,
because a licence we looked up and a licence the zoo declared are different kinds of claim.

`BSD3-Clause` is kept although SPDX spells it `BSD-3-Clause`. A typo for an unambiguous
licence is a different thing from `YOLO`, where the name identifies nothing and the terms
are whatever the URL beside it says on the day it is read.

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
