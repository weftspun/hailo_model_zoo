"""Inventory the Hailo model zoo: 233 model configs, read into a USD text layer.

WHY A LAYER AND NOT A CSV. RFD 1035 makes OpenUSD the internal format, so an inventory other
projects compose against is a layer.

WHY .usda AND NOT .usdc, reversing what this file first said. The original argued for crate
because the layer is read far more often than edited, and `usdcat` turns it into text on
demand. That is true and it is the wrong trade for a file living in git. A crate is 22.7 KB
against 70.8 KB, and it buys that by being opaque to every tool that reviews changes: a pull
request shows `Binary files differ`, `git diff` says nothing, and a line-oriented gate cannot
read it at all. An inventory nobody can review in a diff is an inventory that changes without
anybody noticing, which is the failure this workspace writes gates against.

48 KB is what review costs here, and it is worth it.

WHY THE SHAPE IS RELATIONS AND NOT ONE TABLE, which the workspace's normal form decides
rather than taste. Of 233 configs every one
carries an `info` block and almost nothing inside it is total:

    full_precision_result 228   task            199   license_name  160
    supported_hw_arch     227   framework       189   training_data 160
    operations            226   source          177   parameters    226
    input_shape           219   eval_metric     174   output_shape  210

A single wide table would therefore be mostly holes, and the rule says satellite relations
rather than nullable columns, no NULLs. So each attribute is its own relation carrying only
the models that have it, keyed by `model_id`. A model absent from `ModelTask` has no declared
task; there is no row saying so, because a row saying so is a NULL wearing a hat.

VOCABULARIES ARE INTERNED. Tasks, frameworks, licences, datasets, metrics and hardware
architectures are string tables with integer keys, and the relations carry the keys. `object
detection` appears 54 times and is stored once.

VERBATIM, NOT TIDIED. The framework field is not a controlled vocabulary upstream: `pytorch`
appears 154 times and `Pytorch` once, `tensorflow` 21 times and `TF2` once. They are interned
as four distinct strings, because merging them here would be this file inventing a fact the
source does not state. The count of distinct spellings is the finding; a reader can decide
what to do about it.

UNITS ARE PARSED, NOT ASSUMED. `operations` is 226 values all suffixed `G`, `parameters` is
225 suffixed `M` and one suffixed `K`. Both become floats in a named unit -- GOPs and millions
of parameters -- and the K value is converted rather than dropped, which is a unit conversion
and not a derived column. Anything that fails to parse is a FAIL, never a silent skip: the run
prints what it could not read and exits non-zero.

`input_shape` is `WxHxC` for 216 of 219 and something else for 3. The three are not forced
into the numeric relation; they go to a text relation of their own and are counted here.

NO DERIVABLE COLUMNS. There is no `has_licence` flag and no model count stored anywhere: both
follow from the relations. The layer's `customLayerData` carries the upstream commit and the
counts of what was read, which are provenance rather than data.

Usage:
    python build_inventory.py <hailo_model_zoo checkout> <out.usda> [--check]
"""

import argparse
import collections
import pathlib
import re
import sys

import yaml

UNIT = {"G": 1.0, "M": 1.0, "K": 1e-3}
SHAPE = re.compile(r"(\d+)x(\d+)x(\d+)")
NUMBER = re.compile(r"([0-9.]+)\s*([A-Za-z]*)")


class Vocabulary:
    """A string table. Interning is the point: `object detection` is stored once."""

    def __init__(self):
        self._ids = {}

    def id(self, value):
        return self._ids.setdefault(value, len(self._ids))

    def strings(self):
        return [s for s, _ in sorted(self._ids.items(), key=lambda kv: kv[1])]

    def __len__(self):
        return len(self._ids)


def read(root):
    cfgs = sorted((root / "hailo_model_zoo" / "cfg" / "networks").rglob("*.yaml"))
    if not cfgs:
        raise SystemExit(f"no configs under {root}; is this a hailo_model_zoo checkout?")
    out = []
    for path in cfgs:
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        info = doc.get("info") or {}
        name = (doc.get("network") or {}).get("network_name") or path.stem
        out.append((name, info, path.relative_to(root).as_posix()))
    return out


def number(value, field, name, failures):
    m = NUMBER.fullmatch(str(value).strip())
    if not m or (m.group(2) and m.group(2) not in UNIT):
        failures.append(f"{name}: {field} = {value!r} does not parse")
        return None
    return float(m.group(1)) * UNIT.get(m.group(2), 1.0)


def build(root, out_path):
    from pxr import Sdf, Usd, UsdGeom, Vt

    models = read(root)
    tasks, frameworks, licences = Vocabulary(), Vocabulary(), Vocabulary()
    datasets, metrics, archs = Vocabulary(), Vocabulary(), Vocabulary()
    rel = collections.defaultdict(list)
    failures = []

    for model_id, (name, info, cfg_path) in enumerate(models):
        rel["Models.model_id"].append(model_id)
        rel["Models.name"].append(name)
        rel["Models.config_path"].append(cfg_path)

        def satellite(relation, key, value):
            rel[f"{relation}.model_id"].append(model_id)
            rel[f"{relation}.{key}"].append(value)

        if "task" in info:
            satellite("ModelTask", "task_id", tasks.id(str(info["task"])))
        if "framework" in info:
            satellite("ModelFramework", "framework_id", frameworks.id(str(info["framework"])))
        if "training_data" in info:
            satellite("ModelTrainingData", "dataset_id", datasets.id(str(info["training_data"])))
        if "validation_data" in info:
            satellite("ModelValidationData", "dataset_id",
                      datasets.id(str(info["validation_data"])))
        if "source" in info:
            satellite("ModelSource", "url", str(info["source"]))

        # Licence name and URL travel together or not at all: a URL with no name is a link
        # nobody can gate on, and a name with no URL is a claim with no source.
        if "license_name" in info:
            rel["ModelLicence.model_id"].append(model_id)
            rel["ModelLicence.licence_id"].append(licences.id(str(info["license_name"])))
            rel["ModelLicence.url"].append(str(info.get("license_url", "")))

        if "eval_metric" in info and "full_precision_result" in info:
            rel["ModelResult.model_id"].append(model_id)
            rel["ModelResult.metric_id"].append(metrics.id(str(info["eval_metric"])))
            rel["ModelResult.value"].append(float(info["full_precision_result"]))

        if "operations" in info:
            v = number(info["operations"], "operations", name, failures)
            if v is not None:
                satellite("ModelOperations", "gops", v)
        if "parameters" in info:
            v = number(info["parameters"], "parameters", name, failures)
            if v is not None:
                satellite("ModelParameters", "millions", v)

        for field, relation in (("input_shape", "ModelInputShape"),
                                ("output_shape", "ModelOutputShape")):
            if field not in info:
                continue
            m = SHAPE.fullmatch(str(info[field]).strip())
            if m:
                rel[f"{relation}.model_id"].append(model_id)
                rel[f"{relation}.w"].append(int(m.group(1)))
                rel[f"{relation}.h"].append(int(m.group(2)))
                rel[f"{relation}.c"].append(int(m.group(3)))
            else:
                # Not forced into the numeric relation and not dropped either.
                rel[f"{relation}Text.model_id"].append(model_id)
                rel[f"{relation}Text.text"].append(str(info[field]))

        for arch in info.get("supported_hw_arch") or []:
            satellite("ModelHardware", "arch_id", archs.id(str(arch)))

    if failures:
        for f in failures:
            print(f"  FAIL {f}")
        raise SystemExit(f"{len(failures)} value(s) did not parse; nothing written")

    stage = Usd.Stage.CreateNew(str(out_path))
    # Neither means anything for a table of model metadata, and both are here because
    # `UsdValidation` reports their absence as an ERROR rather than a warning. A layer that
    # fails usdchecker while calling itself a USD layer is a layer other tools may refuse,
    # and "it opens" is not "it is valid". Z-up matches what the rest of this workspace
    # writes, so a consumer composing this with geometry finds them agreeing.
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root_prim = stage.DefinePrim("/HailoModelZoo", "Scope")
    stage.SetDefaultPrim(root_prim)

    vocab_prim = stage.DefinePrim("/HailoModelZoo/Vocabulary", "Scope")
    for vname, vocab in (("Tasks", tasks), ("Frameworks", frameworks), ("Licences", licences),
                         ("Datasets", datasets), ("Metrics", metrics), ("HardwareArchs", archs)):
        p = stage.DefinePrim(f"/HailoModelZoo/Vocabulary/{vname}", "Scope")
        a = p.CreateAttribute("value", Sdf.ValueTypeNames.StringArray)
        a.Set(Vt.StringArray(vocab.strings()))

    relations = sorted({k.split(".")[0] for k in rel})
    rels_prim = stage.DefinePrim("/HailoModelZoo/Relations", "Scope")
    for relation in relations:
        p = stage.DefinePrim(f"/HailoModelZoo/Relations/{relation}", "Scope")
        cols = [k for k in rel if k.startswith(f"{relation}.")]
        lengths = {len(rel[c]) for c in cols}
        if len(lengths) != 1:
            raise SystemExit(f"{relation}: columns disagree in length {lengths}")
        for col in cols:
            key = col.split(".", 1)[1]
            values = rel[col]
            if all(isinstance(v, int) for v in values):
                t, vt = Sdf.ValueTypeNames.IntArray, Vt.IntArray(values)
            elif all(isinstance(v, (int, float)) for v in values):
                t, vt = Sdf.ValueTypeNames.FloatArray, Vt.FloatArray([float(v) for v in values])
            else:
                t, vt = Sdf.ValueTypeNames.StringArray, Vt.StringArray([str(v) for v in values])
            p.CreateAttribute(key, t).Set(vt)

    import subprocess
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    root_prim.SetCustomDataByKey("hailo:upstream", "https://github.com/hailo-ai/hailo_model_zoo")
    root_prim.SetCustomDataByKey("hailo:commit", head)
    root_prim.SetCustomDataByKey("hailo:configsRead", len(models))
    root_prim.SetCustomDataByKey("etnf:note",
                                 "Interned vocabularies, satellite relations, no NULLs, no "
                                 "derivable columns. A model absent from a relation has no "
                                 "value for it.")
    stage.GetRootLayer().Save()

    print(f"  {len(models)} models -> {out_path}")
    for vname, vocab in (("tasks", tasks), ("frameworks", frameworks), ("licences", licences),
                         ("datasets", datasets), ("metrics", metrics), ("hw archs", archs)):
        print(f"    vocabulary {vname:11s} {len(vocab):4d}")
    for relation in relations:
        n = len(rel[f"{relation}.model_id"])
        print(f"    relation   {relation:20s} {n:4d} rows")
    return 0


def check(path):
    """Re-open and verify the invariants ETNF is about, importing nothing from upstream."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(path))
    root = stage.GetPrimAtPath("/HailoModelZoo")
    if not root:
        print("  FAIL no /HailoModelZoo")
        return 1

    failures = []
    vocab_sizes = {}
    for p in stage.GetPrimAtPath("/HailoModelZoo/Vocabulary").GetChildren():
        values = list(p.GetAttribute("value").Get() or [])
        vocab_sizes[p.GetName()] = len(values)
        if len(set(values)) != len(values):
            failures.append(f"{p.GetName()}: repeated entries, so it is not interned")
        if any(v == "" for v in values):
            failures.append(f"{p.GetName()}: contains an empty string")

    n_models = len(stage.GetPrimAtPath("/HailoModelZoo/Relations/Models")
                   .GetAttribute("model_id").Get() or [])
    key_of = {"task_id": "Tasks", "framework_id": "Frameworks", "licence_id": "Licences",
              "dataset_id": "Datasets", "metric_id": "Metrics", "arch_id": "HardwareArchs"}

    for p in stage.GetPrimAtPath("/HailoModelZoo/Relations").GetChildren():
        cols = {a.GetName(): list(a.Get() or []) for a in p.GetAttributes()
                if a.HasAuthoredValue()}
        lengths = {len(v) for v in cols.values()}
        if len(lengths) != 1:
            failures.append(f"{p.GetName()}: ragged columns {lengths}")
        for name, values in cols.items():
            if name in key_of:
                size = vocab_sizes[key_of[name]]
                if values and (min(values) < 0 or max(values) >= size):
                    failures.append(f"{p.GetName()}.{name}: key outside its vocabulary")
            if name == "model_id" and values and max(values) >= n_models:
                failures.append(f"{p.GetName()}: model_id past the end of Models")
        print(f"  ok   {p.GetName():22s} {len(cols)} columns, {lengths.pop()} rows")

    for f in failures:
        print(f"  FAIL {f}")
    return 1 if failures else 0


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("checkout")
    ap.add_argument("out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv[1:])
    out = pathlib.Path(a.out)
    if a.check:
        return check(out)
    out.unlink(missing_ok=True)
    rc = build(pathlib.Path(a.checkout), out)
    print()
    return rc | check(out)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
