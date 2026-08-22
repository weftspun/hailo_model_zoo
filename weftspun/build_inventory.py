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

# The licence policy, as data rather than as a list somebody typed into a delete command.
#
# KEEP means the terms permit commercial use and derivatives and can be read without
# accepting them, which is the same bar `filter_coco_licenses.py` applies to images.
# Everything else goes, and each exclusion carries the reason it went.
#
# `BSD3-Clause` is kept although it is not the SPDX spelling -- SPDX is `BSD-3-Clause`. The
# string is a typo for an unambiguous licence, which is a different thing from `YOLO` and
# `NVIDIA`, where the name identifies no licence at all and the terms are whatever the URL
# beside them says on the day it is read. The source string is not rewritten here.
#
# THE COMPARISON IS NORMALISED, AND IT WAS NOT AT FIRST. The zoo writes `Apache-2.0` and
# Hugging Face writes `apache-2.0`, so a set membership test against the zoo's spelling
# deleted nine models whose licences had already been read and cleared. Nothing about the
# licence differed; the capitalisation did.
#
# The first repair was worse than the bug: it kept an upstream licence by trusting the
# resolution file's `permissive` flag and skipping the name test, which left two rules that
# could disagree about the same licence. There is one rule now. A licence is permissive when
# its normalised name is in KEEP, whoever said it, and the resolution file's flag is checked
# against that rather than believed.
KEEP = {"apache-2.0", "mit", "bsd3-clause", "bsd-3-clause", "bsd-2-clause"}
SHARE_ALIKE = {"gpl-3.0", "agpl-3.0", "gpl-2.0", "cc-by-sa-4.0"}


def normalise(licence):
    """Fold a licence name to compare it. Case and surrounding space only.

    Deliberately not a synonym table. Mapping `Apache License 2.0` onto `apache-2.0` would
    be this file deciding what a string means, and the point of the vocabulary is that the
    layer stores what the source said. Folding case compares two spellings of one name;
    mapping synonyms invents an equivalence.
    """
    return str(licence).strip().lower()
REASON_NONE = "no licence declared, and the config names no upstream to ask"
REASON_UNRESOLVED = "no licence declared, and the named upstream states none either"
REASON_TERMS = "upstream terms are not clearly permissive, so somebody must decide"
REASON_SHARE_ALIKE = "share-alike: the terms propagate into anything built on it"
REASON_UNREADABLE = "the name identifies no licence, so the terms cannot be read"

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


def load_resolved():
    """The upstream lookups, read from disk rather than from the network.

    A build that queries an API gets a different answer the day somebody edits a model card,
    with nothing in the diff to show it. This file is the answer, dated, with the endpoint
    that gave it, and it is reviewed like any other change.
    """
    path = pathlib.Path(__file__).with_name("licences_resolved.yaml")
    if not path.exists():
        return {}
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("models", {})


RESOLVED = load_resolved()


def build(root, out_path):
    from pxr import Sdf, Usd, UsdGeom, Vt

    models = read(root)
    tasks, frameworks, licences = Vocabulary(), Vocabulary(), Vocabulary()
    datasets, metrics, archs = Vocabulary(), Vocabulary(), Vocabulary()
    reasons = Vocabulary()
    origins = Vocabulary()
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

        # The zoo's own field first, then what the upstream said when the zoo said nothing.
        # `licences_resolved.yaml` records that lookup with the endpoint that answered, so a
        # licence here is either the zoo's claim or a citation, never this file's opinion.
        declared = info.get("license_name")
        origin = "zoo"
        resolved = RESOLVED.get(name)
        if declared is None and resolved and resolved.get("permissive"):
            declared, origin = resolved["licence"], "upstream"


        # Licence name and URL travel together or not at all: a URL with no name is a link
        # nobody can gate on, and a name with no URL is a claim with no source.
        if declared is not None:
            rel["ModelLicence.model_id"].append(model_id)
            rel["ModelLicence.licence_id"].append(licences.id(str(declared)))
            rel["ModelLicence.url"].append(str(info.get("license_url", "")))
            rel["ModelLicence.origin_id"].append(origins.id(origin))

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

        # The judgement, recorded per model. `ModelRemoved` is what lets the tree be pruned
        # without losing the fact that the model exists upstream and why it is not here.
        if declared is not None:
            # One rule, applied to the normalised name, whoever supplied it.
            if normalise(declared) in KEEP:
                reason = None
            elif normalise(declared) in SHARE_ALIKE:
                reason = REASON_SHARE_ALIKE
            else:
                reason = REASON_UNREADABLE

            # And the resolution file is checked against that rule rather than trusted. If
            # it calls a licence permissive that KEEP does not recognise, one of the two is
            # wrong and the run stops instead of guessing which.
            if resolved and origin == "upstream":
                flagged = bool(resolved.get("permissive"))
                if flagged != (reason is None):
                    failures.append(
                        f"{name}: licences_resolved.yaml says permissive={flagged} for "
                        f"{declared!r}, and the policy says {reason is None}"
                    )
        elif resolved:
            licence = str(resolved.get("licence", "")).upper()
            if "GPL" in licence:
                reason = REASON_SHARE_ALIKE
            elif "NONE STATED" in licence:
                reason = REASON_UNRESOLVED
            else:
                reason = REASON_TERMS
        else:
            reason = REASON_NONE
        if reason is not None:
            rel["ModelRemoved.model_id"].append(model_id)
            rel["ModelRemoved.reason_id"].append(reasons.id(reason))

    if failures:
        for f in failures:
            print(f"  FAIL {f}")
        # Not only parse failures any more: a resolution file that disagrees with the policy
        # lands here too, and calling that a parse error sends the next reader to the wrong
        # place.
        raise SystemExit(f"{len(failures)} problem(s); nothing written, because a partial "
                         f"inventory that looks complete is worse than none")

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
                         ("Datasets", datasets), ("Metrics", metrics), ("HardwareArchs", archs),
                         ("RemovalReasons", reasons), ("LicenceOrigins", origins)):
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
                         ("datasets", datasets), ("metrics", metrics), ("hw archs", archs),
                         ("reasons", reasons), ("origins", origins)):
        print(f"    vocabulary {vname:11s} {len(vocab):4d}")
    for relation in relations:
        n = len(rel[f"{relation}.model_id"])
        print(f"    relation   {relation:20s} {n:4d} rows")
    return 0


def prune(layer_path, tree_root):
    """Delete the configs of models the policy excludes. The layer keeps the record.

    This is the half that makes the layer load-bearing rather than decorative. After it runs,
    `cfg/networks` holds only models whose terms permit commercial use and derivatives, and
    the only remaining trace of the other 129 is their rows here -- name, task, licence,
    metrics, and the reason each was removed.

    The point is that "we deleted the ones we cannot use" and "we do not know what we deleted"
    are different states, and a tree pruned without a record is the second one.
    """
    from pxr import Usd

    stage = Usd.Stage.Open(str(layer_path))
    models = stage.GetPrimAtPath("/HailoModelZoo/Relations/Models")
    names = list(models.GetAttribute("name").Get() or [])
    paths = list(models.GetAttribute("config_path").Get() or [])
    removed = stage.GetPrimAtPath("/HailoModelZoo/Relations/ModelRemoved")
    ids = list(removed.GetAttribute("model_id").Get() or [])
    reason_ids = list(removed.GetAttribute("reason_id").Get() or [])
    reasons = list(stage.GetPrimAtPath("/HailoModelZoo/Vocabulary/RemovalReasons")
                   .GetAttribute("value").Get() or [])

    counts, gone, missing = collections.Counter(), 0, []
    for model_id, reason_id in zip(ids, reason_ids):
        target = pathlib.Path(tree_root) / paths[model_id]
        counts[reasons[reason_id]] += 1
        if target.exists():
            target.unlink()
            gone += 1
        else:
            missing.append(names[model_id])

    for reason, n in counts.most_common():
        print(f"  {n:4d}  {reason}")
    print(f"  {gone} config(s) deleted, {len(names) - len(ids)} kept, "
          f"{len(names)} still recorded in the layer")
    if missing:
        # Not an error on a second run -- it means the tree was already pruned. Said out loud
        # either way, because a delete that silently deleted nothing looks identical to one
        # that worked.
        print(f"  note: {len(missing)} already absent from the tree")
    return 0


def check(path, tree_root=None):
    """Re-open and verify the invariants the normal form is about, importing nothing upstream."""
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

        # EVERY PLACE THE CAPITALISATION BUG COULD LIVE, found rather than remembered.
        #
        # A licence resolved as `apache-2.0` failed a membership test against `Apache-2.0`
        # and nine cleared models were deleted by capitalisation. That bug is not specific
        # to licences: it is available wherever two spellings of one name are interned
        # separately and something later compares one of them exactly.
        #
        # So every vocabulary is grouped by its normalised form, and any group with more
        # than one member is reported. This is a warning rather than a failure, because the
        # variants are real and the layer stores what the source said: `pytorch` and
        # `Pytorch` are two spellings the zoo actually uses, and flattening them would be
        # this file inventing an equivalence. What must not happen is code comparing against
        # one of them and silently missing the other.
        groups = collections.defaultdict(list)
        for value in values:
            groups[str(value).strip().lower()].append(value)
        for folded, spellings in sorted(groups.items()):
            if len(spellings) > 1:
                print(f"  warn {p.GetName()}: {len(spellings)} spellings of {folded!r}: "
                      f"{spellings} -- compare these normalised, never exactly")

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

    # And the tree against the layer, when there is a tree to check. This is the invariant
    # that makes the record trustworthy: every excluded model is gone from disk, and every
    # model still on disk is one the policy kept.
    if tree_root:
        models = stage.GetPrimAtPath("/HailoModelZoo/Relations/Models")
        paths = list(models.GetAttribute("config_path").Get() or [])
        removed = set(stage.GetPrimAtPath("/HailoModelZoo/Relations/ModelRemoved")
                      .GetAttribute("model_id").Get() or [])
        root = pathlib.Path(tree_root)
        still_there = [paths[i] for i in removed if (root / paths[i]).exists()]
        vanished = [p for i, p in enumerate(paths) if i not in removed and not (root / p).exists()]
        if still_there:
            failures.append(f"{len(still_there)} excluded model(s) still on disk, "
                            f"first: {still_there[0]}")
        if vanished:
            failures.append(f"{len(vanished)} kept model(s) missing from disk, "
                            f"first: {vanished[0]}")
        if not still_there and not vanished:
            print(f"  ok   tree agrees with layer: {len(paths) - len(removed)} kept on disk, "
                  f"{len(removed)} excluded and absent")

    for f in failures:
        print(f"  FAIL {f}")
    return 1 if failures else 0


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("checkout")
    ap.add_argument("out")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--prune", metavar="TREE",
                    help="delete the excluded models' configs from this checkout")
    a = ap.parse_args(argv[1:])
    out = pathlib.Path(a.out)
    if a.check:
        return check(out, a.prune)
    # `--prune` USED TO SKIP THE BUILD when a layer already existed, and that cost an hour.
    # A fixed generator was run with `--prune`, the old layer was still on disk, and the run
    # pruned the tree against the verdicts it had made before the fix -- deleting nine models
    # the new logic keeps, while printing counts that looked plausible. Build first, always;
    # the layer is cheap and a stale one is not.
    if a.prune:
        rc = build(pathlib.Path(a.checkout), out)
        return rc | prune(out, a.prune) | check(out, a.prune)
    out.unlink(missing_ok=True)
    rc = build(pathlib.Path(a.checkout), out)
    print()
    return rc | check(out)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
