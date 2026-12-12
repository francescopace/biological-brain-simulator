"""Portable paths for MNIST study manifests. Never rewrite a signed plan."""

import os
from pathlib import Path


def relative_path(path, study_root):
    """New entries are relative to the directory containing plan.json."""
    return os.path.relpath(Path(path).resolve(), Path(study_root).resolve())


def artifact_path(path, study_root):
    """Resolve plan entries and old absolute paths in a relocated results tree."""
    path = Path(path)
    root = Path(study_root).resolve()
    if not path.is_absolute():
        return (root / path).resolve()
    # Historical plans recorded /.../results/<study>/... on the original Mac.
    # Prefer the local copy even if the original tree still exists. The caller
    # verifies the original file or directory digest before consuming it.
    if "results" in path.parts:
        suffix = path.parts[path.parts.index("results") + 1:]
        local = root.parent.joinpath(*suffix)
        if local.exists() or not path.exists():
            return local
    return path


def pilot_checkpoint(path, pilot_root):
    """V1 saved the CLI output prefix, sometimes relative to the original cwd."""
    path = Path(path)
    if path.parent.name == "checkpoints" and path.parent.parent.name.startswith("seed_"):
        # Pilot checkpoints always live inside the pilot directory. Prefer that
        # directory even when the previous workspace is still accessible.
        return Path(pilot_root).resolve().joinpath(*path.parts[-3:])
    return artifact_path(path, pilot_root)


def tuning_output(path, tuning_root):
    """Resolve both new local filenames and old CLI-prefixed CV/decoder files."""
    path = Path(path)
    if path.parent.name in ("selection", "evaluation"):
        return Path(tuning_root).resolve() / path.parent.name / path.name
    return artifact_path(path, tuning_root)


def decoder_plan_paths(plan, root, *, for_storage):
    """Convert tuning/fresh paths at the JSON boundary, leaving source hashes intact.

    Consumers of checked_plan receive absolute paths, including the historical
    grid diagnostics. Only the on-disk manifest uses plan-relative filenames.
    """
    def convert(path):
        return relative_path(path, root) if for_storage else str(artifact_path(path, root))

    result = dict(plan)
    for key in ("source_root", "tuning_root"):
        if key in plan:
            result[key] = convert(plan[key])
    for key in ("input_files", "checkpoints"):
        if key in plan:
            result[key] = {convert(path): digest for path, digest in plan[key].items()}
    fields = {"cache", "checkpoint", "source_cache", "decoder_path"}
    result["rows"] = [
        {key: convert(value) if key in fields else value for key, value in row.items()}
        for row in plan["rows"]
    ]
    return result
