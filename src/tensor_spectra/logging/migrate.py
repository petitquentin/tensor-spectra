"""Upgrade result documents written under an older schema major version to the current one.

Schema 3.0.0 (TensorSpectra 1.0) renamed fields of schema 2.0.0 documents; ``upgrade_document``
applies those renames so results computed by 0.x versions still load. The recorded
``config_hash`` is kept: it identifies the configuration the run actually used.
"""

from __future__ import annotations

from typing import Any

# rope_comparison pre/post metrics: flat 2.0.0 names -> spectral metric paths.
_ROPE_METRICS = {
    "spectral_norm": "norms.spectral",
    "frobenius_norm": "norms.frobenius",
    "stable_rank": "rank.stable",
    "effective_rank": "rank.effective_entropy",
}
_WHITENING_SOURCES = {
    "attention probabilities": "attention_probabilities",
}
_QK_NORM_SUFFIX = "_without_qk_norm"


def _rope_path(path: str) -> str:
    head, _, rest = path.partition(".")
    return _ROPE_METRICS[head] if head in _ROPE_METRICS and not rest else path


def _nest_rope_side(side: dict[str, Any]) -> dict[str, Any]:
    """A 2.0.0 per-record pre/post block (flat names) as spectral-metric paths."""
    nested: dict[str, Any] = {}
    for key, value in side.items():
        if key in _ROPE_METRICS:
            group, name = _ROPE_METRICS[key].split(".")
            nested.setdefault(group, {})[name] = value
        else:
            nested[key] = value
    return nested


def _upgrade_rope_comparison(block: dict[str, Any]) -> None:
    for record in block.get("records") or []:
        for side in ("pre", "post"):
            if isinstance(record.get(side), dict):
                record[side] = _nest_rope_side(record[side])
    containers = [block.get("summary"), block]  # per-target summary, run-level aggregate
    for container in containers:
        if not isinstance(container, dict):
            continue
        for side in ("pre", "post"):
            means = container.get(side)
            if isinstance(means, dict) and not ({"norms", "rank"} & means.keys()):
                container[side] = {_rope_path(path): value for path, value in means.items()}


def _upgrade_whitening(block: dict[str, Any]) -> None:
    if "applied" in block:
        block["enabled"] = block.pop("applied")
    source = block.get("source")
    if isinstance(source, str):
        if source.endswith(" inputs"):
            block["source"] = "inputs"
        else:
            block["source"] = _WHITENING_SOURCES.get(source, source)


def _upgrade_flags(flags: dict[str, Any]) -> None:
    hook_point = flags.get("hook_point")
    if isinstance(hook_point, str) and hook_point.endswith(_QK_NORM_SUFFIX):
        flags["hook_point"] = hook_point.removesuffix(_QK_NORM_SUFFIX)
        flags["qk_norm_applied"] = False
    else:
        flags.setdefault("qk_norm_applied", None)


_VALUE_RENAMES = {
    # (key, old value) -> new value
    ("key_space", "pre_rope"): "pre",
    ("key_space", "post_rope"): "post",
    ("compose", "head"): "unit",
    ("mode", "head"): "unit",  # composition.mode
    ("granularity", "layer"): "per_layer",  # cross_layer.granularity
}


def _walk_2(value: Any) -> Any:
    """A rebuilt copy of ``value`` with the 2.0.0 -> 3.0.0 renames (the input is not modified)."""
    if isinstance(value, list):
        return [_walk_2(item) for item in value]
    if not isinstance(value, dict):
        return value
    upgraded: dict[str, Any] = {}
    for key, item in value.items():
        item = _walk_2(item)
        if key == "centered" and isinstance(item, dict):
            key = "centered_spectrum"  # spectral metrics of the centered matrix
        elif key.startswith("centered."):
            key = "centered_spectrum." + key.removeprefix("centered.")  # metric summary path
        elif isinstance(item, str) and (key, item) in _VALUE_RENAMES:
            item = _VALUE_RENAMES[(key, item)]
        if key == "rope_comparison" and isinstance(item, dict):
            _upgrade_rope_comparison(item)
        elif key == "whitening" and isinstance(item, dict):
            _upgrade_whitening(item)
        elif key == "flags" and isinstance(item, dict) and "hook_point" in item:
            _upgrade_flags(item)
        upgraded[key] = item
    return upgraded


def _from_2(document: dict[str, Any]) -> dict[str, Any]:
    upgraded = _walk_2(document)
    config = (upgraded.get("run") or {}).get("config")
    if isinstance(config, dict):
        # Sections removed in 3.0.0 (they were never read).
        config.pop("figures", None)
        config.pop("extraction", None)
    upgraded["schema_version"] = "3.0.0"
    return upgraded


def upgrade_document(document: dict[str, Any]) -> dict[str, Any]:
    """``document`` upgraded to the current schema major version (a new tree), or as is.

    Schema 2.x documents (TensorSpectra 0.x) are upgraded; documents of the current major
    version and unknown versions are returned unchanged, for validation to accept or reject.
    """
    version = document.get("schema_version")
    if isinstance(version, str) and version.split(".")[0] == "2":
        return _from_2(document)
    return document
