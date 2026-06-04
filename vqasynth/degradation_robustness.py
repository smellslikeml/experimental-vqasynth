"""
Degradation-aware robustness analysis for spatial-reasoning evaluation.

Adapted from "SpaceDG: Benchmarking Spatial Intelligence under Visual
Degradation" (https://arxiv.org/abs/2605.22536v1). SpaceDG shows that
real-world visual degradations (motion blur, low light, weather, lens
distortion, compression, ...) consistently and substantially impair the
spatial reasoning of MLLMs, exposing a robustness gap that pristine-input
benchmarks miss.

This module brings that *result* into VQASynth's evaluation stage: given
the per-item scores the BenchmarkRunner already produces, it tags each item
with a visual-degradation type and reports a per-degradation accuracy
breakdown plus a single ``robustness_gap`` metric (clean accuracy minus the
pooled accuracy under degraded inputs). It deliberately does not attempt to
reproduce SpaceDG's 3DGS degradation-synthesis engine or its 1M-pair
training set -- only the diagnostic that makes the robustness gap visible
on whatever benchmark items carry a degradation label.
"""

# Canonical visual-degradation types covered by SpaceDG, plus the "clean"
# reference condition used to compute the robustness gap.
CLEAN = "clean"

DEGRADATION_TYPES = [
    "motion_blur",
    "defocus_blur",
    "low_light",
    "overexposure",
    "noise",
    "rain",
    "fog",
    "lens_distortion",
    "compression",
]

# Lightweight surface-form aliases so a degradation can be recovered from
# free-form metadata fields (category / subcategory / id) when a benchmark
# does not expose a dedicated key.
_ALIASES = {
    "motion_blur": ["motion blur", "motion-blur", "motionblur", "motion_blur"],
    "defocus_blur": ["defocus", "out of focus", "out-of-focus", "defocus_blur"],
    "low_light": ["low light", "low-light", "lowlight", "dark", "dim", "low_light"],
    "overexposure": ["overexpos", "over-expos", "glare", "bright", "overexposure"],
    "noise": ["noise", "noisy", "iso noise", "grain"],
    "rain": ["rain", "rainy", "snow", "drizzle"],
    "fog": ["fog", "foggy", "haze", "hazy", "mist"],
    "lens_distortion": ["lens distortion", "distortion", "barrel", "fisheye", "lens_distortion"],
    "compression": ["compression", "jpeg", "artifact", "blocky", "codec"],
}


def normalize_degradation(value):
    """Map an arbitrary degradation string onto a canonical type.

    Returns one of ``DEGRADATION_TYPES``, ``CLEAN``, or ``None`` if the
    value carries no recognizable degradation signal.
    """
    if not value:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text in (CLEAN, "none", "pristine", "original", "no_degradation"):
        return CLEAN
    if text in DEGRADATION_TYPES:
        return text
    for canonical, aliases in _ALIASES.items():
        if any(alias in text for alias in aliases):
            return canonical
    return None


def classify_degradation(item):
    """Determine the visual-degradation condition of a normalized item.

    Checks an explicit ``degradation`` field first, then falls back to
    scanning the item's ``subcategory``, ``category`` and ``id`` metadata
    for a recognizable degradation keyword. Items with no degradation
    signal are treated as ``clean`` so they form the reference condition.
    """
    explicit = normalize_degradation(item.get("degradation"))
    if explicit is not None:
        return explicit

    for field in ("subcategory", "category", "id"):
        guess = normalize_degradation(item.get(field))
        if guess is not None:
            return guess

    return CLEAN


def load_spacedg(repo_id="remyxai/SpaceDG-Bench", json_name="SpaceDG-Bench.json"):
    """Load SpaceDG-Bench, the degradation-aware spatial-reasoning benchmark.

    Each item carries a reasoning ``category`` and a visual ``degradation``
    type (motion blur, low light, fog, compression, ...), normalized to the
    same schema the other VQASynth benchmark loaders produce so the existing
    runner and scorers apply unchanged. Returns a list of normalized items.
    """
    import json
    import os

    # Imported lazily to avoid a circular import at module load time.
    from vqasynth.benchmarks import _ensure_zip_extracted

    extract_dir = _ensure_zip_extracted(repo_id, json_name.replace(".json", ".zip"))
    json_path = os.path.join(extract_dir, json_name)
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"{json_name} not found under {extract_dir}")
    dataset_root = os.path.dirname(json_path)

    with open(json_path, "r") as f:
        raw_data = json.load(f)

    items = []
    for entry in raw_data:
        img_paths = entry.get("img_paths", entry.get("images", []))
        resolved = [p if os.path.isabs(p) else os.path.join(dataset_root, p)
                    for p in img_paths]
        deg = normalize_degradation(entry.get("degradation")) or CLEAN
        items.append({
            "id": str(entry.get("id", len(items))),
            "question": entry.get("question", ""),
            "answer": entry.get("answer", ""),
            "question_type": entry.get("question_type", "multi-choice"),
            "category": entry.get("category", "unknown"),
            "subcategory": deg,
            "degradation": deg,
            "options": entry.get("options", []),
            "images": resolved,
            "source": "SpaceDG",
        })
    return items


def score_spacedg_item(item, prediction):
    """Score one SpaceDG item, dispatching on its question type.

    Reuses VQASynth's existing choice / yes-no / distance scorers; visual
    degradation changes how results are *aggregated* (see
    ``summarize_robustness``), not how an individual answer is scored.
    """
    from vqasynth.evaluation import (
        extract_option,
        score_distance,
        score_distance_mra,
        score_yes_no,
    )

    qt = (item.get("question_type") or "multi-choice").lower()
    gt = item["answer"]

    if qt in ("judgment", "yes-no", "yes_no", "boolean"):
        score = score_yes_no(prediction, gt)
        return 0.0 if score is None else score

    if qt in ("distance", "open-ended", "numeric"):
        score = score_distance(prediction, gt, tolerance=2.0)
        if score is None:
            score = score_distance_mra(prediction, gt)
        if score is not None:
            return score
        return 1.0 if prediction.strip().lower() == gt.strip().lower() else 0.0

    pred_opt = extract_option(prediction)
    gt_opt = extract_option(gt) or gt.strip().upper()
    if pred_opt:
        return 1.0 if pred_opt == gt_opt else 0.0
    return 1.0 if prediction.strip().upper() == gt.strip().upper() else 0.0


def _accuracy(scores):
    return sum(scores) / len(scores) if scores else 0.0


def summarize_robustness(per_item):
    """Summarize spatial-reasoning robustness across degradation types.

    Args:
        per_item: list of scored entries (as produced by
            ``BenchmarkRunner.score``). Each entry must carry a numeric
            ``score`` and a ``degradation`` tag.

    Returns a dict:
        {
            "by_degradation": {tag: {"accuracy": float, "count": int}},
            "clean_accuracy": float | None,
            "degraded_accuracy": float | None,   # pooled over degraded items
            "robustness_gap": float | None,      # clean - degraded
            "worst_degradation": str | None,     # lowest-accuracy condition
        }

    ``robustness_gap`` is the headline SpaceDG metric: a large positive
    value means the model leans on pristine inputs and collapses under
    degradation. It is ``None`` when either the clean or the degraded
    condition is absent (so the comparison is undefined).
    """
    buckets = {}
    degraded_scores = []
    clean_scores = []

    for entry in per_item:
        tag = entry.get("degradation") or CLEAN
        score = entry.get("score", 0.0) or 0.0
        buckets.setdefault(tag, []).append(score)
        if tag == CLEAN:
            clean_scores.append(score)
        else:
            degraded_scores.append(score)

    by_degradation = {
        tag: {"accuracy": _accuracy(scores), "count": len(scores)}
        for tag, scores in sorted(buckets.items())
    }

    clean_accuracy = _accuracy(clean_scores) if clean_scores else None
    degraded_accuracy = _accuracy(degraded_scores) if degraded_scores else None

    robustness_gap = None
    if clean_accuracy is not None and degraded_accuracy is not None:
        robustness_gap = clean_accuracy - degraded_accuracy

    worst_degradation = None
    degraded_only = {t: d for t, d in by_degradation.items() if t != CLEAN}
    if degraded_only:
        worst_degradation = min(
            degraded_only, key=lambda t: degraded_only[t]["accuracy"]
        )

    return {
        "by_degradation": by_degradation,
        "clean_accuracy": clean_accuracy,
        "degraded_accuracy": degraded_accuracy,
        "robustness_gap": robustness_gap,
        "worst_degradation": worst_degradation,
    }
