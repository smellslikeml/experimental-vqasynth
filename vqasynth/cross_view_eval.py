"""
Cross-view spatial reasoning evaluation.

Adds a *view-structure* axis on top of the existing spatial-reasoning
benchmark loaders. Many items in MindCube, SpaCE-10 and SpatialScore present
two or more images of the same scene and ask the model to reason about objects,
visibility, geometry, or interactions *across* those viewpoints. A single
"overall accuracy" number hides whether a model has actually moved from
single-view perception to genuine cross-view spatial intelligence.

This module classifies each normalized benchmark item (see the schema in
``vqasynth.benchmarks``) along two cheap, annotation-free dimensions:

  * **view structure** — ``"single-view"`` (zero/one image) vs ``"cross-view"``
    (two or more images, i.e. the item is only answerable by relating
    viewpoints).
  * **cross-view task** — for cross-view items, which facet of cross-view
    understanding the question probes: viewpoint change, object
    correspondence, visibility/occlusion, geometry, or interaction.

The ``BenchmarkRunner`` in ``vqasynth.benchmarks`` calls into these helpers to
emit ``by_view_structure`` / ``by_cross_view_task`` slices alongside its native
category breakdown, so the existing evaluation stage reports cross-view
accuracy without any new dataset or model loader.

Adapted from "CrossView Suite: Harnessing Cross-view Spatial Intelligence of
MLLMs with Dataset, Model and Benchmark" (CrossViewBench). We take the paper's
core evaluation insight — that cross-view spatial reasoning must be measured as
a distinct axis covering objects, visibility, geometry and interactions across
viewpoints — and apply it to the benchmarks the repo already hosts.
"""

import re

SINGLE_VIEW = "single-view"
CROSS_VIEW = "cross-view"

# Cross-view task facets, mirroring the abstract's framing of reasoning about
# "objects, visibility, geometry, and interactions across multiple viewpoints".
TASK_VIEWPOINT = "viewpoint_change"
TASK_CORRESPONDENCE = "object_correspondence"
TASK_VISIBILITY = "visibility"
TASK_GEOMETRY = "geometry"
TASK_INTERACTION = "interaction"
TASK_OTHER = "other"

CROSS_VIEW_TASKS = (
    TASK_VIEWPOINT,
    TASK_CORRESPONDENCE,
    TASK_VISIBILITY,
    TASK_GEOMETRY,
    TASK_INTERACTION,
    TASK_OTHER,
)

# Ordered most-specific-first so the first matching facet wins. Visibility and
# viewpoint cues are checked before the broader geometry vocabulary, which would
# otherwise swallow them ("which occluded box is on the left").
_TASK_PATTERNS = [
    (TASK_VISIBILITY, re.compile(
        r"(visible|not seen|occlud|hidden|out of (view|frame)|can(not| ?'?t)? (you )?see|"
        r"no longer (visible|in view)|blocked from|disappear)",
        re.IGNORECASE)),
    (TASK_VIEWPOINT, re.compile(
        r"(other view|another view|different (view|viewpoint|angle|perspective)|"
        r"from the perspective|if you (were|stood)|after (you )?(rotat|turn)|rotat|"
        r"turned around|facing|camera (moves|moved|turns))",
        re.IGNORECASE)),
    (TASK_CORRESPONDENCE, re.compile(
        r"(same object|same (item|thing)|correspond|which object in|appears in both|"
        r"in both (images|views)|match(ed|es|ing)?\b|the object (seen|shown) in)",
        re.IGNORECASE)),
    (TASK_INTERACTION, re.compile(
        r"(reach|touch|fit (in|inside|into)|interact|collide|stack|placed on|on top of|"
        r"pick up|hold)",
        re.IGNORECASE)),
    (TASK_GEOMETRY, re.compile(
        r"(how far|distance|how close|angle|degrees|direction|to the (left|right)|"
        r"behind|in front|nearest|farthest|closest|above|below|between)",
        re.IGNORECASE)),
]

# MindCube is constructed entirely from multi-view cube settings, so its native
# categories already name the cross-view manipulation under test.
_MINDCUBE_VIEWPOINT_CATEGORIES = {"rotation", "around", "translation", "among"}


def count_views(item):
    """Return the number of images attached to a normalized benchmark item."""
    images = item.get("images") or []
    try:
        return len(images)
    except TypeError:
        return 0


def is_cross_view(item):
    """True when answering the item requires relating two or more views."""
    return classify_view_structure(item) == CROSS_VIEW


def classify_view_structure(item):
    """
    Label a benchmark item as ``"single-view"`` or ``"cross-view"``.

    An item is cross-view when it ships two or more images (the only way the
    repo's benchmarks express "relate these viewpoints"). MindCube items are
    cross-view by construction even if a loader surfaces a single stitched
    image, so their viewpoint-settings categories are honored as a fallback.
    """
    if count_views(item) >= 2:
        return CROSS_VIEW

    category = str(item.get("category", "")).lower()
    if item.get("source") == "MindCube" and category in _MINDCUBE_VIEWPOINT_CATEGORIES:
        return CROSS_VIEW

    return SINGLE_VIEW


def classify_cross_view_task(item):
    """
    For a cross-view item, return which facet of cross-view understanding the
    question probes (one of ``CROSS_VIEW_TASKS``). Single-view items return
    ``None`` so callers can skip them.
    """
    if classify_view_structure(item) != CROSS_VIEW:
        return None

    text = " ".join(
        str(item.get(field, ""))
        for field in ("question", "subcategory", "category")
    )

    for task, pattern in _TASK_PATTERNS:
        if pattern.search(text):
            return task
    return TASK_OTHER


def summarize_cross_view(per_item):
    """
    Aggregate per-item view-structure / cross-view-task scores into accuracy
    breakdowns.

    Args:
        per_item: iterable of dicts each carrying at least ``"score"`` and
            ``"view_structure"``; cross-view rows also carry
            ``"cross_view_task"``. This is the shape produced inside
            ``BenchmarkRunner.score``.

    Returns a dict with ``cross_view_accuracy``, ``cross_view_total`` and the
    ``by_view_structure`` / ``by_cross_view_task`` accuracy tables.
    """
    by_structure = {}
    by_task = {}
    cross_scores = []

    for row in per_item:
        struct = row.get("view_structure", SINGLE_VIEW)
        by_structure.setdefault(struct, []).append(row["score"])
        if struct == CROSS_VIEW:
            cross_scores.append(row["score"])
            task = row.get("cross_view_task") or TASK_OTHER
            by_task.setdefault(task, []).append(row["score"])

    def _agg(scores):
        return {
            "accuracy": sum(scores) / len(scores) if scores else 0.0,
            "count": len(scores),
        }

    return {
        "cross_view_accuracy": _agg(cross_scores)["accuracy"],
        "cross_view_total": len(cross_scores),
        "by_view_structure": {k: _agg(v) for k, v in sorted(by_structure.items())},
        "by_cross_view_task": {k: _agg(v) for k, v in sorted(by_task.items())},
    }
