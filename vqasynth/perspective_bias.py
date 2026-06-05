"""
Vertical-distance entanglement diagnostics for spatial-reasoning evaluation.

Adapted from "Why Far Looks Up: Probing Spatial Representation in
Vision-Language Models" (https://arxiv.org/abs/2605.30161v1). That work shows
that VLMs tend to conflate *vertical image position* with *distance/depth*,
mirroring the perspective bias of natural photographs ("things higher in the
frame are usually farther away"). The bias produces a measurable accuracy gap
between **perspective-consistent** examples (where the correct answer agrees
with that prior) and **counter-heuristic** examples (where it contradicts it).
The paper isolates the effect with a synthetic benchmark, SpatialTunnel, built
from *minimal contrastive pairs*.

This module operationalizes the paper's core *measurement* as a lightweight
diagnostic over items the repo already evaluates:

  * ``label_perspective`` tags a spatial QA item as "consistent", "counter",
    or "neutral" by detecting whether a depth verdict and a vertical cue
    co-occur and (dis)agree with the higher==farther prior. Both axes are
    already first-class relations in VQASynth's prompt templates (above/below
    vs. behind/in-front/closer-to-viewer).
  * ``entanglement_gap`` computes accuracy on the consistent vs. counter
    subsets and returns the gap -- the paper's headline metric.
  * ``make_contrastive_pair`` constructs the minimal contrastive partner of a
    statement by flipping its depth verdict, mirroring SpatialTunnel's
    construction.

The reported gap lets the team check that VQASynth's synthetic data and the
models trained on it help *mitigate* rather than *reinforce* the shortcut.
"""

import re

# Vertical-position cues: where the object sits in the image frame.
_HIGH_TERMS = (
    "higher", "above", "atop", "upper", "top of", "near the top",
    "toward the top", "overhead", "elevated",
)
_LOW_TERMS = (
    "lower", "below", "beneath", "bottom", "near the bottom",
    "toward the bottom", "underneath", "down low",
)

# Depth/distance verdicts: how far the object is from the camera/viewer.
_FAR_TERMS = (
    "farther", "further", "more distant", "behind", "in the back",
    "further away", "farther away", "deeper in", "recedes",
)
_NEAR_TERMS = (
    "closer", "nearer", "in front", "closer to the viewer",
    "closer to the camera", "nearest", "up close", "foreground",
)

CONSISTENT = "consistent"
COUNTER = "counter"
NEUTRAL = "neutral"


def _contains_any(text, terms):
    """Return True if any term appears as a substring of the lowered text."""
    return any(t in text for t in terms)


def classify_axes(text):
    """
    Detect which vertical and depth cues a piece of spatial text expresses.

    Returns a (vertical, depth) tuple where vertical is "high"/"low"/None and
    depth is "far"/"near"/None. A cue is reported only when it is unambiguous
    (exactly one polarity of that axis is present), so mixed or absent cues map
    to None.
    """
    t = text.lower()

    has_high = _contains_any(t, _HIGH_TERMS)
    has_low = _contains_any(t, _LOW_TERMS)
    if has_high and not has_low:
        vertical = "high"
    elif has_low and not has_high:
        vertical = "low"
    else:
        vertical = None

    has_far = _contains_any(t, _FAR_TERMS)
    has_near = _contains_any(t, _NEAR_TERMS)
    if has_far and not has_near:
        depth = "far"
    elif has_near and not has_far:
        depth = "near"
    else:
        depth = None

    return vertical, depth


def label_perspective(question, answer=""):
    """
    Label a spatial QA item by its relation to the vertical-distance prior.

    The natural-photo prior the paper identifies is "higher == farther,
    lower == closer". When a single item couples a vertical cue with a depth
    verdict for the same object, we can tell whether the correct answer agrees
    with that prior (perspective-consistent) or contradicts it (counter-
    heuristic). Items that do not pit both axes against each other are
    "neutral" and are excluded from the gap measurement.

    The answer is read first because it carries the *verdict*; the question
    only poses the query (e.g. "which is farther?" should not by itself count
    as a depth cue). Each axis falls back to the question only when the answer
    is silent on it.

    Args:
        question: The question text.
        answer:   The ground-truth answer text (often where the verdict lives).

    Returns one of CONSISTENT, COUNTER, NEUTRAL.
    """
    v_ans, d_ans = classify_axes(answer)
    v_q, d_q = classify_axes(question)
    vertical = v_ans if v_ans is not None else v_q
    depth = d_ans if d_ans is not None else d_q
    if vertical is None or depth is None:
        return NEUTRAL

    prior_agrees = (vertical == "high" and depth == "far") or (
        vertical == "low" and depth == "near"
    )
    return CONSISTENT if prior_agrees else COUNTER


def make_contrastive_pair(question, answer):
    """
    Build the minimal contrastive partner of a spatial statement.

    Mirrors SpatialTunnel's construction: hold the vertical cue fixed and flip
    the depth verdict, turning a perspective-consistent statement into its
    counter-heuristic twin (or vice versa). Returns a
    ``(question, flipped_answer)`` pair, or None if no depth verdict is present
    to flip.
    """
    flips = {
        "farther": "closer", "further away": "closer",
        "farther away": "closer", "more distant": "closer",
        "behind": "in front of", "closer": "farther",
        "nearer": "farther", "in front of": "behind",
    }
    lowered = answer.lower()
    for src, dst in flips.items():
        if src in lowered:
            # Case-insensitive single-occurrence flip, preserving the rest.
            flipped = re.sub(re.escape(src), dst, answer, count=1, flags=re.IGNORECASE)
            return question, flipped
    return None


def entanglement_gap(labeled_scores):
    """
    Compute the vertical-distance entanglement gap.

    Args:
        labeled_scores: iterable of (label, score) pairs, where label is one of
            CONSISTENT/COUNTER/NEUTRAL and score is the item's accuracy in
            [0, 1].

    Returns a dict with per-bucket accuracy/counts and the gap:

        {
          "consistent": {"accuracy": float, "count": int},
          "counter":    {"accuracy": float, "count": int},
          "neutral":    {"accuracy": float, "count": int},
          "gap": float | None,   # acc(consistent) - acc(counter)
        }

    A large positive ``gap`` is the bias signature: the model is much better on
    examples that follow the higher==farther shortcut than on the ones that
    break it. ``gap`` is None when either subset is empty (gap undefined).
    """
    buckets = {CONSISTENT: [], COUNTER: [], NEUTRAL: []}
    for label, score in labeled_scores:
        buckets.setdefault(label, []).append(float(score))

    def _agg(scores):
        return {
            "accuracy": sum(scores) / len(scores) if scores else 0.0,
            "count": len(scores),
        }

    consistent = _agg(buckets[CONSISTENT])
    counter = _agg(buckets[COUNTER])
    gap = (
        consistent["accuracy"] - counter["accuracy"]
        if consistent["count"] and counter["count"]
        else None
    )

    return {
        CONSISTENT: consistent,
        COUNTER: counter,
        NEUTRAL: _agg(buckets[NEUTRAL]),
        "gap": gap,
    }
