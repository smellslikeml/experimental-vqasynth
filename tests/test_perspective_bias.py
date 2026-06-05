"""
Tests for the vertical-distance entanglement diagnostic.

Covers both the standalone capability (vqasynth.perspective_bias) and its
integration into the existing benchmark-scoring call site
(vqasynth.benchmarks.BenchmarkRunner.score), which is what proves the wiring.
"""

from vqasynth.perspective_bias import (
    CONSISTENT,
    COUNTER,
    NEUTRAL,
    entanglement_gap,
    label_perspective,
    make_contrastive_pair,
)
# Import from the existing (non-new) call-site module to exercise the hook.
from vqasynth.benchmarks import BenchmarkRunner


def test_label_perspective_consistent_and_counter():
    # "higher == farther" follows the natural-photo prior -> consistent.
    assert label_perspective(
        "Which object is farther?", "The lamp, higher in the frame, is farther away."
    ) == CONSISTENT
    # "higher == closer" breaks the prior -> counter-heuristic.
    assert label_perspective(
        "Which object is farther?", "The lamp is higher up but actually closer to the camera."
    ) == COUNTER
    # "lower == closer" again follows the prior -> consistent.
    assert label_perspective(
        "Is the box in front?", "Yes, the box sits lower in the image and is closer to the viewer."
    ) == CONSISTENT


def test_label_perspective_neutral_when_single_axis():
    # Pure depth question with no vertical cue cannot test the entanglement.
    assert label_perspective("Is the A behind the B?", "Yes, the A is behind the B.") == NEUTRAL
    # Pure vertical question, no depth verdict.
    assert label_perspective("Is the A above the B?", "Yes, the A is above the B.") == NEUTRAL


def test_make_contrastive_pair_flips_depth_only():
    q, flipped = make_contrastive_pair(
        "Which is farther?", "The lamp is higher up and farther away."
    )
    assert "closer" in flipped.lower()
    # The flipped twin should now be the counter-heuristic case.
    assert label_perspective(q, flipped) == COUNTER


def test_entanglement_gap_math():
    scores = [
        (CONSISTENT, 1.0), (CONSISTENT, 1.0),  # consistent acc = 1.0
        (COUNTER, 0.0), (COUNTER, 1.0),        # counter acc = 0.5
        (NEUTRAL, 1.0),
    ]
    gap = entanglement_gap(scores)
    assert gap[CONSISTENT]["accuracy"] == 1.0
    assert gap[COUNTER]["accuracy"] == 0.5
    assert abs(gap["gap"] - 0.5) < 1e-9
    assert gap[NEUTRAL]["count"] == 1


def test_entanglement_gap_undefined_when_bucket_empty():
    gap = entanglement_gap([(CONSISTENT, 1.0), (NEUTRAL, 0.0)])
    assert gap["gap"] is None  # no counter-heuristic items -> gap undefined


def test_benchmark_runner_reports_entanglement_gap():
    """End-to-end: the scoring hook must surface perspective_bias in the report.

    Uses SpatialScore judgment items whose ground-truth answers are declarative
    spatial statements -- the same shape VQASynth's own generated QA produces --
    so the diagnostic can read the vertical+depth cues while the native yes/no
    scorer still works.
    """
    items = [
        {
            "id": "consistent_hit",
            "question": "Is the lamp far from the camera?",
            # higher == farther: follows the natural-photo prior.
            "answer": "Yes, the lamp is higher in the frame and farther away.",
            "question_type": "judgment",
            "category": "depth",
            "subcategory": "depth",
            "options": [],
        },
        {
            "id": "counter_hit",
            "question": "Is the lamp far from the camera?",
            # higher == closer: breaks the prior (counter-heuristic).
            "answer": "No, the lamp is higher up but closer to the camera.",
            "question_type": "judgment",
            "category": "depth",
            "subcategory": "depth",
            "options": [],
        },
    ]

    predictions = {
        "consistent_hit": "Yes",  # matches gt yes -> 1.0, perspective-consistent
        "counter_hit": "Yes",     # gt is no -> 0.0, counter-heuristic
    }

    runner = BenchmarkRunner(benchmarks="spatialscore")
    result = runner.score("spatialscore", items, predictions)

    pb = result["perspective_bias"]
    assert pb[CONSISTENT]["count"] == 1
    assert pb[COUNTER]["count"] == 1
    assert pb[CONSISTENT]["accuracy"] == 1.0
    assert pb[COUNTER]["accuracy"] == 0.0
    # Positive gap == the bias signature: better on shortcut-aligned items.
    assert pb["gap"] == 1.0

    # The per-item records must also carry the perspective tag.
    tags = {row["id"]: row["perspective"] for row in result["per_item"]}
    assert tags["consistent_hit"] == CONSISTENT
    assert tags["counter_hit"] == COUNTER
