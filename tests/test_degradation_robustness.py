"""
Tests for the degradation-robustness dimension of the evaluation stage.

These exercise the wiring in the existing ``vqasynth.benchmarks`` module
(BenchmarkRunner + the registered SpaceDG loader/scorer), not just the new
capability module in isolation, to prove the integration is live.
"""

import pytest

# Import from the EXISTING (non-new) call-site module.
from vqasynth.benchmarks import (
    BENCHMARK_LOADERS,
    BENCHMARK_SCORERS,
    BenchmarkRunner,
)
from vqasynth.degradation_robustness import (
    CLEAN,
    classify_degradation,
    normalize_degradation,
    summarize_robustness,
)


def test_spacedg_registered_in_existing_registries():
    """The new benchmark must be wired into the existing dispatch tables."""
    assert "spacedg" in BENCHMARK_LOADERS
    assert "spacedg" in BENCHMARK_SCORERS


def test_normalize_and_classify_degradation():
    assert normalize_degradation("Motion Blur") == "motion_blur"
    assert normalize_degradation("dim lighting") == "low_light"
    assert normalize_degradation("pristine") == CLEAN
    assert normalize_degradation("") is None

    # explicit field wins
    assert classify_degradation({"degradation": "foggy"}) == "fog"
    # fall back to metadata fields
    assert classify_degradation({"subcategory": "JPEG artifacts"}) == "compression"
    # no signal -> clean reference condition
    assert classify_degradation({"category": "relative_position"}) == CLEAN


def _mc_item(item_id, gt, degradation):
    return {
        "id": item_id,
        "question": "(A) left (B) right",
        "answer": gt,
        "question_type": "multi-choice",
        "category": "relative_position",
        "subcategory": degradation,
        "degradation": degradation,
        "options": ["left", "right"],
    }


def test_runner_score_emits_robustness_gap():
    """BenchmarkRunner.score must surface the per-degradation breakdown."""
    runner = BenchmarkRunner(benchmarks=["spacedg"])
    items = [
        _mc_item("1", "A", CLEAN),
        _mc_item("2", "A", "motion_blur"),
        _mc_item("3", "B", "low_light"),
    ]
    # clean correct, both degraded wrong -> maximal robustness gap
    preds = {"1": "A", "2": "B", "3": "A"}

    result = runner.score("spacedg", items, preds)

    assert result["by_degradation"][CLEAN]["accuracy"] == 1.0
    assert result["by_degradation"]["motion_blur"]["accuracy"] == 0.0
    assert result["robustness_gap"] == pytest.approx(1.0)
    # every per-item entry now carries a degradation tag
    assert all("degradation" in row for row in result["per_item"])


def test_robustness_gap_is_none_without_both_conditions():
    """Gap is undefined when there is no clean or no degraded condition."""
    only_degraded = [
        {"score": 1.0, "degradation": "fog"},
        {"score": 0.0, "degradation": "rain"},
    ]
    summary = summarize_robustness(only_degraded)
    assert summary["clean_accuracy"] is None
    assert summary["robustness_gap"] is None
    assert summary["worst_degradation"] == "rain"


def test_spacedg_scorer_handles_question_types():
    """The registered scorer dispatches across choice / yes-no / distance."""
    scorer = BENCHMARK_SCORERS["spacedg"]
    mc = {"question_type": "multi-choice", "answer": "A"}
    assert scorer(mc, "A") == 1.0
    assert scorer(mc, "B") == 0.0

    yn = {"question_type": "judgment", "answer": "yes"}
    assert scorer(yn, "yes") == 1.0
    assert scorer(yn, "no") == 0.0

    dist = {"question_type": "distance", "answer": "2 meters"}
    assert scorer(dist, "2.1 meters") == 1.0
