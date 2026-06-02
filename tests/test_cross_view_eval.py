"""
Tests for the cross-view evaluation axis.

Exercises both the standalone classifier (``vqasynth.cross_view_eval``) and its
wiring into the existing benchmark scorer (``vqasynth.benchmarks``), which is
the actual integration point.
"""

from vqasynth.benchmarks import BenchmarkRunner, format_benchmark_report
from vqasynth.cross_view_eval import (
    CROSS_VIEW,
    SINGLE_VIEW,
    TASK_VIEWPOINT,
    TASK_VISIBILITY,
    classify_cross_view_task,
    classify_view_structure,
    summarize_cross_view,
)


def _item(**overrides):
    base = {
        "id": "x",
        "question": "What is shown?",
        "answer": "A",
        "question_type": "multi-choice",
        "category": "unknown",
        "subcategory": "unknown",
        "options": ["a", "b"],
        "images": [],
        "source": "SpaCE-10",
    }
    base.update(overrides)
    return base


def test_single_image_is_single_view():
    assert classify_view_structure(_item(images=["img0.png"])) == SINGLE_VIEW
    assert classify_cross_view_task(_item(images=["img0.png"])) is None


def test_multi_image_is_cross_view():
    item = _item(images=["a.png", "b.png"])
    assert classify_view_structure(item) == CROSS_VIEW


def test_mindcube_category_fallback_when_single_stitched_image():
    item = _item(source="MindCube", category="rotation", images=["stitched.png"])
    assert classify_view_structure(item) == CROSS_VIEW


def test_cross_view_task_facets():
    vp = _item(images=["a.png", "b.png"],
               question="After you rotate to the other view, where is the mug?")
    assert classify_cross_view_task(vp) == TASK_VIEWPOINT

    vis = _item(images=["a.png", "b.png"],
                question="Which object is occluded in the second image?")
    assert classify_cross_view_task(vis) == TASK_VISIBILITY


def test_summarize_cross_view_aggregation():
    per_item = [
        {"score": 1.0, "view_structure": SINGLE_VIEW, "cross_view_task": None},
        {"score": 0.0, "view_structure": CROSS_VIEW, "cross_view_task": TASK_VIEWPOINT},
        {"score": 1.0, "view_structure": CROSS_VIEW, "cross_view_task": TASK_VIEWPOINT},
    ]
    summary = summarize_cross_view(per_item)
    assert summary["cross_view_total"] == 2
    assert summary["cross_view_accuracy"] == 0.5
    assert summary["by_view_structure"][SINGLE_VIEW]["accuracy"] == 1.0
    assert summary["by_cross_view_task"][TASK_VIEWPOINT]["count"] == 2


def test_runner_score_emits_cross_view_breakdown():
    """The wiring edit: BenchmarkRunner.score must surface the cross-view axis."""
    items = [
        _item(id="s1", images=["only.png"], answer="A"),
        _item(id="c1", images=["v0.png", "v1.png"], answer="A",
              question="In the other view, which box is closest? (A) left (B) right"),
        _item(id="c2", images=["v0.png", "v1.png"], answer="B",
              question="Which item is no longer visible after the camera turns?"),
    ]
    # c1 correct, c2 wrong -> cross-view accuracy 0.5; single-view s1 correct.
    predictions = {"s1": "Answer: A", "c1": "Answer: A", "c2": "Answer: A"}

    runner = BenchmarkRunner(benchmarks="space10")
    result = runner.score("space10", items, predictions)

    assert result["cross_view_total"] == 2
    assert result["cross_view_accuracy"] == 0.5
    assert result["by_view_structure"][SINGLE_VIEW]["count"] == 1
    assert result["by_view_structure"][CROSS_VIEW]["count"] == 2
    assert TASK_VISIBILITY in result["by_cross_view_task"]

    # Cross-view rows are tagged on per-item records.
    by_id = {r["id"]: r for r in result["per_item"]}
    assert by_id["c1"]["view_structure"] == CROSS_VIEW
    assert by_id["s1"]["cross_view_task"] is None


def test_report_and_formatter_include_cross_view():
    # Build a report in the shape BenchmarkRunner.run() emits and confirm the
    # formatter renders the cross-view section (no network/benchmark download).
    report = {
        "summary": {"space10": 0.5},
        "benchmarks": {
            "space10": {
                "overall_accuracy": 0.5,
                "total": 2,
                "cross_view_accuracy": 0.5,
                "cross_view_total": 2,
                "by_category": {},
                "by_subcategory": {},
                "by_view_structure": {
                    SINGLE_VIEW: {"accuracy": 1.0, "count": 0},
                    CROSS_VIEW: {"accuracy": 0.5, "count": 2},
                },
                "by_cross_view_task": {
                    TASK_VIEWPOINT: {"accuracy": 0.5, "count": 2},
                },
            }
        },
    }

    text = format_benchmark_report(report)
    assert "Cross-view" in text
    assert TASK_VIEWPOINT in text
