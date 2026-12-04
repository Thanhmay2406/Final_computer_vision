import pandas as pd

from scripts.report_evidence_tools import (
    manifest_contingency,
    recalculate_source_metrics,
    verify_recorded_hashes,
)


def test_recalculate_source_metrics_keeps_no_prediction_in_source_denominator():
    frame = pd.DataFrame(
        {
            "class_id": [0, 0, 1, 1, 2, 2],
            "accepted": [True, True, True, False, True, False],
            "pred_rf": [0, 1, 1, None, 2, None],
        }
    )

    result = recalculate_source_metrics(frame, ["rf"])[0]

    assert result["source_n"] == 6
    assert result["accepted_n"] == 4
    assert result["correct_source_n"] == 3
    assert result["coverage"] == 4 / 6
    assert result["source_success"] == 3 / 6
    assert result["conditional_accuracy"] == 3 / 4
    assert result["source_macro_recall"] == 0.5


def test_manifest_contingency_partitions_source_test_ids():
    result = manifest_contingency(
        source_test_ids={"a", "b", "c", "d", "e", "f"},
        current_accepted_ids={"a", "b", "c"},
        current_rejected_ids={"d", "e", "f"},
        historical_success_ids={"a", "b", "c", "d"},
        historical_nohand_ids={"e", "f"},
    )

    assert result["rows"] == {
        "historical_success": {"current_accepted": 3, "current_no_hand": 1, "total": 4},
        "historical_no_hand": {"current_accepted": 0, "current_no_hand": 2, "total": 2},
    }
    assert result["current_test_total"] == 6
    assert result["unmatched_ids"] == []


def test_manifest_contingency_rejects_duplicate_partition_membership():
    try:
        manifest_contingency(
            source_test_ids={"a"},
            current_accepted_ids={"a"},
            current_rejected_ids={"a"},
            historical_success_ids={"a"},
            historical_nohand_ids=set(),
        )
    except ValueError as exc:
        assert "partition" in str(exc).lower()
    else:
        raise AssertionError("overlapping current partitions must be rejected")


def test_verify_recorded_hashes_reports_mismatch(tmp_path):
    file_path = tmp_path / "artifact.bin"
    file_path.write_bytes(b"stored artifact")

    result = verify_recorded_hashes(tmp_path, {"artifact.bin": "bad-hash"})

    assert result["checked_files"] == 1
    assert result["passed"] == 0
    assert result["failed"][0]["path"] == "artifact.bin"
