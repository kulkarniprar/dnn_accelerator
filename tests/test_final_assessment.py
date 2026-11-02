import csv
import json
from pathlib import Path

import pytest

from experiments.final_assessment import (
    READY_STATUSES,
    accuracy_drop_pp,
    assemble,
    build_accuracy_rows,
    check_precision_assignments,
    hashes_unchanged,
    readiness_status,
    read_json,
    write_assessment,
)


def test_accuracy_comparison_consolidates_known_values_and_percentage_points():
    quant = [
        {"candidate": "w8a8", "accuracy": 0.7696},
        {"candidate": "w4a4", "accuracy": 0.6402},
    ]
    mixed = {
        "recommendation": {"selected_configuration": "int4_conv4"},
        "configurations": [
            {"name": "int8_reference", "validation_accuracy": 0.7696},
            {"name": "int4_conv4", "validation_accuracy": 0.7616},
        ],
    }
    rows = build_accuracy_rows(0.7716, quant, mixed)
    assert [row["validation_accuracy_percent"] for row in rows] == pytest.approx(
        [77.16, 76.96, 76.16, 64.02]
    )
    assert [row["accuracy_drop_vs_fp32_pp"] for row in rows] == pytest.approx(
        [0.0, 0.20, 1.0, 13.14]
    )
    assert rows[2]["accuracy_drop_vs_int8_pp"] == pytest.approx(0.80)
    assert accuracy_drop_pp(0.7696, 0.7616) == pytest.approx(0.80)


def test_precision_assignments_and_readiness_status_are_validated():
    expected = {layer: {"weight_bits": 8, "activation_bits": 8} for layer in ("conv1", "conv2", "conv3", "conv4", "fc")}
    assert check_precision_assignments(expected, expected)
    changed = dict(expected, conv4={"weight_bits": 4, "activation_bits": 4})
    assert not check_precision_assignments(changed, expected)
    assert readiness_status(True, True) == "READY_WITH_DOCUMENTED_LIMITATIONS"
    assert readiness_status(False, True) == "BLOCKED_PENDING_INVESTIGATION"
    assert READY_STATUSES == {
        "READY_FOR_FINN_CONVERSION", "READY_WITH_DOCUMENTED_LIMITATIONS", "BLOCKED_PENDING_INVESTIGATION"
    }


def test_missing_required_artifact_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="Required source artifact is missing"):
        read_json(tmp_path / "missing.json")


def test_source_hash_integrity_helper_detects_changes(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("initial", encoding="utf-8")
    before = {"source.txt": "initial-hash"}
    assert hashes_unchanged(before, dict(before))
    assert not hashes_unchanged(before, {"source.txt": "changed-hash"})


def test_assessment_outputs_are_valid_json_csv_and_source_read_only(tmp_path):
    data = assemble()
    write_assessment(data, tmp_path)
    expected = {
        "stage3d_final_report.md", "stage3d_final_summary.json", "model_readiness_matrix.csv",
        "artifact_integrity_report.json", "precision_accuracy_comparison.csv",
        "numerical_validation_summary.csv", "research_limitations.md",
    }
    assert expected <= {p.name for p in tmp_path.iterdir()}
    summary = json.loads((tmp_path / "stage3d_final_summary.json").read_text(encoding="utf-8"))
    integrity = json.loads((tmp_path / "artifact_integrity_report.json").read_text(encoding="utf-8"))
    assert len(summary["models"]) == 2
    assert integrity["source_integrity_verified"] is True
    with (tmp_path / "model_readiness_matrix.csv").open(newline="", encoding="utf-8") as stream:
        readiness = list(csv.DictReader(stream))
    assert len(readiness) == 2
    assert all(row["readiness_status"] in READY_STATUSES for row in readiness)
    with (tmp_path / "precision_accuracy_comparison.csv").open(newline="", encoding="utf-8") as stream:
        accuracy_rows = list(csv.DictReader(stream))
    assert len(accuracy_rows) == 4
    assert integrity["all_source_hashes_unchanged"] is True
