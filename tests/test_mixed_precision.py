import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_mixed_precision import (
    CONFIG_NAMES, validate_configurations, config_precision_maps,
    validate_instantiated_model, accuracy_delta_pp, tensor_error_metrics, cache_matches,
    classify_configuration, choose_recommendation, calibration_indices,
    validate_output_dir, _write_aggregate,
)


@pytest.fixture
def stage2c_configs():
    spec = yaml.safe_load((ROOT / "configs" / "mixed_precision.yaml").read_text())
    return spec["configurations"]


def test_four_configurations_are_exact_and_valid(stage2c_configs):
    validate_configurations(stage2c_configs)
    assert tuple(stage2c_configs) == CONFIG_NAMES
    reduced = {"int8_reference": set(), "int4_conv3": {"conv3"},
               "int4_conv4": {"conv4"}, "int4_conv3_conv4": {"conv3", "conv4"}}
    for name, config in stage2c_configs.items():
        assert {layer for layer, precision in config.items() if precision["weight_bits"] == 4} == reduced[name]
        assert {layer for layer, precision in config.items() if precision["activation_bits"] == 4} == reduced[name]


def test_precision_maps_reject_invalid_layers_and_bits(stage2c_configs):
    weights, acts = config_precision_maps(stage2c_configs["int4_conv3_conv4"])
    assert weights == acts
    assert weights == {"conv1": 8, "conv2": 8, "conv3": 4, "conv4": 4, "fc": 8}
    invalid = dict(stage2c_configs)
    invalid["int4_conv3"] = dict(invalid["int4_conv3"])
    invalid["int4_conv3"]["bogus"] = invalid["int4_conv3"].pop("fc")
    with pytest.raises(ValueError, match="layer keys"):
        validate_configurations(invalid)
    invalid = yaml.safe_load((ROOT / "configs" / "mixed_precision.yaml").read_text())["configurations"]
    invalid["int4_conv4"]["conv1"]["weight_bits"] = 2
    with pytest.raises(ValueError, match="only INT4 and INT8"):
        validate_configurations(invalid)


def test_actual_brevitas_quantizer_widths_match_assignment(stage2c_configs):
    from quantization.ptq import QuantCNN
    cfg = {"model": {"num_classes": 10, "in_channels": 3, "conv1_out": 32, "conv2_out": 64, "conv3_out": 128, "conv4_out": 128}}
    for assignment in stage2c_configs.values():
        weights, acts = config_precision_maps(assignment)
        model = QuantCNN(cfg, weights, acts)
        validate_instantiated_model(model, assignment)


def test_accuracy_delta_is_percentage_points():
    assert accuracy_delta_pp(0.7604, 0.7696) == pytest.approx(-0.92)


def test_calibration_subset_matches_fixed_seed42_selection():
    selected=calibration_indices(45000,1000,42)
    expected=torch.randperm(45000,generator=torch.Generator().manual_seed(42))[:1000].tolist()
    assert selected==expected and len(set(selected))==1000


def test_tensor_error_metrics_identical_zero_and_invalid_inputs():
    x = torch.zeros(3, 4)
    same = tensor_error_metrics(x, x)
    assert same == {"mae": 0.0, "mse": 0.0, "max_absolute_error": 0.0, "cosine_similarity": 1.0}
    with pytest.raises(ValueError, match="shapes differ"):
        tensor_error_metrics(torch.zeros(2), torch.zeros(3))
    with pytest.raises(ValueError, match="NaN or infinity"):
        tensor_error_metrics(torch.tensor([float("nan")]), torch.tensor([0.0]))


def test_resume_rejects_stale_configuration_or_checkpoint():
    result = {"evaluation_status": "complete", "configuration_hash": "cfg-a", "checkpoint_sha256": "ckpt-a"}
    assert cache_matches(result, "cfg-a", "ckpt-a")
    assert not cache_matches(result, "cfg-b", "ckpt-a")
    assert not cache_matches(result, "cfg-a", "ckpt-b")
    assert not cache_matches({**result, "evaluation_status": "failed"}, "cfg-a", "ckpt-a")


def test_output_directory_cannot_overlap_prior_stage_artifacts(tmp_path):
    assert validate_output_dir(Path("artifacts/mixed_precision"),ROOT)==(ROOT/"artifacts/mixed_precision").resolve()
    with pytest.raises(ValueError,match="separate"):
        validate_output_dir(Path("artifacts/quantization"),ROOT)
    with pytest.raises(ValueError,match="separate"):
        validate_output_dir(Path("artifacts"),ROOT)


def test_candidate_failure_keeps_prior_success_in_aggregate(tmp_path):
    all8={layer:{"weight_bits":8,"activation_bits":8} for layer in ("conv1","conv2","conv3","conv4","fc")}
    results={"int8_reference":{"name":"int8_reference","evaluation_status":"complete",
              "configuration":{"precision_by_layer":all8},"validation_accuracy":0.7696,
              "validation_loss":0.68,"macro_f1":0.77,"accuracy_delta_vs_int8_pp":0,
              "accuracy_delta_vs_fp32_pp":-0.2,"logit_comparison":{},
              "layer_output_errors":[],"quantization_diagnostics":[]},
             "int4_conv3":{"name":"int4_conv3","evaluation_status":"failed",
              "failure_reason":"injected test error","configuration":{"precision_by_layer":all8},
              "layer_output_errors":[],"quantization_diagnostics":[],"logit_comparison":{}}}
    _write_aggregate(tmp_path,results,[],[],[],0.7716,0.7696,1.0)
    persisted=json.loads((tmp_path/"mixed_precision_results.json").read_text())
    assert persisted[0]["evaluation_status"]=="complete"
    assert persisted[1]["failure_reason"]=="injected test error"


def test_dataset_builder_uses_manifest_without_loading_test_or_resplitting(monkeypatch):
    import torchvision
    from training.train import build_datasets

    class FakeCIFAR10:
        def __init__(self, root, train, download, transform):
            if not train:
                raise AssertionError("Stage 2C must not construct the test dataset")
            self.targets = [0, 0, 1, 1, 2, 2]
            self.transform = transform
        def __len__(self):
            return 6

    monkeypatch.setattr(torchvision.datasets, "CIFAR10", FakeCIFAR10)
    cfg = {"normalization": {"mean": [0, 0, 0], "std": [1, 1, 1]},
           "augmentation": {"random_horizontal_flip": False, "random_crop": {"enabled": False}},
           "dataset": {"root": ".", "split_seed": 9, "train_size": 4,
           "val_size": 2, "test_size": 0, "download": False}}
    manifest = {"train_indices": [0, 2, 4, 5], "val_indices": [1, 3], "split_seed": 9}
    train, val, test, actual = build_datasets(cfg, include_test=False, split_manifest=manifest)
    assert test is None
    assert actual["train_indices"] == manifest["train_indices"]
    assert actual["val_indices"] == manifest["val_indices"]
    assert len(train) == 4 and len(val) == 2


def test_threshold_classification_and_recommendation():
    assert classify_configuration("int8_reference", 0.0, 1.0) == "reference"
    assert classify_configuration("int4_conv4", -0.8, 1.0) == "within_accuracy_threshold"
    assert classify_configuration("int4_conv3", -1.2, 1.0) == "outside_accuracy_threshold"
    results = {}
    for name, reduced in (("int8_reference", set()), ("int4_conv3", {"conv3"}),
                          ("int4_conv4", {"conv4"}), ("int4_conv3_conv4", {"conv3", "conv4"})):
        results[name] = {"evaluation_status": "complete", "accuracy_delta_vs_int8_pp": 0 if not reduced else -0.8,
                         **{f"{layer}_weight_bits": 4 if layer in reduced else 8 for layer in ("conv1", "conv2", "conv3", "conv4", "fc")},
                         "validation_accuracy": 0.75}
    assert choose_recommendation(results, 1.0)["selected_configuration"] == "int4_conv3_conv4"
    assert choose_recommendation(results, 0.5)["selected_configuration"] == "int8_reference"
    results["int4_conv3_conv4"]["evaluation_status"] = "failed"
    assert choose_recommendation(results, 1.0)["status"] == "incomplete"
