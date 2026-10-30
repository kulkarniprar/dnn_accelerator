import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_layer_sensitivity import CANDIDATES, precision_config, calibration_indices, _persist
from quantization.ptq import QuantCNN, transfer_weights


def test_exact_six_candidate_precision_assignments():
    assert list(CANDIDATES) == ["int8_reference", "int4_conv1", "int4_conv2", "int4_conv3", "int4_conv4", "int4_fc"]
    for cid, layer in CANDIDATES.items():
        config = precision_config(layer)
        assert set(config["weight_bits"]) == set(QuantCNN.LAYERS)
        assert set(config["activation_bits"]) == set(QuantCNN.LAYERS)
        for name in QuantCNN.LAYERS:
            expected = 4 if name == layer else 8
            assert config["weight_bits"][name] == expected
            assert config["activation_bits"][name] == expected


def test_quantizers_are_layer_independent_and_transfer_pretrained_weights():
    cfg = {"model": {"num_classes": 10, "in_channels": 3, "conv1_out": 32, "conv2_out": 64, "conv3_out": 128, "conv4_out": 128}}
    bits = precision_config("conv3")
    model = QuantCNN(cfg, bits["weight_bits"], bits["activation_bits"])
    state = model.fp.state_dict()
    transfer_weights(model, {"model_state": state})
    for name in QuantCNN.LAYERS:
        assert model.weight_bits_by_layer[name] == (4 if name == "conv3" else 8)
        assert model.activation_bits_by_layer[name] == (4 if name == "conv3" else 8)
        actual = int(getattr(model, name).quant_weight().bit_width.reshape(-1)[0])
        assert actual == (4 if name == "conv3" else 8)
        assert torch.equal(getattr(model, name).weight, state[f"{name}.weight"])
    proxies = [getattr(model, module).act_quant for module in QuantCNN.BOUNDARIES.values()]
    assert len({id(x) for x in proxies}) == len(QuantCNN.BOUNDARIES)
    with torch.inference_mode():
        logits = model(torch.randn(2, 3, 32, 32))
    assert logits.shape == (2, 10) and torch.isfinite(logits).all()


def test_every_primary_precision_assignment_has_finite_classifier_logits():
    cfg = {"model": {"num_classes": 10, "in_channels": 3, "conv1_out": 32, "conv2_out": 64, "conv3_out": 128, "conv4_out": 128}}
    x = torch.randn(1, 3, 32, 32)
    with torch.inference_mode():
        for layer in [None, *QuantCNN.LAYERS]:
            precision = precision_config(layer)
            model = QuantCNN(cfg, precision["weight_bits"], precision["activation_bits"]).eval()
            transfer_weights(model, {"model_state": model.fp.state_dict()})
            logits = model(x)
            assert logits.shape == (1, 10) and torch.isfinite(logits).all(), layer


def test_calibration_indices_are_seeded_and_match_stage2a_selection():
    a = calibration_indices(45000, 1000, 42)
    b = calibration_indices(45000, 1000, 42)
    assert a == b and len(set(a)) == 1000
    g = torch.Generator().manual_seed(42)
    assert a == torch.randperm(45000, generator=g)[:1000].tolist()


def test_incremental_persistence_keeps_previous_results(tmp_path):
    first = [{"candidate_id": "int8_reference", "evaluation_status": "complete"}]
    _persist(tmp_path, first, [], [])
    second = first + [{"candidate_id": "int4_conv1", "evaluation_status": "failed", "failure_reason": "sample blocker"}]
    _persist(tmp_path, second, [], [])
    saved = json.loads((tmp_path / "layer_sensitivity_results.json").read_text())
    assert saved == second
    assert saved[0]["evaluation_status"] == "complete"
    assert saved[1]["failure_reason"] == "sample blocker"
