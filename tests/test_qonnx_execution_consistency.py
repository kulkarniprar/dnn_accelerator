import numpy as np
import pytest

from experiments.run_qonnx_execution_consistency import compare_logits, compare_tensors


def test_compare_logits_reports_known_metrics_and_prediction_agreement():
    reference = np.asarray([[2.0, 0.0, -1.0, 0, 0, 0, 0, 0, 0, 0],
                            [0.0, 2.0, -1.0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    candidate = reference.copy()
    candidate[0, 0] -= 1.0
    candidate[1, 0] = 3.0
    result = compare_logits(reference, candidate)
    assert result["examples"] == 2
    assert result["logit_mae"] == pytest.approx(0.2)
    assert result["logit_mse"] == pytest.approx(0.5)
    assert result["prediction_agreement_percent"] == 50.0
    assert result["prediction_disagreement_count"] == 1
    assert result["classification_margin_mae"] == pytest.approx(1.0)


def test_compare_intermediate_tensors_accepts_arbitrary_shapes():
    result = compare_tensors(np.asarray([[[1.0, 2.0]]]), np.asarray([[[1.0, 4.0]]]))
    assert result["logit_mae"] == pytest.approx(1.0)
    assert result["logit_mse"] == pytest.approx(2.0)
    assert result["logit_max_absolute_error"] == 2.0
    assert result["exact_equality_percent"] == 50.0


def test_batch128_diagnostic_graph_preserves_nodes_quantizers_and_initializers():
    pytest.importorskip("onnx")
    pytest.importorskip("qonnx")
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.transformation.infer_shapes import InferShapes
    from experiments.run_qonnx_execution_consistency import graph_fingerprint, make_batch_wrapper

    from pathlib import Path
    from experiments.run_qonnx_execution_consistency import EXPORTS

    wrapper = ModelWrapper(str(EXPORTS["int8_reference"])).transform(InferShapes())
    before = graph_fingerprint(wrapper)
    transformed = make_batch_wrapper(wrapper, 128)
    after = graph_fingerprint(transformed)
    assert transformed.get_tensor_shape(transformed.graph.input[0].name) == [128, 3, 32, 32]
    assert transformed.get_tensor_shape(transformed.graph.output[0].name) == [128, 10]
    assert before == after
    assert Path(EXPORTS["int8_reference"]).is_file()
