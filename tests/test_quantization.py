import hashlib
import sys
from pathlib import Path

import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantization.ptq import qrange, symmetric_scale, fake_quant, QuantCNN, transfer_weights, calibrate, _evaluate


def test_integer_ranges_and_scale():
    assert qrange(8) == (-128, 127)
    assert qrange(4) == (-8, 7)
    assert qrange(2) == (-2, 1)
    x = torch.tensor([-1., .2, 2.])
    scale = symmetric_scale(x, 4)
    q = fake_quant(x, 4, scale)
    assert torch.isclose(scale, torch.tensor(2 / 7))
    assert torch.allclose(q / scale, torch.round(q / scale))
    assert q.min() >= -8 * scale and q.max() <= 7 * scale


def test_transfer_validates_names_and_shapes():
    cfg = {'model': {'num_classes': 10, 'in_channels': 3, 'conv1_out': 32, 'conv2_out': 64, 'conv3_out': 128, 'conv4_out': 128}}
    model = QuantCNN(cfg, 8, 8)
    state = model.fp.state_dict()
    transfer_weights(model, {'model_state': state})
    broken = dict(state); broken.pop('fc.bias')
    with pytest.raises(ValueError, match='keys differ'):
        transfer_weights(model, {'model_state': broken})


def test_forward_shapes_finite_and_fp32_checkpoint_immutable():
    cfg = {'model': {'num_classes': 10, 'in_channels': 3, 'conv1_out': 32, 'conv2_out': 64, 'conv3_out': 128, 'conv4_out': 128}}
    model = QuantCNN(cfg, 4, 4).eval()
    from torch.utils.data import DataLoader, TensorDataset
    calibrate(model, DataLoader(TensorDataset(torch.randn(2, 3, 32, 32), torch.zeros(2, dtype=torch.long)), batch_size=2), 2, 4)
    with torch.inference_mode(): y = model(torch.randn(2, 3, 32, 32))
    assert y.shape == (2, 10) and torch.isfinite(y).all()
    ckpt = ROOT / 'artifacts/checkpoints/best_model.pt'
    if ckpt.exists():
        before = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        assert before == 'f81888eb3e08a657f57fc5c1c4e3a0f72d96f796163eeb330ddd3725b921783c'


def test_calibration_and_evaluation_are_reproducible():
    from torch.utils.data import DataLoader, TensorDataset
    cfg = {'model': {'num_classes': 10, 'in_channels': 3, 'conv1_out': 32, 'conv2_out': 64, 'conv3_out': 128, 'conv4_out': 128}}
    torch.manual_seed(8)
    ds = TensorDataset(torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 2, 3]))
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    a, b = QuantCNN(cfg, 8, 8), QuantCNN(cfg, 8, 8)
    transfer_weights(a, {'model_state': a.fp.state_dict()})
    transfer_weights(b, {'model_state': a.fp.state_dict()})
    assert calibrate(a, loader, 4, 17) == calibrate(b, loader, 4, 17)
    assert torch.equal(a.quant_conv3.act_quant.scale(), b.quant_conv3.act_quant.scale())
    ma, za = _evaluate(a, loader, torch.device('cpu'))
    mb, zb = _evaluate(b, loader, torch.device('cpu'))
    assert ma['accuracy'] == mb['accuracy'] and torch.equal(za, zb)
