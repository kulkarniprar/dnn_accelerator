import torch
from torch import nn

from experiments.conv1_isolation import execute_full_batch_context
from experiments.run_conv1_isolation import execution_configuration


class SmallConvModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        return self.fc(self.pool(x).flatten(1))


def test_isolated_conv1_matches_full_model_and_preserves_sample_order():
    torch.manual_seed(21)
    model = SmallConvModel().eval()
    context = torch.randn(5, 3, 8, 8)
    selected = [4, 1, 3]
    outputs, calls = execute_full_batch_context(model, model.conv1, context, 2, selected)
    assert outputs["model_input"].shape == (3, 3, 8, 8)
    assert outputs["full_model_conv1"].shape == (3, 4, 8, 8)
    assert outputs["full_model_logits"].shape == (3, 10)
    torch.testing.assert_close(outputs["full_model_conv1"], outputs["isolated_conv1"], rtol=0, atol=0)
    torch.testing.assert_close(outputs["model_input"], context[selected], rtol=0, atol=0)
    assert [item["actual_batch_size"] for item in calls] == [2, 2, 1]
    assert all(item["full_vs_isolated_exact"] for item in calls)


def test_conv1_isolation_repeats_exactly():
    torch.manual_seed(7)
    model = SmallConvModel().eval()
    context = torch.randn(4, 3, 8, 8)
    first, _ = execute_full_batch_context(model, model.conv1, context, 2, [3, 0])
    second, _ = execute_full_batch_context(model, model.conv1, context, 2, [3, 0])
    for name in first:
        torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)


def test_backend_configuration_restores_mkldnn_and_thread_settings():
    initial_mkldnn = torch.backends.mkldnn.enabled
    initial_threads = torch.get_num_threads()
    with execution_configuration({"mkldnn_enabled": False, "intraop_threads": 1}) as active:
        assert active["mkldnn_enabled"] is False
        assert active["intraop_threads"] == 1
    assert torch.backends.mkldnn.enabled == initial_mkldnn
    assert torch.get_num_threads() == initial_threads
