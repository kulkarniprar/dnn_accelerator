"""
profiling/__init__.py
"""
from .weight_stats import collect_weight_stats
from .activation_stats import collect_activation_stats
from .mac_counter import count_macs
from .capture_reference import capture_reference_outputs, compare_outputs

__all__ = [
    "collect_weight_stats",
    "collect_activation_stats",
    "count_macs",
    "capture_reference_outputs",
    "compare_outputs",
]
