"""Built-in extraction targets."""

from tensor_spectra.extraction.targets.attention_probs import AttentionProbsPlugin
from tensor_spectra.extraction.targets.hidden_states import HiddenStatesPlugin
from tensor_spectra.extraction.targets.kv_cache import KVCachePlugin
from tensor_spectra.extraction.targets.mlp import MLPActivationsPlugin
from tensor_spectra.extraction.targets.queries import QueriesPlugin
from tensor_spectra.extraction.targets.weights import WeightsPlugin

__all__ = [
    "AttentionProbsPlugin",
    "HiddenStatesPlugin",
    "KVCachePlugin",
    "MLPActivationsPlugin",
    "QueriesPlugin",
    "WeightsPlugin",
]
