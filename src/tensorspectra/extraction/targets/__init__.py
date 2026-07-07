"""Built-in extraction targets."""

from tensorspectra.extraction.targets.attention_probs import AttentionProbsPlugin
from tensorspectra.extraction.targets.hidden_states import HiddenStatesPlugin
from tensorspectra.extraction.targets.kv_cache import KVCachePlugin
from tensorspectra.extraction.targets.mlp import MLPActivationsPlugin
from tensorspectra.extraction.targets.queries import QueriesPlugin
from tensorspectra.extraction.targets.weights import WeightsPlugin

__all__ = [
    "AttentionProbsPlugin",
    "HiddenStatesPlugin",
    "KVCachePlugin",
    "MLPActivationsPlugin",
    "QueriesPlugin",
    "WeightsPlugin",
]
