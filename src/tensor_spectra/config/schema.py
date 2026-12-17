"""Typed configuration schema described in section 8 of the specification."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

TargetName = Literal[
    "kv_cache.K",
    "kv_cache.V",
    "queries.Q",
    "hidden_states",
    "mlp_activations",
    "attention_probs",
    "weights.q_proj",
    "weights.k_proj",
    "weights.v_proj",
    "weights.o_proj",
    "weights.up_proj",
    "weights.gate_proj",
    "weights.down_proj",
]


class ConfigModel(BaseModel):
    """Strict base model shared by every configuration section."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)


class OutputConfig(ConfigModel):
    dir: Path = Path("./runs")
    verbosity: Literal["summary", "spectra", "full"] = "summary"
    save_sidecar_npz: bool = True
    float_precision: Annotated[int, Field(ge=0)] = 6


class ModelConfig(ConfigModel):
    hf_id: Annotated[str, Field(min_length=1)]
    revision: Annotated[str, Field(pattern=r"^[0-9a-fA-F]{40}$")]
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    device_map: str | dict[str, int | str] = "auto"
    attn_implementation: Literal["eager", "sdpa", "flash_attention_2"] = "sdpa"
    trust_remote_code: bool = False


class KVCacheTargetConfig(ConfigModel):
    source: Literal["past_key_values", "hooks"] = "past_key_values"
    rope: Literal["post", "pre"] = "post"
    expand_gqa: bool = False
    # 'skip' leaves out the per-projection normalization some models apply before RoPE
    # (Qwen3 k_norm): the raw k_proj/v_proj output, not the cached tensor.
    qk_norm: Literal["apply", "skip"] = "apply"

    @model_validator(mode="after")
    def validate_capture_mode(self) -> KVCacheTargetConfig:
        if self.rope == "pre" and self.source != "hooks":
            raise ValueError("targets.kv_cache.rope='pre' requires source='hooks'")
        if self.qk_norm == "skip" and self.source != "hooks":
            raise ValueError("targets.kv_cache.qk_norm='skip' requires source='hooks'")
        return self


class QueriesTargetConfig(ConfigModel):
    rope: Literal["post", "pre"] = "post"
    qk_norm: Literal["apply", "skip"] = "apply"


class HiddenStatesTargetConfig(ConfigModel):
    include_embeddings: bool = True


class MLPActivationsTargetConfig(ConfigModel):
    point: Literal["pre_activation", "post_activation", "down_proj_in"] = "post_activation"


class AttentionProbsTargetConfig(ConfigModel):
    max_sequence_length: PositiveInt = 4096
    svd: Literal["randomized", "full"] = "randomized"
    top_k: PositiveInt = 64
    # Randomized SVD: extra sketch columns and power iterations (spectral/randomized.py).
    oversampling: Annotated[int, Field(ge=0)] = 8
    power_iterations: Annotated[int, Field(ge=0)] = 2


class WeightsTargetConfig(ConfigModel):
    per_head_split: bool = True

    @model_validator(mode="before")
    @classmethod
    def matrices_was_removed(cls, data: Any) -> Any:
        if isinstance(data, dict) and "matrices" in data:
            raise ValueError(
                "targets.weights.matrices was removed (it was never read): select weight "
                "matrices in targets.selected, e.g. [weights.q_proj, weights.o_proj]"
            )
        return data


class TargetsConfig(ConfigModel):
    selected: Annotated[list[TargetName], Field(min_length=1)] = Field(
        default_factory=lambda: ["kv_cache.K", "kv_cache.V"]
    )
    kv_cache: KVCacheTargetConfig = Field(default_factory=KVCacheTargetConfig)
    queries: QueriesTargetConfig = Field(default_factory=QueriesTargetConfig)
    hidden_states: HiddenStatesTargetConfig = Field(default_factory=HiddenStatesTargetConfig)
    mlp_activations: MLPActivationsTargetConfig = Field(default_factory=MLPActivationsTargetConfig)
    attention_probs: AttentionProbsTargetConfig = Field(default_factory=AttentionProbsTargetConfig)
    weights: WeightsTargetConfig = Field(default_factory=WeightsTargetConfig)

    @model_validator(mode="after")
    def selected_targets_are_unique(self) -> TargetsConfig:
        if len(self.selected) != len(set(self.selected)):
            raise ValueError("targets.selected must not contain duplicates")
        return self


TaskName = Annotated[str, Field(min_length=1)]


class DataConfig(ConfigModel):
    benchmark: Literal["ruler", "synthetic"] = "synthetic"
    # One task or several: samples are drawn for every task, then every sequence length.
    task: TaskName | Annotated[list[TaskName], Field(min_length=1)] = "default"
    # Where tokens are removed when a tokenized prompt exceeds the target length: 'end' (the
    # question at the end is lost), 'middle' (keeps the instructions and the question), or
    # 'start' (keeps the leading special tokens).
    truncation: Literal["end", "middle", "start"] = "end"
    sequence_lengths: Annotated[list[PositiveInt], Field(min_length=1)] = Field(
        default_factory=lambda: [1024]
    )
    n_samples: PositiveInt = 1
    force_exact_length: bool = False
    synthetic_mode: Literal["natural", "repeated", "random"] = "natural"

    @model_validator(mode="after")
    def tasks_are_unique(self) -> DataConfig:
        if isinstance(self.task, list) and len(self.task) != len(set(self.task)):
            raise ValueError("data.task must not contain duplicates")
        return self

    @property
    def tasks(self) -> list[str]:
        """The configured tasks, in order (one for a single task)."""
        return list(self.task) if isinstance(self.task, list) else [self.task]


class DecayFitConfig(ConfigModel):
    type: Literal["power_law", "exponential"] = "power_law"
    index_range: tuple[PositiveInt, PositiveInt | None] = (1, None)

    @model_validator(mode="after")
    def validate_index_range(self) -> DecayFitConfig:
        start, end = self.index_range
        if end is not None and end < start:
            raise ValueError("analysis.decay_fit.index_range end must be >= start")
        return self


class OffsetConfig(ConfigModel):
    # Column-mean and bias diagnostics of token-row matrices, output-bias diagnostics of weight
    # matrices (analysis/offset.py).
    enabled: bool = False
    # Also analyze the column-centered matrix A - 1 mean^T.
    centered_spectrum: bool = True


class AnalysisConfig(ConfigModel):
    granularity: Literal["per_unit", "per_layer", "per_model"] = "per_unit"
    # Matrices analyzed for token-row targets: one per unit (head, or the whole layer for
    # hidden states and MLP activations), one per layer (units side by side), or one per
    # group of layer_group_size consecutive layers.
    compose: Literal["unit", "layer", "layer_group"] = "unit"
    layer_group_size: Annotated[int, Field(ge=2)] = 4
    compute_singular_vectors: bool = False
    top_k_vectors: PositiveInt = 16
    numerical_rank_tol_rel: Annotated[
        list[Annotated[float, Field(gt=0, le=1)]], Field(min_length=1)
    ] = Field(default_factory=lambda: [1.0e-1, 1.0e-2, 1.0e-3])
    energy_thresholds: Annotated[list[Annotated[float, Field(gt=0, le=1)]], Field(min_length=1)] = (
        Field(default_factory=lambda: [0.90, 0.95, 0.99])
    )
    decay_fit: DecayFitConfig = Field(default_factory=DecayFitConfig)
    # sigma_1 / sigma_k for each k listed (e.g. [10] for kappa = sigma_1 / sigma_10).
    sigma_ratios: list[Annotated[int, Field(ge=2)]] = Field(default_factory=list)
    offset: OffsetConfig = Field(default_factory=OffsetConfig)
    per_row_norms: bool = True
    per_col_norms: bool = True
    per_row_value_stats: bool = False
    per_col_value_stats: bool = False
    cross_unit_principal_angles: bool = True
    cross_layer_summary: bool = True
    # Pre-RoPE keys/queries (rope: pre) are also rotated by the model's RoPE and both spectra
    # are compared under rope_comparison (analysis/rope.py).
    rope_comparison: bool = False


class ClusteringConfig(ConfigModel):
    method: Literal["agglomerative", "spectral", "none"] = "agglomerative"
    metric: Literal["cka", "principal_angles", "spectral_divergence", "procrustes", "raw"] = "cka"
    # Static weight targets have no token axis, so token-anchored CKA is undefined for them.
    static_metric: Literal["principal_angles", "spectral_divergence", "procrustes", "raw"] = (
        "principal_angles"
    )
    linkage: Literal["single", "complete", "average", "ward"] = "average"
    select_k: Literal["silhouette", "fixed", "none"] = "silhouette"
    fixed_k: Annotated[int, Field(ge=2)] | None = None

    @model_validator(mode="after")
    def fixed_cluster_count_is_present(self) -> ClusteringConfig:
        if self.select_k == "fixed" and self.fixed_k is None:
            raise ValueError("cross_layer.clustering.fixed_k is required when select_k='fixed'")
        return self


class CrossLayerConfig(ConfigModel):
    enabled: bool = True
    targets: list[TargetName] | None = None
    measures: Annotated[
        list[Literal["cka", "principal_angles", "spectral_divergence", "procrustes", "raw"]],
        Field(min_length=1),
    ] = Field(default_factory=lambda: ["cka", "principal_angles", "spectral_divergence"])
    granularity: Literal["per_layer", "per_unit"] = "per_layer"
    top_k_subspace: PositiveInt = 16
    per_unit_matching: Literal["hungarian", "identity"] = "hungarian"
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)


RankValue = PositiveInt | Annotated[float, Field(gt=0, lt=1)]


class LowRankConfig(ConfigModel):
    ranks: Annotated[list[RankValue], Field(min_length=1)] = Field(
        default_factory=lambda: [1, 2, 4, 8, 16, 32, 64]
    )
    error_norms: Annotated[list[Literal["frobenius", "spectral"]], Field(min_length=1)] = Field(
        default_factory=lambda: ["frobenius", "spectral"]
    )
    whiten: bool = False
    per_row_error: bool = False


class QuantizationConfig(ConfigModel):
    bits: Annotated[list[PositiveInt], Field(min_length=1)] = Field(
        default_factory=lambda: [2, 3, 4, 8]
    )
    scheme: Literal["affine", "symmetric"] = "affine"
    granularity: Literal["per_tensor", "per_row", "per_col", "per_group"] = "per_col"
    group_size: PositiveInt = 128
    clip_percentile: Annotated[float, Field(gt=0, le=100)] | None = None


class FactorQuantizationConfig(ConfigModel):
    """Per-factor overrides of approximation.quantization (unset fields inherit it)."""

    bits: Annotated[list[Annotated[int, Field(ge=2)]], Field(min_length=1)] | None = None
    scheme: Literal["affine", "symmetric"] | None = None
    granularity: Literal["per_tensor", "per_row", "per_col", "per_group"] | None = None
    group_size: PositiveInt | None = None


class CombinedApproximationConfig(ConfigModel):
    enabled: bool = True
    budgets_bits_per_value: Annotated[list[PositiveFloat], Field(min_length=1)] = Field(
        default_factory=lambda: [1.0, 2.0, 4.0]
    )
    # A = U S (u_sigma) or A = U S^1/2, B = S^1/2 V^T (sqrt_sigma).
    factorization: Literal["u_sigma", "sqrt_sigma"] = "u_sigma"
    # Left factor A [rows, k] and right factor B [k, cols]; one scale per direction is
    # per_col for A and per_row for B. Setting bits on either evaluates every pair of widths.
    left: FactorQuantizationConfig = Field(default_factory=FactorQuantizationConfig)
    right: FactorQuantizationConfig = Field(default_factory=FactorQuantizationConfig)
    # Distinct codes used (and their entropy) per direction of each quantized factor.
    occupied_levels: bool = False


class AttentionAwareConfig(ConfigModel):
    enabled: bool = False
    # Where keys are approximated: on the post-RoPE cache (post), or before RoPE and then
    # rotated to compute the logits (pre; needs targets.kv_cache.rope: pre).
    key_space: Literal["post", "pre"] = "post"
    # Also measure attention-output errors with only the keys, then only the values
    # approximated (needs kv_cache.V; each adds the cost of the joint output errors).
    separate_kv: bool = False


class ApproximationConfig(ConfigModel):
    enabled: bool = True
    targets: list[TargetName] | None = None
    # 'column' approximates A - 1 mu^T and adds the exact column mean back (all curves,
    # attention-aware errors included); errors stay relative to A.
    center: Literal["none", "column"] = "none"
    low_rank: LowRankConfig = Field(default_factory=LowRankConfig)
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    combined: CombinedApproximationConfig = Field(default_factory=CombinedApproximationConfig)
    attention_aware: AttentionAwareConfig = Field(default_factory=AttentionAwareConfig)


class TensorSpectraConfig(ConfigModel):
    seed: Annotated[int, Field(ge=0)] = 1234
    run_name: Annotated[str, Field(min_length=1)] = "tensor_spectra-run"
    output: OutputConfig = Field(default_factory=OutputConfig)
    model: ModelConfig
    targets: TargetsConfig = Field(default_factory=TargetsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    cross_layer: CrossLayerConfig = Field(default_factory=CrossLayerConfig)
    approximation: ApproximationConfig = Field(default_factory=ApproximationConfig)

    @model_validator(mode="before")
    @classmethod
    def removed_sections(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "figures" in data:
                raise ValueError(
                    "the figures section was removed (it was never read): pass figure options "
                    "to `python -m tensor_spectra figures` (--format, --out, --only, --dpi, "
                    "--targets, ...)"
                )
            if "extraction" in data:
                raise ValueError(
                    "the extraction section was removed (extraction.analysis_dtype was never "
                    "read): matrices are analyzed in float32, and results record the dtype "
                    "actually used in analysis_dtype"
                )
        return data

    @model_validator(mode="after")
    def validate_target_dependencies(self) -> TensorSpectraConfig:
        selected = set(self.targets.selected)
        for section_name, configured_targets in (
            ("cross_layer.targets", self.cross_layer.targets),
            ("approximation.targets", self.approximation.targets),
        ):
            if configured_targets is not None:
                missing = set(configured_targets) - selected
                if missing:
                    names = ", ".join(sorted(missing))
                    raise ValueError(f"{section_name} contains unselected targets: {names}")

        if self.analysis.compose != "unit":
            if self.targets.kv_cache.expand_gqa and selected.intersection(
                {"kv_cache.K", "kv_cache.V"}
            ):
                raise ValueError(
                    "analysis.compose concatenates the KV heads of a layer; "
                    "targets.kv_cache.expand_gqa would repeat each one"
                )
            composed_whitening = [
                target for target in self.whitened_targets() if not target.startswith("weights.")
            ]
            if composed_whitening:
                raise ValueError(
                    "approximation.low_rank.whiten calibrates per-head KV matrices and cannot "
                    f"be combined with analysis.compose (whitened: {', '.join(composed_whitening)})"
                )

        skipped_norm = (
            self.targets.kv_cache.qk_norm == "skip" or self.targets.queries.qk_norm == "skip"
        )
        if self.approximation.attention_aware.enabled:
            if skipped_norm:
                raise ValueError(
                    "approximation.attention_aware needs the queries and keys the model attends "
                    "with: set targets.kv_cache.qk_norm and targets.queries.qk_norm to 'apply'"
                )
            if "queries.Q" not in selected:
                raise ValueError(
                    "approximation.attention_aware requires 'queries.Q' in targets.selected"
                )
            key_space = self.approximation.attention_aware.key_space
            if key_space == "pre" and self.targets.kv_cache.rope != "pre":
                raise ValueError(
                    "approximation.attention_aware.key_space='pre' approximates pre-RoPE "
                    "keys: set targets.kv_cache.rope to 'pre' (with source 'hooks')"
                )
            if key_space == "post" and (
                self.targets.kv_cache.rope != "post" or self.targets.queries.rope != "post"
            ):
                raise ValueError(
                    "attention-aware errors with key_space='post' need post-RoPE queries "
                    "and keys (targets.kv_cache.rope and targets.queries.rope = 'post'); use "
                    "key_space='pre' to approximate pre-RoPE keys"
                )
            if not selected.intersection({"kv_cache.K", "kv_cache.V"}):
                raise ValueError(
                    "approximation.attention_aware requires a KV-cache target in targets.selected"
                )
            if self.approximation.attention_aware.separate_kv and "kv_cache.V" not in selected:
                raise ValueError(
                    "approximation.attention_aware.separate_kv measures attention outputs, "
                    "which need 'kv_cache.V' in targets.selected"
                )

        if self.analysis.rope_comparison:
            pre_rope = [
                target
                for target, rope in (
                    ("kv_cache.K", self.targets.kv_cache.rope),
                    ("queries.Q", self.targets.queries.rope),
                )
                if target in selected and rope == "pre"
            ]
            if not pre_rope:
                raise ValueError(
                    "analysis.rope_comparison rotates pre-RoPE captures: select kv_cache.K "
                    "with targets.kv_cache.rope='pre' (source 'hooks') or queries.Q with "
                    "targets.queries.rope='pre'"
                )

        combined = self.approximation.combined
        if combined.enabled and combined.occupied_levels:
            widths = {
                *(combined.left.bits or self.approximation.quantization.bits),
                *(combined.right.bits or self.approximation.quantization.bits),
            }
            if 32 in widths:
                raise ValueError(
                    "approximation.combined.occupied_levels counts integer codes, which 32-bit "
                    "(unquantized) widths do not have: remove 32 from the factor bit widths"
                )
        if self.approximation.center != "none" and self.whitened_targets():
            raise ValueError(
                "approximation.center does not apply to whitened low-rank curves: disable "
                "approximation.low_rank.whiten or centering"
            )
        whitened = set(self.whitened_targets())
        if whitened.intersection({"kv_cache.K", "kv_cache.V"}):
            required = {"queries.Q"} | ({"kv_cache.K"} if "kv_cache.V" in whitened else set())
            missing = required - selected
            if missing:
                raise ValueError(
                    "approximation.low_rank.whiten weights the KV cache by the attention that "
                    f"reads it and requires {', '.join(sorted(missing))} in targets.selected"
                )
            if skipped_norm:
                raise ValueError(
                    "approximation.low_rank.whiten on the KV cache needs the normalized queries "
                    "and keys (targets.kv_cache.qk_norm and targets.queries.qk_norm = 'apply')"
                )
            if self.targets.kv_cache.rope != "post" or self.targets.queries.rope != "post":
                raise ValueError(
                    "approximation.low_rank.whiten on the KV cache needs post-RoPE queries and "
                    "keys (targets.kv_cache.rope and targets.queries.rope = 'post')"
                )
        return self

    def approximated_targets(self) -> list[str]:
        """Selected targets that receive reconstruction-approximation curves."""
        if not self.approximation.enabled:
            return []
        return list(self.approximation.targets or self.targets.selected)

    def whitened_targets(self) -> list[str]:
        """Approximated targets that get an activation-aware (whitened) low-rank curve."""
        if not self.approximation.low_rank.whiten:
            return []
        return [
            target
            for target in self.approximated_targets()
            if target in {"kv_cache.K", "kv_cache.V"} or target.startswith("weights.")
        ]
