# Gallery

A sample of the figures TensorSpectra draws, all from one `full` analysis of
[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (revision `7ae5576`,
24 layers, 14 query heads, 2 key/value heads of dimension 64) on one synthetic prompt of 256
tokens. Each figure exists for every target (KV cache, queries, hidden states, MLP activations,
attention maps, projection weights); the [figure catalogue](visualization.md) describes them all.

The figures come from this command (a GPU is optional; the model is captured in `float32`):

```bash
python -m tensor_spectra full --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --sequence-lengths 256 --n-samples 1 --model.dtype float32 --out full/qwen25-0.5b
```

It writes every figure under `full/qwen25-0.5b/figures/<run>/<figure>/` and an HTML gallery in
`full/qwen25-0.5b/index.html` ([Full analysis](visualization.md#full-analysis)). Any single figure
can be drawn again from a saved result without loading the model, for example:

```bash
python -m tensor_spectra figures --input full/qwen25-0.5b/runs/main/result.json \
  --out figures --only spectra --targets kv_cache.K
```

The [`examples/gallery.sh`](../examples/gallery.sh) script runs the analysis and copies the
figures of this page into `docs/assets/gallery/`.

## Spectra

### Normalized spectral shape

Singular values normalized by σ₁ against the normalized index, for early, middle, and late layers
(median and 10–90% band over the matrices of each depth phase), with a fitted power-law decay
(dashed, exponent α and R² in the legend); right, the cumulative energy retained by the leading
fraction of the rank.

`--only spectra` · run `main` · target `kv_cache.K`

![Normalized spectra of the keys for early, middle and late layers](assets/gallery/spectra.png)

### Spectrum of every layer

Mean σᵢ of every layer, colored by depth from the first (dark) to the last layer (yellow); right,
the spectrum after centering the columns. Layer 0 stands apart from the others.

`--only layer_spectra` · run `main` · target `kv_cache.K`

![Singular values of the keys for every layer, raw and column-centered](assets/gallery/layer_spectra.png)

## Ranks and conditioning against depth

Effective-rank and 95%-energy-rank fractions, stable rank, and condition number σ₁/σ_r for each
layer: median over heads and prompts, with the 10–90% band.

`--only rank_depth` · run `main` · target `kv_cache.K`

![Effective rank, energy rank, stable rank and condition number of the keys against depth](assets/gallery/rank_depth.png)

## Layer-by-head maps

The same descriptors, plus the spectral-decay exponent and its fit quality, for every layer and
every head, to locate the heads that behave differently.

`--only heatmap` · run `main` · target `queries.Q`

![Maps of spectral descriptors of the queries by layer and head](assets/gallery/heatmap.png)

## Norm tails and outlier channels

ℓ₂ norms of the tokens (rows) and channels (columns) per layer — median, 99th percentile, and
maximum — and the fraction of outlier channels.

`--only norms` · run `main` · target `kv_cache.K`

![Token and channel norms of the keys against depth, with the outlier-channel fraction](assets/gallery/norms.png)

## Cross-layer similarity

Similarity between every pair of layers under three measures (CKA, principal angles between the
leading subspaces, orthogonal Procrustes), the similarity of adjacent layers, a hierarchical
clustering of the layers, and the depth phases it yields.

`--only inter_layer` · run `main` · target `kv_cache.K`

![Cross-layer similarity matrices, adjacent-layer curves, dendrogram and depth phases of the keys](assets/gallery/inter_layer.png)

## Approximation

### Low rank, quantization, and their combination

Relative error of a truncated SVD against the retained rank (with the logit error of the whitened
truncation), of a per-column quantization against the bit width, of low rank combined with
quantization against the bits per original value (Pareto front), and the errors those
approximations cause in the attention logits and output.

`--only approximation` · run `main` · target `kv_cache.K`

![Low-rank (plain and whitened), quantization, combined and attention-aware approximation errors of the keys](assets/gallery/approximation.png)

### Occupied quantization levels

For the low-rank factors quantized at 2, 3, 4, and 8 bits, the number of quantization levels each
direction actually uses and the entropy of its codes.

`--only occupied_levels` · run `main` · target `kv_cache.K`

![Occupied quantization levels and code entropy per direction of the low-rank factors of the keys](assets/gallery/occupied_levels.png)

## Before and after RoPE

Spectral metrics of the keys captured before the rotary position embedding (dashed) and after it
(solid), against depth, and the relative change of the singular values.

`--only rope_comparison` · run `pre_rope` · target `kv_cache.K`

![Spectral metrics of the keys before and after RoPE against depth](assets/gallery/rope_comparison.png)
