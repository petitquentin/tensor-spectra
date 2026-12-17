# Limitations

What TensorSpectra refuses or approximates, what it does in each case, and what to do instead.
A case that is not supported is never replaced by a different computation: it raises an error,
is recorded under `failures` in the result document, or is skipped with a `reason` in the result;
the other targets and samples are still analyzed.

## Causal language models only

Models are loaded with `AutoModelForCausalLM`, and every input is one causally masked sequence
fed without padding. Encoder and encoder-decoder models are not supported.

## Models must fit on the selected devices

With `model.device_map: auto`, Accelerate may offload part of a model that does not fit on the
accelerators to CPU RAM or disk. Offloaded weights are meta tensors, loaded only during the
forward, and TensorSpectra reads weights directly (`weights.*` targets, whitening,
attention-aware analysis).

- **What happens:** loading fails with `OffloadedModelError`, which names the offloaded modules.
  A model split across several GPUs without offloading is accepted.
- **What to do:** set `model.device_map` to a single device that holds the whole model (`cuda`,
  `mps` or `cpu`), use a smaller `model.dtype` (`bfloat16` or `float16`), or use a smaller model
  or a larger GPU. See [Configuration](configuration.md#loading-and-inspecting-models).

## Attention that cannot be recomputed

Attention-aware errors and the attention probabilities that weight whitened `kv_cache.V` are
recomputed from the captured queries and keys. The model's logit scaling, logit soft-capping and
sliding windows are reproduced (see [Analyses](analysis.md#attention-aware-approximation-and-rope-comparison)).
Other attention features are not:

- attention sinks (a learned logit per head added to the softmax, e.g. GPT-OSS);
- bidirectional attention;
- layer types other than full and sliding attention (e.g. chunked attention).

- **What happens:** if one layer has such a feature, only what recomputes attention is skipped,
  for every layer so that means stay comparable. Attention-output errors are `null` and the
  attention-aware block names the layer and the feature in `attention_output_reason`; logit
  errors, which compare raw scores `Q Kᵀ`, are still computed. Whitened `kv_cache.V` curves
  report `{"enabled": false, "reason": ...}`. Everything else, including the spectra and
  unweighted curves of `kv_cache.V`, is analyzed as usual.
- **What to do:** nothing; the reason in the result says which layer was not reproduced.

## Sliding-window caches

Sliding-window layers (Mistral, Gemma 2/3, Cohere2, GPT-OSS, ...) keep only their last window of
tokens in `past_key_values`.

- **What happens:** with `targets.kv_cache.source: past_key_values`, a prompt longer than the
  window fails with an explicit error.
- **What to do:** set `targets.kv_cache.source: hooks` to capture every token. See
  [Extraction targets](targets.md#extracting-kv-cache-matrices).

## Whitening is calibrated on one sample

Whitened (activation-aware) low-rank curves weight each matrix by data from a single forward
pass, not by a calibration set averaged over many sequences as in ASVD or SVD-LLM:

- `kv_cache.K` and `kv_cache.V` are weighted by the queries and attention of their own sample;
- `weights.*` are weighted by the projection inputs of the sample that captured them: the first
  sample, or the next one if their capture failed. A run that selects only `weights.*` targets
  reads the first sample of the first entry of `data.sequence_lengths` for that purpose.

The whitening block names that sample in `calibration_sample` (see
[Result document](model-analysis-output.md#approximation-analysis)).

- **What to do:** to calibrate weights on more tokens, put the longest length first in
  `data.sequence_lengths`. Compare whitened weight curves across runs only when they share
  `calibration_sample`.

## Quadratic cost in sequence length

`attention_probs` matrices and attention-aware outputs grow as `T²` per head.

- **What happens:** `attention_probs` refuses sequences longer than
  `targets.attention_probs.max_sequence_length` (4096 by default); attention-aware outputs are
  computed in float64 by blocks of query rows, so their time, not their memory, grows as `T²`.
- **What to do:** use randomized spectra for `attention_probs` (`svd: randomized`, the default)
  at long context, and keep attention-aware analysis to the lengths you need.
