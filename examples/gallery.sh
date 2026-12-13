#!/usr/bin/env bash
set -euo pipefail

# Regenerate the figures of the documentation gallery (docs/gallery.md).
#
# Run from the repository root:
#
#   bash examples/gallery.sh
#
# It runs a full analysis of Qwen2.5-0.5B-Instruct at a pinned revision on one
# synthetic prompt of 256 tokens, then copies the figures shown in the gallery
# into docs/assets/gallery/, downscaled to 1400 px wide and stored as 256-color
# PNGs to keep the repository small. Set DEVICE_MAP=cpu without a GPU.

MODEL="Qwen/Qwen2.5-0.5B-Instruct"
REVISION="7ae557604adf67be50417f59c2c2f167def9a775"
OUT="${OUT:-full/qwen25-0.5b-gallery}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
DEST="docs/assets/gallery"

uv run python -m tensor_spectra full --model "$MODEL" --revision "$REVISION" \
  --sequence-lengths 256 --n-samples 1 \
  --model.dtype float32 --model.device_map "$DEVICE_MAP" --out "$OUT" --skip-existing

mkdir -p "$DEST"
uv run python - "$OUT/figures" "$DEST" <<'EOF'
import sys
from pathlib import Path

from PIL import Image

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
cond = "Qwen_Qwen2.5-0.5B-Instruct__s256"
figures = {
    "spectra": "main/spectra/kv_cache.K__spectra.png",
    "layer_spectra": f"main/layer_spectra/kv_cache.K__layer_spectra__{cond}.png",
    "rank_depth": "main/rank_depth/kv_cache.K__rank_depth.png",
    "heatmap": "main/heatmap/queries.Q__heatmap.png",
    "norms": "main/norms/kv_cache.K__norms.png",
    "inter_layer": "main/inter_layer/kv_cache.K__inter_layer.png",
    "approximation": "main/approximation/kv_cache.K__approximation.png",
    "occupied_levels": f"main/occupied_levels/kv_cache.K__occupied_levels__{cond}.png",
    "rope_comparison": f"pre_rope/rope_comparison/kv_cache.K__rope_comparison__{cond}.png",
}
for name, path in figures.items():
    image = Image.open(src / path).convert("RGB")
    if image.width > 1400:
        image = image.resize((1400, round(image.height * 1400 / image.width)), Image.LANCZOS)
    image = image.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    image.save(dst / f"{name}.png", optimize=True)
    print(f"{dst / name}.png")
EOF
