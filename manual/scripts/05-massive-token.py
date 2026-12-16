"""Chapter 5: linear CKA between hidden states with and without the token of largest norm.

Run from the repository root: uv run python manual/scripts/05-massive-token.py
Arguments override the configuration of the chapter, e.g. --model.device_map mps or cpu.
"""

from __future__ import annotations

import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from tensor_spectra.analysis import linear_cka
from tensor_spectra.config import load_config

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DATASET = "self-long/RULER-llama3-1M"
DATASET_REVISION = "830b270b18679614f5c7581ed0c4d26eae876583"
DEVICE = load_config("manual/configs/05-cross-layer.yaml", sys.argv[1:]).model.device_map

# Sample 2 of runs/manual/ch05-cross-layer: qa_1 at 8k nominal tokens, row 236 (6120 tokens).
row = load_dataset(DATASET, "qa_1_8k", revision=DATASET_REVISION, split="validation")[236]
text = row["input"] + row.get("answer_prefix", "")
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=REVISION, dtype=torch.float32, device_map=DEVICE
).eval()
ids = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
with torch.no_grad():
    hidden = model(ids, output_hidden_states=True).hidden_states  # 25 entries
hidden = [h[0].double().cpu() for h in hidden]
print("tokens", ids.shape[1])

for layer in (3, 12, 20):
    norms = hidden[layer].norm(dim=1)
    top = int(norms.argmax())
    median = norms.median()
    print(f"hidden state {layer}: largest row {top}, norm {norms[top]:.0f}, median {median:.0f}")

keep = torch.ones(ids.shape[1], dtype=torch.bool)
keep[int(hidden[12].norm(dim=1).argmax())] = False
for a, b in ((2, 3), (3, 12), (3, 20), (12, 20), (21, 22)):
    full = linear_cka(hidden[a], hidden[b])
    without = linear_cka(hidden[a][keep], hidden[b][keep])
    print(f"CKA({a:2d},{b:2d}) all tokens {full:.3f}   without that token {without:.3f}")
