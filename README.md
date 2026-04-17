# KV Packet

Mathematically faithful PyTorch reference implementation of
**["KV Packet: Recomputation-Free Context-Independent KV Caching for LLMs"](https://arxiv.org/abs/2604.13226)**.

Cached document KV states become *immutable packets* by wrapping the
document embedding sequence with a pair of global, trainable soft-token
adapters — a **Header** `H` and a **Trailer** `T`. Independently
prefilled packets are RoPE-realigned and directly concatenated at
serving time: no selective recomputation, no model fine-tuning,
no inference-time forward passes beyond the query itself.

## Paper -> code mapping

| Paper element | Location in code |
|---|---|
| Eq. 1 — RoPE cache realignment  `k_i^{S+Δ} = R_{Θ,Δ} k_i^S` | `kv_packet.py::rope_shift_keys` |
| Eq. 2 — Packet assembly  `P(D; φ) = [h_1…h_{N_h}, e_1…e_L, t_1…t_{N_t}]` | `kv_packet.py::wrap_with_packet` |
| Global adapter `φ = {H, T}` (§3.1) | `kv_packet.py::KVPacketAdapter` |
| Self-supervised distillation loss (§3.2.1, step 5)  `ℒ = (1/|G|) Σ_t D_KL(P_teacher^t ‖ P_student^t)` | `kv_packet.py::kv_packet_distill_loss` |
| Reference pass: full causal attention over `[D_1…D_M, Q]`, teacher generates `G` | `train_kv_packet.py::run_teacher_pass` |
| Student pass: packetize each `D_i`, RoPE-shift, concatenate, forward `[Q, G]` | `train_kv_packet.py::run_student_pass` |
| Offline packet prefill (each document independently) | `train_kv_packet.py::prefill_packet` |
| RoPE realignment + packet concatenation at serving time | `train_kv_packet.py::concat_packets_with_rope_shift` |
| Frozen backbone (`ℳ` is its own teacher) | `train_kv_packet.py::pretrain_backbone` (freezes params after pretrain) |

### The training objective at a glance

```
Teacher  :  full causal prefill over [D_1 … D_M, Q] ; continuation G
Student  :  P(D_i; φ) prefilled independently  →  RoPE shift (Eq. 1)
            →  concatenated KV cache           →  forward [Q, G]
Loss     :  ℒ = (1/|G|) Σ_{t=1..|G|}  KL(P_teacher^t ‖ P_student^t)
Gradient :  only φ = {H, T} — backbone is frozen (`requires_grad_(False)`)
```

### The packet (Eq. 2), pictorially

```
offline for each document D :      [ H   ‖   e_1 e_2 … e_L  ‖   T   ]
                                    └── N_h ──┘└── L ──────┘└── N_t ┘
                                    → prefill with frozen ℳ, store full KV
                                      for all N_h + L + N_t positions.

serving time, caches of D_1 , D_2 , …  :
        [cache(D_1)] ‖ [cache(D_2)] ‖ … ‖ [cache(D_M)]
    each cache's Keys are RoPE-shifted (Eq. 1) to its new absolute
    position in the concatenated stream — O(|cache|) element-wise cost,
    no attention re-execution.  Then [Q, G] is forwarded against the
    concatenated cache with standard causal attention.
```

## Run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch
./.venv/bin/python train_kv_packet.py
```

Runs on CPU in under a minute (≈ 30 s on an M-series Mac).

## Verified result (seed 0)

Tiny RoPE Transformer (`d_model=64, n_heads=4, n_layers=2`) first
pretrained on a synthetic bucket-conditioned continuation task, then
frozen. Adapter φ (`N_h = N_t = 4`) is trained *only* with the
self-supervised KL objective.

| | first 10 steps | last 10 steps |
|---|---|---|
| mean KL(P_teacher ‖ P_student) | **0.1204** | **0.0508** |

Across 3 additional seeds the adapter consistently reduced KL:
`0.0546 → 0.0322`, `0.0695 → 0.0354`, `0.1129 → 0.0687`.

The demo asserts `last10 < first10`.

## Public API

```python
from kv_packet import (
    KVPacketAdapter,         # learnable φ = {H, T}  (Eq. 2)
    wrap_with_packet,        # inserts H/T around document embeddings
    rope_shift_keys,         # Eq. 1 — realigns cached Keys by Δ positions
    kv_packet_distill_loss,  # mean_t KL(P_teacher^t ‖ P_student^t)
    KVPacketLoss,
    DEFAULT_N_HEADER,        # N_h = 4 default (paper: "a few kilobytes")
    DEFAULT_N_TRAILER,       # N_t = 4
    DEFAULT_ROPE_BASE,       # 10000.0 (standard RoPE base)
)
```

## Plugging in real HuggingFace models

The abstractions above are model-agnostic — you bring the backbone,
KV Packet brings the adapter and the loss.

```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B", torch_dtype="bfloat16")
for p in model.parameters():
    p.requires_grad_(False)

adapter = KVPacketAdapter(
    hidden_dim=model.config.hidden_size,
    n_header=8, n_trailer=8,
).to(model.device).to(model.dtype)
```

**Offline packet prefill** for a document `D`:

```python
# Embed the document (use the model's own embedding layer).
e = model.get_input_embeddings()(doc_input_ids)           # (1, L, d)
packet_embeds = wrap_with_packet(e, adapter)              # (1, N_h+L+N_t, d)
# HF Llama/Qwen accept inputs_embeds and return a `past_key_values` cache.
out = model(inputs_embeds=packet_embeds, use_cache=True, return_dict=True)
packet_cache = out.past_key_values                         # persist this
```

**Serving time** — concatenate multiple packet caches (per-layer K, V),
applying `rope_shift_keys` to each layer's K with the serving-time
offsets, then pass the merged cache as `past_key_values` alongside the
freshly embedded `[Q, G]` tokens. The model needs no modifications
because KV Packet only touches (a) the embedding stream and (b) the
cached K tensors — both are standard HF surfaces.

**Training** — run the reference pass by prefilling `[D_1…D_M, Q]`
without the adapter and sampling / teacher-forcing a continuation `G`,
then run the student pass as above, and minimize
`kv_packet_distill_loss(teacher_logits_on_G, student_logits_on_G)` with
`torch.optim.AdamW(adapter.parameters(), …)` — only `H` and `T` move.

### Practical notes

- The paper's RoPE-shift (Eq. 1) is applied to **Keys only**; Values
  are position-invariant in RoPE and are copied verbatim.
- `N_h + N_t` is the entire *serving-time* storage overhead of the
  whole retrieval corpus — it is a single pair of `(N_h+N_t) × d`
  float tensors shared across every document (paper §3.1).
- Because only `φ` is trainable, per-step memory is dominated by the
  backbone forward, not by the adapter gradients.

## Citation

```
@article{kvpacket2026,
  title   = {KV Packet: Recomputation-Free Context-Independent KV Caching for LLMs},
  author  = {Chen, Chuangtao and Zhang, Grace Li and Yin, Xunzhao and Zhuo, Cheng and Li, Bing and Schlichtmann, Ulf},
  journal = {arXiv preprint arXiv:2604.13226},
  year    = {2026}
}
```

## License

MIT.
