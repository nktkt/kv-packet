"""
KV Packet — faithful to the equations in
https://arxiv.org/abs/2604.13226 (§3.1, §3.2, Eqs. 1, 2, and the
self-supervised distillation loss of §3.2.1).

Notation (paper):
    D                : a document (ordered token sequence)
    e_1 … e_L        : token embeddings of D
    H = [h_1 … h_{N_h}] ∈ ℝ^{N_h × d}   : trainable *Header* soft-tokens
    T = [t_1 … t_{N_t}] ∈ ℝ^{N_t × d}   : trainable *Trailer* soft-tokens
    φ = {H, T}       : the global, document-independent adapter
    P(D; φ)          : KV Packet for D (Eq. 2)
    ℳ                : frozen backbone LM (teacher == student, weights shared)
    Q                : user query (suffix appended after the packets)
    G = g_1 … g_{|G|}: teacher's auto-regressive continuation on the full
                       prefill [D_1, …, D_M, Q]
    P_teacher^t, P_student^t : per-step predictive distributions over V

Eq. 1 — RoPE positional realignment (context-independent cache shift):
        k_i^{S+Δ} = R_{Θ,Δ} k_i^S,    ∀ Δ ∈ ℤ
    a precomputed Key cached at offline position S can be cheaply
    rotated to a new position S+Δ at serving time.  Element-wise cost.

Eq. 2 — KV Packet (the paper's central abstraction):
        P(D; φ) = [ h_1, …, h_{N_h}, e_1, …, e_L, t_1, …, t_{N_t} ]
    Header+document-embeddings+Trailer are prefill'd together offline;
    the resulting KV states of *all* N_h + L + N_t positions are stored
    as the packet's cache.  At serving time, independently-prefilled
    packets are concatenated and rotated via Eq. 1 — no recomputation.

Self-supervised distillation loss (§3.2.1, step 5):
        ℒ = (1/|G|)  Σ_{t=1..|G|}  D_KL( P_teacher^t  ‖  P_student^t )
    • teacher pass: full-context causal attention over [D_1…D_M, Q, G]
      (no adapters, no packetization) → P_teacher.
    • student pass: each D_i is wrapped as P(D_i; φ) via Eq. 2,
      realigned with Eq. 1, concatenated, then [Q, G] is forwarded
      against the concatenated KV cache → P_student.
    Only φ = {H, T} receives gradient — the backbone ℳ is frozen.

This module provides model-agnostic primitives:
    • ``KVPacketAdapter``  — learnable Header/Trailer parameters φ (Eq. 2).
    • ``wrap_with_packet`` — insert H/T around document embeddings (Eq. 2).
    • ``rope_shift_keys``  — Eq. 1 applied to cached K states.
    • ``kv_packet_distill_loss`` — the self-supervised KL objective.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_N_HEADER = 4        # N_h: Header soft-token length (a few kilobytes — paper §3.1)
DEFAULT_N_TRAILER = 4       # N_t: Trailer soft-token length
DEFAULT_ROPE_BASE = 10000.0 # standard RoPE base (Su et al., 2024)


# ---------------------------------------------------------------------------
# Eq. 2 — KV Packet adapter: the trainable Header H and Trailer T
# ---------------------------------------------------------------------------


class KVPacketAdapter(nn.Module):
    """Global, document-independent Header / Trailer soft-tokens φ = {H, T}.

    H ∈ ℝ^{N_h × d}, T ∈ ℝ^{N_t × d}.  A *single* H and T are shared
    across all documents in the corpus; training is offline, and the
    serving-time cost is a constant O(1) few kilobytes regardless of the
    retrieval-corpus size (paper §3.1, end).
    """

    def __init__(
        self,
        hidden_dim: int,
        n_header: int = DEFAULT_N_HEADER,
        n_trailer: int = DEFAULT_N_TRAILER,
        init_std: float = 0.02,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_header = n_header
        self.n_trailer = n_trailer
        self.H = nn.Parameter(torch.randn(n_header, hidden_dim) * init_std)
        self.T = nn.Parameter(torch.randn(n_trailer, hidden_dim) * init_std)

    @property
    def packet_overhead(self) -> int:
        """N_h + N_t — extra positions per packet relative to the raw doc."""
        return self.n_header + self.n_trailer


def wrap_with_packet(
    doc_embeddings: torch.Tensor,    # (B, L, d)
    adapter: KVPacketAdapter,
) -> torch.Tensor:
    """Eq. 2:  P(D; φ) = [ H ; e_1…e_L ; T ]  at the *embedding* level.

    The wrapped sequence is prefill'd by the frozen backbone exactly as
    if it were a normal token-embedding stream, so the resulting KV
    cache is the packet cache.  Adapters are inserted before KV
    generation (paper §3.1): "at the embedding level prior to KV
    generation, requiring no architecture-specific implementation".
    """
    B, L, d = doc_embeddings.shape
    assert d == adapter.hidden_dim, (
        f"adapter hidden_dim={adapter.hidden_dim} ≠ embedding dim={d}"
    )
    H = adapter.H.unsqueeze(0).expand(B, -1, -1)   # (B, N_h, d)
    T = adapter.T.unsqueeze(0).expand(B, -1, -1)   # (B, N_t, d)
    return torch.cat([H, doc_embeddings, T], dim=1)  # (B, N_h + L + N_t, d)


# ---------------------------------------------------------------------------
# Eq. 1 — RoPE realignment of cached keys
# ---------------------------------------------------------------------------


def _build_rope_cache(
    head_dim: int,
    positions: torch.Tensor,   # (P,) integer positions
    base: float = DEFAULT_ROPE_BASE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cos, sin) of shape (P, head_dim) for the given absolute
    positions.  head_dim must be even."""
    assert head_dim % 2 == 0, "RoPE requires even head_dim"
    device = positions.device
    dtype = torch.float32
    half = head_dim // 2
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, device=device, dtype=dtype) / half)
    )  # (half,)
    # outer product: (P, half)
    freqs = positions.to(dtype).unsqueeze(-1) * inv_freq.unsqueeze(0)
    # duplicate for the interleaved (pair) layout commonly used by Llama/Qwen
    cos = freqs.cos().repeat_interleave(2, dim=-1)  # (P, head_dim)
    sin = freqs.sin().repeat_interleave(2, dim=-1)  # (P, head_dim)
    return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Pairwise (x_{2i}, x_{2i+1}) → (-x_{2i+1}, x_{2i}) — the Llama/Qwen
    RoPE pair convention used in Eq. 1 of the paper."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    rot = torch.stack([-x2, x1], dim=-1)
    return rot.reshape_as(x)


def rope_shift_keys(
    k: torch.Tensor,                  # (B, n_heads, P, head_dim) or (B, P, d)
    source_positions: torch.Tensor,   # (P,)  absolute positions where k was cached
    target_positions: torch.Tensor,   # (P,)  new absolute positions at serving time
    base: float = DEFAULT_ROPE_BASE,
) -> torch.Tensor:
    """Eq. 1 of the paper:  k^{S+Δ}_i = R_{Θ, Δ} · k^S_i.

    Applies the *relative* rotation R_{Θ, Δ} = R_{Θ, target} · R_{Θ, source}^⊤
    in one pass — equivalent to removing the source rotation then applying
    the target rotation, at near-zero computational cost (element-wise).
    """
    assert k.dim() in (3, 4), "k must be (B, P, d) or (B, H, P, d_h)"
    head_dim = k.size(-1)
    # rotation applied = target - source (same Δ for every position)
    delta = (target_positions - source_positions).to(torch.float32)
    cos, sin = _build_rope_cache(head_dim, delta, base=base)
    # broadcast to k's shape
    while cos.dim() < k.dim():
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    cos = cos.to(dtype=k.dtype, device=k.device)
    sin = sin.to(dtype=k.dtype, device=k.device)
    return k * cos + _rotate_half(k) * sin


# ---------------------------------------------------------------------------
# Self-supervised distillation loss (§3.2.1, step 5)
# ---------------------------------------------------------------------------


@dataclass
class KVPacketLoss:
    total: torch.Tensor
    kl_mean: torch.Tensor


def kv_packet_distill_loss(
    teacher_logits: torch.Tensor,    # (B, |G|, V)  full-attention reference
    student_logits: torch.Tensor,    # (B, |G|, V)  KV-packet reconstruction
    ignore_mask: torch.Tensor | None = None,   # (B, |G|) — 1 where valid
) -> KVPacketLoss:
    """ℒ = (1/|G|) Σ_t D_KL( P_teacher^t ‖ P_student^t ).

    Averaged over valid generation positions t ∈ {1..|G|} and the batch.
    Teacher is `detach()`-ed — gradients flow only to the adapter φ via
    the student pass (paper §3.2: "the model ℳ serves as its own
    teacher ... the adapters are optimized").
    """
    teacher_logp = F.log_softmax(teacher_logits.detach(), dim=-1)
    teacher_p = teacher_logp.exp()
    student_logp = F.log_softmax(student_logits, dim=-1)
    kl_per_pos = (teacher_p * (teacher_logp - student_logp)).sum(dim=-1)  # (B, |G|)
    if ignore_mask is not None:
        mask = ignore_mask.to(kl_per_pos.dtype)
        kl = (kl_per_pos * mask).sum() / mask.sum().clamp_min(1.0)
    else:
        kl = kl_per_pos.mean()
    return KVPacketLoss(total=kl, kl_mean=kl.detach())
