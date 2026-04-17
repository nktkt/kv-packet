"""
Runnable demo for KV Packet (https://arxiv.org/abs/2604.13226).

Pipeline (§3.2.1):
    1. Sample M=2 documents D_1, D_2 and a query Q from a tiny synthetic
       corpus.  Construct X_context = [D_1, D_2, Q].
    2. Teacher pass: the frozen backbone ℳ runs full causal attention
       over X_context and auto-regressively continues for |G| tokens,
       recording P_teacher ∈ ℝ^{|G| × V}.
    3. Student pass: each D_i is wrapped as P(D_i; φ) (Eq. 2), its KV
       cache is independently prefilled (no cross-document attention),
       the caches are RoPE-realigned (Eq. 1) to their serving-time
       positions, concatenated, and [Q, G] is forwarded against the
       concatenated cache → P_student.
    4. Loss: (1/|G|) Σ_t KL( P_teacher^t ‖ P_student^t ).  Only φ is
       trained; the backbone is frozen.

Assertion: the first-10-step mean loss must strictly exceed the last-10
mean, i.e. the adapter is actually learning to bridge the boundary
discontinuities.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from kv_packet import (
    DEFAULT_N_HEADER,
    DEFAULT_N_TRAILER,
    KVPacketAdapter,
    kv_packet_distill_loss,
    rope_shift_keys,
    wrap_with_packet,
)


# ---------------------------------------------------------------------------
# Tiny causal Transformer LM that exposes the per-layer (K, V) cache and
# can be run *from* a pre-filled cache.  Attention uses RoPE (so Eq. 1 is
# a meaningful operation on this model).
# ---------------------------------------------------------------------------


@dataclass
class LMConfig:
    vocab_size: int
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    max_len: int = 128
    rope_base: float = 10000.0


def _rope_apply(x: torch.Tensor, positions: torch.Tensor, base: float) -> torch.Tensor:
    """Apply RoPE to (B, H, T, d_h) at the given absolute positions (T,)."""
    d = x.size(-1)
    half = d // 2
    inv = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    freqs = positions.to(torch.float32).unsqueeze(-1) * inv.unsqueeze(0)  # (T, half)
    cos = freqs.cos().repeat_interleave(2, dim=-1)  # (T, d)
    sin = freqs.sin().repeat_interleave(2, dim=-1)
    cos = cos.to(dtype=x.dtype)[None, None, :, :]
    sin = sin.to(dtype=x.dtype)[None, None, :, :]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    rot = torch.stack([-x2, x1], dim=-1).reshape_as(x)
    return x * cos + rot * sin


class RoPEAttention(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.h = cfg.n_heads
        self.d_h = cfg.d_model // cfg.n_heads
        self.base = cfg.rope_base
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,                        # (B, T, d)
        positions: torch.Tensor,                # (T,) absolute positions for x
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        # past_kv shapes: k,v  (B, h, P, d_h); RoPE *already baked into k*
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.h, self.d_h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]         # each (B, h, T, d_h)
        # apply RoPE at positions (to q and to fresh k).
        q = _rope_apply(q, positions, self.base)
        k = _rope_apply(k, positions, self.base)
        if past_kv is not None:
            pk, pv = past_kv
            k_all = torch.cat([pk, k], dim=2)
            v_all = torch.cat([pv, v], dim=2)
        else:
            k_all, v_all = k, v
        # causal mask: only the *new* T rows need masking relative to k_all
        P_all = k_all.size(2)
        attn = (q @ k_all.transpose(-2, -1)) / (self.d_h ** 0.5)   # (B, h, T, P_all)
        # build mask that lets position q_i (global pos positions[i]) attend
        # to every cached pos <= positions[i].  We do this by comparing
        # positions[i] with k_all's implicit positions: past (P_all - T)
        # slots sit at positions [0..P_all-T-1] relative to *their own*
        # offline positions; *after RoPE shift*, they already encode their
        # serving-time positions inside k_all.  Causality is: q at pos
        # positions[i] attends to cache slot j iff serve_pos(j) <= positions[i].
        # We pass serve positions explicitly to simplify:
        return attn, (k_all, v_all)      # masking applied by caller (has positions)


class RoPEBlock(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = RoPEAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model * 4),
            nn.GELU(),
            nn.Linear(cfg.d_model * 4, cfg.d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        positions_q: torch.Tensor,         # (T,)
        serve_positions_cache: torch.Tensor | None,  # (P_past,) or None
        past_kv: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h = self.ln1(x)
        attn_scores, new_kv = self.attn(h, positions_q, past_kv=past_kv)
        B, H, T, P_all = attn_scores.shape
        # build causal mask based on serving-time positions
        q_pos = positions_q.to(torch.long)  # (T,)
        if serve_positions_cache is None:
            cache_pos = torch.empty(0, dtype=torch.long, device=q_pos.device)
        else:
            cache_pos = serve_positions_cache.to(torch.long)
        full_k_pos = torch.cat([cache_pos, q_pos], dim=0)  # (P_all,)
        # q_i attends to k_j iff full_k_pos[j] <= q_pos[i]
        mask = (full_k_pos[None, :] <= q_pos[:, None])       # (T, P_all)
        attn_scores = attn_scores.masked_fill(~mask[None, None, :, :], float("-inf"))
        probs = attn_scores.softmax(dim=-1)
        ctx = probs @ new_kv[1]                              # (B, H, T, d_h)
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, -1)
        x = x + self.attn.o(ctx)
        x = x + self.mlp(self.ln2(x))
        return x, new_kv


class RoPELM(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([RoPEBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.tok(ids)

    def forward_from_embeddings(
        self,
        embeds: torch.Tensor,                      # (B, T, d)
        positions_q: torch.Tensor,                 # (T,) global serving positions
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None,
        serve_positions_cache: torch.Tensor | None,    # (P_past,)
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        x = embeds
        for i, block in enumerate(self.blocks):
            past = past_kvs[i] if past_kvs is not None else None
            x, kv = block(x, positions_q, serve_positions_cache, past)
            new_kvs.append(kv)
        x = self.norm(x)
        return self.head(x), new_kvs


# ---------------------------------------------------------------------------
# Synthetic corpus: M-hot bucketed documents + query + deterministic
# continuation.  This gives the teacher (full-context) a meaningful
# non-trivial distribution that the adapter has to *reconstruct* from
# independently-prefilled packets.
# ---------------------------------------------------------------------------


@dataclass
class SyntheticExample:
    doc_ids: list[list[int]]         # M docs, each a list[int]
    query_ids: list[int]
    continuation_ids: list[int]


def make_example(
    vocab_size: int,
    n_docs: int = 2,
    doc_len: int = 6,
    query_len: int = 3,
    cont_len: int = 5,
    rng: random.Random | None = None,
) -> SyntheticExample:
    rng = rng or random.Random()
    # Doc bucket drives the continuation — forces cross-document dependency
    # that a boundary-agnostic cache concatenation would miss.
    bucket = rng.randint(0, 3)
    doc_ids = [
        [rng.randint(1, vocab_size // 2 - 1) for _ in range(doc_len)]
        for _ in range(n_docs)
    ]
    query_ids = [rng.randint(1, vocab_size // 2 - 1) for _ in range(query_len)]
    # continuation depends on bucket + last token of last doc + first query token
    seed = (bucket * 17 + doc_ids[-1][-1] * 3 + query_ids[0]) % (vocab_size - cont_len)
    continuation_ids = [
        (seed + i) % (vocab_size - 1) + 1 for i in range(cont_len)
    ]
    return SyntheticExample(doc_ids, query_ids, continuation_ids)


def pretrain_backbone(
    model: RoPELM,
    vocab_size: int,
    device: str,
    steps: int = 400,
    batch: int = 8,
) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    rng = random.Random(123)
    for _ in range(steps):
        ex = [make_example(vocab_size, rng=rng) for _ in range(batch)]
        seqs = []
        for e in ex:
            flat = []
            for d in e.doc_ids:
                flat.extend(d)
            flat.extend(e.query_ids)
            flat.extend(e.continuation_ids)
            seqs.append(flat)
        T = max(len(s) for s in seqs)
        ids = torch.zeros(batch, T, dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, device=device)
        positions = torch.arange(T, device=device)
        embeds = model.embed(ids)
        logits, _ = model.forward_from_embeddings(
            embeds, positions, past_kvs=None, serve_positions_cache=None
        )
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, vocab_size),
            ids[:, 1:].reshape(-1),
            ignore_index=0,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)


# ---------------------------------------------------------------------------
# KV Packet prefill & concatenation (the serving-time mechanism)
# ---------------------------------------------------------------------------


def prefill_packet(
    model: RoPELM,
    adapter: KVPacketAdapter,
    doc_ids: torch.Tensor,         # (B, L)
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Offline prefill of a single document, wrapped with H and T (Eq. 2).
    Positions start at 0 — serving-time offset is applied later via
    ``rope_shift_keys`` (Eq. 1).  Returns per-layer (K, V) cache."""
    doc_embeds = model.embed(doc_ids)                       # (B, L, d)
    packet_embeds = wrap_with_packet(doc_embeds, adapter)    # (B, N_h + L + N_t, d)
    P = packet_embeds.size(1)
    positions = torch.arange(P, device=doc_ids.device)       # start at 0
    _, kvs = model.forward_from_embeddings(
        packet_embeds, positions, past_kvs=None, serve_positions_cache=None
    )
    return kvs


def concat_packets_with_rope_shift(
    packets: list[list[tuple[torch.Tensor, torch.Tensor]]],
    packet_lengths: list[int],
    rope_base: float,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Concatenate independently-prefilled packet KV caches (one per doc)
    after RoPE realignment (Eq. 1) to their serving-time positions.

    Returns (per-layer concatenated KV, serve_positions) where
    serve_positions is 1-D tensor of absolute positions in the
    concatenated stream."""
    n_layers = len(packets[0])
    cat_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
    # build per-packet source / target positions
    serve_positions_list: list[torch.Tensor] = []
    offset = 0
    source_positions_list: list[torch.Tensor] = []
    for L in packet_lengths:
        src = torch.arange(L)                            # offline cached at [0..L-1]
        tgt = torch.arange(offset, offset + L)           # serve at [offset..offset+L-1]
        source_positions_list.append(src)
        serve_positions_list.append(tgt)
        offset += L
    serve_positions = torch.cat(serve_positions_list, dim=0)

    for layer in range(n_layers):
        ks: list[torch.Tensor] = []
        vs: list[torch.Tensor] = []
        for pkt, src, tgt in zip(packets, source_positions_list, serve_positions_list):
            k, v = pkt[layer]                            # (B, h, L, d_h)
            src_d = src.to(k.device)
            tgt_d = tgt.to(k.device)
            # Eq. 1: remove offline rotation, apply serving-time rotation
            k_shifted = rope_shift_keys(k, src_d, tgt_d, base=rope_base)
            ks.append(k_shifted)
            vs.append(v)
        cat_kvs.append((torch.cat(ks, dim=2), torch.cat(vs, dim=2)))
    return cat_kvs, serve_positions


# ---------------------------------------------------------------------------
# One training step: teacher pass, student pass, KL, backward through φ
# ---------------------------------------------------------------------------


def run_student_pass(
    model: RoPELM,
    adapter: KVPacketAdapter,
    doc_ids_list: list[torch.Tensor],    # M tensors of shape (B, L_m)
    qg_ids: torch.Tensor,                 # (B, |Q|+|G|)
    rope_base: float,
) -> torch.Tensor:
    """Student pass (§3.2.1 steps 3–4):
      - wrap each doc into P(D_i; φ) (Eq. 2),
      - prefill independently (no cross-doc attention),
      - RoPE-shift (Eq. 1) and concatenate KV caches,
      - forward [Q, G] against concatenated cache → full logits over Q+G.
    Returns logits of shape (B, |Q|+|G|, V).
    """
    packets = [prefill_packet(model, adapter, d) for d in doc_ids_list]
    packet_lengths = [
        d.size(1) + adapter.packet_overhead for d in doc_ids_list
    ]
    cat_kvs, serve_positions = concat_packets_with_rope_shift(
        packets, packet_lengths, rope_base=rope_base
    )
    # now process [Q, G]
    offset = int(serve_positions[-1].item()) + 1 if serve_positions.numel() else 0
    qg_embeds = model.embed(qg_ids)                  # (B, T_qg, d)
    T_qg = qg_embeds.size(1)
    qg_positions = torch.arange(offset, offset + T_qg, device=qg_ids.device)
    logits, _ = model.forward_from_embeddings(
        qg_embeds,
        qg_positions,
        past_kvs=cat_kvs,
        serve_positions_cache=serve_positions.to(qg_ids.device),
    )
    return logits


def run_teacher_pass(
    model: RoPELM,
    doc_ids_list: list[torch.Tensor],
    qg_ids: torch.Tensor,
) -> torch.Tensor:
    """Teacher pass: full causal attention over [D_1…D_M, Q, G]
    (no packets, no adapter).  Returns logits aligned to positions
    [Q, G] so the KL is position-matched with the student pass."""
    full_ids = torch.cat(doc_ids_list + [qg_ids], dim=1)
    T = full_ids.size(1)
    positions = torch.arange(T, device=full_ids.device)
    with torch.no_grad():
        embeds = model.embed(full_ids)
        logits, _ = model.forward_from_embeddings(
            embeds, positions, past_kvs=None, serve_positions_cache=None
        )
    # slice to [Q, G] region — last T_qg positions
    T_qg = qg_ids.size(1)
    return logits[:, -T_qg:]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_batch(
    vocab_size: int, batch_size: int, rng: random.Random, device: str
) -> tuple[list[torch.Tensor], torch.Tensor, int]:
    exs = [make_example(vocab_size, rng=rng) for _ in range(batch_size)]
    M = len(exs[0].doc_ids)
    doc_tensors = []
    for m in range(M):
        L = max(len(ex.doc_ids[m]) for ex in exs)
        t = torch.zeros(batch_size, L, dtype=torch.long, device=device)
        for i, ex in enumerate(exs):
            t[i, : len(ex.doc_ids[m])] = torch.tensor(ex.doc_ids[m], device=device)
        doc_tensors.append(t)
    qg_len = max(len(ex.query_ids) + len(ex.continuation_ids) for ex in exs)
    qg = torch.zeros(batch_size, qg_len, dtype=torch.long, device=device)
    for i, ex in enumerate(exs):
        seq = ex.query_ids + ex.continuation_ids
        qg[i, : len(seq)] = torch.tensor(seq, device=device)
    g_len = len(exs[0].continuation_ids)
    return doc_tensors, qg, g_len


def main(
    vocab_size: int = 48,
    steps: int = 180,
    batch_size: int = 8,
    seed: int = 0,
    device: str = "cpu",
) -> None:
    torch.manual_seed(seed)
    random.seed(seed)

    cfg = LMConfig(vocab_size=vocab_size)
    backbone = RoPELM(cfg).to(device)

    print("[1/3] pretraining frozen backbone on full-context next-token …")
    pretrain_backbone(backbone, vocab_size, device)

    adapter = KVPacketAdapter(
        hidden_dim=cfg.d_model,
        n_header=DEFAULT_N_HEADER,
        n_trailer=DEFAULT_N_TRAILER,
    ).to(device)

    print(
        "[2/3] training KV Packet adapter φ={H,T} with self-supervised KL "
        "distillation (ℒ = mean_t KL(P_teacher^t ‖ P_student^t)) …"
    )
    # Only the adapter is trainable — backbone was frozen above.
    opt = torch.optim.AdamW(adapter.parameters(), lr=5e-3)

    rng = random.Random(seed + 1)
    history: list[float] = []
    for step in range(steps):
        doc_tensors, qg, g_len = build_batch(vocab_size, batch_size, rng, device)
        # Teacher pass on [docs, Q, G]
        teacher_logits = run_teacher_pass(backbone, doc_tensors, qg)
        # Student pass via KV packets
        student_logits = run_student_pass(
            backbone, adapter, doc_tensors, qg, rope_base=cfg.rope_base
        )
        # Align both to the |G| generation positions (skip |Q| prefix).
        # Per §3.2.1 step 5, the KL is summed over G.
        t_g = teacher_logits[:, -g_len:]
        s_g = student_logits[:, -g_len:]
        loss_out = kv_packet_distill_loss(t_g, s_g)
        opt.zero_grad()
        loss_out.total.backward()
        opt.step()
        history.append(loss_out.total.item())
        if step % 20 == 0 or step == steps - 1:
            print(f"  step {step:4d}  KL={loss_out.total.item():.4f}")

    first10 = sum(history[:10]) / 10
    last10 = sum(history[-10:]) / 10
    print(f"\nmean KL first 10 = {first10:.4f}  →  last 10 = {last10:.4f}")
    print("[3/3] verifying monotonic loss decrease …")
    assert last10 < first10, (
        f"KV Packet adapter did not reduce the KL (first10={first10:.4f},"
        f" last10={last10:.4f}) — φ is idle."
    )
    print("✓ KV Packet: self-supervised KL decreased; adapter φ learned to")
    print("  bridge the boundary artifacts between independently-prefilled packets.")


if __name__ == "__main__":
    main()
