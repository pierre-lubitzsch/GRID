"""ComeIR (Conditional Memory Enhanced Item Representation, arXiv 2605.11447) ported to TIGER.

No public code exists; this follows the paper's Sections 3.2-3.4 and Appendices A.1-A.3, B.2.1.
Per history item n with SID codes (c_n^1..c_n^L) and the content embedding m_n the SIDs were
quantized from:

1. Item-guided token scoring (Eq. 3): q_n = W_I m_n, alpha_n^l = softmax_l(q_n . e_{c_n^l}/sqrt d),
   s0_n = sum_l alpha_n^l e_{c_n^l}.
2. General conditional-memory read (Eq. 4-5, A.1): multi-head hashed n-gram lookup
   phi(x) = (XOR_j x_{n-j} * m_j) mod H_k (distinct prime H_k per head, fixed odd multipliers,
   independently seeded per level), concatenated over orders and heads -> a; v = W_V a,
   lambda = sigmoid((W_Q q).(W_K a)/sqrt(d_g) + b), read = Norm(W_O(lambda v)).
   Intra-item tables carry the low-rank residual M[h] + B A[h] (Eq. 22).
3. Intra-item memory (Eq. 6-8): prefix code kappa_{n,t} = sum_{j<=t} c^j C^{j-1}; at level t>=2 the
   pattern is (kappa_{n,1..t}), orders 1..min(t,3); z_{n,t} = read_t(s0_n, .);
   eta^S_{n,l} = RMSNorm(W_{C,l}[z_{n,2};..;z_{n,l}] + b), eta^S_{n,1} = 0.
4. Inter-item memory (Eq. 9-12, A.3): at level l the pattern is the chronological sequence of the
   items' level-l prefix codes; orders 1..O_l with O = (3,2,1) for L=3 (we use (3,2,1,1) for our
   L=4); query = causal window attention (w=5) over s0; eta~ = read; eta = eta~ +
   ShortConv_l(eta~) (depth-wise causal conv, kernel 4, dilation O_l); level attention
   beta = softmax_l(w_A . SiLU(W_A eta_l)) shared across levels; eta_bar = sum_l beta_l eta_l.
5. Memory merge (Eq. 13): u_{n,l} = [eta^S_{n,l}; eta^T_{n,l}],
   omega = sigmoid((W_Q^M s0).(W_{K,l}^M u) + b_l), r~ = LN(s0 + sum_l omega F_l(u)),
   r_n = r~ + eta_bar^T_n (F_l: two-layer SiLU MLP).

Adaptations to TIGER (documented in the paper draft):
* Injection: ComeIR feeds r_n as the item-level LLM input (token merge, one position per item). In
  TIGER the encoder keeps its flattened SID tokens and r_n is ADDED to each of the item's L token
  embeddings, the same interface as our item memory, so both are compared at the same point.
* The Memory-restoring Prediction Head (Section 3.5) is not ported: TIGER decodes with a T5 decoder
  and weight-tied output embeddings, not a per-level linear head on a single state. Only the
  representation side (their "R-memory") is used.
* Sizes: d = 128 (TIGER) instead of the LLM width; per-order address dim 128 (intra 2 heads x 64,
  inter 4 heads x 32) instead of 256; low-rank r_S = 16 (ratio 0.25 as in the paper);
  table rows per head = `rows` (prime at or below; small domains capped) so the total parameter
  count can be matched to our item memory; the paper's default tables (up to 2^21 rows) are far
  larger than the whole TIGER model.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

_MOD = (1 << 31) - 1


def _prime_at_or_below(n: int) -> int:
    n = max(2, int(n))
    def is_p(k):
        if k < 2:
            return False
        if k % 2 == 0:
            return k == 2
        r = int(math.isqrt(k))
        return all(k % i for i in range(3, r + 1, 2))
    while not is_p(n):
        n -= 1
    return n


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class HashedRead(nn.Module):
    """General conditional-memory read for one SID level (Eq. 4-5, 20-22).

    ``keys``: (..., n_orders) int64 already-combined n-gram hashes per order (before the per-head
    modulus); query (..., dq) -> (..., d)."""

    def __init__(self, n_orders: int, heads: int, dh: int, rows: list[list[int]], dq: int, d: int,
                 lowrank: int = 0, dg: int = 64) -> None:
        super().__init__()
        self.n_orders, self.heads, self.dh = n_orders, heads, dh
        self.tables = nn.ModuleList()
        self.lr_A = nn.ModuleList() if lowrank else None
        mods = []
        for o in range(n_orders):
            for k in range(heads):
                H = rows[o][k]
                t = nn.Embedding(H, dh)
                nn.init.normal_(t.weight, std=0.02)
                self.tables.append(t)
                if lowrank:
                    a = nn.Embedding(H, lowrank)
                    nn.init.normal_(a.weight, std=1e-3)  # "initialized near zero"
                    self.lr_A.append(a)
                mods.append(H)
        self.register_buffer("mods", torch.tensor(mods, dtype=torch.long), persistent=False)
        self.lr_B = nn.Linear(lowrank, dh, bias=False) if lowrank else None
        da = n_orders * heads * dh
        self.W_V = nn.Linear(da, d)
        self.W_Q = nn.Linear(dq, dg, bias=False)
        self.W_K = nn.Linear(da, dg, bias=False)
        self.b = nn.Parameter(torch.zeros(1))
        self.W_O = nn.Linear(d, d)
        self.norm = RMSNorm(d)
        self.dg = dg

    def forward(self, keys: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        parts = []
        i = 0
        for o in range(self.n_orders):
            for k in range(self.heads):
                idx = keys[..., o] % self.mods[i]
                v = self.tables[i](idx)
                if self.lr_A is not None:
                    v = v + self.lr_B(self.lr_A[i](idx))
                parts.append(v)
                i += 1
        a = torch.cat(parts, dim=-1)
        v = self.W_V(a)
        lam = torch.sigmoid((self.W_Q(q) * self.W_K(a)).sum(-1, keepdim=True) / math.sqrt(self.dg) + self.b)
        return self.norm(self.W_O(lam * v))


def _ngram_hash(seq: torch.Tensor, order: int, mult: torch.Tensor, pad: int) -> torch.Tensor:
    """seq (..., T) int64 -> (..., T) hash of the order-`order` suffix ending at each position
    (XOR of x_{n-j} * m_j, left positions padded with `pad`)."""
    out = torch.zeros_like(seq)
    for j in range(order):
        sh = F.pad(seq, (j, 0), value=pad)[..., : seq.size(-1)] if j else seq
        out = out ^ ((sh % _MOD) * mult[j])
    return out


class ComeIRMemory(nn.Module):
    def __init__(self, content: torch.Tensor, L: int, C: int, d: int, rows: int = 512,
                 intra_heads: int = 2, inter_heads: int = 4, addr_dim: int = 128, lowrank: int = 16,
                 inter_orders: tuple | None = None, window: int = 5, seed: int = 0) -> None:
        super().__init__()
        self.L, self.C, self.d, self.window = int(L), int(C), int(d), int(window)
        self.register_buffer("content", content.float(), persistent=False)  # (N, d_I) frozen m_n
        self.W_I = nn.Linear(content.size(1), d, bias=False)
        g = torch.Generator().manual_seed(int(seed))
        # odd multipliers < 2^31, independently seeded per (memory, level)
        def mults(n):
            return (torch.randint(1 << 20, 1 << 30, (n,), generator=g) * 2 + 1).long()
        # ---- intra-item: levels t = 2..L, orders 1..min(t,3) over (kappa_1..kappa_t)
        dhS = addr_dim // intra_heads
        self.intra = nn.ModuleList()
        self.intra_orders = []
        for t in range(2, L + 1):
            no = min(t, 3)
            # distinct primes per head
            rws = [[_prime_at_or_below(rows - 2 * k) for k in range(intra_heads)] for _ in range(no)]
            self.intra.append(HashedRead(no, intra_heads, dhS, rws, d, d, lowrank=lowrank))
            self.intra_orders.append(no)
            self.register_buffer(f"mS{t}", mults(3), persistent=False)
        self.compose = nn.ModuleList([nn.Linear((l - 1) * d, d) for l in range(2, L + 1)])
        self.compose_norm = nn.ModuleList([RMSNorm(d) for _ in range(2, L + 1)])
        # ---- inter-item: levels l = 1..L, orders 1..O_l
        O = list(inter_orders) if inter_orders else ([3, 2, 1] + [1] * max(0, L - 3))[:L]
        self.inter_O = O
        dhT = addr_dim // inter_heads
        self.inter = nn.ModuleList()
        for l in range(1, L + 1):
            dom = C ** l
            cap = min(rows, dom) if l == 1 else rows
            rws = [[_prime_at_or_below(min(cap, dom ** (o + 1)) - 2 * k) for k in range(inter_heads)]
                   for o in range(O[l - 1])]
            self.inter.append(HashedRead(O[l - 1], inter_heads, dhT, rws, d, d))
            self.register_buffer(f"mT{l}", mults(3), persistent=False)
        self.WqP = nn.ModuleList([nn.Linear(d, 64, bias=False) for _ in range(L)])
        self.WkP = nn.ModuleList([nn.Linear(d, 64, bias=False) for _ in range(L)])
        self.conv = nn.ModuleList([nn.Conv1d(d, d, 4, dilation=O[l], groups=d) for l in range(L)])
        self.W_A = nn.Linear(d, d)
        self.w_A = nn.Linear(d, 1, bias=False)
        # ---- memory merge
        self.WqM = nn.Linear(d, 64, bias=False)
        self.WkM = nn.ModuleList([nn.Linear(2 * d, 64, bias=False) for _ in range(L)])
        self.bM = nn.Parameter(torch.zeros(L))
        self.FM = nn.ModuleList([nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
                                 for _ in range(L)])
        self.ln = nn.LayerNorm(d)

    def forward(self, codes: torch.Tensor, item_ids: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
        """codes (B, n, L) raw SID codes, item_ids (B, n) (-1 = padding), tok (B, n, L, d) SID token
        embeddings -> (B, n, d) item representations r_n (0 for padding)."""
        B, n, L, d = tok.shape
        valid = item_ids >= 0
        c = codes.clamp(min=0).long()
        # 1. item-guided token scoring
        m = self.content[item_ids.clamp(min=0)]
        q = self.W_I(m)                                                     # (B, n, d)
        alpha = torch.softmax((tok * q.unsqueeze(2)).sum(-1) / math.sqrt(d), dim=-1)
        s0 = (alpha.unsqueeze(-1) * tok).sum(2)                             # (B, n, d)
        # prefix codes kappa_{n,t}, t = 1..L  (B, n, L)
        powers = torch.tensor([self.C ** j for j in range(L)], device=c.device, dtype=torch.long)
        kappa = torch.cumsum(c * powers, dim=-1)
        kappa = torch.where(valid.unsqueeze(-1), kappa, torch.full_like(kappa, -1))
        # 3. intra-item: pattern over the prefix sequence kappa_{n,1..t}
        z = []
        for ti, t in enumerate(range(2, L + 1)):
            mult = getattr(self, f"mS{t}")
            seq = kappa[..., :t]                                            # (B, n, t)
            keys = torch.stack([_ngram_hash(seq, o + 1, mult, pad=7919)[..., -1]
                                for o in range(self.intra_orders[ti])], dim=-1)  # (B, n, no)
            keys = keys.abs()
            z.append(self.intra[ti](keys, s0))
        etaS = [torch.zeros_like(s0)]
        for li, l in enumerate(range(2, L + 1)):
            etaS.append(self.compose_norm[li](self.compose[li](torch.cat(z[: l - 1], dim=-1))))
        # 4. inter-item: per level, chronological sequence of level-l prefixes across items
        # causal window query (w items) over s0
        idx = torch.arange(n, device=c.device)
        win = (idx.unsqueeze(0) <= idx.unsqueeze(1)) & (idx.unsqueeze(1) - idx.unsqueeze(0) < self.window)
        # a position always sees itself, so padded rows (no valid key) never fall back to a
        # uniform average over the whole sequence (which would leak later items)
        win = (win.unsqueeze(0) & valid.unsqueeze(1)) | torch.eye(n, dtype=torch.bool, device=c.device)
        etaT = []
        for l in range(L):
            qa = self.WqP[l](s0); ka = self.WkP[l](s0)
            att = (qa @ ka.transpose(1, 2)) / 8.0
            att = att.masked_fill(~win, -1e9)
            qT = torch.softmax(att, dim=-1) @ s0                             # (B, n, d)
            mult = getattr(self, f"mT{l + 1}")
            seq = kappa[..., l]                                              # (B, n)
            keys = torch.stack([_ngram_hash(seq, o + 1, mult, pad=104729) for o in range(self.inter_O[l])],
                               dim=-1).abs()                                 # (B, n, O_l)
            e = self.inter[l](keys, qT) * valid.unsqueeze(-1).to(qT.dtype)    # (B, n, d), 0 at padding
            pad = (4 - 1) * self.inter_O[l]
            sc = self.conv[l](F.pad(e.transpose(1, 2), (pad, 0))).transpose(1, 2)
            etaT.append(e + sc)
        ET = torch.stack(etaT, dim=2)                                        # (B, n, L, d)
        beta = torch.softmax(self.w_A(F.silu(self.W_A(ET))).squeeze(-1), dim=-1)
        etabar = (beta.unsqueeze(-1) * ET).sum(2)
        # 5. memory merge
        qM = self.WqM(s0)
        acc = s0
        for l in range(L):
            u = torch.cat([etaS[l], etaT[l]], dim=-1)
            om = torch.sigmoid((qM * self.WkM[l](u)).sum(-1, keepdim=True) + self.bM[l])
            acc = acc + om * self.FM[l](u)
        r = self.ln(acc) + etabar
        return r * valid.unsqueeze(-1).to(r.dtype)


def build_comeir_memory(num_items: int, L: int, C: int, d: int, embedding_path: str, **kw) -> ComeIRMemory:
    emb = torch.load(embedding_path, map_location="cpu", weights_only=False)
    if emb.size(0) != num_items:
        raise ValueError(f"content embedding rows ({emb.size(0)}) != num_items ({num_items})")
    return ComeIRMemory(emb, L=L, C=C, d=d, **kw)
