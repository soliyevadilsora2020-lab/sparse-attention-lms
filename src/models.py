"""Heterogeneous Transformer for tabular + LMS activity sequences.

Two attention variants share every other component:
  * full   - standard scaled dot-product attention over all N = G + L tokens,
             score tensor of size N x N per head;
  * sparse - global tokens (CLS + tabular feature tokens) attend to all tokens
             and are attended by all tokens; sequence tokens additionally attend
             to a local band of neighbouring blocks (block size b, previous,
             current and next block).  Score tensor size about L x (3b + G).
Both are implemented with explicit matrix products (no fused kernels) so that
memory and time differences come from the attention pattern only.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FullAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dh = h, d // h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, n_global, key_mask):
        # x: (B, N, d); key_mask: (B, N) True = valid
        B, N, d = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dh)          # (B,H,N,N)
        s = s.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        a = s.softmax(-1)
        y = (a @ v).transpose(1, 2).reshape(B, N, d)
        return self.out(y)


class SparseAttention(nn.Module):
    """Global + block-local (banded) attention."""

    def __init__(self, d, h, block):
        super().__init__()
        self.h, self.dh, self.b = h, d // h, block
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, n_global, key_mask):
        B, N, d = x.shape
        G, L, b = n_global, N - n_global, self.b
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        scale = 1.0 / math.sqrt(self.dh)

        # 1) global queries attend to every token: (B,H,G,N)
        sg = (q[:, :, :G] @ k.transpose(-1, -2)) * scale
        sg = sg.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        yg = sg.softmax(-1) @ v                                     # (B,H,G,dh)

        # 2) sequence queries: local band + global keys
        pad = (-L) % b
        qs, ks, vs = q[:, :, G:], k[:, :, G:], v[:, :, G:]
        ms = key_mask[:, G:]
        if pad:
            qs = F.pad(qs, (0, 0, 0, pad))
            ks = F.pad(ks, (0, 0, 0, pad))
            vs = F.pad(vs, (0, 0, 0, pad))
            ms = F.pad(ms, (0, pad), value=False)
        nb = (L + pad) // b
        qb = qs.view(B, self.h, nb, b, self.dh)
        kb = ks.view(B, self.h, nb, b, self.dh)
        vb = vs.view(B, self.h, nb, b, self.dh)
        mb = ms.view(B, nb, b)

        # previous / next blocks (zero padded at the borders, masked out)
        kp = torch.cat([torch.zeros_like(kb[:, :, :1]), kb[:, :, :-1]], 2)
        kn = torch.cat([kb[:, :, 1:], torch.zeros_like(kb[:, :, :1])], 2)
        vp = torch.cat([torch.zeros_like(vb[:, :, :1]), vb[:, :, :-1]], 2)
        vn = torch.cat([vb[:, :, 1:], torch.zeros_like(vb[:, :, :1])], 2)
        mp = torch.cat([torch.zeros_like(mb[:, :1]), mb[:, :-1]], 1)
        mn = torch.cat([mb[:, 1:], torch.zeros_like(mb[:, :1])], 1)
        kl = torch.cat([kp, kb, kn], 3)                             # (B,H,nb,3b,dh)
        vl = torch.cat([vp, vb, vn], 3)
        ml = torch.cat([mp, mb, mn], 2)                             # (B,nb,3b)

        sl = (qb @ kl.transpose(-1, -2)) * scale                    # (B,H,nb,b,3b)
        sl = sl.masked_fill(~ml[:, None, :, None, :], float("-inf"))
        kg, vg = k[:, :, :G], v[:, :, :G]
        sgl = torch.einsum("bhnqd,bhkd->bhnqk", qb, kg) * scale     # (B,H,nb,b,G)
        s = torch.cat([sgl, sl], -1)
        a = s.softmax(-1)
        ys = torch.einsum("bhnqk,bhkd->bhnqd", a[..., :G], vg) + a[..., G:] @ vl
        ys = ys.reshape(B, self.h, nb * b, self.dh)[:, :, :L]

        y = torch.cat([yg, ys], 2).transpose(1, 2).reshape(B, N, d)
        return self.out(y)


class Block(nn.Module):
    def __init__(self, d, h, attn, block, drop):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = FullAttention(d, h) if attn == "full" else SparseAttention(d, h, block)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, G, m):
        x = x + self.drop(self.att(self.n1(x), G, m))
        return x + self.drop(self.ff(self.n2(x)))


class HeteroTransformer(nn.Module):
    """CLS token + one token per tabular feature + one token per time step."""

    def __init__(self, n_tab, n_act, max_len, d=32, h=4, layers=2,
                 attn="full", block=32, drop=0.1):
        super().__init__()
        self.tab_w = nn.Parameter(torch.randn(n_tab, d) * 0.1)      # feature tokenizer
        self.tab_b = nn.Parameter(torch.zeros(n_tab, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.act = nn.Linear(n_act, d)
        self.pos = nn.Embedding(max_len, d)
        self.type_emb = nn.Embedding(3, d)                               # cls / tab / seq
        self.blocks = nn.ModuleList([Block(d, h, attn, block, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        self.n_global = 1 + n_tab

    def forward(self, tab, seq):
        B, L, _ = seq.shape
        t = tab[:, :, None] * self.tab_w + self.tab_b                # (B,F,d)
        s = self.act(seq) + self.pos(torch.arange(L, device=seq.device))
        c = self.cls.expand(B, -1, -1)
        types = torch.cat([torch.zeros(1), torch.ones(t.shape[1]), 2 * torch.ones(L)]).long()
        x = torch.cat([c, t, s], 1) + self.type_emb(types.to(seq.device))
        m = torch.ones(B, x.shape[1], dtype=torch.bool, device=x.device)
        for blk in self.blocks:
            x = blk(x, self.n_global, m)
        return self.head(self.norm(x[:, 0])).squeeze(-1)
