"""CPU tests for the ComeIR port (src/models/components/network_blocks/comeir_memory.py)."""
import torch

from src.models.components.network_blocks.comeir_memory import ComeIRMemory, _ngram_hash


def _mem(rows=64, N=50, dI=16, d=32):
    torch.manual_seed(0)
    return ComeIRMemory(torch.randn(N, dI), L=4, C=16, d=d, rows=rows)


def _batch(B=3, n=6, N=50, d=32):
    codes = torch.randint(0, 16, (B, n, 4))
    ids = torch.randint(0, N, (B, n))
    ids[0, :2] = -1
    codes[0, :2] = -1
    return codes, ids, torch.randn(B, n, 4, d, requires_grad=True)


def test_shapes_padding_and_grads():
    m = _mem()
    codes, ids, tok = _batch()
    r = m(codes, ids, tok)
    assert r.shape == (3, 6, 32) and torch.isfinite(r).all()
    assert r[0, :2].abs().sum() == 0  # padding positions contribute nothing
    r.sum().backward()
    assert all(p.grad is not None for p in m.parameters())  # DDP: every parameter used
    assert tok.grad is not None


def test_hash_is_deterministic_and_order_sensitive():
    mult = torch.tensor([3, 5, 7])
    a = torch.tensor([[1, 2, 3]])
    assert torch.equal(_ngram_hash(a, 2, mult, pad=11), _ngram_hash(a, 2, mult, pad=11))
    b = torch.tensor([[2, 1, 3]])
    assert _ngram_hash(a, 2, mult, pad=11)[0, -1] != _ngram_hash(b, 2, mult, pad=11)[0, -1]


def test_causal_inter_item_context():
    # the representation of item n must not depend on later items (causal window, causal conv)
    m = _mem().eval()
    codes, ids, tok = _batch()
    r1 = m(codes, ids, tok)
    codes2, ids2, tok2 = codes.clone(), ids.clone(), tok.detach().clone()
    codes2[:, -1] = (codes2[:, -1] + 1) % 16
    ids2[:, -1] = (ids2[:, -1] + 1) % 50
    tok2[:, -1] = torch.randn_like(tok2[:, -1])
    r2 = m(codes2, ids2, tok2)
    assert torch.allclose(r1[:, :-1], r2[:, :-1], atol=1e-5)
