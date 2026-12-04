"""CPU smoke tests for the RPG port (src/models/modules/semantic_id/rpg_generation_model.py).

Run from GRID/: python -m pytest -q test_rpg_model.py
"""
import functools
import os
import tempfile

import src.utils  # noqa: F401  (resolves a circular import in src.data)
import torch

from src.data.loading.components.interfaces import SequentialModelInputData, SequentialModuleLabelData
from src.models.modules.semantic_id.rpg_generation_model import RPGGenerativeRecommender

N, M, K = 50, 4, 8


class _Eval:
    metrics = {}

    def __call__(self, **kw):
        self.last = kw


def _files(tmp):
    torch.manual_seed(0)
    sid = torch.randint(0, K, (M, N))
    emb = torch.randn(N, 16)
    sp, ep = os.path.join(tmp, "sid.pt"), os.path.join(tmp, "emb.pt")
    torch.save(sid, sp)
    torch.save(emb, ep)
    return sp, ep


def _model(tmp, item_memory=None):
    sp, ep = _files(tmp)
    im = None if item_memory is None else {"embedding_path": ep, **item_memory}
    return RPGGenerativeRecommender(
        rpg_sid_path=sp, optimizer=functools.partial(torch.optim.AdamW, lr=1e-3), evaluator=_Eval(),
        codebook_size=K, max_item_seq_len=6, n_embd=32, n_layer=1, n_head=2, n_inner=64,
        top_k_for_generation=5, warmup_steps=1, total_steps=10, item_memory=im)


def _batch():
    seq = torch.tensor([[3, 7, 9, -1, -1, -1], [1, 2, 3, 4, 5, -1]])
    lab = torch.tensor([11, 6])
    mi = SequentialModelInputData()
    mi.transformed_sequences["sequence_data"] = seq
    mi.mask = (seq >= 0).long()
    ld = SequentialModuleLabelData()
    ld.labels["sequence_data"] = lab
    return mi, ld


def test_targets_shift_and_label():
    with tempfile.TemporaryDirectory() as t:
        m = _model(t)
        mi, ld = _batch()
        tgt = m._targets(mi.transformed_sequences["sequence_data"], ld.labels["sequence_data"])
        assert tgt.tolist() == [[7, 9, 11, -1, -1, -1], [2, 3, 4, 5, 6, -1]]


def test_forward_loss_generate_plain():
    with tempfile.TemporaryDirectory() as t:
        m = _model(t)
        mi, ld = _batch()
        m.train()
        _, loss = m.model_step(mi, ld)
        assert torch.isfinite(loss) and loss.item() > 0
        loss.backward()
        m.eval()
        ids, sc = m.generate(mi)
        assert ids.shape == (2, 5, 1) and sc.shape == (2, 5)
        assert (sc[:, :-1] >= sc[:, 1:]).all()
        lp = m.per_row_target_log_prob(mi, ld)
        assert lp.shape == (2,) and (lp <= 0).all()
        # item score of the label = mean over digits of its code log-probs = lp / M
        s = m.item_scores(m._last_states(mi))
        assert torch.allclose(s[torch.arange(2), ld.labels["sequence_data"]], lp / M, atol=1e-5)


def test_item_memory_imc_and_pathways():
    with tempfile.TemporaryDirectory() as t:
        m = _model(t, {"p_drop": 0.1, "p_nbr": 0.2, "consistency_weight": 0.1, "row_dim": 8})
        assert m.item_memory.values.weight.shape == (N, 8)
        mi, ld = _batch()
        m.train()
        _, loss = m.model_step(mi, ld)
        loss.backward()
        assert m.item_memory.values.weight.grad.abs().sum() > 0
        m.eval()
        on = m.item_scores(m._last_states(mi))
        m._item_eval_pathway = "null"
        off = m.item_scores(m._last_states(mi))
        m._item_eval_pathway = "skip"
        skip = m.item_scores(m._last_states(mi))
        assert not torch.allclose(on, off) and not torch.allclose(on, skip)
