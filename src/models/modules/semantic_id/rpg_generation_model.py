"""RPG: long unordered semantic IDs predicted in parallel (Hou et al., KDD 2025, arXiv 2506.05781).

Port of the official model (third_party/RPG_KDD2025, genrec/models/RPG/model.py) to this library:

* each item has an m-digit OPQ semantic ID (scripts/opq_sids.py, our (m, N) tensor layout); one
  shared token table holds all m x codebook_size code embeddings (index 1 + i*K + c, 0 = padding);
* an item's INPUT embedding is the mean of its m code embeddings: one position per item;
* a GPT-2 decoder (2 layers, d 448, 4 heads, FFN 1024, embedding / attention dropout 0.5);
* m residual prediction heads; digit i's logits are the cosine similarity between the normalized
  head state and the normalized digit-i code embeddings, divided by the temperature tau;
* loss = mean over digits of the per-digit cross-entropy at EVERY position (next item), as in RPG;
* inference: item score = mean over digits of the per-digit log-softmax at the item's code, over
  ALL items (exhaustive; the paper's graph-constrained decoding is an approximation of this argmax
  and is not ported: it starts from random beams).

Data. The model works in ITEM-ID space: the data config maps item ids through the identity "SID"
(embeddings/<ds>_itemid, num_hierarchies=1), so inputs are item ids padded with -1 and the label is
the next item id; the evaluator then compares item ids (generated_ids (B, k, 1)), and the spam
metrics read the target item ids from the same identity tensor. Training uses collate_fn_train on
each user's training sequence (last sequence_length items, label = last item) and supervises every
position (targets = the sequence shifted by one, the label at the last real position), which is
RPG's objective; RPG additionally adds windows ending at later items for users with more than
max_item_seq_len + 1 training items (rare on Amazon 5-core), we keep the most recent ones only.

Item memory (model.item_memory, see item_memory.py): the item's memory term is added to its pooled
input embedding (the cleaner analogue of TIGER's per-token broadcast). Rows default to 128
dimensions (row_dim) with the adapter mapping 128 -> d, so the memory costs what it costs in TIGER.
Pathway dropout / neighbour substitution act inside the memory; consistency_weight adds
KL(stopgrad(p_own) || p_nbr) (per digit, mean over digits) at the supervised positions;
eval_pathway nulltoken|skip switches the input memory off at inference.

Item digit (item_memory.item_digit_weight = w > 0): the explicit item embedding also acts as one more
unordered "code" on the output side, like RPG's tied code embeddings: an extra residual head, cosine
logits / tau against the item's memory row through the (shared) adapter, softmax over all N items.
Loss and item score become (sum over the m code digits + w * item digit) / (m + w); w = 1 is one
extra digit of equal weight. item_memory.input_term = false keeps only this output side.

Unlearning (phase 2) hook: :meth:`per_row_target_log_prob` returns log p(target item) per row,
the sum over digits of the target codes' log-probabilities at the last position.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torchmetrics.aggregation import BaseAggregator
from transformers import GPT2Config, GPT2Model
from transformers.optimization import get_scheduler

from src.components.eval_metrics import Evaluator
from src.data.loading.components.interfaces import (
    SequentialModelInputData,
    SequentialModuleLabelData,
)
from src.models.components.network_blocks.item_memory import build_item_memory
from src.models.modules.base_module import BaseModule

log = logging.getLogger(__name__)


class ResBlock(nn.Module):
    """x + SiLU(W x), W initialised to zero (identity at start), as in RPG."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.linear.weight)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.linear(x))


class RPGGenerativeRecommender(BaseModule):
    def __init__(
        self,
        rpg_sid_path: str,
        optimizer: Any,
        evaluator: Evaluator,
        scheduler: Any = None,
        codebook_size: int = 256,
        max_item_seq_len: int = 50,
        n_embd: int = 448,
        n_layer: int = 2,
        n_head: int = 4,
        n_inner: int = 1024,
        activation_function: str = "gelu_new",
        resid_pdrop: float = 0.0,
        embd_pdrop: float = 0.5,
        attn_pdrop: float = 0.5,
        layer_norm_epsilon: float = 1e-12,
        initializer_range: float = 0.02,
        temperature: float = 0.07,
        top_k_for_generation: int = 10,
        warmup_steps: int = 10000,
        total_steps: int = 15000,
        item_memory: Optional[Dict[str, Any]] = None,
        feature_to_model_input_map: Dict[str, str] = {},
        **kwargs: Any,
    ) -> None:
        sid = torch.load(rpg_sid_path, map_location="cpu", weights_only=False).long()  # (m, N)
        m, n_items = int(sid.size(0)), int(sid.size(1))
        cfg = GPT2Config(
            vocab_size=m * codebook_size + 2, n_positions=max_item_seq_len + 1, n_embd=n_embd,
            n_layer=n_layer, n_head=n_head, n_inner=n_inner, activation_function=activation_function,
            resid_pdrop=resid_pdrop, embd_pdrop=embd_pdrop, attn_pdrop=attn_pdrop,
            layer_norm_epsilon=layer_norm_epsilon, initializer_range=initializer_range,
        )
        super().__init__(model=GPT2Model(cfg), optimizer=optimizer, scheduler=scheduler,
                         loss_function=None, evaluator=evaluator)
        self.save_hyperparameters(logger=False, ignore=["evaluator", "optimizer", "scheduler"])
        if int(sid.max()) >= codebook_size or int(sid.min()) < 0:
            raise ValueError(f"codes of {rpg_sid_path} out of [0, {codebook_size})")
        self.n_digit, self.codebook_size, self.n_items = m, int(codebook_size), n_items
        self.n_embd, self.temperature = int(n_embd), float(temperature)
        self.max_item_seq_len = int(max_item_seq_len)
        self.top_k_for_generation = int(top_k_for_generation)
        self.warmup_steps, self.total_steps = int(warmup_steps), int(total_steps)
        self.feature_to_model_input_map = feature_to_model_input_map
        # item -> its m token indices in the shared table (1 + digit * K + code)
        offs = 1 + torch.arange(m).unsqueeze(0) * codebook_size
        self.register_buffer("item_tokens", sid.t() + offs, persistent=False)  # (N, m)
        self.pred_heads = nn.ModuleList([ResBlock(n_embd) for _ in range(m)])

        self.item_memory = None
        self._item_digit_weight = 0.0
        self._item_input_term = True
        self.item_head = None
        self._item_consistency_weight = 0.0
        self._item_eval_pathway = "none"
        if item_memory is not None:
            im = dict(item_memory)
            if float(im.get("score_weight", 0.0)) > 0 or float(im.get("score_loss_weight", 0.0)) > 0:
                raise NotImplementedError("RPG: use item_digit_weight for the output side")
            self._item_digit_weight = float(im.get("item_digit_weight", 0.0))
            self._item_input_term = bool(im.get("input_term", True))
            if not self._item_input_term and self._item_digit_weight <= 0:
                raise ValueError("RPG: input_term=false needs item_digit_weight > 0")
            self.item_memory = build_item_memory(
                num_items=n_items, dim=n_embd, embedding_path=str(im["embedding_path"]),
                max_neighbors=int(im.get("max_neighbors", 4)), p_drop=float(im.get("p_drop", 0.1)),
                p_nbr=float(im.get("p_nbr", 0.2)), tau=float(im.get("tau", 0.1)),
                init_scale=float(im.get("init_scale", 0.02)), recipe=str(im.get("recipe", "ours")),
                # 128-d rows (as in TIGER) unless set; the adapter maps them to n_embd
                row_dim=int(im.get("row_dim", 128)) or None,
                head_frac=float(im.get("head_frac", 1.0)),
                counts_path=(str(im["counts_path"]) if im.get("counts_path") else None),
                eval_quant=str(im.get("eval_quant", "none")),
            )
            self._item_consistency_weight = float(im.get("consistency_weight", 0.0))
            if "eval_pathway" in im and im["eval_pathway"] is None:
                raise ValueError("item_memory.eval_pathway is YAML null; use nulltoken or omit it")
            ep = str(im.get("eval_pathway", "none")).lower()
            self._item_eval_pathway = "null" if ep == "nulltoken" else ep
            if self._item_eval_pathway not in ("none", "null", "skip"):
                raise ValueError(f"item_memory.eval_pathway must be none|nulltoken|skip, got {ep!r}")
            if float(im.get("p_drop", 0.1)) == 0 and str(im.get("recipe", "ours")) == "ours":
                self.item_memory.null_value.requires_grad_(False)
            if self._item_digit_weight > 0:
                self.item_head = ResBlock(n_embd)

    # ------------------------------------------------------------------ model
    @property
    def gpt2(self) -> GPT2Model:
        return self.model

    def _item_ids(self, model_input: SequentialModelInputData) -> torch.Tensor:
        seq = model_input.transformed_sequences["sequence_data"]
        return seq.long()  # (B, L) item ids, -1 = padding

    def hidden_states(self, item_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """(B, L) item ids (-1 pad) -> (B, L, d) final hidden states."""
        valid = item_ids >= 0
        tok = self.item_tokens[item_ids.clamp(min=0)]  # (B, L, m)
        tok = torch.where(valid.unsqueeze(-1), tok, torch.zeros_like(tok))
        emb = self.gpt2.wte(tok).mean(dim=-2)
        if self.item_memory is not None and self._item_input_term and self._item_eval_pathway != "skip":
            if self._item_eval_pathway == "null" and not self.training:
                mem = self.item_memory(item_ids, drop_mask=torch.ones_like(item_ids, dtype=torch.bool))
            else:
                mem = self.item_memory(item_ids)
            emb = emb + mem.to(emb.dtype)
        return self.gpt2(inputs_embeds=emb, attention_mask=mask.long()).last_hidden_state

    def digit_log_probs(self, h: torch.Tensor) -> torch.Tensor:
        """(..., d) states -> (..., m, K) per-digit log-softmax over that digit's codes."""
        tok = F.normalize(self.gpt2.wte.weight[1: 1 + self.n_digit * self.codebook_size], dim=-1)
        tok = tok.view(self.n_digit, self.codebook_size, -1)  # (m, K, d)
        st = torch.stack([self.pred_heads[i](h) for i in range(self.n_digit)], dim=-2)  # (..., m, d)
        st = F.normalize(st, dim=-1)
        logits = torch.einsum("...md,mkd->...mk", st, tok) / self.temperature
        return F.log_softmax(logits.float(), dim=-1)

    def item_digit_log_probs(self, h: torch.Tensor) -> torch.Tensor:
        """(P, d) states -> (P, N) log-softmax over all items of the item digit: cosine between the
        item head's state and each item's clean memory row through the adapter, divided by tau."""
        im = self.item_memory
        rows = im._rows(torch.arange(self.n_items, device=h.device))
        emb = F.normalize(im.adapter(rows), dim=-1)  # (N, d)
        st = F.normalize(self.item_head(h), dim=-1)
        return F.log_softmax((st @ emb.t()).float() / self.temperature, dim=-1)

    def _targets(self, item_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Next-item target at every position: the input shifted by one, the label at the last real
        position, -1 elsewhere."""
        tgt = torch.full_like(item_ids, -1)
        tgt[:, :-1] = item_ids[:, 1:]
        lengths = (item_ids >= 0).sum(1)
        rows = torch.arange(item_ids.size(0), device=item_ids.device)
        ok = lengths > 0
        tgt[rows[ok], lengths[ok] - 1] = labels.view(-1)[ok].long()
        return tgt

    def model_step(
        self,
        model_input: SequentialModelInputData,
        label_data: Optional[SequentialModuleLabelData] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ids = self._item_ids(model_input)
        h = self.hidden_states(ids, model_input.mask)
        if label_data is None:
            return h, torch.zeros((), device=h.device)
        labels = list(label_data.labels.values())[0].to(ids.device)
        tgt = self._targets(ids, labels)
        sel = tgt >= 0
        lp = self.digit_log_probs(h[sel])  # (P, m, K)
        codes = (self.item_tokens[tgt[sel]] - 1) % self.codebook_size  # (P, m)
        nll = -lp.gather(-1, codes.unsqueeze(-1)).squeeze(-1)  # (P, m)
        loss = nll.mean()  # = mean over digits of the per-digit CE (RPG)
        if self._item_digit_weight > 0:
            w = self._item_digit_weight
            ce_item = -self.item_digit_log_probs(h[sel]).gather(-1, tgt[sel].unsqueeze(-1)).squeeze(-1)
            loss = ((nll.sum(-1) + w * ce_item) / (self.n_digit + w)).mean()
        if self.training and self.item_memory is not None and self._item_consistency_weight > 0:
            loss = loss + self._item_consistency_weight * self._consistency(ids, model_input.mask, sel, lp)
        return h, loss

    def _consistency(self, ids, mask, sel, lp_own) -> torch.Tensor:
        """KL(stopgrad(p_own) || p_nbr) per digit, mean over digits, mean over positions; p_nbr with
        every memory entry replaced by its (detached) neighbour average."""
        im = self.item_memory
        im.force_mode = "neighbor"
        try:
            h_nbr = self.hidden_states(ids, mask)
        finally:
            im.force_mode = None
        lp_nbr = self.digit_log_probs(h_nbr[sel])
        kl = F.kl_div(lp_nbr, lp_own.detach(), log_target=True, reduction="none").sum(-1)  # (P, m)
        return kl.mean()

    # -------------------------------------------------------------- inference
    def _last_states(self, model_input: SequentialModelInputData) -> torch.Tensor:
        ids = self._item_ids(model_input)
        h = self.hidden_states(ids, model_input.mask)
        last = ((ids >= 0).sum(1) - 1).clamp(min=0)
        return h[torch.arange(h.size(0), device=h.device), last]  # (B, d)

    def item_scores(self, h_last: torch.Tensor) -> torch.Tensor:
        """(B, d) -> (B, N): mean over digits of the log-prob of each item's code (RPG's score)."""
        lp = self.digit_log_probs(h_last)  # (B, m, K)
        codes = (self.item_tokens - 1) % self.codebook_size  # (N, m)
        s = torch.zeros(h_last.size(0), self.n_items, device=h_last.device)
        for i in range(self.n_digit):
            s = s + lp[:, i, codes[:, i]]
        if self._item_digit_weight > 0:
            w = self._item_digit_weight
            return (s + w * self.item_digit_log_probs(h_last)) / (self.n_digit + w)
        return s / self.n_digit

    @torch.no_grad()
    def generate(self, model_input: SequentialModelInputData, k: Optional[int] = None):
        s = self.item_scores(self._last_states(model_input))
        top = s.topk(int(k or self.top_k_for_generation), dim=-1)
        return top.indices.unsqueeze(-1), top.values.exp()  # (B, k, 1) item ids, (B, k)

    def per_row_target_log_prob(
        self, model_input: SequentialModelInputData, label_data: SequentialModuleLabelData
    ) -> torch.Tensor:
        """log p(label item) per row = sum over digits of log p(target code) at the last position
        (the per-row quantity Forget+Repair / NAU ascend / descend). Differentiable."""
        ids = self._item_ids(model_input)
        h = self.hidden_states(ids, model_input.mask)
        last = ((ids >= 0).sum(1) - 1).clamp(min=0)
        hl = h[torch.arange(h.size(0), device=h.device), last]
        lp = self.digit_log_probs(hl)  # (B, m, K)
        labels = list(label_data.labels.values())[0].to(ids.device).view(-1).long()
        codes = (self.item_tokens[labels] - 1) % self.codebook_size
        return lp.gather(-1, codes.unsqueeze(-1)).squeeze(-1).sum(-1)

    # ---------------------------------------------------------------- loops
    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        batch = batch[0] if isinstance(batch[0], (tuple, list)) else batch
        _, loss = self.model_step(batch[0], batch[1])
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True,
                 logger=True, sync_dist=True)
        return loss

    def eval_step(self, batch: Any, loss_to_aggregate: BaseAggregator) -> None:
        model_input, label_data = batch[0], batch[1]
        _, loss = self.model_step(model_input, label_data)
        generated_ids, scores = self.generate(model_input)
        uid = model_input.transformed_sequences.get("user_id")
        if uid is not None and torch.is_tensor(uid):
            uid = (uid[:, 0] if uid.ndim > 1 else uid).reshape(-1).long().to(scores.device)
        else:
            uid = None
        self.evaluator(
            marginal_probs=scores,
            generated_ids=generated_ids,
            labels=list(label_data.labels.values())[0].to(scores.device),
            user_ids=uid,
        )
        loss_to_aggregate(loss)

    def configure_optimizers(self) -> Dict[str, Any]:
        """AdamW (lr / weight decay from the optimizer config) with RPG's cosine schedule and linear
        warmup over total_steps optimizer steps (the official trainer: warmup 10k, cosine over
        epochs x steps per epoch)."""
        opt = self.optimizer(params=self.parameters())
        sch = get_scheduler("cosine", optimizer=opt, num_warmup_steps=self.warmup_steps,
                            num_training_steps=self.total_steps)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step", "frequency": 1}}
