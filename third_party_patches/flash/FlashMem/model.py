"""FlashMem: official FLASH (genrec/models/Flash) + our regularized explicit item memory.

One learned row v_i in R^r per item (r = mem_dim) and an adapter A: r -> n_embd; A v_i is added to the
aggregated item input embedding (after concat -> Linear, before the GPT-2 backbone). Training-time
regularizers (as in our TIGER item memory, arm im_rnd): per history item, w.p. mem_p_drop the row is
replaced by a learned null vector, w.p. mem_p_nbr by the detached average of k ~ U{1..mem_max_k} rows
of random other items (fixed per item). At evaluation each item reads its own row; padding (id 0)
contributes zero. Everything else (codebook dropout, alignment loss on the aggregated embedding without the
memory, heads, generation) is FLASH's unchanged: forward() is FLASH's forward with only the memory term
inserted before the backbone.

Item digit (mem_item_weight = w > 0): the explicit item embedding also acts as one more unordered code on
the output side: an extra ResBlock head, cosine logits against every item's clean row through the
adapter, divided by a learned temperature (initialised like FLASH's), softmax over all items. Loss =
(m * FLASH's per-head mean CE + w * item CE) / (m + w); item score = FLASH's sum of per-head log-probs
+ w * the item log-prob. mem_input = false drops the input term (output side only).
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from genrec.models.Flash.model import Flash, ResBlock


class FlashMem(Flash):
    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        n_items = int(dataset.n_items)          # includes the padding id 0
        r = int(config.get('mem_dim', 128))
        self.mem_p_drop = float(config.get('mem_p_drop', 0.1))
        self.mem_p_nbr = float(config.get('mem_p_nbr', 0.2))
        k = int(config.get('mem_max_k', 4))
        self.mem_values = nn.Embedding(n_items, r)
        nn.init.normal_(self.mem_values.weight, std=float(config.get('mem_init_std', 0.02)))
        self.mem_null = nn.Parameter(torch.zeros(r))
        self.mem_adapter = nn.Linear(r, config['n_embd'])
        g = torch.Generator().manual_seed(int(config.get('rand_seed', 0)))
        self.register_buffer('mem_nbr', torch.randint(1, n_items, (n_items, k), generator=g), persistent=False)
        self.mem_input = bool(config.get('mem_input', True))
        self.mem_item_weight = float(config.get('mem_item_weight', 0.0))
        if not self.mem_input and self.mem_item_weight <= 0:
            raise ValueError('mem_input=false needs mem_item_weight > 0')
        if self.mem_item_weight > 0:
            self.mem_item_head = ResBlock(config['n_embd'])
            self.mem_item_log_temp = nn.Parameter(torch.tensor(float(np.log(float(config['temperature'])))))

    def _item_digit_log_probs(self, h: torch.Tensor) -> torch.Tensor:
        """(P, d) backbone states -> (P, N-1) log-softmax over items 1..N-1 of the item digit."""
        emb = F.normalize(self.mem_adapter(self.mem_values.weight[1:]), dim=-1)
        st = F.normalize(self.mem_item_head(h), dim=-1)
        return F.log_softmax((st @ emb.t()).float() / self.mem_item_log_temp.exp(), dim=-1)

    def _memory_term(self, ids: torch.Tensor) -> torch.Tensor:
        v = self.mem_values(ids)                                   # (B, L, r)
        if self.training and (self.mem_p_drop > 0 or self.mem_p_nbr > 0):
            u = torch.rand(ids.shape, device=ids.device).unsqueeze(-1)
            if self.mem_p_nbr > 0:
                kmax = self.mem_nbr.size(1)
                k = torch.randint(1, kmax + 1, ids.shape, device=ids.device)
                keep = (torch.arange(kmax, device=ids.device) < k.unsqueeze(-1)).float()
                nb = self.mem_values(self.mem_nbr[ids]).detach()  # (B, L, K, r)
                mix = (nb * keep.unsqueeze(-1)).sum(-2) / keep.sum(-1, keepdim=True)
                v = torch.where(u < self.mem_p_drop + self.mem_p_nbr, mix, v)
            if self.mem_p_drop > 0:
                v = torch.where(u < self.mem_p_drop, self.mem_null.to(v.dtype).expand_as(v), v)
        return self.mem_adapter(v) * (ids > 0).unsqueeze(-1).to(v.dtype)

    def forward(self, batch: dict, return_loss=True):
        # Encode: token set → codebook dropout → concat → Linear → item embedding
        input_tokens = self.item_id2tokens[batch['input_ids']]       # (B, L, n_digit)
        token_embs = self.gpt2.wte(input_tokens)                     # (B, L, n_digit, n_embd)
        B, L, m, d = token_embs.shape


        if self.training and self.codebook_dropout > 0.0:
            # (B, L, n_digit) mask — each token position independently dropped
            keep_mask = (torch.rand(B, L, m, device=token_embs.device)
                         > self.codebook_dropout).float()

            min_keep = max(m // 2, 1)
            too_few = keep_mask.sum(dim=-1) < min_keep  # (B, L)
            if too_few.any():
                flat_mask = keep_mask.view(-1, m)
                flat_too_few = too_few.view(-1)
                n_fix = int(flat_too_few.sum().item())
                # Random per-row permutations, take first min_keep indices
                rand_keys = torch.rand(n_fix, m, device=token_embs.device)
                fix_indices = rand_keys.argsort(dim=-1)[:, :min_keep]
                new_rows = torch.zeros(n_fix, m, device=token_embs.device)
                new_rows.scatter_(1, fix_indices, 1.0)
                flat_mask[flat_too_few] = new_rows

            scale = m / keep_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            token_embs = token_embs * keep_mask.unsqueeze(-1) * scale.unsqueeze(-1)

        # Aggregate codebook embeddings: concat → Linear → (B, L, n_embd)
        input_embs = self.token_aggregator(token_embs.view(B, L, m * d))

        # FlashMem: add the regularized item memory term (alignment below stays on input_embs)
        mem_embs = self._memory_term(batch['input_ids']) if self.mem_input else 0.0

        # GPT-2 forward
        outputs = self.gpt2(
            inputs_embeds=input_embs + mem_embs,
            attention_mask=batch['attention_mask'],
        )

        # Parallel prediction heads
        final_states = [self.pred_heads[i](outputs.last_hidden_state).unsqueeze(-2)
                        for i in range(self.n_pred_head)]
        final_states = torch.cat(final_states, dim=-2)  # (B, L, n_heads, n_embd)
        outputs.final_states = final_states

        if return_loss:
            assert 'labels' in batch

            # --- Fixed-position CE Recommendation Loss ---
            rec_loss = self._fixed_position_ce_loss(final_states, batch['labels'])
            lab = batch['labels'].view(-1)
            sel = lab != -100
            if self.mem_item_weight > 0 and sel.any():
                w, m = self.mem_item_weight, self.n_pred_head
                h = outputs.last_hidden_state.reshape(-1, outputs.last_hidden_state.size(-1))[sel]
                ce_item = F.nll_loss(self._item_digit_log_probs(h), lab[sel] - 1)
                rec_loss = (m * rec_loss + w * ce_item) / (m + w)
            total_loss = rec_loss

            # --- Alignment Loss: align input_embs (pre-GPT-2) with LLM text embeddings ---
            if self.align_weight > 0.0:
                align_input = self._compute_alignment_loss(
                    batch['input_ids'], batch['attention_mask'],
                    input_embs, self.text_projector,
                )
                total_loss = total_loss + self.align_weight * align_input

            # --- L2 Regularization on codebook embeddings ---
            if self.codebook_l2_weight > 0.0:
                # Penalize large codebook embedding norms (exclude PAD and EOS)
                codebook_embs = self.gpt2.wte.weight[1:-1]  # (n_codebook * codebook_size, n_embd)
                l2_loss = codebook_embs.pow(2).sum() / codebook_embs.shape[0]
                total_loss = total_loss + self.codebook_l2_weight * l2_loss

            outputs.loss = total_loss
        return outputs


    def generate(self, batch, n_return_sequences=1):
        """FLASH's generate (sum of per-head log-probs over all items) + w * the item digit's log-prob."""
        if self.mem_item_weight <= 0:
            return super().generate(batch, n_return_sequences)
        outputs = self.forward(batch, return_loss=False)
        idx = (batch['seq_lens'] - 1).view(-1, 1, 1)
        h_last = outputs.last_hidden_state.gather(1, idx.expand(-1, 1, self.config['n_embd'])).squeeze(1)
        states = outputs.final_states.gather(
            dim=1, index=idx.view(-1, 1, 1, 1).expand(-1, 1, self.n_pred_head, self.config['n_embd']))
        states = F.normalize(states, dim=-1)
        token_emb = F.normalize(self.gpt2.wte.weight[1:-1], dim=-1)
        temps = self.log_temperature.exp()
        if not self.per_head_temperature:
            temps = temps.expand(self.n_pred_head)
        token_embs = torch.chunk(token_emb, self.n_pred_head, dim=0)
        token_logits = torch.cat([F.log_softmax(states[:, 0, i, :] @ token_embs[i].T / temps[i], dim=-1)
                                  for i in range(self.n_pred_head)], dim=-1)
        item_logits = torch.gather(
            token_logits.unsqueeze(-2).expand(-1, self.dataset.n_items - 1, -1), -1,
            (self.item_id2tokens[1:, :] - 1).unsqueeze(0).expand(token_logits.shape[0], -1, -1)).sum(-1)
        item_logits = item_logits + self.mem_item_weight * self._item_digit_log_probs(h_last)
        preds = item_logits.topk(n_return_sequences, dim=-1).indices + 1
        return preds.unsqueeze(-1)
