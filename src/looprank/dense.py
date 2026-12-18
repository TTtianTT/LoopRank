"""Dense reference (Stage 6): a non-looped Transformer cut into T equal blocks, exposed with the OuroLoop interface
(prepare / entry / body(x, ctx, t) / readout, T, d) so run_policy / evaluate work unchanged.

h_0 = token embedding, h_t = output of block t (residual stream, NOT normalised: Qwen applies its final RMSNorm only
before the head), readout(h) = lm_head(norm(h)). Unlike Ouro, block t has its own weights (time-dependent F), so
"static-only" (= rank-0 bottleneck) means: blocks 2..T-1 are fed b = h_1 and only block T's output is read, i.e.
the result of blocks 1 and T on h_1 — a "skip blocks 2..T-1" control, not a repeated-computation control.
"""
from __future__ import annotations

import torch


class DenseBlocks:
    def __init__(self, model, T: int = 4):
        self.model = model
        self.core = model.model
        self.lm_head = model.lm_head
        n = int(model.config.num_hidden_layers)
        assert n % T == 0, (n, T)
        self.T = T
        self.per = n // T
        self.L = n
        self.d = int(model.config.hidden_size)
        self.dtype = next(model.parameters()).dtype
        self.device = next(model.parameters()).device

    def prepare(self, input_ids, attention_mask):
        from transformers.masking_utils import create_causal_mask

        core = self.core
        ids = input_ids.to(self.device)
        am = attention_mask.to(self.device)
        h0 = core.embed_tokens(ids)
        cache_position = torch.arange(h0.shape[1], device=h0.device)
        position_ids = cache_position.unsqueeze(0)
        mask = create_causal_mask(config=core.config, input_embeds=h0, attention_mask=am,
                                  cache_position=cache_position, past_key_values=None, position_ids=position_ids)
        pe = core.rotary_emb(h0, position_ids)
        return {"h0": h0, "mask": mask, "position_ids": position_ids, "cache_position": cache_position, "pe": pe,
                "attention_mask": am}

    def entry(self, ctx):
        return ctx["h0"]

    def body(self, x, ctx, t: int):
        h = x
        for layer in self.core.layers[(t - 1) * self.per: t * self.per]:
            out = layer(h, attention_mask=ctx["mask"], position_ids=ctx["position_ids"], past_key_value=None,
                        use_cache=False, cache_position=ctx["cache_position"], position_embeddings=ctx["pe"])
            h = out[0] if isinstance(out, tuple) else out
        return h

    def readout(self, h):
        return self.lm_head(self.core.norm(h))
