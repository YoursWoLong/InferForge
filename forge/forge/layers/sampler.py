from __future__ import annotations

import torch
import torch.nn as nn


class Sampler(nn.Module):
    @torch.inference_mode()
    def forward(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor | None = None,
        top_ps: torch.Tensor | None = None,
        repetition_penalties: torch.Tensor | None = None,
        token_ids: list[list[int]] | None = None,
        seeds: list[int | None] | None = None,
    ) -> torch.Tensor:
        logits = logits.float()

        if (
            repetition_penalties is not None
            and token_ids is not None
            and (repetition_penalties - 1.0).abs().max().item() > 1e-6
        ):
            logits = self._apply_repetition_penalty(
                logits, token_ids, repetition_penalties.to(logits.device)
            )

        temperatures = temperatures.to(logits.device).clamp(min=0.0)
        greedy = temperatures <= 0
        safe_t = temperatures.clone()
        safe_t[greedy] = 1.0
        scaled = logits / safe_t.unsqueeze(-1)

        if top_ks is not None:
            scaled = self._apply_top_k(scaled, top_ks.to(logits.device))
        if top_ps is not None:
            scaled = self._apply_top_p(scaled, top_ps.to(logits.device))

        sample = self._sample(scaled, seeds, logits.device)
        if greedy.any():
            argmax = logits.argmax(dim=-1)
            sample = torch.where(greedy, argmax, sample)
        return sample

    @staticmethod
    def _apply_repetition_penalty(
        logits: torch.Tensor,
        token_ids: list[list[int]],
        penalties: torch.Tensor,
    ) -> torch.Tensor:
        out = logits
        for i, (ids, penalty) in enumerate(zip(token_ids, penalties.tolist())):
            p = float(penalty)
            if abs(p - 1.0) < 1e-6 or not ids:
                continue
            uniq = torch.tensor(list(set(ids)), dtype=torch.long, device=logits.device)
            vals = out[i].index_select(0, uniq)
            out[i].index_copy_(0, uniq, torch.where(vals > 0, vals / p, vals * p))
        return out

    @staticmethod
    def _apply_top_k(logits: torch.Tensor, top_ks: torch.Tensor) -> torch.Tensor:
        vocab = logits.size(-1)
        ks = [int(k) for k in top_ks.tolist()]
        if all(k <= 0 or k >= vocab for k in ks):
            return logits
        if len(set(ks)) == 1:
            k = ks[0]
            if k <= 0 or k >= vocab:
                return logits
            thresh, indices = torch.topk(logits, k, dim=-1)
            out = torch.full_like(logits, float("-inf"))
            return out.scatter_(-1, indices, thresh)

        out = logits.clone()
        for i, k in enumerate(ks):
            if k <= 0 or k >= vocab:
                continue
            thresh, _ = torch.topk(out[i], k)
            out[i] = out[i].masked_fill(out[i] < thresh[-1], float("-inf"))
        return out

    @staticmethod
    def _apply_top_p(logits: torch.Tensor, top_ps: torch.Tensor) -> torch.Tensor:
        if (top_ps >= 1.0 - 1e-6).all():
            return logits
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)

        mask = cum > top_ps.unsqueeze(-1)
        mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        out = torch.empty_like(logits).scatter_(-1, sorted_idx, sorted_logits)

        keep = (top_ps >= 1.0 - 1e-6).unsqueeze(-1)
        return torch.where(keep, logits, out)

    @staticmethod
    def _sample(
        scaled: torch.Tensor,
        seeds: list[int | None] | None,
        device: torch.device,
    ) -> torch.Tensor:
        probs = torch.softmax(scaled, dim=-1)
        if seeds is None or all(s is None for s in seeds):
            return torch.multinomial(probs, num_samples=1).squeeze(-1)


        uniq = {s for s in seeds if s is not None}
        if len(uniq) == 1 and all(s is not None for s in seeds):
            gen = torch.Generator(device=device)
            gen.manual_seed(next(iter(uniq)))
            return torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)

        out = torch.empty(probs.size(0), dtype=torch.long, device=device)
        for i, seed in enumerate(seeds):
            if seed is None:
                out[i] = torch.multinomial(probs[i], num_samples=1)
            else:
                gen = torch.Generator(device=device)
                gen.manual_seed(int(seed))
                out[i] = torch.multinomial(probs[i], num_samples=1, generator=gen)
        return out
