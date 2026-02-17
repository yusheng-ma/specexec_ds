"""
SpecExec, version 4b
"""

import numpy as np
import torch
import logging
import math

from . import utils
from .spec_base import SpecBase
from .trees import TOKENS, POSITIONS, PARENTS, STATUS  # noqa: F401

logger = utils.get_logger()


class SpecExecBase(SpecBase):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def reset_engines(self, prefix_len, max_budget, max_new_tokens, **kwargs):
        super().reset_engines()
        safety_margin = 64  # account for warmup tokens and excess generation
        draft_max_len = prefix_len + max_new_tokens + max_budget + safety_margin + 256
        target_max_len = prefix_len + max_new_tokens + max_budget + safety_margin
        if hasattr(self, "tree"):
            self.tree.set_max_len(draft_max_len)
        else:
            self.draft_engine.set_max_len(draft_max_len)

        self.target_engine.set_max_len(target_max_len)
        logger.info(f"Max_len reset: {draft_max_len=}, {target_max_len=}")

    @torch.inference_mode()
    def grow_tree(self, max_budget, max_beam_len, max_n_beams=32, max_branch_width=16, min_log_prob=-10, decay_factor=0.95, **kwargs):
        """grows speculative tree
        Args:
            Engines, tokenizer,
            max_tokens (_type_): maximum tree size in tokens
            max_beam_length (_type_): number of growth iterations
            max_n_beams (int, optional): number of tokens considered at each iteration
            max_branch_width (int, optional): max number of children per branch.
            min_log_prob: limit for proba of added tokens. Defaults to -10.
        Returns:
            statistics and tree
        """

        logger.debug(f"=================  G R O W  {self.__class__.__name__}  ================================================== ")
        self.decay_factor_log = math.log(decay_factor)
        expected_ratios = []
        input_tokens_count = []  # for logging
        self.max_budget = max_budget
        pick_best = self.draft_engine.config.model_type in ["llama"]  # list models that support `cache_position` argument
        # TypeError: DeepseekV2ForCausalLM.forward() got an unexpected keyword argument 'cache_position'
        logger.debug(f"{self.draft_engine.config.model_type=}, {pick_best=}")

        # ===== DEEPSEEK-V2 WARMUP =====
        if (self.draft_engine.config.model_type == "deepseek_v2" 
            and self.draft_engine.kv_len_used == 0):
            prompt_ids = self.tree.tokens[:self.tree.prefix_len].unsqueeze(0)
            pos_ids = self.tree.positions[:self.tree.prefix_len].unsqueeze(0)
            L = self.tree.prefix_len
            
            # Build square causal mask [1, 1, L, L]
            attention_mask = torch.tril(torch.ones(L, L, dtype=torch.float16, device=self.device))
            attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)
            
            _ = self.draft_engine.forward(
                input_ids=prompt_ids,
                attention_mask=attention_mask,
                position_ids=pos_ids,
                cache_position=None,
            )
            logger.info(f"✅ DeepSeek-V2 warmup completed, kv_len_used={self.draft_engine.kv_len_used}")

        for next_position in range(self.tree.prefix_len, self.tree.prefix_len + max_beam_len):
            logger.debug(f"{next_position=} ----------------------- {self.tree.end=}")

            draft_logits, parent_indices, parent_scores, parent_positions = self.tree.process_candidates(lim=max_n_beams, pick_best=pick_best)

            # debug for DS
            logger.debug(f"draft_logits stats: min={draft_logits.min().item():.3f}, max={draft_logits.max().item():.3f}, "
                        f"has_nan={torch.isnan(draft_logits).any().item()}, has_inf={torch.isinf(draft_logits).any().item()}")
            logger.debug(f"{parent_scores=}, {parent_indices=}, {parent_positions=}")

            logger.debug(f"after process_candidates {draft_logits.shape=}, {self.tree.end=}")

            best_child_token_ids, best_child_positions, best_parent_idxs, cum_beam_scores = self.get_next_beams(
                draft_logits,
                parent_pos=parent_positions,
                parent_idxs=parent_indices,
                beam_scores=parent_scores,
                num_beams=max_budget,
                decay_factor_log=self.decay_factor_log,
                max_branch_width=max_branch_width,
            )

            input_tokens_count.append(best_child_token_ids.numel())

            if best_child_token_ids.shape[-1] == 0:  # no new beams
                logger.debug("no children offered")
                # break if no child generated (possibly due to min_log_prob too high for the budget)
                break
            # break if new tokens are not in top budget by log prob
            if self.tree.end - self.tree.prefix_len >= max_budget:
                lowest_tree_log_prob = self.tree.log_probs[self.tree.prefix_len : self.tree.end].topk(k=max_budget, dim=-1, sorted=False).values.min()
                best_new_log_prob = cum_beam_scores.max()
                if best_new_log_prob <= lowest_tree_log_prob:
                    logger.debug(f"early stop: pos {next_position}: best_new={best_new_log_prob:.2f} <= lowest_tree_prob={lowest_tree_log_prob:.2f}")
                    break
            self.tree.add(best_child_token_ids, best_child_positions, best_parent_idxs, cum_beam_scores, new_status=self.tree.CANDIDATE)

        if self.tree.end - self.tree.prefix_len > max_budget:
            logger.debug(f"Have to trim: Draft token count: {self.tree.end - self.tree.prefix_len} > max_budget {max_budget}")
            self.tree.trim_budget(budget=max_budget)

        stats = {
            "tree_w": np.unique(self.tree.positions.tolist(), return_counts=True)[1].max(),
            "tree_h": self.tree.positions.max().item() - self.tree.prefix_len + 1,
            "tree_size": self.tree.size - self.tree.prefix_len,  # tree size net of prefix len
            "input_len_0": sum(input_tokens_count),
            "draft_iters": next_position - self.tree.prefix_len + 1 if "next_position" in locals() else 0,
            "lowest_cum_log_prob": round(self.tree.log_probs[: self.tree.end].min().item(), 4),
        }
        logger.debug(f"input_tokens_count: {sum(input_tokens_count)}, {input_tokens_count}")
        logger.debug(
            f"tree layer sizes: {torch.unique(self.tree.positions[self.tree.prefix_len:], return_counts=True)[1].tolist()}"
        )  # Tree nodes counts by level
        logger.info(f"{stats}")

        return stats

    @torch.inference_mode()
    def validate_tree(self, temperature=1.0, top_p=1.0, **kwargs):
        """validation of the generated sequences with Target model"""
        logger.debug(f"=================  V A L I D A T E   {self.__class__.__name__}   ============================")

        target_token_map_bool = self.tree.status[: self.tree.end] >= self.tree.PROCESSED
        target_token_map_bool[: self.tree.prefix_len] = False
        target_token_idxs = torch.where(target_token_map_bool)[0]
        target_parent_idxs = self.tree.parents[: self.tree.end][target_token_map_bool]

        input_token_map_bool = target_token_map_bool.clone()
        input_token_map_bool[target_parent_idxs] = True
        if self.target_engine.kv_len_used == 0:
            input_token_map_bool[: self.tree.prefix_len] = True

        if self.tree.end > self.target_engine.max_len:
            logger.info(f"target_engine max_len expands from {self.target_engine.set_max_len} to {self.tree.end}")
            self.target_engine.set_max_len(self.tree.end)

        input_ids = self.tree.tokens[input_token_map_bool].unsqueeze(0)
        cache_position = torch.where(input_token_map_bool)[0]
        position_ids = self.tree.positions[input_token_map_bool].unsqueeze(0)

        logger.info(
            f"VAL | input_ids.shape={input_ids.shape}, "
            f"kv_len_used={self.target_engine.kv_len_used}, "
            f"prefix_len={self.tree.prefix_len}, tree_end={self.tree.end}, "
            f"cache_position={cache_position[:5].tolist()}...{cache_position[-5:].tolist() if len(cache_position)>5 else []}"
        )

        # Get target model type for conditional logic
        target_model_type = getattr(self.target_engine.config, "model_type", "").lower()
        
        if target_model_type == "deepseek_v2":
            # ===== DEEPSEEK-V2 SPECIFIC LOGIC =====
            num_tokens = input_ids.shape[1]
            total_len = self.target_engine.kv_len_used + num_tokens
            
            # Build attention mask: [1, 1, num_tokens, total_len]
            attention_mask = torch.zeros(
                1, 1, num_tokens, total_len,
                dtype=torch.float16,
                device=self.device
            )
            for i, pos in enumerate(self.tree.positions[input_token_map_bool]):
                attention_mask[0, 0, i, :pos + 1] = 1.0

            logger.debug(f"[Target DeepSeek-V2] input_ids.shape={input_ids.shape}, total_len={total_len}")
            logger.debug(f"input_ids=__{self.tokenizer.decode(input_ids.squeeze().tolist(), skip_special_tokens=False)}__")
            target_logits = self.target_engine.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache_position=None,  # Not supported
            )
            
        else:
            # ===== ORIGINAL LOGIC FOR OTHER MODELS =====
            amask_target = self.tree.amask[:, :, cache_position, : self.target_engine.max_len]
            logger.debug(f"[Target other model] input_ids.shape={input_ids.shape}")
            logger.debug(f"input_ids=__{self.tokenizer.decode(input_ids.squeeze().tolist(), skip_special_tokens=False)}__")
            target_logits = self.target_engine.forward(
                input_ids=input_ids,
                attention_mask=self.tree.invert_mask(amask_target, dtype=self.target_engine.model.dtype),
                position_ids=position_ids,
                cache_position=cache_position,
            )

        target_logits = target_logits.squeeze(0)

        # --- [NEW, NON-INTRUSIVE] Save validation-time artifacts for visualization (best-effort)
        try:
            # save logits and a softmax/proba snapshot for later mapping (CPU, detached)
            self._last_validate_target_logits = target_logits.detach().cpu() if isinstance(target_logits, torch.Tensor) else None
        except Exception:
            self._last_validate_target_logits = None

        try:
            # compute and save sampling proba if possible (use helper, but don't alter main flow)
            try:
                _tprobs = utils.get_sampling_probas(target_logits, temperature, top_p)
            except Exception:
                # fallback to plain softmax
                try:
                    _tprobs = torch.softmax(target_logits / max(temperature, 1e-12), dim=-1)
                except Exception:
                    _tprobs = None
            self._last_validate_tprobs = _tprobs.detach().cpu() if isinstance(_tprobs, torch.Tensor) else None
        except Exception:
            self._last_validate_tprobs = None

        try:
            # heuristic offset used elsewhere to map tree indices to logits rows
            num_unprocessed_tokens = self.tree.prefix_len - self.target_engine.kv_len_used
            logits_offset = self.tree.prefix_len - num_unprocessed_tokens
            self._last_validate_logits_offset = int(logits_offset) if logits_offset is not None else None
        except Exception:
            self._last_validate_logits_offset = None

        try:
            self._last_validate_cache_position = cache_position.detach().cpu().tolist() if isinstance(cache_position, torch.Tensor) else (list(cache_position) if isinstance(cache_position, (list, tuple)) else None)
        except Exception:
            self._last_validate_cache_position = None

        # --- end of non-intrusive saves ---

        all_target_token_choices, all_target_token_logprobs = self.sampler_from_logits(
            logits=target_logits, temperature=temperature, top_p=top_p
        )

        # Matching target and draft choices to find the longest accepted sequence
        interim_t = torch.ones_like(self.tree.tokens)
        interim_t[input_token_map_bool] = all_target_token_choices

        draft_token_choices = self.tree.tokens[target_token_map_bool]
        target_token_choices = interim_t[target_parent_idxs]
        accept_flags = draft_token_choices == target_token_choices
        accept_idxs = target_token_idxs[accept_flags]

        # ---------------------- Diagnostic logging patch ----------------------
        # Put this after computing `accept_flags`, `accept_idxs`, and before computing accepted_amask / best_sequence_index.
        try:
            # 1) Show mapping of input_token_map_bool -> cache_position -> all_target_token_choices
            try:
                # show mapping of cache_position -> target top choice
                cps = cache_position.tolist() if isinstance(cache_position, torch.Tensor) else list(cache_position)
            except Exception:
                cps = None

            # all_target_token_choices is returned from sampler_from_logits: shape [num_rows] or [num_rows,1] -> ensure 1D
            at_choices = all_target_token_choices.detach().cpu().tolist() if isinstance(all_target_token_choices, torch.Tensor) else list(all_target_token_choices)
            # sometimes it's (n,1) or (n,) normalize:
            if isinstance(at_choices, list) and any(isinstance(x, (list, tuple)) for x in at_choices):
                at_choices = [int(x[0]) for x in at_choices]

            # Draft choices (for tokens that were candidates)
            dt_choices = draft_token_choices.detach().cpu().tolist() if isinstance(draft_token_choices, torch.Tensor) else list(draft_token_choices)
            tgt_choices = target_token_choices.detach().cpu().tolist() if isinstance(target_token_choices, torch.Tensor) else list(target_token_choices)
            accept_flags_list = accept_flags.detach().cpu().tolist() if isinstance(accept_flags, torch.Tensor) else list(accept_flags)

            # print header
            logger.info("---- ACCEPTANCE DIAGNOSTICS ----")
            logger.info("cache_position sample (first 10): %s", cps[:10] if cps is not None else "N/A")
            logger.info("all_target_token_choices (len=%d): %s", len(at_choices), at_choices[:20])

            # print per-candidate mapping: index in target_token_idxs -> tree idx -> draft token -> target token -> accept_flag
            rows = []
            for i, tree_idx in enumerate(target_token_idxs.tolist()):
                tree_idx_int = int(tree_idx)
                draft_tok = int(self.tree.tokens[tree_idx_int].item()) if hasattr(self.tree.tokens[tree_idx_int], "item") else int(self.tree.tokens[tree_idx_int])
                tgt_tok = tgt_choices[i] if i < len(tgt_choices) else None
                flag = accept_flags_list[i] if i < len(accept_flags_list) else None
                # get human strings
                try:
                    draft_str = self.tokenizer.decode([draft_tok], skip_special_tokens=False)
                except Exception:
                    draft_str = repr(draft_tok)
                try:
                    tgt_str = self.tokenizer.decode([tgt_tok], skip_special_tokens=False) if tgt_tok is not None else "N/A"
                except Exception:
                    tgt_str = repr(tgt_tok)
                rows.append((i, tree_idx_int, draft_tok, draft_str, tgt_tok, tgt_str, flag))
            # log a handful
            for r in rows[:40]:
                logger.info("cand[%d] tree_idx=%d draft=%d(%s) target_choice=%s(%s) accept=%s", r[0], r[1], r[2], r[3], r[4], r[5], r[6])

            # 2) target probabilities: top choice prob and draft token prob in that row (if tprobs available)
            tprobs_saved = getattr(self, "_last_validate_tprobs", None)
            if tprobs_saved is not None:
                # tprobs_saved on CPU; convert to tensor if needed
                # we need to map tree indices -> logits row (use same heuristic as visualization)
                logger.info("Target-probs available: computing per-candidate target prob for draft token and top choice prob.")
                for i, tree_idx in enumerate(target_token_idxs.tolist()):
                    try:
                        parent_idx = int(self.tree.parents[tree_idx].item())
                        offset = getattr(self, "_last_validate_logits_offset", None)
                        if offset is not None:
                            row = int(parent_idx - offset)
                        else:
                            pos = int(self.tree.positions[tree_idx].item())
                            kv_used = getattr(self.target_engine, "kv_len_used", 0) or 0
                            row = int(pos - (self.tree.prefix_len - kv_used))
                        if 0 <= row < tprobs_saved.shape[0]:
                            tgt_choice_id = at_choices[row] if row < len(at_choices) else None
                            # top choice prob
                            top_choice_id = int(torch.tensor(at_choices[row]).item()) if row < len(at_choices) else None
                            top_prob = float(tprobs_saved[row, top_choice_id].item()) if (top_choice_id is not None and 0 <= top_choice_id < tprobs_saved.shape[1]) else None
                            # prob of draft token
                            draft_tok = int(self.tree.tokens[tree_idx].item())
                            draft_prob = float(tprobs_saved[row, draft_tok].item()) if 0 <= draft_tok < tprobs_saved.shape[1] else None
                            logger.info("row=%d tree_idx=%d top_id=%s top_prob=%.5f draft_id=%d draft_prob=%s", row, tree_idx, top_choice_id, top_prob if top_prob is not None else float('nan'), draft_tok, f"{draft_prob:.5f}" if draft_prob is not None else "N/A")
                        else:
                            logger.info("row=%s out of range for tprobs shape %s", row, tprobs_saved.shape)
                    except Exception:
                        logger.exception("error computing target probs for cand at tree_idx=%s", tree_idx)

            # 3) Mask summaries and sequence selection diagnostics
            try:
                logger.info("accepted_amask shape=%s, mask_row_sums (first 20)=%s", accepted_amask.shape if 'accepted_amask' in locals() else "N/A", (mask_row_sums[:20].tolist() if 'mask_row_sums' in locals() else "N/A"))
                logger.info("seq_lengths (first 20)=%s", (seq_lengths[:20].tolist() if 'seq_lengths' in locals() else "N/A"))
                logger.info("best_sequence_index=%s", (best_sequence_index.item() if hasattr(best_sequence_index, 'item') else str(best_sequence_index)))
                # best_sequence_mask
                try:
                    logger.info("best_sequence_mask sum=%d, indices accepted in final seq=%s", int(best_sequence_mask.sum().item()), (torch.where(best_sequence_mask)[0][:50].tolist() if best_sequence_mask is not None else "N/A"))
                except Exception:
                    pass
            except Exception:
                logger.exception("error printing mask diagnostics")
            logger.info("---- END ACCEPTANCE DIAGNOSTICS ----")
        except Exception:
            logger.exception("acceptance diagnostics logging failed")
        # ---------------------- end patch ----------------------

        accept_mask = torch.zeros(self.tree.end, device=self.device)
        accept_mask[: self.tree.prefix_len] = 1
        accept_mask[accept_idxs] = 1
        
        # Use tree's amask for legacy models, but for DeepSeek-V2 we don't need it for acceptance logic
        if target_model_type != "deepseek_v2":
            amask_target = self.tree.amask[:, :, cache_position, : self.target_engine.max_len]  # clipping to target max_len
            accepted_amask = amask_target[0, 0, :, : self.tree.end] * accept_mask
            mask_row_sums = amask_target[0, 0, :, : self.tree.end].sum(axis=1)
        else:
            # For DeepSeek-V2, create a simple causal mask for acceptance logic
            seq_len = self.tree.end
            causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=self.device))
            accepted_amask = causal_mask * accept_mask
            mask_row_sums = causal_mask.sum(axis=1)

        seq_lengths = accepted_amask.sum(axis=1)
        best_sequence_index = (mask_row_sums * (mask_row_sums == seq_lengths)).argmax()
        
        if target_model_type != "deepseek_v2":
            best_sequence_mask = amask_target[0, 0, best_sequence_index, : self.tree.end].to(torch.bool)
        else:
            best_sequence_mask = (torch.arange(self.tree.end, device=self.device) <= best_sequence_index)

        fresh_token_idxs = torch.where(best_sequence_mask[self.tree.prefix_len :])[0] + self.tree.prefix_len
        fresh_token_ids = self.tree.tokens[fresh_token_idxs].tolist()

        # (prepare visualization maps — non-intrusive, purely for display; do this before committing/reset)
        try:
            import math

            accepted_idxs_list = fresh_token_idxs.tolist() if isinstance(fresh_token_idxs, torch.Tensor) else list(fresh_token_idxs)
            accepted_mask_local = best_sequence_mask.clone().to(torch.bool) if isinstance(best_sequence_mask, torch.Tensor) else None

            # draft token-level prob: token_lp = cum(idx) - cum(parent)
            draft_prob_map = {}
            try:
                for idx in accepted_idxs_list:
                    try:
                        parent = int(self.tree.parents[idx].item()) if hasattr(self.tree.parents[idx], "item") else int(self.tree.parents[idx])
                        cum = float(self.tree.log_probs[idx].item())
                        parent_cum = float(self.tree.log_probs[parent].item()) if parent >= 0 else 0.0
                        token_lp = cum - parent_cum
                        draft_prob_map[idx] = float(math.exp(token_lp))
                    except Exception:
                        draft_prob_map[idx] = None
            except Exception:
                draft_prob_map = {}

            # target mapping using saved snapshot (best-effort)
            target_prob_map = {}
            tprobs_saved = getattr(self, "_last_validate_tprobs", None)
            offset_saved = getattr(self, "_last_validate_logits_offset", None)
            if tprobs_saved is not None:
                for idx in accepted_idxs_list:
                    try:
                        parent_idx = int(self.tree.parents[idx].item()) if hasattr(self.tree.parents[idx], "item") else int(self.tree.parents[idx])
                        if offset_saved is not None:
                            row = parent_idx - offset_saved
                        else:
                            pos = int(self.tree.positions[idx].item())
                            row = pos - (self.tree.prefix_len - (self.target_engine.kv_len_used or 0))
                        row = int(row)
                        tokid = int(self.tree.tokens[idx].item())
                        if 0 <= row < tprobs_saved.shape[0]:
                            target_prob_map[idx] = float(tprobs_saved[row, tokid].item())
                        else:
                            target_prob_map[idx] = None
                    except Exception:
                        target_prob_map[idx] = None
            else:
                target_prob_map = {}

            # call visualize if requested (non-intrusive)
            if kwargs.get("visualize_draft", False):
                try:
                    self.visualize_draft_tree(
                        max_lines=kwargs.get("visualize_max_tokens", 200),
                        indent_step=kwargs.get("visualize_indent_step", 4),
                        only_draft=kwargs.get("visualize_only_draft", True),
                        show_threshold=kwargs.get("visualize_show_threshold", True),
                        budget=kwargs.get("visualize_budget", kwargs.get("max_budget", None)),
                        accepted_idxs=accepted_idxs_list,
                        accepted_mask=accepted_mask_local,
                        draft_prob_map=draft_prob_map,
                        target_prob_map=target_prob_map,
                    )
                except Exception:
                    logger.exception("visualize_draft_tree (pre-reset) failed")
        except Exception:
            logger.exception("prepare visualization maps failed")

        last_accepted_token_position = fresh_token_idxs[-1] if fresh_token_idxs.numel() else self.tree.prefix_len - 1
        self.tree.reset_to_sequence(best_sequence_mask, target_engine=self.target_engine)

        extra_token_id = interim_t[last_accepted_token_position]
        self.tree.add(
            token_ids=extra_token_id,
            positions=self.tree.positions[self.tree.size - 1] + 1,
            parent_idxs=torch.tensor([self.tree.size - 1], device=self.device),
            log_probs=torch.tensor(0.0, device=self.device),
            new_status=self.tree.CANDIDATE,
        )
        self.tree.prefix_len = self.tree.end
        self.tree.data[STATUS, : self.tree.prefix_len - 1] = self.tree.PROMPT

        fresh_token_ids.append(extra_token_id.item())

        if logger.level <= logging.INFO:
            logger.info(f"Accepted tokens: {len(fresh_token_ids)} | '{self.tokenizer.decode(fresh_token_ids)}'")

        stats = {
            "input_len_1": input_ids.shape[-1],
            "cache_len_1": self.target_engine.kv_len_used,
            "accepted_tokens": len(fresh_token_ids),
        }
        return stats, fresh_token_ids

    @staticmethod
    @torch.inference_mode()
    def sampler_from_logits(logits, temperature=1.0, top_p=0.9, min_tokens_to_keep=1):
        """
        Performs token sampling from logits using top-p (nucleus) sampling or deterministic selection.
        Args:
            logits (torch.Tensor): Logits from a language model.
            temperature (float): Adjusts distribution sharpness (higher = more random);  0 for greedy.
            top_p (float): Cumulative probability threshold for top-p sampling.
            min_tokens_to_keep (int): Minimum tokens to keep regardless of top_p.
        Returns: Tuple[torch.Tensor, torch.Tensor]: Indices and log probabilities of selected tokens.
        """

        # --- [ADDED] Diagnostic info logging (non-intrusive) ---
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            logger.info(
                f"⚠️ Logits contain NaN/Inf | min={logits.min().item():.3f}, max={logits.max().item():.3f}"
            )

        if temperature > 0:
            if temperature != 1:
                scores = logits / temperature
            else:
                scores = logits

            if top_p != 1.0:
                sorted_logits, sorted_indices = torch.sort(scores, descending=True)
                cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                sorted_indices_to_remove = cumulative_probs <= (1 - top_p)
                sorted_indices_to_remove[..., -min_tokens_to_keep:] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                scores.masked_fill_(indices_to_remove, -float("inf"))

            probs = torch.softmax(scores, dim=-1)

            # --- [ADDED] Safety check before multinomial ---
            if (probs < 0).any() or torch.isnan(probs).any() or torch.isinf(probs).any() or (probs.sum(dim=-1) == 0).any():
                logger.info(
                    f"⚠️ Invalid probs | min={probs.min().item():.6f}, max={probs.max().item():.6f}, "
                    f"has_neg={(probs < 0).any().item()}, has_nan={torch.isnan(probs).any().item()}, "
                    f"zero_row={(probs.sum(dim=-1) == 0).any().item()}"
                )

            _ = torch.multinomial(probs, 1)[:, 0]  # warmup
            selection = torch.multinomial(probs, 1)[:, 0]

            logprobs = torch.log_softmax(scores, dim=-1)
            logprobs = torch.index_select(logprobs, 1, selection).diag()

        else:
            selection = torch.argmax(logits, dim=-1)
            logprobs = torch.zeros_like(selection)

        return selection.to(logits.device), logprobs.to(logits.device)

    @torch.inference_mode()
    def get_next_beams(self, logits, parent_pos, parent_idxs, beam_scores, num_beams=None, min_log_prob=None, decay_factor_log=0, max_branch_width=4, **kwargs):
        """
        produces up to num_beams top beams by cumulative log_prob
        with log_prob >= min_log_prob limit
        decay_factor_log - accounts for uncertainty in acceptance of the draft tokens
        """

        logprobs = torch.log_softmax(logits, dim=-1)  # shape: [n_beams, voc_size]
        logprobs_k = logprobs.topk(k=max_branch_width, dim=-1, sorted=False)
        leaves_ids = logprobs_k.indices
        leaves_p = logprobs_k.values

        flat_incoming_probs = (beam_scores.unsqueeze(-1) + decay_factor_log + leaves_p).flatten()
        flat_incoming_ids = leaves_ids.flatten()
        sorted_incoming_probs = flat_incoming_probs.sort(descending=True)
        flat_sorted_log_probs = sorted_incoming_probs.values
        flat_sorted_indices = sorted_incoming_probs.indices

        joint_probs = torch.concat(
            [self.tree.log_probs[self.tree.prefix_len : self.tree.end], flat_sorted_log_probs]
        )  # existing + new probs, for finding threshold

        if joint_probs.shape[-1] > num_beams or joint_probs.shape[-1] + (self.tree.end - self.tree.prefix_len) > self.tree.max_len:
            min_joint_prob = joint_probs.topk(k=num_beams, sorted=False, dim=-1).values.min()

            flat_best_mask = torch.where(flat_sorted_log_probs >= min_joint_prob)[0]
            flat_best_probs = flat_sorted_log_probs[flat_best_mask]
            flat_best_indices = flat_sorted_indices[flat_best_mask]
            best_child_token_ids = flat_incoming_ids[flat_best_indices]

            if flat_best_indices.shape[-1] + self.tree.end > self.tree.max_len:
                logger.debug(f"get_next_beams: trimming draft from {self.tree.end - self.tree.prefix_len} to {self.max_budget=} tokens; {self.tree.end}")
                interim_idx = self.tree.trim_budget(min_log_prob=min_joint_prob)
                parent_idxs = interim_idx[parent_idxs]
        else:
            flat_best_probs = flat_sorted_log_probs
            flat_best_indices = flat_sorted_indices
            best_child_token_ids = flat_incoming_ids[flat_sorted_indices]

        best_hypo_ids = flat_best_indices // max_branch_width

        best_parent_idxs = parent_idxs[best_hypo_ids]
        best_child_pos = parent_pos[best_hypo_ids] + 1

        logger.debug(f"[get_next_beams] logits shape: {logits.shape}")
        logger.debug(f"beam_scores: {beam_scores}")
        logger.debug(f"leaves_p min/max: {leaves_p.min().item():.3f} ~ {leaves_p.max().item():.3f}")
        logger.debug(f"flat_incoming_probs top5: {flat_incoming_probs.topk(5).values}")
        logger.debug(f"joint_probs length: {joint_probs.shape[0]}, num_beams: {num_beams}")
        if joint_probs.shape[0] > num_beams:
            logger.debug(f"min_joint_prob: {min_joint_prob:.3f}")

        return best_child_token_ids, best_child_pos, best_parent_idxs, flat_best_probs


class SpecExecBeams(SpecExecBase):
    @torch.inference_mode()
    def grow_tree(self, max_n_beams, max_beam_len, min_log_prob=None, **kwargs):

        logger.debug(f"=================  G R O W  {self.__class__.__name__}  ==================================================")

        input_tokens_count = []  # for logging
        n_beams = 1

        for next_position in range(self.tree.prefix_len, self.tree.prefix_len + max_beam_len):
            draft_logits, parent_indices, parent_scores, parent_positions = self.tree.process_candidates(lim=None)

            best_child_token_ids, best_child_positions, best_parent_idxs, cum_beam_scores = self.get_next_beams(
                draft_logits,
                parent_pos=parent_positions,
                parent_idxs=parent_indices,
                beam_scores=parent_scores,
                num_beams=max_n_beams,
                min_log_prob=min_log_prob,
            )

            n_beams = best_child_token_ids.shape[-1]
            input_tokens_count.append(best_child_token_ids.numel())

            if n_beams == 0:
                logging.debug(f"beams exhausted after {next_position - self.tree.prefix_len} steps")
                break

            self.tree.add(best_child_token_ids, best_child_positions, best_parent_idxs, cum_beam_scores, new_status=self.tree.CANDIDATE)

        logger.debug(f"generated: n_beams={n_beams}, n_tokens={self.tree.size - self.tree.prefix_len}")

        stats = {
            "tree_w": np.unique(self.tree.positions.tolist(), return_counts=True)[1].max(),
            "tree_h": self.tree.positions.max().item() - self.tree.prefix_len + 1,
            "tree_size": self.tree.size - self.tree.prefix_len,  # tree size net of prefix len
            "input_len_0": sum(input_tokens_count),
            "draft_iters": next_position - self.tree.prefix_len + 1 if "next_position" in locals() else 0,
            "lowest_cum_log_prob": round(self.tree.log_probs[: self.tree.end].min().item(), 4),
        }
        return stats

    @torch.inference_mode()
    def get_next_beams(self, logits, parent_pos, parent_idxs, beam_scores, num_beams=None, min_log_prob=None, **kwargs):
        """
        produces up to num_beams top beams by cumulative log_prob
        with log_prob >= min_log_prob limit
        """
        logprobs = torch.log_softmax(logits, dim=-1)  # shape: [n_beams, voc_size]

        flat_log_probs = (beam_scores.unsqueeze(-1) + logprobs).flatten()
        flat_best = flat_log_probs.topk(k=num_beams, largest=True)

        if min_log_prob is not None:
            flat_best_mask = torch.where(flat_best.values > min_log_prob)[0]
            flat_best_values = flat_best.values[flat_best_mask]
            flat_best_indices = flat_best.indices[flat_best_mask]
        else:
            flat_best_values = flat_best.values
            flat_best_indices = flat_best.indices

        best_hypo_ids = flat_best_indices // self.tokenizer.vocab_size
        best_child_token_ids = flat_best_indices % self.tokenizer.vocab_size

        best_parent_idxs = parent_idxs[best_hypo_ids]
        best_child_pos = parent_pos[best_hypo_ids] + 1

        return best_child_token_ids, best_child_pos, best_parent_idxs, flat_best_values
