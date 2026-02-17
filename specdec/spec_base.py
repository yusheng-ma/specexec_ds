"""
Base class for SpecInfer, SpecExec and whatever comes next
"""

from abc import ABC, abstractmethod

import numpy as np
import torch

from .trees import Tree
from . import utils

if "logger" not in globals():
    logger = utils.get_logger()


class SpecBase(ABC):
    def __init__(self, draft_engine, target_engine, tokenizer):
        self.draft_engine = draft_engine
        self.target_engine = target_engine
        self.tokenizer = tokenizer
        self.device = self.draft_engine.device

    def generate(self, *args, **kwargs):
        """wrapper around generator"""
        for _ in self.generate_and_yield(*args, **kwargs):
            pass
        return self.prefix_tokens

    @torch.inference_mode()
    def generate_and_yield(
        self,
        prompt,
        max_new_tokens,
        seed=None,
        verbose_output=False,
        **kwargs,
    ):
        if kwargs:
            logger.debug(f"Found unused {kwargs=}")

        self.prefix_tokens = self.tokenizer.encode(prompt)
        self.original_num_tokens = len(self.prefix_tokens)

        logger.info(f"{self.__class__.__name__} starting generation.")
        logger.debug(f"Prompt: '{prompt}'")

        self.history = []
        self.log = []
        self.summary = {
            **kwargs,
            "draft_model_name": self.draft_engine.config._name_or_path,
            "target_model_name": self.target_engine.config._name_or_path,
            "prompt_len": len(self.prefix_tokens),
            "prompt_text": prompt,
            "seed": seed,
            "max_new_tokens": max_new_tokens,
        }

        utils.set_seed(seed)
        torch.cuda.reset_peak_memory_stats()

        if hasattr(self, "tree"):
            del self.tree
        self.reset_engines(prefix_len=len(self.prefix_tokens), max_new_tokens=max_new_tokens, **kwargs)

        self.tree = Tree(prefix_tokens=self.prefix_tokens, draft_engine=self.draft_engine, tokenizer=self.tokenizer)
        self.levels = self.get_tree_levels(**kwargs)  # in case the child class works with fixed trees

        # warmup:
        logger.debug("=====  W A R M U P  ========")
        with utils.Timing(synchronize=True) as tw0:
            stats0 = self.grow_tree(prefix_tokens=self.prefix_tokens, **kwargs)
        with utils.Timing(synchronize=True) as tw1:
            stats1, warmup_tokens = self.validate_tree(**kwargs)
        torch.cuda.empty_cache()

        logger.debug(f"warmup time={tw0.elapsed + tw1.elapsed:.3f}; generated {len(warmup_tokens)} tokens.")
        self.prefix_tokens.extend(warmup_tokens)

        # main generation cycle
        iter = 1
        test_time = 0
        eos_flag = False

        while len(self.prefix_tokens) < max_new_tokens + self.original_num_tokens + len(warmup_tokens) and not eos_flag:
            logger.debug(f"=====  I T E R  {iter}  ========")

            with utils.Timing(synchronize=True) as t0:
                stats0 = self.grow_tree(prefix_tokens=self.prefix_tokens, **kwargs)
            with utils.Timing(synchronize=True) as t1:
                stats1, fresh_tokens = self.validate_tree(**kwargs)
            test_time += t0.elapsed + t1.elapsed
            torch.cuda.empty_cache()

            logger.info(
                f"{iter:>3}.  "
                + f"Draft: {t0.elapsed:.3f}s, {stats0['tree_w']}w/{stats0['tree_h']}h/{stats0['tree_size']}size;  "
                + f"Target: {t1.elapsed:.3f}s, +{len(fresh_tokens)} tokens: {self.tokenizer.convert_ids_to_tokens(fresh_tokens)};  inp1:{stats1['input_len_1']}"
            )

            if self.tokenizer.eos_token_id in fresh_tokens:
                fresh_tokens = fresh_tokens[: fresh_tokens.index(self.tokenizer.eos_token_id)]
                eos_flag = True
            self.prefix_tokens.extend(fresh_tokens)

            log1 = {
                "iter": iter,
                "t0": round(t0.elapsed, 2),
                "t1": round(t1.elapsed, 2),
                "new_tokens": len(fresh_tokens),
            }
            self.log.append({**log1, **stats0, **stats1})
            iter += 1
            yield fresh_tokens

        self.summary.update(
            {
                "iters": len(self.log),
                "new_tokens": len(self.prefix_tokens) - self.original_num_tokens - len(warmup_tokens),
                "tree_h": round(np.mean([x.get("tree_h") for x in self.log]), 1),
                "tree_w": int(np.mean([x.get("tree_w") for x in self.log])),
                "tree_size": int(np.mean([x.get("tree_size") for x in self.log])),
                "t0": round(sum([x.get("t0", 0) for x in self.log]) / len(self.log), 4),
                "t1": round(sum([x.get("t1", 0) for x in self.log]) / len(self.log), 4),
                "tft": round(tw0.elapsed + tw1.elapsed, 4),
                "input_0": int(sum([x.get("input_len_0", 0) for x in self.log]) / len(self.log)),
                "input_1": int(sum([x.get("input_len_1", 0) for x in self.log]) / len(self.log)),
                "min_CLP": round(np.mean([x.get("lowest_cum_log_prob", 0) for x in self.log]), 2),
                "draft_iters": round(np.mean([x.get("draft_iters", 0) for x in self.log]), 1),
                "mem_use": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
        )
        self.summary["gen_rate"] = round(self.summary["new_tokens"] / self.summary["iters"], 1)
        self.summary["speed"] = round(self.summary["new_tokens"] / test_time, 2)
        logger.debug(f"\nResult tokens: {self.prefix_tokens}\n string:  {repr(self.tokenizer.decode(self.prefix_tokens))}")

        if verbose_output:
            print("Prompt:", "." * 80)
            print(utils.colored(prompt, "GREEN"))
            print("Generated", "." * 80)
            print(utils.colored(repr(self.tokenizer.decode(self.prefix_tokens[self.original_num_tokens :])), "CYAN"))
            print("=" * 80)

    @abstractmethod
    def grow_tree(self, tree, **kwargs):
        pass

    @abstractmethod
    def validate_tree(self, **kwargs):
        pass

    def get_tree_levels(self, **kwargs):
        # sets self.levels to None unless a child class overrides this method
        pass

    def reset_engines(self, **kwargs):
        self.draft_engine.clear_kv()
        self.target_engine.clear_kv()

    # --- 用以取代 / 更新原有 visualize_draft_tree 的實作 ---
    def visualize_draft_tree(
        self,
        max_lines: int = 200,
        indent_step: int = 4,
        only_draft: bool = True,
        show_threshold: bool = True,
        budget: int | None = None,
        accepted_idxs: list | None = None,
        accepted_mask: object | None = None,  # torch.Tensor or None
        draft_prob_map: dict | None = None,
        target_prob_map: dict | None = None,
    ) -> None:
        """
        Pretty-print tree as indented list and (optionally) show acceptance info.
        If target_prob_map is not provided, attempt to use self._last_validate_tprobs and
        self._last_validate_logits_offset to construct it (saved from validate_tree).
        """
        import math
        try:
            if not hasattr(self, "tree") or self.tree is None:
                logger.info("visualize_draft_tree: no tree present")
                return

            prefix_len = int(getattr(self.tree, "prefix_len", 0))
            end = int(self.tree.end)

            # compute draft-only min cum logprob for quick visibility
            draft_min = None
            if end > prefix_len:
                try:
                    draft_min = float(self.tree.log_probs[prefix_len:end].min().item())
                except Exception:
                    draft_min = None

            # compute threshold via helper if requested
            threshold = None
            if show_threshold and budget is not None and hasattr(self.tree, "get_best_min_prob"):
                try:
                    threshold = float(self.tree.get_best_min_prob(budget))
                    # treat sentinel extreme as N/A for readability
                    if threshold == torch.finfo(self.tree.log_probs.dtype).min:
                        threshold = None
                except Exception:
                    threshold = None

            # Build children map for nodes after prefix (stems)
            children = {}
            for idx in range(prefix_len, end):
                try:
                    p = int(self.tree.parents[idx].item()) if hasattr(self.tree.parents[idx], "item") else int(self.tree.parents[idx])
                except Exception:
                    p = -1
                children.setdefault(p, []).append(idx)
            for p in children:
                children[p].sort(key=lambda i: int(self.tree.positions[i].item()) if hasattr(self.tree.positions[i], "item") else int(self.tree.positions[i]))

            # If target_prob_map not provided, attempt to build from saved self._last_validate_tprobs
            if (not target_prob_map) and hasattr(self, "_last_validate_tprobs") and getattr(self, "_last_validate_tprobs", None) is not None:
                try:
                    tprobs = getattr(self, "_last_validate_tprobs")
                    offset = getattr(self, "_last_validate_logits_offset", None)
                    # tprobs is CPU tensor [rows, vocab]
                    built = {}
                    for idx in range(prefix_len, end):
                        try:
                            parent_idx = int(self.tree.parents[idx].item()) if hasattr(self.tree.parents[idx], "item") else int(self.tree.parents[idx])
                            if offset is not None:
                                row = parent_idx - offset
                            else:
                                pos = int(self.tree.positions[idx].item())
                                kv_used = getattr(self.target_engine, "kv_len_used", 0) or 0
                                row = pos - (self.tree.prefix_len - kv_used)
                            row = int(row)
                            tokid = int(self.tree.tokens[idx].item())
                            if 0 <= row < tprobs.shape[0]:
                                built[idx] = float(tprobs[row, tokid].item())
                            else:
                                built[idx] = None
                        except Exception:
                            built[idx] = None
                    target_prob_map = built
                except Exception:
                    # fallback: leave target_prob_map as None
                    target_prob_map = target_prob_map or {}

            # helpers for printing
            def tok_str(i):
                try:
                    tid = int(self.tree.tokens[i].item()) if hasattr(self.tree.tokens[i], "item") else int(self.tree.tokens[i])
                    return self.tokenizer.decode([tid], skip_special_tokens=False)
                except Exception:
                    return f"<tok_{i}>"

            def cum_lp(i):
                try:
                    return float(self.tree.log_probs[i].item())
                except Exception:
                    return math.nan

            def local_lp(i):
                try:
                    p = int(self.tree.parents[i].item()) if hasattr(self.tree.parents[i], "item") else int(self.tree.parents[i])
                    return float(self.tree.log_probs[i].item()) - float(self.tree.log_probs[p].item())
                except Exception:
                    return math.nan

            # find roots (parent < prefix_len)
            roots = []
            for i in range(prefix_len, end):
                try:
                    p = int(self.tree.parents[i].item()) if hasattr(self.tree.parents[i], "item") else int(self.tree.parents[i])
                except Exception:
                    p = -1
                if p < prefix_len:
                    roots.append(i)
            roots.sort()

            # prepare accepted structures
            accepted_set = set(accepted_idxs or [])
            accepted_mask_tensor = None
            try:
                if accepted_mask is not None:
                    # ensure boolean tensor on cpu
                    if isinstance(accepted_mask, torch.Tensor):
                        accepted_mask_tensor = accepted_mask.detach().cpu()
                    else:
                        # attempt conversion
                        accepted_mask_tensor = torch.as_tensor(list(accepted_mask)).to(torch.bool).cpu()
            except Exception:
                accepted_mask_tensor = None

            lines = []
            printed = 0

            def walk(node_idx, depth):
                nonlocal printed
                if printed >= max_lines:
                    return
                try:
                    status_val = int(self.tree.status[node_idx].item()) if hasattr(self.tree.status[node_idx], "item") else int(self.tree.status[node_idx])
                except Exception:
                    status_val = -1
                status_label = "PRCD" if status_val >= getattr(self.tree, "PROCESSED", 1) else "DRFT"

                text = tok_str(node_idx)
                c = cum_lp(node_idx)
                l = local_lp(node_idx)
                dprob = draft_prob_map.get(node_idx) if draft_prob_map else None
                tprob = target_prob_map.get(node_idx) if target_prob_map else None
                acc_mark = ""
                if node_idx in accepted_set:
                    acc_mark += " <ACCEPTED>"
                if accepted_mask_tensor is not None:
                    try:
                        if bool(accepted_mask_tensor[node_idx]):
                            acc_mark += " <IN_SEQ>"
                    except Exception:
                        pass

                # format line
                prob_part = ""
                if not math.isnan(c):
                    if not math.isnan(l):
                        prob_part = f"({c:.3f} | {l:+.3f})"
                    else:
                        prob_part = f"({c:.3f})"
                extra = []
                if dprob is not None:
                    extra.append(f"d={dprob:.4f}")
                if tprob is not None:
                    extra.append(f"t={tprob:.4f}")
                extra_str = f"[{', '.join(extra)}]" if extra else ""
                line = f"{' ' * (depth * indent_step)}{text}  {prob_part}  {extra_str}  [{status_label}]{acc_mark}  idx={node_idx}"
                lines.append(line)
                printed += 1
                if printed >= max_lines:
                    return
                for ch in children.get(node_idx, []):
                    walk(ch, depth + 1)

            logger.info("==== Draft tree (indented) ====")
            if budget is not None:
                logger.info(f"(budget={budget}) prune threshold (approx) = {threshold if threshold is not None else 'N/A'}")
            if draft_min is not None:
                logger.info(f"current lowest cumulative log-prob among draft nodes = {draft_min:.4f}")

            if only_draft:
                if not roots:
                    logger.info("(no draft nodes beyond prefix)")
                else:
                    for r in roots:
                        walk(r, 0)
                        if printed >= max_lines:
                            break
            else:
                for r in roots:
                    walk(r, 0)
                    if printed >= max_lines:
                        break

            if lines:
                logger.info("\n" + "\n".join(lines))
            else:
                logger.info("(no nodes printed)")

        except Exception:
            logger.exception("visualize_draft_tree failed")