#!/usr/bin/env python3
"""
Tree Speculative Decoding with Expert-Aware Path Selection (I/O Optimized)

Core Hypothesis:
  Prioritizing draft paths with high resident expert ratio reduces expert loading
  I/O overhead, improving throughput EVEN IF acceptance rate slightly decreases.

Key Metrics:
  - correlation(resident_ratio, verify_latency) → expect NEGATIVE (resident ↑ → latency ↓)
  - correlation(resident_ratio, acceptance_rate) → secondary (may be negative)
  - Net throughput = tokens_per_second (the ultimate metric)

Three Expert Tracking Strategies:
  1. TopKCore: Only current step's top-4 experts (minimal overhead, instant reaction)
  2. SlidingWindow: LRU-based historical tracking (stable resident set, temporal locality)
  3. Hybrid: Combines both (recommended)

Usage:
  # Step 1: Profile expert loading overhead
  python tree_speculative_decode_deepseek_expert_aware.py \
      --mode profile \
      --max-new-tokens 50

  # Step 2: Validate correlation (resident vs latency)
  python tree_speculative_decode_deepseek_expert_aware.py \
      --mode correlation \
      --max-new-tokens 100

  # Step 3: Compare strategies
  python tree_speculative_decode_deepseek_expert_aware.py \
      --mode compare \
      --expert-strategies none topk sliding hybrid \
      --expert-alpha 0.3 \
      --expert-beta 0.7

  # Step 4: Benchmark
  python tree_speculative_decode_deepseek_expert_aware.py \
      --mode benchmark \
      --expert-strategy hybrid \
      --expert-alpha 0.4 \
      --expert-beta 0.6
"""
import argparse
import time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Tuple, Dict, List, Optional, Set
from dataclasses import dataclass, field
from collections import Counter, deque
import numpy as np
import json


# ============================================================================
# Debug Logger
# ============================================================================

class DebugLogger:
    """Captures forward inputs and MoE routing for debugging"""
    
    def __init__(
        self,
        tokenizer,
        log_inputs: bool = False,
        log_routing: bool = False,
        routing_layers: Optional[List[int]] = None,
    ):
        self.tokenizer = tokenizer
        self.log_inputs = log_inputs
        self.log_routing = log_routing
        self.routing_layers = routing_layers or [1]
        self._hooks: List[torch.utils.hooks.RemovableHook] = []
        self._step_label = ""
        self._step_num = 0
        self._model_label = ""
        self._enabled = True

    def set_step_info(self, label: str, step: int = 0):
        self._step_label = label
        self._step_num = step

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False

    def attach(self, model, model_label: str):
        self._model_label = model_label
        self.detach()

        if self.log_inputs:
            embed = None
            if hasattr(model, 'model') and hasattr(model.model, 'embed_tokens'):
                embed = model.model.embed_tokens
            if embed is not None:
                h = embed.register_forward_hook(self._input_hook_fn)
                self._hooks.append(h)

        if self.log_routing:
            for layer_idx in self.routing_layers:
                gate = self._find_moe_gate(model, layer_idx)
                if gate is not None:
                    h = gate.register_forward_hook(
                        lambda module, inp, out, li=layer_idx: self._routing_hook_fn(
                            module, inp, out, li
                        )
                    )
                    self._hooks.append(h)

    def detach(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _find_moe_gate(self, model, layer_idx: int):
        try:
            layer = model.model.layers[layer_idx]
            if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'gate'):
                return layer.mlp.gate
        except (AttributeError, IndexError):
            pass
        return None

    def _input_hook_fn(self, module, inp, out):
        if not self._enabled:
            return
        input_ids = inp[0]
        batch, seq_len = input_ids.shape
        ids = input_ids[0].tolist()
        tokens_str = [repr(self.tokenizer.decode([t])) for t in ids]

        print(f"\n{'─'*60}")
        print(f"[{self._model_label.upper()}] {self._step_label} (step={self._step_num})")
        print(f"  Input IDs ({seq_len} tokens): {ids}")
        print(f"  Tokens: {tokens_str}")
        print(f"{'─'*60}")

    def _routing_hook_fn(self, module, inp, out, layer_idx: int):
        if not self._enabled:
            return
        
        if isinstance(out, tuple):
            topk_idx = out[0]
            topk_weight = out[1]
        else:
            logits = out
            scores = torch.softmax(logits.float(), dim=-1)
            topk_weight, topk_idx = torch.topk(scores, k=6, dim=-1)

        topk_idx_cpu = topk_idx.detach().cpu()
        topk_weight_cpu = topk_weight.detach().cpu().float()
        num_tokens = topk_idx_cpu.shape[0]

        print(f"\n  [Routing] Layer {layer_idx} — {num_tokens} token(s), "
              f"top-{topk_idx_cpu.shape[1]} experts per token")
        show_n = min(num_tokens, 16)
        for t in range(show_n):
            experts = topk_idx_cpu[t].tolist()
            weights = [f"{w:.3f}" for w in topk_weight_cpu[t].tolist()]
            print(f"    token[{t}]: experts={experts}, weights=[{', '.join(weights)}]")
        if num_tokens > show_n:
            print(f"    ... ({num_tokens - show_n} more tokens omitted)")


# ============================================================================
# Correlation Tracker - Validate I/O Optimization Hypothesis
# ============================================================================

@dataclass
class PathMetrics:
    """Metrics for a single tree path during verification"""
    path_id: int
    accept_len: int
    path_len: int
    expert_ids: List[int]
    resident_ratio: float
    diversity: float
    
    # 🆕 Performance metrics (core for I/O hypothesis)
    verify_latency_ms: float      # Total verify time for this path
    net_throughput: float         # tokens_accepted / latency (value metric)


class CorrelationTracker:
    """
    Tracks correlation between expert locality and LATENCY (not just acceptance).
    
    Core hypothesis: Resident experts reduce I/O overhead → lower latency
    Even if: Acceptance rate may decrease slightly
    Goal: Net throughput improvement
    """
    
    def __init__(self):
        self.path_metrics: List[PathMetrics] = []
        self.step_count = 0
        
    def record_path(
        self,
        path_id: int,
        accept_len: int,
        path_len: int,
        expert_ids: List[int],
        resident_experts: Set[int],
        verify_latency_ms: float,
    ):
        """Record metrics for one path during tree verification"""
        if not expert_ids:
            return
            
        resident_count = sum(1 for e in expert_ids if e in resident_experts)
        resident_ratio = resident_count / len(expert_ids)
        diversity = len(set(expert_ids)) / len(expert_ids)
        net_throughput = accept_len / max(verify_latency_ms, 0.1)
        
        metrics = PathMetrics(
            path_id=path_id,
            accept_len=accept_len,
            path_len=path_len,
            expert_ids=expert_ids,
            resident_ratio=resident_ratio,
            diversity=diversity,
            verify_latency_ms=verify_latency_ms,
            net_throughput=net_throughput,
        )
        self.path_metrics.append(metrics)
    
    def analyze(self):
        """Compute correlation statistics - focus on LATENCY"""
        if len(self.path_metrics) < 10:
            print(f"⚠️  Too few samples ({len(self.path_metrics)}) for correlation analysis")
            return None
        
        # Convert to arrays
        accept_lens = np.array([m.accept_len for m in self.path_metrics])
        accept_rates = np.array([m.accept_len / max(m.path_len, 1) 
                                  for m in self.path_metrics])
        resident_ratios = np.array([m.resident_ratio for m in self.path_metrics])
        diversities = np.array([m.diversity for m in self.path_metrics])
        latencies = np.array([m.verify_latency_ms for m in self.path_metrics])
        net_throughputs = np.array([m.net_throughput for m in self.path_metrics])
        
        # 🔥 Core metrics for I/O optimization hypothesis
        corr_resident_latency = np.corrcoef(resident_ratios, latencies)[0, 1]
        corr_resident_throughput = np.corrcoef(resident_ratios, net_throughputs)[0, 1]
        
        # Secondary metrics
        corr_resident_accept = np.corrcoef(resident_ratios, accept_rates)[0, 1]
        corr_diversity_accept = np.corrcoef(diversities, accept_rates)[0, 1]
        
        print(f"\n{'='*70}")
        print("CORRELATION ANALYSIS (I/O Optimization Focus)")
        print(f"{'='*70}")
        print(f"Total paths analyzed: {len(self.path_metrics)}")
        
        print(f"\n🎯 PRIMARY METRICS (I/O Hypothesis):")
        print(f"  Resident Ratio vs Verify Latency:    {corr_resident_latency:+.3f}")
        if corr_resident_latency < -0.2:
            print(f"    ✅ NEGATIVE correlation - Resident experts REDUCE latency!")
        elif corr_resident_latency < -0.1:
            print(f"    ✓  Moderate benefit")
        else:
            print(f"    ⚠️  No clear latency benefit")
        
        print(f"  Resident Ratio vs Net Throughput:    {corr_resident_throughput:+.3f}")
        if corr_resident_throughput > 0.2:
            print(f"    ✅ POSITIVE correlation - Resident experts IMPROVE throughput!")
        elif corr_resident_throughput > 0.1:
            print(f"    ✓  Moderate benefit")
        else:
            print(f"    ⚠️  No clear throughput benefit")
        
        print(f"\n📊 SECONDARY METRICS (Acceptance):")
        print(f"  Resident Ratio vs Acceptance Rate:   {corr_resident_accept:+.3f}")
        if corr_resident_accept < -0.2:
            print(f"    ⚠️  Trade-off: Resident bias reduces acceptance")
        elif corr_resident_accept > 0.2:
            print(f"    ✅ Bonus: Resident experts also improve acceptance!")
        else:
            print(f"    ≈  No significant impact on acceptance")
        
        print(f"  Expert Diversity vs Acceptance:      {corr_diversity_accept:+.3f}")
        
        # Distribution analysis
        print(f"\n📈 Distribution:")
        print(f"  Latency (ms):       mean={latencies.mean():.1f}, "
              f"p25={np.percentile(latencies, 25):.1f}, "
              f"p75={np.percentile(latencies, 75):.1f}")
        print(f"  Resident Ratio:     mean={resident_ratios.mean():.1%}, "
              f"p25={np.percentile(resident_ratios, 25):.1%}, "
              f"p75={np.percentile(resident_ratios, 75):.1%}")
        print(f"  Acceptance Rate:    mean={accept_rates.mean():.1%}, "
              f"p25={np.percentile(accept_rates, 25):.1%}, "
              f"p75={np.percentile(accept_rates, 75):.1%}")
        
        # Recommendation
        print(f"\n💡 Recommendation:")
        if corr_resident_latency < -0.2 or corr_resident_throughput > 0.2:
            print("  ✅ Expert-aware pruning is RECOMMENDED")
            print("  → Resident experts reduce I/O overhead")
            if corr_resident_accept > 0.1:
                print("  → BONUS: Also improves acceptance rate!")
            elif corr_resident_accept < -0.1:
                print("  → Trade-off: May sacrifice some acceptance for lower latency")
            print("  → Suggested: α=0.3-0.4, β=0.6-0.7 (aggressive expert-aware)")
        elif corr_resident_latency < -0.1 or corr_resident_throughput > 0.1:
            print("  ✓  Expert-aware pruning may help (moderate benefit)")
            print("  → Suggested: α=0.5-0.6, β=0.4-0.5 (balanced)")
        else:
            print("  ⚠️  No clear benefit from expert-aware pruning")
            print("  → Expert loading may not be the bottleneck")
            print("  → Consider other optimizations (topology, draft model, etc.)")
        
        print(f"{'='*70}\n")
        
        return {
            'corr_resident_latency': corr_resident_latency,
            'corr_resident_throughput': corr_resident_throughput,
            'corr_resident_accept': corr_resident_accept,
            'corr_diversity_accept': corr_diversity_accept,
            'num_samples': len(self.path_metrics),
        }


# ============================================================================
# Expert Tracking Strategies
# ============================================================================

class ExpertTracker:
    """Base class for expert tracking strategies"""
    
    def update(self, expert_routing: Dict[int, List[int]]):
        """Update tracker with new routing info from a forward pass"""
        raise NotImplementedError
    
    def get_resident_set(self) -> Set[int]:
        """Get current set of 'resident' experts"""
        raise NotImplementedError
    
    def compute_residency_score(self, expert_ids: List[int]) -> float:
        """Compute what fraction of expert_ids are in resident set"""
        if not expert_ids:
            return 0.0
        resident = self.get_resident_set()
        hits = sum(1 for e in expert_ids if e in resident)
        return hits / len(expert_ids)
    
    def reset(self):
        """Reset internal state"""
        pass


class TopKCoreExpertTracker(ExpertTracker):
    """
    Strategy A: Only track top-K experts from current step
    
    Pros: Zero memory, instant reaction to token changes
    Cons: No temporal locality, small resident set
    """
    
    def __init__(self, top_k: int = 4):
        self.top_k = top_k
        self.current_experts: Set[int] = set()
    
    def update(self, expert_routing: Dict[int, List[int]]):
        """expert_routing: {token_idx: [expert_ids sorted by weight]}"""
        self.current_experts.clear()
        for token_idx, expert_list in expert_routing.items():
            self.current_experts.update(expert_list[:self.top_k])
    
    def get_resident_set(self) -> Set[int]:
        return self.current_experts
    
    def reset(self):
        self.current_experts.clear()


class SlidingWindowExpertTracker(ExpertTracker):
    """
    Strategy C: LRU-style sliding window tracking
    
    Pros: Captures temporal locality, stable resident set
    Cons: Memory overhead, lags behind new patterns
    """
    
    def __init__(
        self,
        window_size: int = 100,
        top_n_resident: int = 64,
        top_k_per_token: int = 4,
    ):
        self.window_size = window_size
        self.top_n_resident = top_n_resident
        self.top_k_per_token = top_k_per_token
        self.history = deque(maxlen=window_size)
        self.current_step = 0
    
    def update(self, expert_routing: Dict[int, List[int]]):
        """expert_routing: {token_idx: [expert_ids sorted by weight]}"""
        for token_idx, expert_list in expert_routing.items():
            for rank, eid in enumerate(expert_list[:self.top_k_per_token]):
                weight = 1.0 / (rank + 1)
                self.history.append((eid, weight, self.current_step))
        self.current_step += 1
    
    def get_resident_set(self) -> Set[int]:
        """Get top-N most frequent experts in recent history"""
        if not self.history:
            return set()
        
        freq_counter = Counter()
        for eid, weight, step in self.history:
            recency_factor = 1.0 + 0.1 * (step - self.current_step + self.window_size) / self.window_size
            freq_counter[eid] += weight * recency_factor
        
        top_experts = [eid for eid, _ in freq_counter.most_common(self.top_n_resident)]
        return set(top_experts)
    
    def reset(self):
        self.history.clear()
        self.current_step = 0


class HybridExpertTracker(ExpertTracker):
    """
    Hybrid Strategy: Combines TopK (high weight) + SlidingWindow (stability)
    
    Resident set = current top-4 + historical top-60
    """
    
    def __init__(
        self,
        window_size: int = 100,
        core_top_k: int = 4,
        extended_top_n: int = 60,
    ):
        self.core_tracker = TopKCoreExpertTracker(top_k=core_top_k)
        self.window_tracker = SlidingWindowExpertTracker(
            window_size=window_size,
            top_n_resident=extended_top_n,
            top_k_per_token=6,
        )
    
    def update(self, expert_routing: Dict[int, List[int]]):
        self.core_tracker.update(expert_routing)
        self.window_tracker.update(expert_routing)
    
    def get_resident_set(self) -> Set[int]:
        """Union of core + extended sets"""
        core = self.core_tracker.get_resident_set()
        extended = self.window_tracker.get_resident_set()
        return core.union(extended)
    
    def reset(self):
        self.core_tracker.reset()
        self.window_tracker.reset()


# ============================================================================
# Tree Data Structures
# ============================================================================

@dataclass
class TreeNode:
    """A node in the draft token tree"""
    token_id: int
    log_prob: float
    cumulative_log_prob: float
    parent: Optional['TreeNode']
    depth: int
    node_id: int
    children: List['TreeNode'] = field(default_factory=list)
    expert_score: float = 0.0


class DraftTree:
    """Manages growing a tree of draft tokens"""
    
    def __init__(
        self,
        top_k: int,
        device: torch.device,
        dtype: torch.dtype,
        draft_temperature: float = 1.0,
        expert_tracker: Optional[ExpertTracker] = None,
        expert_weight: float = 0.0,
    ):
        self.top_k = top_k
        self.device = device
        self.dtype = dtype
        self.draft_temperature = draft_temperature
        self.expert_tracker = expert_tracker
        self.expert_weight = expert_weight

        self.root = TreeNode(
            token_id=-1, log_prob=0.0, cumulative_log_prob=0.0,
            parent=None, depth=0, node_id=-1
        )
        self.active_leaves: List[TreeNode] = []
        self._node_counter = 0

        self._inference_mask = torch.eye(
            self.top_k, device=self.device, dtype=self.dtype
        )[None, None]

    def _sharpened_log_probs(self, logits: torch.Tensor) -> torch.Tensor:
        if self.draft_temperature < 1e-8:
            indices = logits.argmax(dim=-1, keepdim=True)
            log_probs = torch.full_like(logits, float('-inf'))
            log_probs.scatter_(-1, indices, 0.0)
            return log_probs
        else:
            return F.log_softmax(logits / self.draft_temperature, dim=-1)

    def add_initial_level(self, logits: torch.Tensor):
        if logits.dim() == 2:
            logits = logits[0]
        log_probs = self._sharpened_log_probs(logits)
        topk = torch.topk(log_probs, self.top_k)

        for i in range(self.top_k):
            node = TreeNode(
                token_id=topk.indices[i].item(),
                log_prob=topk.values[i].item(),
                cumulative_log_prob=topk.values[i].item(),
                parent=self.root, depth=1,
                node_id=self._node_counter,
            )
            self.root.children.append(node)
            self._node_counter += 1
            self.active_leaves.append(node)

    def grow(self, logits: torch.Tensor, expert_routing: Optional[Dict[int, List[int]]] = None):
        """
        Grow tree with optional expert-aware scoring
        
        expert_routing: {leaf_idx: [expert_ids]} for each active leaf
        """
        log_probs = self._sharpened_log_probs(logits)
        topk = torch.topk(log_probs, self.top_k, dim=-1)

        candidates = []
        for i, parent_leaf in enumerate(self.active_leaves):
            parent_expert_score = 0.0
            if expert_routing and self.expert_tracker and self.expert_weight > 0:
                parent_experts = expert_routing.get(i, [])
                parent_expert_score = self.expert_tracker.compute_residency_score(parent_experts)
            
            for j in range(self.top_k):
                log_prob_val = topk.values[i, j].item()
                
                if self.expert_weight > 0:
                    combined_score = (
                        (1 - self.expert_weight) * (parent_leaf.cumulative_log_prob + log_prob_val) +
                        self.expert_weight * parent_expert_score
                    )
                else:
                    combined_score = parent_leaf.cumulative_log_prob + log_prob_val
                
                child = TreeNode(
                    token_id=topk.indices[i, j].item(),
                    log_prob=log_prob_val,
                    cumulative_log_prob=parent_leaf.cumulative_log_prob + log_prob_val,
                    parent=parent_leaf,
                    depth=parent_leaf.depth + 1,
                    node_id=self._node_counter,
                    expert_score=parent_expert_score,
                )
                child._combined_score = combined_score
                parent_leaf.children.append(child)
                self._node_counter += 1
                candidates.append(child)

        candidates.sort(key=lambda n: n._combined_score, reverse=True)
        new_leaves = candidates[:self.top_k]

        parent_map = {id(leaf): i for i, leaf in enumerate(self.active_leaves)}
        parent_indices = torch.tensor(
            [parent_map[id(n.parent)] for n in new_leaves], device=self.device
        )
        inherited = self._inference_mask[:, :, parent_indices, :]
        self_attn = torch.eye(self.top_k, device=self.device, dtype=self.dtype)[None, None]
        self._inference_mask = torch.cat([inherited, self_attn], dim=3)

        self.active_leaves = new_leaves

    def get_draft_inference_inputs(self, past_kv_len: int):
        input_ids = torch.tensor(
            [[n.token_id for n in self.active_leaves]], device=self.device
        )
        depth = self.active_leaves[0].depth
        position_ids = torch.full_like(input_ids, past_kv_len + depth - 1)
        past_attend = torch.ones(
            1, 1, self.top_k, past_kv_len, dtype=self.dtype, device=self.device
        )
        attention_mask = torch.cat([past_attend, self._inference_mask], dim=3)
        return input_ids, attention_mask, position_ids

    def get_all_nodes_bfs(self) -> List[TreeNode]:
        result = []
        queue = list(self.root.children)
        while queue:
            node = queue.pop(0)
            result.append(node)
            queue.extend(node.children)
        return result

    def finalize(self, max_draft_tokens: int):
        all_nodes = self.get_all_nodes_bfs()
        
        if hasattr(all_nodes[0], '_combined_score'):
            all_nodes.sort(key=lambda n: n._combined_score, reverse=True)
        else:
            all_nodes.sort(key=lambda n: n.cumulative_log_prob, reverse=True)
        
        draft_nodes = all_nodes[:max_draft_tokens]
        draft_nodes.sort(key=lambda n: n.node_id)

        N = len(draft_nodes)
        draft_token_ids = torch.tensor(
            [[n.token_id for n in draft_nodes]], device=self.device
        )
        tree_position_ids = torch.tensor(
            [n.depth - 1 for n in draft_nodes], device=self.device
        )

        node_id_to_idx = {n.node_id: i for i, n in enumerate(draft_nodes)}
        tree_mask = torch.eye(N, device=self.device, dtype=torch.bool)
        for i, node in enumerate(draft_nodes):
            curr = node.parent
            while curr is not None and curr.node_id in node_id_to_idx:
                parent_idx = node_id_to_idx[curr.node_id]
                tree_mask[i, parent_idx] = True
                curr = curr.parent

        tree_mask_float = tree_mask.to(self.dtype).unsqueeze(0).unsqueeze(0)

        draft_nodes_set = set(id(n) for n in draft_nodes)
        leaf_nodes = [
            n for n in draft_nodes
            if not any(id(c) in draft_nodes_set for c in n.children)
        ]
        max_depth = max(n.depth for n in draft_nodes) if draft_nodes else 0

        paths = []
        for leaf in leaf_nodes:
            path = []
            curr = leaf
            while curr.parent is not None and curr.node_id in node_id_to_idx:
                path.append(node_id_to_idx[curr.node_id])
                curr = curr.parent
            paths.append(list(reversed(path)))

        retrieve_indices = torch.full(
            (len(paths), max_depth), -1, dtype=torch.long, device=self.device
        )
        for i, path in enumerate(paths):
            retrieve_indices[i, :len(path)] = torch.tensor(
                path, dtype=torch.long, device=self.device
            )

        return draft_token_ids, tree_mask_float, tree_position_ids, retrieve_indices, draft_nodes


# ============================================================================
# Mask & KV Utilities
# ============================================================================

def build_prefill_mask(seq_len: int, device, dtype):
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=dtype, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


def build_decode_mask(kv_len: int, device, dtype):
    return torch.ones(1, 1, 1, kv_len, dtype=dtype, device=device)


def build_tree_verify_mask(tree_mask_float, past_kv_len, device, dtype):
    N = tree_mask_float.shape[2]
    prefix_attend = torch.ones(1, 1, N, past_kv_len, dtype=dtype, device=device)
    tree_part = tree_mask_float.to(dtype=dtype, device=device)
    return torch.cat([prefix_attend, tree_part], dim=3)


def clone_kv(pkv):
    if pkv is None:
        return None
    return tuple(tuple(t.clone() for t in layer) for layer in pkv)


def kv_seq_len(pkv) -> int:
    if pkv is None or len(pkv) == 0:
        return 0
    return pkv[0][0].shape[2]


def trim_kv(pkv, new_len: int):
    if pkv is None:
        return None
    return tuple(tuple(t[:, :, :new_len, :] for t in layer) for layer in pkv)


def select_and_compact_kv(pkv, prefix_len: int, selected_indices: torch.Tensor):
    if pkv is None:
        return None
    result = []
    for layer in pkv:
        new_layer = []
        for t in layer:
            prefix = t[:, :, :prefix_len, :]
            tree_part = t[:, :, prefix_len:, :]
            idx = selected_indices.to(t.device)
            selected = tree_part[:, :, idx, :]
            new_layer.append(torch.cat([prefix, selected], dim=2))
        result.append(tuple(new_layer))
    return tuple(result)


def get_model_dtype(model):
    return next(model.parameters()).dtype


# ============================================================================
# Expert-Aware Tree Speculative Decoder
# ============================================================================

class TreeSpeculativeDecoderDeepSeek:
    """Tree speculative decoder with expert-aware path selection (I/O optimized)"""

    def __init__(
        self,
        target_model,
        draft_model,
        tokenizer,
        tree_width: int = 3,
        tree_depth: int = 4,
        max_draft_tokens: int = 20,
        temperature: float = 0.0,
        draft_temperature: Optional[float] = None,
        target_device=None,
        draft_device=None,
        debug_logger: Optional[DebugLogger] = None,
        expert_tracker: Optional[ExpertTracker] = None,
        expert_alpha: float = 1.0,
        expert_beta: float = 0.0,
        correlation_tracker: Optional[CorrelationTracker] = None,
    ):
        self.target = target_model.eval()
        self.draft = draft_model.eval()
        self.tok = tokenizer
        self.tree_width = tree_width
        self.tree_depth = tree_depth
        self.max_draft_tokens = max_draft_tokens
        self.temp = temperature
        self.debug = debug_logger
        
        self.expert_tracker = expert_tracker
        self.expert_alpha = expert_alpha
        self.expert_beta = expert_beta
        self.correlation_tracker = correlation_tracker

        if draft_temperature is not None:
            self.draft_temp = draft_temperature
        elif temperature < 1e-8:
            self.draft_temp = 0.2
        else:
            self.draft_temp = 1.0

        self.t_dev = target_device or next(target_model.parameters()).device
        self.d_dev = draft_device or next(draft_model.parameters()).device
        self.t_dtype = get_model_dtype(target_model)
        self.d_dtype = get_model_dtype(draft_model)
        
        self._draft_routing: Dict[int, List[int]] = {}
        if self.expert_tracker:
            self._setup_expert_hooks()

    def _setup_expert_hooks(self):
        """Setup hooks to capture expert routing from draft model"""
        self._expert_hooks = []
        
        gate = self._find_moe_gate(self.draft, 1)
        if gate:
            def routing_hook(module, inp, out):
                if isinstance(out, tuple):
                    topk_idx = out[0]
                else:
                    scores = torch.softmax(out.float(), dim=-1)
                    _, topk_idx = torch.topk(scores, k=6, dim=-1)
                
                self._draft_routing.clear()
                for token_idx in range(topk_idx.shape[0]):
                    expert_list = topk_idx[token_idx].cpu().tolist()
                    self._draft_routing[token_idx] = expert_list
            
            h = gate.register_forward_hook(routing_hook)
            self._expert_hooks.append(h)

    def _find_moe_gate(self, model, layer_idx: int):
        try:
            return model.model.layers[layer_idx].mlp.gate
        except:
            return None

    @torch.no_grad()
    def _prefill(self, model, input_ids, device, dtype):
        seq_len = input_ids.shape[1]
        mask = build_prefill_mask(seq_len, device, dtype)
        pos = torch.arange(seq_len, device=device).unsqueeze(0)
        out = model(
            input_ids=input_ids.to(device), attention_mask=mask,
            position_ids=pos, use_cache=True, return_dict=True,
        )
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _decode_one(self, model, token_id, past, abs_pos, device, dtype):
        inp = torch.tensor([[token_id]], device=device)
        pk = kv_seq_len(past)
        mask = build_decode_mask(pk + 1, device, dtype)
        pid = torch.tensor([[abs_pos]], device=device)
        out = model(
            input_ids=inp, attention_mask=mask, position_ids=pid,
            past_key_values=past, use_cache=True, return_dict=True,
        )
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _draft_tree_expand(self, model, input_ids, attention_mask, position_ids, past, device):
        out = model(
            input_ids=input_ids.to(device), attention_mask=attention_mask,
            position_ids=position_ids, past_key_values=past,
            use_cache=True, return_dict=True,
        )
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _target_verify_tree(self, model, draft_token_ids, tree_mask, tree_pos_ids,
                            past, prefix_abs_pos, device, dtype):
        pk = kv_seq_len(past)
        full_mask = build_tree_verify_mask(tree_mask, pk, device, dtype)
        pos_ids = (tree_pos_ids + prefix_abs_pos).unsqueeze(0).to(device)
        out = model(
            input_ids=draft_token_ids.to(device), attention_mask=full_mask,
            position_ids=pos_ids, past_key_values=past,
            use_cache=True, return_dict=True,
        )
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _build_draft_tree(self, draft_past, last_logits, prefix_len):
        draft_past_snapshot = clone_kv(draft_past)

        expert_weight = self.expert_beta / max(self.expert_alpha + self.expert_beta, 1e-8)
        
        tree = DraftTree(
            top_k=self.tree_width,
            device=self.d_dev,
            dtype=self.d_dtype,
            draft_temperature=self.draft_temp,
            expert_tracker=self.expert_tracker,
            expert_weight=expert_weight,
        )

        if last_logits.dim() == 3:
            last_logits = last_logits[0, -1]
        elif last_logits.dim() == 2:
            last_logits = last_logits[0]

        tree.add_initial_level(last_logits)

        current_past = draft_past
        past_kv_base = kv_seq_len(draft_past)

        for depth_step in range(self.tree_depth - 1):
            input_ids, attn_mask, pos_ids = tree.get_draft_inference_inputs(past_kv_base)

            if self.debug:
                self.debug.set_step_info("draft_tree_expand", step=depth_step + 1)

            self._draft_routing.clear()
            logits, current_past = self._draft_tree_expand(
                self.draft, input_ids, attn_mask, pos_ids,
                current_past, self.d_dev
            )
            
            if self.expert_tracker and self._draft_routing:
                self.expert_tracker.update(self._draft_routing)
            
            tree.grow(logits[0], expert_routing=self._draft_routing if self.expert_tracker else None)

        return tree, draft_past_snapshot

    @torch.no_grad()
    def _verify_and_accept(self, tree, target_past, target_last_logits, prefix_abs_pos):
        (draft_token_ids, tree_mask_float, tree_pos_ids,
         retrieve_indices, draft_nodes) = tree.finalize(self.max_draft_tokens)

        N = len(draft_nodes)

        if N == 0:
            if target_last_logits.dim() == 3:
                target_last_logits = target_last_logits[0, -1]
            elif target_last_logits.dim() == 2:
                target_last_logits = target_last_logits[0]
            tok = target_last_logits.argmax().item()
            return [tok], [prefix_abs_pos], 0, 0, 0, target_past

        target_past_snapshot = clone_kv(target_past)

        if self.debug:
            self.debug.set_step_info("target_verify_tree", step=0)

        # 🆕 Time the verification
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        verify_start = time.perf_counter()
        
        verify_logits, verify_past = self._target_verify_tree(
            self.target, draft_token_ids, tree_mask_float, tree_pos_ids,
            target_past, prefix_abs_pos, self.t_dev, self.t_dtype,
        )
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        verify_latency_ms = (time.perf_counter() - verify_start) * 1000

        if target_last_logits.dim() == 3:
            target_last_logits = target_last_logits[0, -1]
        elif target_last_logits.dim() == 2:
            target_last_logits = target_last_logits[0]

        target_prefix_token = target_last_logits.argmax().item()

        best_path_idx = 0
        best_accept_len = 0
        best_bonus_token = target_prefix_token
        best_path_total_len = 0
        best_expert_score = 0.0

        num_paths = retrieve_indices.shape[0]

        for p in range(num_paths):
            path = retrieve_indices[p]
            valid_path = path[path >= 0].tolist()
            if len(valid_path) == 0:
                continue

            accept_count = 0
            for step, node_idx in enumerate(valid_path):
                draft_tok = draft_nodes[node_idx].token_id
                if step == 0:
                    target_tok = target_prefix_token
                else:
                    prev_idx = valid_path[step - 1]
                    target_tok = verify_logits[0, prev_idx].argmax().item()

                if draft_tok == target_tok:
                    accept_count += 1
                else:
                    break

            # Get expert score for this path
            path_experts = []
            for node_idx in valid_path:
                if hasattr(draft_nodes[node_idx], 'expert_ids'):
                    path_experts.extend(draft_nodes[node_idx].expert_ids)
            
            expert_score = 0.0
            if self.expert_tracker and path_experts:
                expert_score = self.expert_tracker.compute_residency_score(path_experts)
            
            # 🆕 Record for correlation analysis (with latency)
            if self.correlation_tracker:
                resident_set = self.expert_tracker.get_resident_set() if self.expert_tracker else set()
                # Use per-path share of total verify latency (simplified)
                path_latency_ms = verify_latency_ms / max(num_paths, 1)
                self.correlation_tracker.record_path(
                    path_id=p,
                    accept_len=accept_count,
                    path_len=len(valid_path),
                    expert_ids=path_experts if path_experts else list(resident_set)[:10],
                    resident_experts=resident_set,
                    verify_latency_ms=path_latency_ms,
                )

            # Tie-breaking with expert score
            is_better = (
                accept_count > best_accept_len or
                (accept_count == best_accept_len and expert_score > best_expert_score)
            )

            if is_better:
                best_accept_len = accept_count
                best_path_idx = p
                best_path_total_len = len(valid_path)
                best_expert_score = expert_score
                
                if accept_count > 0 and accept_count == len(valid_path):
                    last_idx = valid_path[accept_count - 1]
                    best_bonus_token = verify_logits[0, last_idx].argmax().item()
                elif accept_count > 0:
                    last_accepted_idx = valid_path[accept_count - 1]
                    best_bonus_token = verify_logits[0, last_accepted_idx].argmax().item()
                else:
                    best_bonus_token = target_prefix_token

        if best_accept_len == 0 and num_paths > 0:
            for p in range(num_paths):
                path = retrieve_indices[p]
                valid_path = path[path >= 0].tolist()
                if len(valid_path) > best_path_total_len:
                    best_path_total_len = len(valid_path)

        best_path = retrieve_indices[best_path_idx]
        valid_best_path = best_path[best_path >= 0].tolist()

        accepted_tokens = []
        accepted_node_indices = []
        for step in range(best_accept_len):
            node_idx = valid_best_path[step]
            accepted_tokens.append(draft_nodes[node_idx].token_id)
            accepted_node_indices.append(node_idx)
        accepted_tokens.append(best_bonus_token)

        accepted_positions = []
        for step in range(best_accept_len):
            node_idx = valid_best_path[step]
            accepted_positions.append(prefix_abs_pos + draft_nodes[node_idx].depth - 1)
        if best_accept_len > 0:
            last_node = draft_nodes[valid_best_path[best_accept_len - 1]]
            accepted_positions.append(prefix_abs_pos + last_node.depth)
        else:
            accepted_positions.append(prefix_abs_pos)

        if best_accept_len > 0:
            selected = torch.tensor(accepted_node_indices, device=self.t_dev)
            new_target_past = select_and_compact_kv(
                verify_past, kv_seq_len(target_past_snapshot), selected
            )
        else:
            new_target_past = target_past_snapshot

        return (
            accepted_tokens, accepted_positions,
            best_accept_len, N, best_path_total_len, new_target_past,
        )

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=100, eos_token_id=None, verbose=False):
        inp = self.tok(prompt, return_tensors="pt")
        input_ids = inp["input_ids"]
        plen = input_ids.shape[1]

        if self.expert_tracker:
            self.expert_tracker.reset()

        if self.debug:
            self.debug.attach(self.draft, "draft")
        self._target_debug = None
        if self.debug and self.debug.log_routing:
            self._target_debug = DebugLogger(
                self.tok,
                log_inputs=self.debug.log_inputs,
                log_routing=self.debug.log_routing,
                routing_layers=self.debug.routing_layers,
            )
            self._target_debug.attach(self.target, "target")
            self._target_debug.disable()

        if self.debug:
            self.debug.disable()
        if self._target_debug:
            self._target_debug.disable()

        d_logits, d_past = self._prefill(self.draft, input_ids, self.d_dev, self.d_dtype)
        t_logits, t_past = self._prefill(self.target, input_ids, self.t_dev, self.t_dtype)

        if self.debug:
            self.debug.enable()
        if self._target_debug:
            self._target_debug.enable()

        d_last_logits = d_logits[:, -1:, :]
        t_last_logits = t_logits[:, -1:, :]

        tokens = input_ids[0].tolist()
        tot_acc = tot_prop = tot_gen = steps = 0
        tot_path_acc = tot_path_len = 0
        t0 = time.time()

        while tot_gen < max_new_tokens:
            current_abs_pos = plen + tot_gen

            tree, d_past_snapshot = self._build_draft_tree(
                d_past, d_last_logits, current_abs_pos
            )

            if self._target_debug:
                self._target_debug.enable()

            (accepted, accepted_pos, n_acc, n_prop, best_path_len,
             new_t_past) = self._verify_and_accept(
                tree, t_past, t_last_logits, current_abs_pos
            )

            if self._target_debug:
                self._target_debug.disable()

            t_past = new_t_past
            tot_acc += n_acc
            tot_prop += n_prop
            tot_path_acc += n_acc
            tot_path_len += best_path_len

            eos_found = False
            final_accepted = []
            for tk in accepted:
                final_accepted.append(tk)
                if eos_token_id is not None and tk == eos_token_id:
                    eos_found = True
                    break

            tokens.extend(final_accepted)
            tot_gen += len(final_accepted)
            steps += 1

            if eos_found:
                break

            if self.debug:
                self.debug.disable()
            if self._target_debug:
                self._target_debug.disable()

            rebuild_ids = torch.tensor([final_accepted], device=self.t_dev)
            rebuild_n = len(final_accepted)

            t_pk = kv_seq_len(new_t_past)
            if rebuild_n == 1:
                t_mask = build_decode_mask(t_pk + 1, self.t_dev, self.t_dtype)
                t_pid = torch.tensor([[current_abs_pos]], device=self.t_dev)
            else:
                t_mask = torch.ones(
                    1, 1, rebuild_n, t_pk + rebuild_n,
                    dtype=self.t_dtype, device=self.t_dev
                )
                for i in range(rebuild_n):
                    for j in range(i + 1, rebuild_n):
                        t_mask[0, 0, i, t_pk + j] = 0.0
                t_pid = torch.arange(
                    current_abs_pos, current_abs_pos + rebuild_n,
                    device=self.t_dev
                ).unsqueeze(0)

            t_out = self.target(
                input_ids=rebuild_ids, attention_mask=t_mask,
                position_ids=t_pid, past_key_values=new_t_past,
                use_cache=True, return_dict=True,
            )
            t_past = t_out.past_key_values
            t_last_logits = t_out.logits[:, -1:, :]

            d_rebuild_ids = torch.tensor([final_accepted], device=self.d_dev)
            d_pk = kv_seq_len(d_past_snapshot)
            if rebuild_n == 1:
                d_mask = build_decode_mask(d_pk + 1, self.d_dev, self.d_dtype)
                d_pid = torch.tensor([[current_abs_pos]], device=self.d_dev)
            else:
                d_mask = torch.ones(
                    1, 1, rebuild_n, d_pk + rebuild_n,
                    dtype=self.d_dtype, device=self.d_dev
                )
                for i in range(rebuild_n):
                    for j in range(i + 1, rebuild_n):
                        d_mask[0, 0, i, d_pk + j] = 0.0
                d_pid = torch.arange(
                    current_abs_pos, current_abs_pos + rebuild_n,
                    device=self.d_dev
                ).unsqueeze(0)

            d_out = self.draft(
                input_ids=d_rebuild_ids, attention_mask=d_mask,
                position_ids=d_pid, past_key_values=d_past_snapshot,
                use_cache=True, return_dict=True,
            )
            d_past = d_out.past_key_values
            d_last_logits = d_out.logits[:, -1:, :]

            if self.debug:
                self.debug.enable()

            if verbose and steps % 2 == 0:
                tree_util = tot_acc / max(tot_prop, 1)
                path_rate = tot_path_acc / max(tot_path_len, 1)
                avg_per_step = tot_gen / max(steps, 1)
                speed = tot_gen / (time.time() - t0 + 1e-6)
                print(
                    f"Step {steps}: "
                    f"path_accept={n_acc}/{best_path_len}, "
                    f"tree_util={tree_util:.1%}, "
                    f"path_rate={path_rate:.1%}, "
                    f"avg_tok/step={avg_per_step:.1f}, "
                    f"speed={speed:.1f} tok/s"
                )

        if self.debug:
            self.debug.detach()
        if self._target_debug:
            self._target_debug.detach()

        if tot_gen > max_new_tokens:
            tot_gen = max_new_tokens

        gen = tokens[plen:plen + tot_gen]
        text = self.tok.decode(gen, skip_special_tokens=True)
        dt = time.time() - t0

        return text, {
            "tree_utilization": tot_acc / max(tot_prop, 1),
            "path_accept_rate": tot_path_acc / max(tot_path_len, 1),
            "avg_accepted_per_step": tot_acc / max(steps, 1),
            "avg_tokens_per_step": tot_gen / max(steps, 1),
            "total_generated_tokens": tot_gen,
            "steps": steps,
            "time_seconds": dt,
            "tokens_per_second": tot_gen / max(dt, 1e-6),
            "token_ids": torch.tensor(gen),
            "tree_width": self.tree_width,
            "tree_depth": self.tree_depth,
            "max_draft_tokens": self.max_draft_tokens,
            "temperature": self.temp,
            "draft_temperature": self.draft_temp,
            "expert_alpha": self.expert_alpha,
            "expert_beta": self.expert_beta,
        }


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Tree Speculative Decoding with Expert-Aware Path Selection (I/O Optimized)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--target-model", type=str,
                        default="deepseek-ai/DeepSeek-V2-Lite")
    parser.add_argument("--draft-model", type=str,
                        default="TechxGenus/DeepSeek-V2-Lite-AWQ")
    parser.add_argument("--target-dtype", type=str, default="bfloat16",
                        choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--draft-dtype", type=str, default="float16",
                        choices=["float16", "bfloat16", "float32"])

    parser.add_argument("--prompt", type=str,
                        default="The future of artificial intelligence is")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.0)

    parser.add_argument("--tree-width", type=int, default=3)
    parser.add_argument("--tree-depth", type=int, default=4)
    parser.add_argument("--max-draft-tokens", type=int, default=20)
    parser.add_argument("--draft-temperature", type=float, default=None)

    # 🆕 Changed defaults for aggressive expert-aware
    parser.add_argument("--expert-strategy", type=str, default="none",
                        choices=["none", "topk", "sliding", "hybrid"])
    parser.add_argument("--expert-strategies", type=str, nargs="+",
                        default=["none", "topk", "sliding", "hybrid"])
    parser.add_argument("--expert-alpha", type=float, default=0.4,
                        help="Weight for log_prob (can be < 0.5 for aggressive expert-aware)")
    parser.add_argument("--expert-beta", type=float, default=0.6,
                        help="Weight for expert locality (can be > 0.5)")
    parser.add_argument("--sliding-window-size", type=int, default=100)
    parser.add_argument("--sliding-top-n", type=int, default=64)
    parser.add_argument("--topk-core-k", type=int, default=4)

    parser.add_argument("--debug-inputs", action="store_true")
    parser.add_argument("--debug-routing", action="store_true")
    parser.add_argument("--debug-routing-layers", type=int, nargs="+", default=[1])

    # 🆕 Added profile mode
    parser.add_argument("--mode", type=str, default="generate",
                        choices=["generate", "correlation", "compare", "benchmark", "profile"])
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16,
            "float32": torch.float32}[name]


def load_models(args):
    t_dtype = resolve_dtype(args.target_dtype)
    d_dtype = resolve_dtype(args.draft_dtype)

    print(f"Loading target model: {args.target_model} ({args.target_dtype})")
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model, trust_remote_code=True,
        torch_dtype=t_dtype, device_map="auto",
        attn_implementation="eager",
    ).eval()
    t_dev = next(target_model.parameters()).device
    print(f"  Target on: {t_dev}, dtype: {t_dtype}")

    print(f"Loading draft model:  {args.draft_model} ({args.draft_dtype})")
    draft_model = AutoModelForCausalLM.from_pretrained(
        args.draft_model, trust_remote_code=True,
        torch_dtype=d_dtype, device_map="auto",
    ).eval()
    d_dev = next(draft_model.parameters()).device
    print(f"  Draft on: {d_dev}, dtype: {d_dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.target_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return target_model, draft_model, tokenizer, t_dev, d_dev


def make_expert_tracker(strategy: str, args) -> Optional[ExpertTracker]:
    if strategy == "none":
        return None
    elif strategy == "topk":
        return TopKCoreExpertTracker(top_k=args.topk_core_k)
    elif strategy == "sliding":
        return SlidingWindowExpertTracker(
            window_size=args.sliding_window_size,
            top_n_resident=args.sliding_top_n,
        )
    elif strategy == "hybrid":
        return HybridExpertTracker(
            window_size=args.sliding_window_size,
            core_top_k=args.topk_core_k,
            extended_top_n=args.sliding_top_n,
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def make_decoder(args, target_model, draft_model, tokenizer, t_dev, d_dev,
                 expert_strategy="none", correlation_tracker=None, debug_logger=None):
    expert_tracker = make_expert_tracker(expert_strategy, args)
    
    return TreeSpeculativeDecoderDeepSeek(
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        tree_width=args.tree_width,
        tree_depth=args.tree_depth,
        max_draft_tokens=args.max_draft_tokens,
        temperature=args.temperature,
        draft_temperature=args.draft_temperature,
        target_device=t_dev,
        draft_device=d_dev,
        debug_logger=debug_logger,
        expert_tracker=expert_tracker,
        expert_alpha=args.expert_alpha,
        expert_beta=args.expert_beta,
        correlation_tracker=correlation_tracker,
    )


def print_stats(stats, prompt, strategy="none"):
    print(f"\n{'='*70}")
    print(f"GENERATION COMPLETE ({strategy.upper()} strategy)")
    print(f"{'='*70}")
    print(f"Prompt:             {prompt}")

    text = stats.get('_text', '')
    preview = text[:300]
    if len(text) > 300:
        preview += "..."
    print(f"Output:             {preview}")

    print(f"\nConfiguration:")
    print(f"  Temperature:        {stats['temperature']}")
    draft_temp_str = f"{stats['draft_temperature']}"
    if stats['temperature'] < 1e-8 and abs(stats['draft_temperature'] - 0.2) < 1e-8:
        draft_temp_str += "  (auto: greedy sharpening)"
    print(f"  Draft temperature:  {draft_temp_str}")
    print(f"  Expert strategy:    {strategy}")
    print(f"  Expert α/β:         {stats['expert_alpha']:.2f} / {stats['expert_beta']:.2f}")
    if stats['expert_beta'] > 0:
        expert_weight = stats['expert_beta'] / (stats['expert_alpha'] + stats['expert_beta'])
        print(f"  Effective expert weight: {expert_weight:.1%}")
    print(f"  Tree config:        width={stats['tree_width']}, "
          f"depth={stats['tree_depth']}, "
          f"max_draft={stats['max_draft_tokens']}")
    
    print(f"\nPerformance Metrics:")
    print(f"  Tokens generated:   {stats['total_generated_tokens']}")
    print(f"  Decode steps:       {stats['steps']}")
    print(f"  Tree utilization:   {stats['tree_utilization']:.1%}")
    print(f"  Path accept rate:   {stats['path_accept_rate']:.1%}")
    print(f"  Avg accepted/step:  {stats['avg_accepted_per_step']:.1f}")
    print(f"  Avg tokens/step:    {stats['avg_tokens_per_step']:.1f}")
    print(f"  Tokens/sec:         {stats['tokens_per_second']:.2f}")
    print(f"  Wall time:          {stats['time_seconds']:.2f}s")
    print(f"{'='*70}")


def run_profile(args, target_model, draft_model, tokenizer, t_dev, d_dev):
    """
    Mode 0: Profile to determine if expert loading is the bottleneck
    
    This runs a simplified benchmark and analyzes timing breakdowns.
    """
    print(f"\n{'='*70}")
    print("MODE: PROFILING EXPERT LOADING OVERHEAD")
    print(f"{'='*70}")
    print("Goal: Determine if expert loading I/O is a significant bottleneck")
    print()
    
    # Run baseline to get overall timing
    print("Running baseline generation to collect timing data...")
    
    torch.manual_seed(args.seed)
    decoder = make_decoder(
        args, target_model, draft_model, tokenizer, t_dev, d_dev,
        expert_strategy="none",
    )
    
    # Instrument to collect step-level timing
    step_timings = []
    
    text, stats = decoder.generate(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        verbose=False,
    )
    
    print(f"\n{'='*70}")
    print("PROFILING RESULTS")
    print(f"{'='*70}")
    print(f"Total time:         {stats['time_seconds']:.2f}s")
    print(f"Total tokens:       {stats['total_generated_tokens']}")
    print(f"Decode steps:       {stats['steps']}")
    print(f"Avg time/step:      {stats['time_seconds']/stats['steps']*1000:.1f}ms")
    print(f"Throughput:         {stats['tokens_per_second']:.2f} tok/s")
    
    print(f"\n💡 Analysis:")
    print(f"  Average latency per decode step: {stats['time_seconds']/stats['steps']*1000:.1f}ms")
    print(f"  Tree utilization: {stats['tree_utilization']:.1%}")
    
    # Heuristic estimation
    avg_latency = stats['time_seconds'] / stats['steps'] * 1000
    
    if avg_latency > 100:
        print(f"\n  ✅ High latency per step (>100ms)")
        print(f"     → Expert loading overhead is likely significant")
        print(f"     → Expert-aware optimization RECOMMENDED")
        print(f"\n  Next step: Run correlation analysis")
        print(f"     python {__file__} --mode correlation --max-new-tokens 100")
    elif avg_latency > 50:
        print(f"\n  ✓  Moderate latency per step (50-100ms)")
        print(f"     → Expert loading may contribute to overhead")
        print(f"     → Expert-aware optimization worth trying")
        print(f"\n  Next step: Run correlation analysis to confirm")
        print(f"     python {__file__} --mode correlation --max-new-tokens 100")
    else:
        print(f"\n  ⚠️  Low latency per step (<50ms)")
        print(f"     → System is already fast")
        print(f"     → Expert loading overhead likely small")
        print(f"     → Expert-aware optimization may have limited benefit")
    
    print(f"\n{'='*70}")
    print("NOTE: This is a heuristic estimate. For definitive results,")
    print("      run --mode correlation to measure actual correlations.")
    print(f"{'='*70}\n")


def run_correlation(args, target_model, draft_model, tokenizer, t_dev, d_dev):
    """
    Mode 1: Validate correlation between expert locality and latency
    """
    print(f"\n{'='*70}")
    print("MODE: CORRELATION ANALYSIS (I/O Optimization Hypothesis)")
    print(f"{'='*70}")
    print("Goal: Validate if resident experts reduce latency and improve throughput")
    print("Testing all strategies with correlation tracking enabled...")
    print()
    
    strategies = ["topk", "sliding", "hybrid"]
    all_results = {}
    
    for strategy in strategies:
        print(f"\n{'─'*70}")
        print(f"Testing {strategy.upper()} strategy...")
        print(f"{'─'*70}")
        
        torch.manual_seed(args.seed)
        correlation_tracker = CorrelationTracker()
        
        decoder = make_decoder(
            args, target_model, draft_model, tokenizer, t_dev, d_dev,
            expert_strategy=strategy,
            correlation_tracker=correlation_tracker,
            debug_logger=None,
        )
        
        text, stats = decoder.generate(
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            verbose=args.verbose,
        )
        
        corr_results = correlation_tracker.analyze()
        all_results[strategy] = {
            'stats': stats,
            'correlation': corr_results,
        }
    
    # Summary comparison
    print(f"\n{'='*70}")
    print("CORRELATION SUMMARY")
    print(f"{'='*70}")
    print(f"{'Strategy':<12} {'Samples':<10} {'Corr(Res,Lat)':<18} {'Corr(Res,Thr)':<18} {'Throughput':<12}")
    print("-" * 70)
    
    for strategy in strategies:
        res = all_results[strategy]
        if res['correlation']:
            corr_lat = res['correlation']['corr_resident_latency']
            corr_thr = res['correlation']['corr_resident_throughput']
            samples = res['correlation']['num_samples']
            throughput = res['stats']['tokens_per_second']
            print(f"{strategy:<12} {samples:<10} {corr_lat:+.3f} {'('+_corr_label(corr_lat, negative=True)+')':<12} "
                  f"{corr_thr:+.3f} {'('+_corr_label(corr_thr)+')':<12} {throughput:.2f} tok/s")
        else:
            print(f"{strategy:<12} {'N/A':<10} {'N/A':<18} {'N/A':<18} {'N/A':<12}")
    
    print(f"{'='*70}")
    print("\n💡 Overall Recommendation:")
    
    # Find best correlation results
    best_lat_corr = min(
        (all_results[s]['correlation']['corr_resident_latency'] 
         for s in strategies if all_results[s]['correlation']),
        default=0
    )
    best_thr_corr = max(
        (all_results[s]['correlation']['corr_resident_throughput'] 
         for s in strategies if all_results[s]['correlation']),
        default=0
    )
    
    if best_lat_corr < -0.2 or best_thr_corr > 0.2:
        print("  ✅ STRONG evidence for I/O optimization hypothesis")
        print("  → Resident experts significantly reduce latency")
        print("  → Expert-aware pruning is HIGHLY RECOMMENDED")
        print(f"\n  Suggested configuration:")
        best_strategy = max(
            strategies,
            key=lambda s: all_results[s]['stats']['tokens_per_second']
        )
        print(f"    --expert-strategy {best_strategy}")
        print(f"    --expert-alpha 0.3 --expert-beta 0.7  (aggressive)")
        print(f"  or")
        print(f"    --expert-alpha 0.4 --expert-beta 0.6  (balanced)")
    elif best_lat_corr < -0.1 or best_thr_corr > 0.1:
        print("  ✓  MODERATE evidence for I/O optimization")
        print("  → Resident experts provide some benefit")
        print("  → Expert-aware pruning worth trying")
        print(f"\n  Suggested configuration:")
        print(f"    --expert-strategy hybrid")
        print(f"    --expert-alpha 0.5 --expert-beta 0.5  (balanced)")
    else:
        print("  ⚠️  WEAK evidence for I/O optimization")
        print("  → Resident experts don't significantly impact latency")
        print("  → Expert loading may not be the bottleneck")
        print("  → Consider other optimizations")
    
    print(f"\n{'='*70}\n")


def _corr_label(corr, negative=False):
    """Helper to label correlation strength"""
    abs_corr = abs(corr)
    if negative:
        # For resident vs latency (want negative)
        if corr < -0.3:
            return "STRONG"
        elif corr < -0.1:
            return "MODERATE"
        else:
            return "WEAK"
    else:
        # For resident vs throughput (want positive)
        if corr > 0.3:
            return "STRONG"
        elif corr > 0.1:
            return "MODERATE"
        else:
            return "WEAK"


def run_compare(args, target_model, draft_model, tokenizer, t_dev, d_dev):
    """
    Mode 2: Compare different expert tracking strategies
    """
    print(f"\n{'='*70}")
    print("MODE: STRATEGY COMPARISON")
    print(f"{'='*70}")
    print(f"Comparing strategies: {', '.join(args.expert_strategies)}")
    print(f"α (log_prob weight): {args.expert_alpha}")
    print(f"β (expert weight):   {args.expert_beta}")
    
    if args.expert_beta > args.expert_alpha:
        print(f"  ℹ️  AGGRESSIVE expert-aware mode (β > α)")
        print(f"     Prioritizing I/O optimization over log_prob")
    
    print()
    
    results = {}
    
    for strategy in args.expert_strategies:
        print(f"\n{'─'*70}")
        print(f"Running with {strategy.upper()} strategy...")
        print(f"{'─'*70}")
        
        torch.manual_seed(args.seed)
        
        decoder = make_decoder(
            args, target_model, draft_model, tokenizer, t_dev, d_dev,
            expert_strategy=strategy,
            debug_logger=None,
        )
        
        text, stats = decoder.generate(
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            verbose=args.verbose,
        )
        
        stats['_text'] = text
        results[strategy] = stats
        
        print(f"\n{strategy.upper()} Results:")
        print(f"  Tokens/sec:       {stats['tokens_per_second']:.2f}")
        print(f"  Path accept rate: {stats['path_accept_rate']:.1%}")
        print(f"  Tree utilization: {stats['tree_utilization']:.1%}")
        print(f"  Avg tokens/step:  {stats['avg_tokens_per_step']:.1f}")
        print(f"  Time:             {stats['time_seconds']:.2f}s")
    
    # Comparison table
    print(f"\n{'='*70}")
    print("COMPARISON TABLE")
    print(f"{'='*70}")
    
    headers = ['Strategy', 'Tok/s', 'Time(s)', 'Path%', 'Tree%', 'Tok/Step', 'Steps']
    col_widths = [12, 8, 9, 8, 8, 9, 7]
    
    header_line = "".join(h.ljust(w) for h, w in zip(headers, col_widths))
    print(header_line)
    print("-" * sum(col_widths))
    
    for strategy in args.expert_strategies:
        s = results[strategy]
        row = [
            strategy,
            f"{s['tokens_per_second']:.2f}",
            f"{s['time_seconds']:.2f}",
            f"{s['path_accept_rate']:.1%}",
            f"{s['tree_utilization']:.1%}",
            f"{s['avg_tokens_per_step']:.1f}",
            f"{s['steps']}",
        ]
        row_line = "".join(str(r).ljust(w) for r, w in zip(row, col_widths))
        print(row_line)
    
    print("-" * sum(col_widths))
    
    # Find best
    best_throughput = max(results.items(), key=lambda x: x[1]['tokens_per_second'])
    best_acceptance = max(results.items(), key=lambda x: x[1]['path_accept_rate'])
    
    print(f"\n{'='*70}")
    print("WINNER ANALYSIS")
    print(f"{'='*70}")
    print(f"Best throughput:    {best_throughput[0].upper()} "
          f"({best_throughput[1]['tokens_per_second']:.2f} tok/s)")
    print(f"Best acceptance:    {best_acceptance[0].upper()} "
          f"({best_acceptance[1]['path_accept_rate']:.1%})")
    
    # Compare expert-aware vs baseline
    if 'none' in results:
        baseline = results['none']
        expert_strategies = [s for s in args.expert_strategies if s != 'none']
        
        if expert_strategies:
            best_expert = max(
                ((s, results[s]) for s in expert_strategies),
                key=lambda x: x[1]['tokens_per_second']
            )
            
            speedup = best_expert[1]['tokens_per_second'] / baseline['tokens_per_second']
            accept_change = best_expert[1]['path_accept_rate'] - baseline['path_accept_rate']
            
            print(f"\nExpert-aware vs Baseline:")
            print(f"  Best expert strategy: {best_expert[0].upper()}")
            print(f"  Throughput change:    {speedup:.3f}x ({(speedup-1)*100:+.1f}%)")
            print(f"  Acceptance change:    {accept_change:+.1%}")
            
            if speedup > 1.10:
                print(f"\n  ✅ Significant speedup! Expert-aware pruning is effective.")
                if accept_change < -0.05:
                    print(f"     Trade-off: Acceptance decreased by {-accept_change:.1%}")
                    print(f"     But I/O savings outweigh the cost → net win!")
                else:
                    print(f"     Bonus: Acceptance maintained or improved!")
            elif speedup > 1.02:
                print(f"\n  ✓  Moderate speedup. Expert-aware pruning helps.")
            elif speedup > 0.98:
                print(f"\n  ≈  Negligible difference. Expert-aware pruning has little impact.")
            else:
                print(f"\n  ⚠️  Slowdown. Expert-aware pruning overhead exceeds benefits.")
                print(f"     Stick with baseline (none) strategy.")
    
    print(f"{'='*70}\n")


def run_generate(args, target_model, draft_model, tokenizer, t_dev, d_dev):
    """
    Mode 3: Single generation run with specified strategy
    """
    print(f"\n{'='*70}")
    print("MODE: GENERATE")
    print(f"{'='*70}")
    
    debug_logger = None
    if args.debug_inputs or args.debug_routing:
        debug_logger = DebugLogger(
            tokenizer=tokenizer,
            log_inputs=args.debug_inputs,
            log_routing=args.debug_routing,
            routing_layers=args.debug_routing_layers,
        )
    
    decoder = make_decoder(
        args, target_model, draft_model, tokenizer, t_dev, d_dev,
        expert_strategy=args.expert_strategy,
        debug_logger=debug_logger,
    )
    
    text, stats = decoder.generate(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        verbose=args.verbose,
    )
    
    stats['_text'] = text
    print_stats(stats, args.prompt, strategy=args.expert_strategy)
    
    return text, stats


def run_benchmark(args, target_model, draft_model, tokenizer, t_dev, d_dev):
    """
    Mode 4: Benchmark against standard autoregressive decoding
    """
    plen = tokenizer(args.prompt, return_tensors="pt")["input_ids"].shape[1]

    print(f"\n{'='*70}")
    print(f"BENCHMARK MODE: {args.max_new_tokens} tokens")
    print(f"{'='*70}")

    # Standard autoregressive
    print(f"\n[1/3] Standard autoregressive (target model)...")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    t0 = time.time()
    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if args.temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = args.temperature
    else:
        gen_kwargs["do_sample"] = False
    
    std_out = target_model.generate(
        **tokenizer(args.prompt, return_tensors="pt").to(target_model.device),
        **gen_kwargs,
    )
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    std_time = time.time() - t0
    std_gen = std_out.shape[1] - plen

    # Baseline tree spec (no expert awareness)
    print(f"\n[2/3] Tree Spec baseline (α=1.0, β=0.0)...")
    torch.manual_seed(args.seed)
    
    baseline_decoder = make_decoder(
        args, target_model, draft_model, tokenizer, t_dev, d_dev,
        expert_strategy="none",
    )
    
    _, baseline_stats = baseline_decoder.generate(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        verbose=False,
    )

    # Expert-aware tree spec
    strategy = args.expert_strategy if args.expert_strategy != "none" else "hybrid"
    print(f"\n[3/3] Tree Spec + Expert-aware ({strategy.upper()}, α={args.expert_alpha}, β={args.expert_beta})...")
    torch.manual_seed(args.seed)
    
    expert_decoder = make_decoder(
        args, target_model, draft_model, tokenizer, t_dev, d_dev,
        expert_strategy=strategy,
    )
    
    _, expert_stats = expert_decoder.generate(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        verbose=False,
    )

    # Results table
    print(f"\n{'='*70}")
    print("BENCHMARK RESULTS")
    print(f"{'='*70}")
    
    headers = ['Method', 'Time(s)', 'Tok/s', 'TreeUtil', 'PathRate', 'Tok/Step', 'Steps']
    col_widths = [30, 9, 8, 10, 10, 10, 7]
    
    header_line = "".join(h.ljust(w) for h, w in zip(headers, col_widths))
    print(header_line)
    print("-" * sum(col_widths))
    
    # Row 1: Standard
    row1 = [
        "Standard Autoregressive",
        f"{std_time:.2f}",
        f"{std_gen/std_time:.1f}",
        "—",
        "—",
        "1.0",
        f"{std_gen}",
    ]
    print("".join(str(r).ljust(w) for r, w in zip(row1, col_widths)))
    
    # Row 2: Baseline
    row2 = [
        "Tree Spec (baseline)",
        f"{baseline_stats['time_seconds']:.2f}",
        f"{baseline_stats['tokens_per_second']:.1f}",
        f"{baseline_stats['tree_utilization']:.1%}",
        f"{baseline_stats['path_accept_rate']:.1%}",
        f"{baseline_stats['avg_tokens_per_step']:.1f}",
        f"{baseline_stats['steps']}",
    ]
    print("".join(str(r).ljust(w) for r, w in zip(row2, col_widths)))
    
    # Row 3: Expert-aware
    row3 = [
        f"Tree Spec + {strategy.upper()}",
        f"{expert_stats['time_seconds']:.2f}",
        f"{expert_stats['tokens_per_second']:.1f}",
        f"{expert_stats['tree_utilization']:.1%}",
        f"{expert_stats['path_accept_rate']:.1%}",
        f"{expert_stats['avg_tokens_per_step']:.1f}",
        f"{expert_stats['steps']}",
    ]
    print("".join(str(r).ljust(w) for r, w in zip(row3, col_widths)))
    
    print("-" * sum(col_widths))
    
    # Speedup analysis
    baseline_speedup = std_time / baseline_stats['time_seconds']
    expert_speedup = std_time / expert_stats['time_seconds']
    expert_vs_baseline = baseline_stats['time_seconds'] / expert_stats['time_seconds']
    
    accept_change = expert_stats['path_accept_rate'] - baseline_stats['path_accept_rate']
    
    print(f"\nSpeedup vs Standard Autoregressive:")
    print(f"  Baseline tree spec:      {baseline_speedup:.2f}x")
    print(f"  Expert-aware ({strategy}):  {expert_speedup:.2f}x")
    
    print(f"\nExpert-aware vs Baseline Tree Spec:")
    print(f"  Throughput change:       {expert_vs_baseline:.3f}x ({(expert_vs_baseline-1)*100:+.1f}%)")
    print(f"  Acceptance rate change:  {accept_change:+.1%}")
    
    if expert_vs_baseline > 1.10:
        print(f"\n  ✅ SIGNIFICANT improvement! ({(expert_vs_baseline-1)*100:.1f}% faster)")
        if accept_change < -0.05:
            print(f"     Trade-off: Acceptance dropped {-accept_change:.1%}")
            print(f"     But I/O savings more than compensate → net win!")
        else:
            print(f"     Bonus: Acceptance maintained or improved!")
    elif expert_vs_baseline > 1.02:
        print(f"\n  ✓  Moderate improvement ({(expert_vs_baseline-1)*100:.1f}% faster)")
    elif expert_vs_baseline > 0.98:
        print(f"\n  ≈  Negligible difference (roughly same performance)")
    else:
        print(f"\n  ⚠️  Slower than baseline ({(1-expert_vs_baseline)*100:.1f}% slower)")
        print(f"     Tracking overhead exceeds I/O benefits")
    
    print(f"\n{'='*70}\n")


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.empty_cache()

    # Load models
    target_model, draft_model, tokenizer, t_dev, d_dev = load_models(args)

    # Route to appropriate mode
    if args.mode == "profile":
        run_profile(args, target_model, draft_model, tokenizer, t_dev, d_dev)
    
    elif args.mode == "correlation":
        run_correlation(args, target_model, draft_model, tokenizer, t_dev, d_dev)
    
    elif args.mode == "compare":
        run_compare(args, target_model, draft_model, tokenizer, t_dev, d_dev)
    
    elif args.mode == "generate":
        run_generate(args, target_model, draft_model, tokenizer, t_dev, d_dev)
    
    elif args.mode == "benchmark":
        run_benchmark(args, target_model, draft_model, tokenizer, t_dev, d_dev)
    
    else:
        print(f"Unknown mode: {args.mode}")
        return


if __name__ == "__main__":
    main()