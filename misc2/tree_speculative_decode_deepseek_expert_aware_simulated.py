#!/usr/bin/env python3
"""
Tree Speculative Decoding with Expert Cache Simulation

CRITICAL: This version SIMULATES expert loading overhead by:
1. Limiting GPU cache to N experts (e.g., 64 out of total unique expert slots)
2. Adding artificial latency for cache misses (expert_size / bandwidth)
3. Using LRU eviction policy

Key fixes from previous version:
  - Hooks installed on ALL MoE layers (not just layer 1)
  - Expert IDs encoded as (layer_idx * num_experts_per_layer + expert_id)
    so experts from different layers are distinct cache entries
  - Creates much larger expert address space (e.g. 27 layers x 64 = 1728 slots)
    so the 64-slot cache is actually stressed
  - Profile mode uses a real expert tracker so hooks fire and data flows
  - Expert IDs accumulated along tree paths so every node has experts
  - Routing captured during prefill and rebuild steps

Usage:
  # Step 1: Profile with simulation
  python tree_speculative_decoder.py \
      --mode profile \
      --simulate-expert-cache \
      --max-resident-experts 64 \
      --max-new-tokens 50

  # Step 2: Correlation with simulation
  python tree_speculative_decoder.py \
      --mode correlation \
      --simulate-expert-cache \
      --max-resident-experts 64 \
      --max-new-tokens 100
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


# ============================================================================
# Expert Cache Simulator
# ============================================================================

class ExpertCacheSimulator:
    """
    Simulates limited GPU expert cache with artificial loading overhead.

    Expert IDs are encoded as (layer_idx * num_experts_per_layer + local_id)
    so the total address space is num_moe_layers * num_experts_per_layer.
    """

    def __init__(
        self,
        max_resident_experts: int = 64,
        expert_size_mb: float = 45.0,
        bandwidth_gbps: float = 16.0,
        enable_overhead: bool = True,
    ):
        self.max_resident = max_resident_experts
        self.expert_size_mb = expert_size_mb
        self.bandwidth_gbps = bandwidth_gbps
        self.enable_overhead = enable_overhead
        self.cache: deque = deque(maxlen=max_resident_experts)
        self.total_accesses = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_loading_time_ms = 0.0
        self.load_time_per_expert_ms = (expert_size_mb / 1024) / bandwidth_gbps * 1000

        print(f"\n🔧 Expert Cache Simulator Initialized:")
        print(f"  Max resident experts: {max_resident_experts}")
        print(f"  Expert size:          {expert_size_mb:.1f} MB")
        print(f"  PCIe bandwidth:       {bandwidth_gbps:.1f} GB/s")
        print(f"  Loading time/expert:  {self.load_time_per_expert_ms:.2f} ms")
        print(f"  Overhead enabled:     {enable_overhead}\n")

    def access_experts(self, expert_ids: List[int]) -> float:
        if not self.enable_overhead or not expert_ids:
            return 0.0
        loading_time_ms = 0.0
        unique_experts = list(dict.fromkeys(expert_ids))
        for eid in unique_experts:
            self.total_accesses += 1
            if eid in self.cache:
                self.cache_hits += 1
                self.cache.remove(eid)
                self.cache.append(eid)
            else:
                self.cache_misses += 1
                loading_time_ms += self.load_time_per_expert_ms
                self.cache.append(eid)
        self.total_loading_time_ms += loading_time_ms
        return loading_time_ms

    def get_resident_experts(self) -> Set[int]:
        return set(self.cache)

    def get_stats(self) -> Dict:
        hit_rate = self.cache_hits / max(self.total_accesses, 1)
        return {
            'total_accesses': self.total_accesses,
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'hit_rate': hit_rate,
            'miss_rate': 1 - hit_rate,
            'total_loading_time_ms': self.total_loading_time_ms,
            'avg_loading_per_miss_ms': self.total_loading_time_ms / max(self.cache_misses, 1),
        }

    def reset(self):
        self.cache.clear()
        self.total_accesses = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_loading_time_ms = 0.0

    def print_stats(self):
        stats = self.get_stats()
        print(f"\n{'='*70}")
        print("EXPERT CACHE STATISTICS")
        print(f"{'='*70}")
        print(f"Total accesses:        {stats['total_accesses']}")
        print(f"Cache hits:            {stats['cache_hits']} ({stats['hit_rate']:.1%})")
        print(f"Cache misses:          {stats['cache_misses']} ({stats['miss_rate']:.1%})")
        print(f"Total loading time:    {stats['total_loading_time_ms']:.1f} ms")
        print(f"Avg loading per miss:  {stats['avg_loading_per_miss_ms']:.2f} ms")
        print(f"{'='*70}\n")


# ============================================================================
# Correlation Tracker
# ============================================================================

@dataclass
class PathMetrics:
    path_id: int
    accept_len: int
    path_len: int
    expert_ids: List[int]
    resident_ratio: float
    diversity: float
    verify_latency_ms: float
    net_throughput: float
    simulated_loading_ms: float = 0.0


class CorrelationTracker:
    def __init__(self):
        self.path_metrics: List[PathMetrics] = []

    def record_path(self, path_id, accept_len, path_len, expert_ids,
                    resident_experts, verify_latency_ms, simulated_loading_ms=0.0):
        if not expert_ids:
            return
        resident_count = sum(1 for e in expert_ids if e in resident_experts)
        resident_ratio = resident_count / len(expert_ids)
        diversity = len(set(expert_ids)) / len(expert_ids)
        net_throughput = accept_len / max(verify_latency_ms, 0.1)
        self.path_metrics.append(PathMetrics(
            path_id=path_id, accept_len=accept_len, path_len=path_len,
            expert_ids=expert_ids, resident_ratio=resident_ratio,
            diversity=diversity, verify_latency_ms=verify_latency_ms,
            net_throughput=net_throughput, simulated_loading_ms=simulated_loading_ms,
        ))

    def analyze(self):
        if len(self.path_metrics) < 10:
            print(f"⚠️  Too few samples ({len(self.path_metrics)}) for correlation analysis")
            return None

        accept_rates = np.array([m.accept_len / max(m.path_len, 1) for m in self.path_metrics])
        resident_ratios = np.array([m.resident_ratio for m in self.path_metrics])
        diversities = np.array([m.diversity for m in self.path_metrics])
        latencies = np.array([m.verify_latency_ms for m in self.path_metrics])
        net_throughputs = np.array([m.net_throughput for m in self.path_metrics])
        simulated_loadings = np.array([m.simulated_loading_ms for m in self.path_metrics])

        def safe_corrcoef(x, y):
            if np.std(x) < 1e-9 or np.std(y) < 1e-9:
                return np.nan
            return np.corrcoef(x, y)[0, 1]

        corr_resident_latency = safe_corrcoef(resident_ratios, latencies)
        corr_resident_throughput = safe_corrcoef(resident_ratios, net_throughputs)
        corr_resident_accept = safe_corrcoef(resident_ratios, accept_rates)
        corr_diversity_accept = safe_corrcoef(diversities, accept_rates)
        corr_resident_loading = safe_corrcoef(resident_ratios, simulated_loadings)

        def fmt(name, val):
            return f"  {name}  {val:+.3f}" if not np.isnan(val) else f"  {name}  N/A (zero variance)"

        print(f"\n{'='*70}")
        print("CORRELATION ANALYSIS (I/O Optimization with Simulation)")
        print(f"{'='*70}")
        print(f"Total paths analyzed: {len(self.path_metrics)}")

        print(f"\n🎯 PRIMARY METRICS (Simulated I/O):")
        print(fmt("Resident Ratio vs Simulated Loading:", corr_resident_loading))
        if not np.isnan(corr_resident_loading):
            if corr_resident_loading < -0.3:
                print(f"    ✅ STRONG negative correlation - Higher resident -> less loading!")
            elif corr_resident_loading < -0.1:
                print(f"    ✓  MODERATE negative correlation")
            else:
                print(f"    ⚠️  WEAK correlation")

        print(fmt("Resident Ratio vs Total Latency:    ", corr_resident_latency))
        if not np.isnan(corr_resident_latency):
            if corr_resident_latency < -0.2:
                print(f"    ✅ NEGATIVE correlation - Resident experts REDUCE latency!")
            elif corr_resident_latency < -0.1:
                print(f"    ✓  Moderate benefit")
            else:
                print(f"    ⚠️  No clear latency benefit")

        print(fmt("Resident Ratio vs Net Throughput:   ", corr_resident_throughput))
        if not np.isnan(corr_resident_throughput):
            if corr_resident_throughput > 0.2:
                print(f"    ✅ POSITIVE correlation - Resident experts IMPROVE throughput!")
            elif corr_resident_throughput > 0.1:
                print(f"    ✓  Moderate benefit")
            else:
                print(f"    ⚠️  No clear throughput benefit")

        print(f"\n📊 SECONDARY METRICS (Acceptance):")
        print(fmt("Resident Ratio vs Acceptance Rate:  ", corr_resident_accept))
        if not np.isnan(corr_resident_accept):
            if corr_resident_accept < -0.2:
                print(f"    ⚠️  Trade-off: Resident bias reduces acceptance")
            elif corr_resident_accept > 0.2:
                print(f"    ✅ Bonus: Resident experts also improve acceptance!")
            else:
                print(f"    ≈  No significant impact on acceptance")
        print(fmt("Expert Diversity vs Acceptance:     ", corr_diversity_accept))

        print(f"\n📈 Distribution:")
        print(f"  Latency (ms):       mean={latencies.mean():.1f}, "
              f"p25={np.percentile(latencies, 25):.1f}, p75={np.percentile(latencies, 75):.1f}")
        print(f"  Simulated Loading:  mean={simulated_loadings.mean():.1f} ms, "
              f"p25={np.percentile(simulated_loadings, 25):.1f}, p75={np.percentile(simulated_loadings, 75):.1f}")
        print(f"  Resident Ratio:     mean={resident_ratios.mean():.1%}, "
              f"p25={np.percentile(resident_ratios, 25):.1%}, p75={np.percentile(resident_ratios, 75):.1%}, "
              f"std={np.std(resident_ratios):.1%}")
        print(f"  Acceptance Rate:    mean={accept_rates.mean():.1%}, "
              f"p25={np.percentile(accept_rates, 25):.1%}, p75={np.percentile(accept_rates, 75):.1%}")

        print(f"\n💡 Recommendation:")
        if np.std(resident_ratios) < 0.01:
            print(f"  ⚠️  WARNING: Resident ratios have near-zero variance ({np.std(resident_ratios):.3f})")
            print(f"  -> All paths have similar resident ratios")
            print(f"  -> Try: 1. Decrease --max-resident-experts  2. Increase tree width/depth")
        elif not np.isnan(corr_resident_loading) and corr_resident_loading < -0.2:
            print("  ✅ Expert-aware pruning is RECOMMENDED (simulated benefit)")
            print("  -> Suggested: alpha=0.3-0.4, beta=0.6-0.7")
        elif not np.isnan(corr_resident_loading) and corr_resident_loading < -0.1:
            print("  ✓  Expert-aware pruning may help (moderate)")
            print("  -> Suggested: alpha=0.5-0.6, beta=0.4-0.5")
        else:
            print("  ⚠️  No clear benefit from expert-aware pruning")
        print(f"{'='*70}\n")

        return {
            'corr_resident_latency': corr_resident_latency,
            'corr_resident_throughput': corr_resident_throughput,
            'corr_resident_accept': corr_resident_accept,
            'corr_diversity_accept': corr_diversity_accept,
            'corr_resident_loading': corr_resident_loading,
            'num_samples': len(self.path_metrics),
            'resident_ratio_std': np.std(resident_ratios),
        }


# ============================================================================
# Expert Tracking Strategies
# ============================================================================

class ExpertTracker:
    def update(self, expert_routing: Dict[int, List[int]]):
        raise NotImplementedError

    def get_resident_set(self) -> Set[int]:
        raise NotImplementedError

    def compute_residency_score(self, expert_ids: List[int]) -> float:
        if not expert_ids:
            return 0.0
        resident = self.get_resident_set()
        return sum(1 for e in expert_ids if e in resident) / len(expert_ids)

    def reset(self):
        pass


class TopKCoreExpertTracker(ExpertTracker):
    def __init__(self, top_k: int = 4):
        self.top_k = top_k
        self.current_experts: Set[int] = set()

    def update(self, expert_routing: Dict[int, List[int]]):
        self.current_experts.clear()
        for expert_list in expert_routing.values():
            self.current_experts.update(expert_list[:self.top_k])

    def get_resident_set(self) -> Set[int]:
        return self.current_experts

    def reset(self):
        self.current_experts.clear()


class SlidingWindowExpertTracker(ExpertTracker):
    def __init__(self, window_size=100, top_n_resident=64, top_k_per_token=4):
        self.window_size = window_size
        self.top_n_resident = top_n_resident
        self.top_k_per_token = top_k_per_token
        self.history = deque(maxlen=window_size)
        self.current_step = 0

    def update(self, expert_routing: Dict[int, List[int]]):
        for expert_list in expert_routing.values():
            for rank, eid in enumerate(expert_list[:self.top_k_per_token]):
                self.history.append((eid, 1.0 / (rank + 1), self.current_step))
        self.current_step += 1

    def get_resident_set(self) -> Set[int]:
        if not self.history:
            return set()
        freq = Counter()
        for eid, weight, step in self.history:
            recency = 1.0 + 0.1 * (step - self.current_step + self.window_size) / self.window_size
            freq[eid] += weight * recency
        return set(eid for eid, _ in freq.most_common(self.top_n_resident))

    def reset(self):
        self.history.clear()
        self.current_step = 0


class HybridExpertTracker(ExpertTracker):
    def __init__(self, window_size=100, core_top_k=4, extended_top_n=60):
        self.core = TopKCoreExpertTracker(top_k=core_top_k)
        self.window = SlidingWindowExpertTracker(window_size=window_size,
                                                  top_n_resident=extended_top_n, top_k_per_token=6)

    def update(self, expert_routing: Dict[int, List[int]]):
        self.core.update(expert_routing)
        self.window.update(expert_routing)

    def get_resident_set(self) -> Set[int]:
        return self.core.get_resident_set() | self.window.get_resident_set()

    def reset(self):
        self.core.reset()
        self.window.reset()


# ============================================================================
# Tree Data Structures
# ============================================================================

@dataclass
class TreeNode:
    token_id: int
    log_prob: float
    cumulative_log_prob: float
    parent: Optional['TreeNode']
    depth: int
    node_id: int
    children: List['TreeNode'] = field(default_factory=list)
    expert_score: float = 0.0
    expert_ids: List[int] = field(default_factory=list)


class DraftTree:
    def __init__(self, top_k, device, dtype, draft_temperature=1.0,
                 expert_tracker=None, expert_weight=0.0):
        self.top_k = top_k
        self.device = device
        self.dtype = dtype
        self.draft_temperature = draft_temperature
        self.expert_tracker = expert_tracker
        self.expert_weight = expert_weight
        self.root = TreeNode(token_id=-1, log_prob=0.0, cumulative_log_prob=0.0,
                             parent=None, depth=0, node_id=-1)
        self.active_leaves: List[TreeNode] = []
        self._node_counter = 0
        self._inference_mask = torch.eye(top_k, device=device, dtype=dtype)[None, None]

    def _sharpened_log_probs(self, logits):
        if self.draft_temperature < 1e-8:
            indices = logits.argmax(dim=-1, keepdim=True)
            lp = torch.full_like(logits, float('-inf'))
            lp.scatter_(-1, indices, 0.0)
            return lp
        return F.log_softmax(logits / self.draft_temperature, dim=-1)

    def add_initial_level(self, logits, expert_routing=None):
        if logits.dim() == 2:
            logits = logits[0]
        log_probs = self._sharpened_log_probs(logits)
        topk = torch.topk(log_probs, self.top_k)

        init_experts: List[int] = []
        init_score = 0.0
        if expert_routing:
            max_idx = max(expert_routing.keys())
            init_experts = expert_routing.get(max_idx, [])
            if self.expert_tracker and self.expert_weight > 0 and init_experts:
                init_score = self.expert_tracker.compute_residency_score(init_experts)

        for i in range(self.top_k):
            node = TreeNode(
                token_id=topk.indices[i].item(), log_prob=topk.values[i].item(),
                cumulative_log_prob=topk.values[i].item(), parent=self.root,
                depth=1, node_id=self._node_counter,
                expert_score=init_score, expert_ids=list(init_experts),
            )
            self.root.children.append(node)
            self._node_counter += 1
            self.active_leaves.append(node)

    def grow(self, logits, expert_routing=None):
        log_probs = self._sharpened_log_probs(logits)
        topk = torch.topk(log_probs, self.top_k, dim=-1)
        candidates = []
        for i, parent in enumerate(self.active_leaves):
            cur_experts = expert_routing.get(i, []) if expert_routing else []
            cur_score = 0.0
            if cur_experts and self.expert_tracker and self.expert_weight > 0:
                cur_score = self.expert_tracker.compute_residency_score(cur_experts)

            for j in range(self.top_k):
                lp = topk.values[i, j].item()
                cum = parent.cumulative_log_prob + lp
                if self.expert_weight > 0:
                    combined = (1 - self.expert_weight) * cum + self.expert_weight * cur_score
                else:
                    combined = cum
                accum_experts = list(parent.expert_ids) + list(cur_experts)
                child = TreeNode(
                    token_id=topk.indices[i, j].item(), log_prob=lp,
                    cumulative_log_prob=cum, parent=parent,
                    depth=parent.depth + 1, node_id=self._node_counter,
                    expert_score=cur_score, expert_ids=accum_experts,
                )
                child._combined_score = combined
                parent.children.append(child)
                self._node_counter += 1
                candidates.append(child)

        candidates.sort(key=lambda n: n._combined_score, reverse=True)
        new_leaves = candidates[:self.top_k]
        parent_map = {id(leaf): i for i, leaf in enumerate(self.active_leaves)}
        parent_indices = torch.tensor([parent_map[id(n.parent)] for n in new_leaves], device=self.device)
        inherited = self._inference_mask[:, :, parent_indices, :]
        self_attn = torch.eye(self.top_k, device=self.device, dtype=self.dtype)[None, None]
        self._inference_mask = torch.cat([inherited, self_attn], dim=3)
        self.active_leaves = new_leaves

    def get_draft_inference_inputs(self, past_kv_len):
        ids = torch.tensor([[n.token_id for n in self.active_leaves]], device=self.device)
        depth = self.active_leaves[0].depth
        pos = torch.full_like(ids, past_kv_len + depth - 1)
        past_attend = torch.ones(1, 1, self.top_k, past_kv_len, dtype=self.dtype, device=self.device)
        attn = torch.cat([past_attend, self._inference_mask], dim=3)
        return ids, attn, pos

    def get_all_nodes_bfs(self):
        result, queue = [], list(self.root.children)
        while queue:
            node = queue.pop(0)
            result.append(node)
            queue.extend(node.children)
        return result

    def finalize(self, max_draft_tokens):
        all_nodes = self.get_all_nodes_bfs()
        if all_nodes and hasattr(all_nodes[0], '_combined_score'):
            all_nodes.sort(key=lambda n: n._combined_score, reverse=True)
        else:
            all_nodes.sort(key=lambda n: n.cumulative_log_prob, reverse=True)
        draft_nodes = all_nodes[:max_draft_tokens]
        draft_nodes.sort(key=lambda n: n.node_id)
        N = len(draft_nodes)
        token_ids = torch.tensor([[n.token_id for n in draft_nodes]], device=self.device)
        tree_pos = torch.tensor([n.depth - 1 for n in draft_nodes], device=self.device)
        id_to_idx = {n.node_id: i for i, n in enumerate(draft_nodes)}
        mask = torch.eye(N, device=self.device, dtype=torch.bool)
        for i, node in enumerate(draft_nodes):
            c = node.parent
            while c is not None and c.node_id in id_to_idx:
                mask[i, id_to_idx[c.node_id]] = True
                c = c.parent
        mask_float = mask.to(self.dtype).unsqueeze(0).unsqueeze(0)
        dns = set(id(n) for n in draft_nodes)
        leaves = [n for n in draft_nodes if not any(id(c) in dns for c in n.children)]
        max_d = max(n.depth for n in draft_nodes) if draft_nodes else 0
        paths = []
        for leaf in leaves:
            p, c = [], leaf
            while c.parent is not None and c.node_id in id_to_idx:
                p.append(id_to_idx[c.node_id])
                c = c.parent
            paths.append(list(reversed(p)))
        ret = torch.full((len(paths), max_d), -1, dtype=torch.long, device=self.device)
        for i, p in enumerate(paths):
            ret[i, :len(p)] = torch.tensor(p, dtype=torch.long, device=self.device)
        return token_ids, mask_float, tree_pos, ret, draft_nodes


# ============================================================================
# Utility Functions
# ============================================================================

def build_prefill_mask(seq_len, device, dtype):
    return torch.tril(torch.ones(seq_len, seq_len, dtype=dtype, device=device)).unsqueeze(0).unsqueeze(0)

def build_decode_mask(kv_len, device, dtype):
    return torch.ones(1, 1, 1, kv_len, dtype=dtype, device=device)

def build_tree_verify_mask(tree_mask_float, past_kv_len, device, dtype):
    N = tree_mask_float.shape[2]
    prefix = torch.ones(1, 1, N, past_kv_len, dtype=dtype, device=device)
    return torch.cat([prefix, tree_mask_float.to(dtype=dtype, device=device)], dim=3)

def clone_kv(pkv):
    if pkv is None: return None
    return tuple(tuple(t.clone() for t in layer) for layer in pkv)

def kv_seq_len(pkv):
    if pkv is None or len(pkv) == 0: return 0
    return pkv[0][0].shape[2]

def select_and_compact_kv(pkv, prefix_len, selected_indices):
    if pkv is None: return None
    result = []
    for layer in pkv:
        nl = []
        for t in layer:
            idx = selected_indices.to(t.device)
            nl.append(torch.cat([t[:, :, :prefix_len, :], t[:, :, prefix_len:, :][:, :, idx, :]], dim=2))
        result.append(tuple(nl))
    return tuple(result)

def get_model_dtype(model):
    return next(model.parameters()).dtype


# ============================================================================
# Decoder with Expert Cache Simulation
# ============================================================================

class TreeSpeculativeDecoderDeepSeek:
    def __init__(self, target_model, draft_model, tokenizer,
                 tree_width=3, tree_depth=4, max_draft_tokens=20,
                 temperature=0.0, draft_temperature=None,
                 target_device=None, draft_device=None,
                 expert_tracker=None, expert_alpha=1.0, expert_beta=0.0,
                 correlation_tracker=None, expert_cache_sim=None):
        self.target = target_model.eval()
        self.draft = draft_model.eval()
        self.tok = tokenizer
        self.tree_width = tree_width
        self.tree_depth = tree_depth
        self.max_draft_tokens = max_draft_tokens
        self.temp = temperature
        self.expert_tracker = expert_tracker
        self.expert_alpha = expert_alpha
        self.expert_beta = expert_beta
        self.correlation_tracker = correlation_tracker
        self.expert_cache_sim = expert_cache_sim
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
        self._num_experts_per_layer = 64
        self._expert_hooks = []
        # Always set up hooks if we have either tracker or cache simulator
        if self.expert_tracker or self.expert_cache_sim:
            self._setup_expert_hooks()

    def _setup_expert_hooks(self):
        moe_layers = self._find_all_moe_layers(self.draft)
        if not moe_layers:
            print("⚠️  WARNING: No MoE gate layers found in draft model!")
            return
        num_hooked = 0
        for layer_idx, gate_module in moe_layers:
            ne = self._detect_num_experts(gate_module)
            if ne > 0:
                self._num_experts_per_layer = ne

            def make_hook(li):
                def routing_hook(module, inp, out):
                    if isinstance(out, tuple):
                        topk_idx = out[0]
                    else:
                        scores = torch.softmax(out.float(), dim=-1)
                        _, topk_idx = torch.topk(scores, k=min(6, scores.shape[-1]), dim=-1)
                    for token_idx in range(topk_idx.shape[0]):
                        local = topk_idx[token_idx].cpu().tolist()
                        global_ids = [li * self._num_experts_per_layer + eid for eid in local]
                        if token_idx not in self._draft_routing:
                            self._draft_routing[token_idx] = []
                        self._draft_routing[token_idx].extend(global_ids)
                return routing_hook

            h = gate_module.register_forward_hook(make_hook(layer_idx))
            self._expert_hooks.append(h)
            num_hooked += 1

        total_slots = num_hooked * self._num_experts_per_layer
        print(f"📡 Expert hooks installed on {num_hooked} MoE layers")
        print(f"   Experts per layer: {self._num_experts_per_layer}")
        print(f"   Total expert address space: {total_slots}")
        if self.expert_cache_sim:
            print(f"   Cache capacity: {self.expert_cache_sim.max_resident} / {total_slots} "
                  f"({self.expert_cache_sim.max_resident / max(total_slots, 1):.1%})")

    def _find_all_moe_layers(self, model) -> List[Tuple[int, object]]:
        moe_layers = []
        try:
            layers = model.model.layers
        except AttributeError:
            return moe_layers
        for layer_idx, layer in enumerate(layers):
            gate = None
            for attr_path in [('mlp', 'gate'), ('mlp', 'router'),
                              ('block_sparse_moe', 'gate'), ('moe', 'gate')]:
                obj, found = layer, True
                for attr in attr_path:
                    if hasattr(obj, attr):
                        obj = getattr(obj, attr)
                    else:
                        found = False
                        break
                if found and obj is not None:
                    gate = obj
                    break
            if gate is not None:
                moe_layers.append((layer_idx, gate))
        return moe_layers

    def _detect_num_experts(self, gate_module):
        if hasattr(gate_module, 'out_features'): return gate_module.out_features
        if hasattr(gate_module, 'weight'): return gate_module.weight.shape[0]
        return 0

    @torch.no_grad()
    def _prefill(self, model, input_ids, device, dtype):
        sl = input_ids.shape[1]
        mask = build_prefill_mask(sl, device, dtype)
        pos = torch.arange(sl, device=device).unsqueeze(0)
        out = model(input_ids=input_ids.to(device), attention_mask=mask,
                    position_ids=pos, use_cache=True, return_dict=True)
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _draft_tree_expand(self, model, input_ids, attention_mask, position_ids, past, device):
        out = model(input_ids=input_ids.to(device), attention_mask=attention_mask,
                    position_ids=position_ids, past_key_values=past,
                    use_cache=True, return_dict=True)
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _target_verify_tree(self, model, draft_token_ids, tree_mask, tree_pos_ids,
                            past, prefix_abs_pos, device, dtype):
        pk = kv_seq_len(past)
        full_mask = build_tree_verify_mask(tree_mask, pk, device, dtype)
        pos_ids = (tree_pos_ids + prefix_abs_pos).unsqueeze(0).to(device)
        out = model(input_ids=draft_token_ids.to(device), attention_mask=full_mask,
                    position_ids=pos_ids, past_key_values=past,
                    use_cache=True, return_dict=True)
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _build_draft_tree(self, draft_past, last_logits, prefix_len):
        draft_past_snapshot = clone_kv(draft_past)
        ew = self.expert_beta / max(self.expert_alpha + self.expert_beta, 1e-8)
        tree = DraftTree(top_k=self.tree_width, device=self.d_dev, dtype=self.d_dtype,
                         draft_temperature=self.draft_temp,
                         expert_tracker=self.expert_tracker, expert_weight=ew)
        if last_logits.dim() == 3: last_logits = last_logits[0, -1]
        elif last_logits.dim() == 2: last_logits = last_logits[0]

        init_routing = dict(self._draft_routing) if self._draft_routing else None
        tree.add_initial_level(last_logits, expert_routing=init_routing)

        current_past = draft_past
        past_kv_base = kv_seq_len(draft_past)

        for _ in range(self.tree_depth - 1):
            ids, attn, pos = tree.get_draft_inference_inputs(past_kv_base)
            self._draft_routing.clear()
            logits, current_past = self._draft_tree_expand(
                self.draft, ids, attn, pos, current_past, self.d_dev)
            if self.expert_tracker and self._draft_routing:
                self.expert_tracker.update(self._draft_routing)
            tree.grow(logits[0], expert_routing=self._draft_routing if self._draft_routing else None)

        return tree, draft_past_snapshot

    @torch.no_grad()
    def _verify_and_accept(self, tree, target_past, target_last_logits, prefix_abs_pos):
        (draft_token_ids, tree_mask_float, tree_pos_ids,
         retrieve_indices, draft_nodes) = tree.finalize(self.max_draft_tokens)
        N = len(draft_nodes)
        if N == 0:
            if target_last_logits.dim() == 3: target_last_logits = target_last_logits[0, -1]
            elif target_last_logits.dim() == 2: target_last_logits = target_last_logits[0]
            return [target_last_logits.argmax().item()], [prefix_abs_pos], 0, 0, 0, target_past

        target_past_snapshot = clone_kv(target_past)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.perf_counter()
        verify_logits, verify_past = self._target_verify_tree(
            self.target, draft_token_ids, tree_mask_float, tree_pos_ids,
            target_past, prefix_abs_pos, self.t_dev, self.t_dtype)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        base_latency_ms = (time.perf_counter() - t0) * 1000

        if target_last_logits.dim() == 3: target_last_logits = target_last_logits[0, -1]
        elif target_last_logits.dim() == 2: target_last_logits = target_last_logits[0]
        target_prefix_token = target_last_logits.argmax().item()

        best_path_idx, best_accept_len, best_bonus = 0, 0, target_prefix_token
        best_path_total_len, best_expert_score = 0, 0.0
        num_paths = retrieve_indices.shape[0]

        # ───────────────────────────���────────────────────────────────
        # Phase 1: 用 cache 快照（只讀）評估所有 path
        #          不呼叫 access_experts()，不改變 cache 狀態
        # ────────────────────────────────────────────────────────────
        cache_snapshot = self.expert_cache_sim.get_resident_experts() if self.expert_cache_sim else set()
        tracker_resident = self.expert_tracker.get_resident_set() if self.expert_tracker else set()

        # 用於 correlation 記錄的每條 path 資料
        path_records = []

        for p in range(num_paths):
            valid_path = retrieve_indices[p][retrieve_indices[p] >= 0].tolist()
            if not valid_path:
                continue
            accept_count = 0
            for step, node_idx in enumerate(valid_path):
                draft_tok = draft_nodes[node_idx].token_id
                target_tok = target_prefix_token if step == 0 else verify_logits[0, valid_path[step-1]].argmax().item()
                if draft_tok == target_tok:
                    accept_count += 1
                else:
                    break

            path_experts = list(draft_nodes[valid_path[-1]].expert_ids)

            # 用快照計算 resident ratio（只讀，不改 cache）
            expert_score = 0.0
            if path_experts and cache_snapshot:
                expert_score = sum(1 for e in path_experts if e in cache_snapshot) / len(path_experts)
            elif path_experts and tracker_resident:
                expert_score = sum(1 for e in path_experts if e in tracker_resident) / len(path_experts)

            # 用快照計算 simulated loading（只讀，不改 cache）
            sim_loading_ms = 0.0
            if self.expert_cache_sim and path_experts:
                unique_experts = list(dict.fromkeys(path_experts))
                miss_count = sum(1 for e in unique_experts if e not in cache_snapshot)
                sim_loading_ms = miss_count * self.expert_cache_sim.load_time_per_expert_ms

            path_latency_ms = base_latency_ms / max(num_paths, 1) + sim_loading_ms

            # 暫存記錄，Phase 2 再寫入 correlation tracker
            path_records.append({
                'p': p,
                'accept_count': accept_count,
                'valid_path': valid_path,
                'path_experts': path_experts,
                'expert_score': expert_score,
                'sim_loading_ms': sim_loading_ms,
                'path_latency_ms': path_latency_ms,
                'cache_snapshot': cache_snapshot,  # 所有 path 共享同一個快照
            })

            if accept_count > best_accept_len or (accept_count == best_accept_len and expert_score > best_expert_score):
                best_accept_len = accept_count
                best_path_idx = p
                best_path_total_len = len(valid_path)
                best_expert_score = expert_score
                if accept_count > 0:
                    last_idx = valid_path[min(accept_count, len(valid_path)) - 1]
                    best_bonus = verify_logits[0, last_idx].argmax().item()
                else:
                    best_bonus = target_prefix_token

        if best_accept_len == 0:
            for rec in path_records:
                if len(rec['valid_path']) > best_path_total_len:
                    best_path_total_len = len(rec['valid_path'])

        # ────────────────────────────────────────────────────────────
        # Phase 2: 只對 best path 呼叫 access_experts()（更新 cache）
        # ────────────────────────────────────────────────────────────
        best_record = None
        for rec in path_records:
            if rec['p'] == best_path_idx:
                best_record = rec
                break

        if best_record and self.expert_cache_sim and best_record['path_experts']:
            self.expert_cache_sim.access_experts(best_record['path_experts'])

        # ────────────────────────────────────────────────────────────
        # Phase 3: 寫入 correlation tracker（所有 path，用快照的數據）
        # ────────────────────────────────────────────────────────────
        if self.correlation_tracker:
            for rec in path_records:
                if rec['path_experts']:
                    self.correlation_tracker.record_path(
                        path_id=rec['p'],
                        accept_len=rec['accept_count'],
                        path_len=len(rec['valid_path']),
                        expert_ids=rec['path_experts'],
                        resident_experts=rec['cache_snapshot'],
                        verify_latency_ms=rec['path_latency_ms'],
                        simulated_loading_ms=rec['sim_loading_ms'],
                    )

        # ────────────────────────────────────────────────────────────
        # Phase 4: 組裝結果（不變）
        # ────────────────────────────────────────────────────────────
        valid_best = retrieve_indices[best_path_idx][retrieve_indices[best_path_idx] >= 0].tolist()
        accepted_tokens, accepted_node_indices = [], []
        for step in range(best_accept_len):
            ni = valid_best[step]
            accepted_tokens.append(draft_nodes[ni].token_id)
            accepted_node_indices.append(ni)
        accepted_tokens.append(best_bonus)

        accepted_positions = []
        for step in range(best_accept_len):
            accepted_positions.append(prefix_abs_pos + draft_nodes[valid_best[step]].depth - 1)
        if best_accept_len > 0:
            accepted_positions.append(prefix_abs_pos + draft_nodes[valid_best[best_accept_len - 1]].depth)
        else:
            accepted_positions.append(prefix_abs_pos)

        if best_accept_len > 0:
            sel = torch.tensor(accepted_node_indices, device=self.t_dev)
            new_past = select_and_compact_kv(verify_past, kv_seq_len(target_past_snapshot), sel)
        else:
            new_past = target_past_snapshot

        return accepted_tokens, accepted_positions, best_accept_len, N, best_path_total_len, new_past

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=100, eos_token_id=None, verbose=False):
        inp = self.tok(prompt, return_tensors="pt")
        input_ids = inp["input_ids"]
        plen = input_ids.shape[1]

        if self.expert_tracker: self.expert_tracker.reset()
        if self.expert_cache_sim: self.expert_cache_sim.reset()

        # Prefill draft - capture routing
        self._draft_routing.clear()
        d_logits, d_past = self._prefill(self.draft, input_ids, self.d_dev, self.d_dtype)
        if self.expert_tracker and self._draft_routing:
            self.expert_tracker.update(self._draft_routing)
        if self.expert_cache_sim and self._draft_routing:
            for tok_idx in sorted(self._draft_routing.keys()):
                self.expert_cache_sim.access_experts(self._draft_routing[tok_idx])

        t_logits, t_past = self._prefill(self.target, input_ids, self.t_dev, self.t_dtype)
        d_last = d_logits[:, -1:, :]
        t_last = t_logits[:, -1:, :]

        tokens = input_ids[0].tolist()
        tot_acc = tot_prop = tot_gen = steps = 0
        tot_path_acc = tot_path_len = 0
        t0 = time.time()

        while tot_gen < max_new_tokens:
            cur_pos = plen + tot_gen
            tree, d_snap = self._build_draft_tree(d_past, d_last, cur_pos)
            accepted, _, n_acc, n_prop, best_pl, new_t_past = self._verify_and_accept(
                tree, t_past, t_last, cur_pos)

            t_past = new_t_past
            tot_acc += n_acc
            tot_prop += n_prop
            tot_path_acc += n_acc
            tot_path_len += best_pl

            eos_found = False
            final = []
            for tk in accepted:
                final.append(tk)
                if eos_token_id is not None and tk == eos_token_id:
                    eos_found = True
                    break
            tokens.extend(final)
            tot_gen += len(final)
            steps += 1
            if eos_found:
                break

            # Target rebuild
            rb_ids = torch.tensor([final], device=self.t_dev)
            rb_n = len(final)
            t_pk = kv_seq_len(new_t_past)
            if rb_n == 1:
                t_mask = build_decode_mask(t_pk + 1, self.t_dev, self.t_dtype)
                t_pid = torch.tensor([[cur_pos]], device=self.t_dev)
            else:
                t_mask = torch.ones(1, 1, rb_n, t_pk + rb_n, dtype=self.t_dtype, device=self.t_dev)
                for i in range(rb_n):
                    for j in range(i + 1, rb_n):
                        t_mask[0, 0, i, t_pk + j] = 0.0
                t_pid = torch.arange(cur_pos, cur_pos + rb_n, device=self.t_dev).unsqueeze(0)
            t_out = self.target(input_ids=rb_ids, attention_mask=t_mask, position_ids=t_pid,
                                past_key_values=new_t_past, use_cache=True, return_dict=True)
            t_past = t_out.past_key_values
            t_last = t_out.logits[:, -1:, :]

            # Draft rebuild - capture routing for next iteration
            d_rb_ids = torch.tensor([final], device=self.d_dev)
            d_pk = kv_seq_len(d_snap)
            if rb_n == 1:
                d_mask = build_decode_mask(d_pk + 1, self.d_dev, self.d_dtype)
                d_pid = torch.tensor([[cur_pos]], device=self.d_dev)
            else:
                d_mask = torch.ones(1, 1, rb_n, d_pk + rb_n, dtype=self.d_dtype, device=self.d_dev)
                for i in range(rb_n):
                    for j in range(i + 1, rb_n):
                        d_mask[0, 0, i, d_pk + j] = 0.0
                d_pid = torch.arange(cur_pos, cur_pos + rb_n, device=self.d_dev).unsqueeze(0)

            self._draft_routing.clear()
            d_out = self.draft(input_ids=d_rb_ids, attention_mask=d_mask, position_ids=d_pid,
                               past_key_values=d_snap, use_cache=True, return_dict=True)
            d_past = d_out.past_key_values
            d_last = d_out.logits[:, -1:, :]
            if self.expert_tracker and self._draft_routing:
                self.expert_tracker.update(self._draft_routing)

            if verbose and steps % 2 == 0:
                tu = tot_acc / max(tot_prop, 1)
                pr = tot_path_acc / max(tot_path_len, 1)
                spd = tot_gen / (time.time() - t0 + 1e-6)
                ci = ""
                if self.expert_cache_sim:
                    cs = self.expert_cache_sim.get_stats()
                    ci = f", cache_hit={cs['hit_rate']:.1%}, load={cs['total_loading_time_ms']:.0f}ms"
                print(f"Step {steps}: path_accept={n_acc}/{best_pl}, tree_util={tu:.1%}, "
                      f"path_rate={pr:.1%}, avg_tok/step={tot_gen/steps:.1f}, speed={spd:.1f} tok/s{ci}")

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
# CLI and Modes (profile + correlation only)
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Tree Speculative Decoding with Expert Cache Simulation",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--target-model", type=str, default="deepseek-ai/DeepSeek-V2-Lite")
    p.add_argument("--draft-model", type=str, default="TechxGenus/DeepSeek-V2-Lite-AWQ")
    p.add_argument("--target-dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--draft-dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--prompt", type=str, default="The future of artificial intelligence is")
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--tree-width", type=int, default=3)
    p.add_argument("--tree-depth", type=int, default=4)
    p.add_argument("--max-draft-tokens", type=int, default=20)
    p.add_argument("--draft-temperature", type=float, default=None)
    p.add_argument("--simulate-expert-cache", action="store_true")
    p.add_argument("--max-resident-experts", type=int, default=64)
    p.add_argument("--expert-size-mb", type=float, default=45.0)
    p.add_argument("--bandwidth-gbps", type=float, default=16.0)
    p.add_argument("--expert-strategy", type=str, default="none",
                   choices=["none", "topk", "sliding", "hybrid"])
    p.add_argument("--expert-alpha", type=float, default=0.4)
    p.add_argument("--expert-beta", type=float, default=0.6)
    p.add_argument("--sliding-window-size", type=int, default=100)
    p.add_argument("--sliding-top-n", type=int, default=64)
    p.add_argument("--topk-core-k", type=int, default=4)
    p.add_argument("--mode", type=str, default="profile", choices=["profile", "correlation"])
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def resolve_dtype(name):
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def load_models(args):
    t_dtype = resolve_dtype(args.target_dtype)
    d_dtype = resolve_dtype(args.draft_dtype)
    print(f"Loading target model: {args.target_model} ({args.target_dtype})")
    target = AutoModelForCausalLM.from_pretrained(
        args.target_model, trust_remote_code=True, torch_dtype=t_dtype,
        device_map="auto", attn_implementation="eager").eval()
    t_dev = next(target.parameters()).device
    print(f"  Target on: {t_dev}, dtype: {t_dtype}")

    print(f"Loading draft model:  {args.draft_model} ({args.draft_dtype})")
    draft = AutoModelForCausalLM.from_pretrained(
        args.draft_model, trust_remote_code=True, torch_dtype=d_dtype,
        device_map="auto").eval()
    d_dev = next(draft.parameters()).device
    print(f"  Draft on: {d_dev}, dtype: {d_dtype}")

    tok = AutoTokenizer.from_pretrained(args.target_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return target, draft, tok, t_dev, d_dev


def make_expert_tracker(strategy, args):
    if strategy == "none": return None
    if strategy == "topk": return TopKCoreExpertTracker(top_k=args.topk_core_k)
    if strategy == "sliding":
        return SlidingWindowExpertTracker(window_size=args.sliding_window_size,
                                          top_n_resident=args.sliding_top_n)
    if strategy == "hybrid":
        return HybridExpertTracker(window_size=args.sliding_window_size,
                                    core_top_k=args.topk_core_k, extended_top_n=args.sliding_top_n)
    raise ValueError(f"Unknown strategy: {strategy}")


def make_expert_cache_sim(args):
    if not args.simulate_expert_cache:
        return None
    return ExpertCacheSimulator(max_resident_experts=args.max_resident_experts,
                                 expert_size_mb=args.expert_size_mb,
                                 bandwidth_gbps=args.bandwidth_gbps)


def make_decoder(args, target, draft, tok, t_dev, d_dev,
                 expert_strategy="none", correlation_tracker=None):
    tracker = make_expert_tracker(expert_strategy, args)
    cache_sim = make_expert_cache_sim(args)
    return TreeSpeculativeDecoderDeepSeek(
        target_model=target, draft_model=draft, tokenizer=tok,
        tree_width=args.tree_width, tree_depth=args.tree_depth,
        max_draft_tokens=args.max_draft_tokens, temperature=args.temperature,
        draft_temperature=args.draft_temperature,
        target_device=t_dev, draft_device=d_dev,
        expert_tracker=tracker, expert_alpha=args.expert_alpha,
        expert_beta=args.expert_beta, correlation_tracker=correlation_tracker,
        expert_cache_sim=cache_sim)


def run_profile(args, target, draft, tok, t_dev, d_dev):
    print(f"\n{'='*70}")
    print("MODE: PROFILING WITH EXPERT CACHE SIMULATION")
    print(f"{'='*70}")
    if not args.simulate_expert_cache:
        print("⚠️  WARNING: --simulate-expert-cache not enabled\n")

    torch.manual_seed(args.seed)
    # FIX: profile mode uses "hybrid" tracker so hooks fire and expert data flows
    decoder = make_decoder(args, target, draft, tok, t_dev, d_dev, expert_strategy="hybrid")

    text, stats = decoder.generate(args.prompt, max_new_tokens=args.max_new_tokens,
                                    eos_token_id=tok.eos_token_id, verbose=args.verbose)

    print(f"\n{'='*70}")
    print("PROFILING RESULTS")
    print(f"{'='*70}")
    print(f"Total time:         {stats['time_seconds']:.2f}s")
    print(f"Total tokens:       {stats['total_generated_tokens']}")
    print(f"Decode steps:       {stats['steps']}")
    print(f"Avg time/step:      {stats['time_seconds']/max(stats['steps'],1)*1000:.1f}ms")
    print(f"Throughput:         {stats['tokens_per_second']:.2f} tok/s")

    if decoder.expert_cache_sim:
        decoder.expert_cache_sim.print_stats()
        cs = decoder.expert_cache_sim.get_stats()
        if cs['total_accesses'] > 0:
            overhead_ratio = cs['total_loading_time_ms'] / (stats['time_seconds'] * 1000)
            print(f"💡 Analysis:")
            print(f"  Cache miss rate:        {cs['miss_rate']:.1%}")
            print(f"  Avg loading per miss:   {cs['avg_loading_per_miss_ms']:.2f}ms")
            print(f"  Total loading overhead: {cs['total_loading_time_ms']:.1f}ms")
            print(f"  Loading overhead ratio: {overhead_ratio:.1%} of total time")
            if overhead_ratio > 0.2:
                print(f"\n  ✅ Significant I/O overhead -> Expert-aware optimization RECOMMENDED")
            elif overhead_ratio > 0.1:
                print(f"\n  ✓  Moderate I/O overhead -> Expert-aware optimization may help")
            else:
                print(f"\n  ⚠️  Low I/O overhead -> Cache is sufficient")
        else:
            print("⚠️  No expert accesses recorded - check model MoE layer detection")

    print(f"\n  Next step: Run correlation analysis")
    print(f"     python {__file__} --mode correlation \\")
    print(f"         --simulate-expert-cache \\")
    print(f"         --max-resident-experts {args.max_resident_experts} \\")
    print(f"         --max-new-tokens 100")
    print(f"{'='*70}\n")


def run_correlation(args, target, draft, tok, t_dev, d_dev):
    print(f"\n{'='*70}")
    print("MODE: CORRELATION ANALYSIS WITH SIMULATION")
    print(f"{'='*70}")
    if not args.simulate_expert_cache:
        print("⚠️  WARNING: --simulate-expert-cache not enabled\n")

    strategies = ["topk", "sliding", "hybrid"]
    all_results = {}

    for strategy in strategies:
        print(f"\n{'─'*70}")
        print(f"Testing {strategy.upper()} strategy...")
        print(f"{'─'*70}")

        torch.manual_seed(args.seed)
        ct = CorrelationTracker()
        decoder = make_decoder(args, target, draft, tok, t_dev, d_dev,
                               expert_strategy=strategy, correlation_tracker=ct)

        text, stats = decoder.generate(args.prompt, max_new_tokens=args.max_new_tokens,
                                        eos_token_id=tok.eos_token_id, verbose=args.verbose)
        corr = ct.analyze()

        cache_stats = None
        if decoder.expert_cache_sim:
            cache_stats = decoder.expert_cache_sim.get_stats()
            print(f"\nCache Statistics for {strategy.upper()}:")
            print(f"  Total accesses: {cache_stats['total_accesses']}")
            print(f"  Hit rate:       {cache_stats['hit_rate']:.1%}")
            print(f"  Miss rate:      {cache_stats['miss_rate']:.1%}")
            print(f"  Total loading:  {cache_stats['total_loading_time_ms']:.1f}ms")

        all_results[strategy] = {'stats': stats, 'correlation': corr, 'cache_stats': cache_stats}

    # Summary
    print(f"\n{'='*70}")
    print("CORRELATION SUMMARY")
    print(f"{'='*70}")
    print(f"{'Strategy':<12} {'Samples':<10} {'Corr(R,Load)':<16} {'Res.Ratio Std':<15} {'Hit Rate':<12} {'Throughput':<12}")
    print("-" * 77)

    for strategy in strategies:
        res = all_results[strategy]
        if res['correlation']:
            corr_load = res['correlation'].get('corr_resident_loading', np.nan)
            samples = res['correlation']['num_samples']
            rr_std = res['correlation']['resident_ratio_std']
            throughput = res['stats']['tokens_per_second']
            hit_rate = res['cache_stats']['hit_rate'] if res['cache_stats'] else 0.0
            corr_str = f"{corr_load:+.3f}" if not np.isnan(corr_load) else "N/A"
            print(f"{strategy:<12} {samples:<10} {corr_str:<16} {rr_std:<15.3f} {hit_rate:>6.1%}      {throughput:.2f} tok/s")
        else:
            print(f"{strategy:<12} {'N/A':<10} {'N/A':<16} {'N/A':<15} {'N/A':<12} {'N/A':<12}")

    print(f"{'='*70}")

    # Overall recommendation
    valid_corrs = []
    for s in strategies:
        if all_results[s]['correlation']:
            val = all_results[s]['correlation'].get('corr_resident_loading', np.nan)
            if not np.isnan(val):
                valid_corrs.append((s, val))

    print("\n💡 Overall Recommendation:")
    if valid_corrs:
        best_strategy, best_corr = min(valid_corrs, key=lambda x: x[1])
        if best_corr < -0.2:
            print("  ✅ STRONG correlation detected (simulated)")
            print("  -> Resident experts reduce loading overhead")
            print("  -> Expert-aware optimization RECOMMENDED")
            print(f"\n  Best strategy: {best_strategy.upper()} (corr={best_corr:+.3f})")
            print(f"  Suggested config:")
            print(f"    --expert-strategy {best_strategy}")
            print(f"    --expert-alpha 0.4 --expert-beta 0.6")
        elif best_corr < -0.1:
            print("  ✓  MODERATE correlation (simulated)")
            print(f"  -> Best strategy: {best_strategy.upper()} (corr={best_corr:+.3f})")
            print("  -> Expert-aware may help with alpha=0.5, beta=0.5")
        else:
            print("  ⚠️  WEAK correlation across all strategies")
            print("  -> Expert-aware pruning may not help")
            print("  -> Try: decrease --max-resident-experts for more cache pressure")
    else:
        print("  ⚠️  No valid correlation data (all NaN)")
        print("  -> All resident ratios have zero variance")
        print("  -> Decrease --max-resident-experts (e.g., 16 or 32)")
        print("  -> Or increase --tree-width / --tree-depth")

    print(f"{'='*70}\n")


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.empty_cache()

    target, draft, tok, t_dev, d_dev = load_models(args)

    if args.mode == "profile":
        run_profile(args, target, draft, tok, t_dev, d_dev)
    elif args.mode == "correlation":
        run_correlation(args, target, draft, tok, t_dev, d_dev)
    else:
        print(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()