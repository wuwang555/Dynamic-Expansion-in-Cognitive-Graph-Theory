# universe_enhanced.py
"""
Enhanced Cognitive Universe Module (clean redesign)
-----------------
Strict separation between single-layer (fixed-interval) and multilayer adaptive strategies.
All strategies correctly implemented without cross-contamination.
"""

import math
import random
import json
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List, Set, Tuple

import networkx as nx
import numpy as np
from scipy import stats

from config import MULTILAYER_CONFIG
from emergence.detector_fixed import EmergenceDetectorFixed
from emergence.universe import CognitiveUniverse


# ============================================================================
# Dynamic Concept Generator — purely for single-layer mode
# ============================================================================
class DynamicConceptGenerator:
    """Single-layer concept generator with immediate decision per event."""

    STRATEGY_FULL = "full"
    STRATEGY_FIRST = "first"
    STRATEGY_FREQ = "frequency"
    STRATEGY_ADAPTIVE = "adaptive"

    def __init__(self, strategy: str = "first", freq_threshold: int = 3,
                 keyword_retention_rate: float = 0.6,
                 adaptive_threshold: float = 0.7,
                 lambda1: float = 0.4, lambda2: float = 0.2,
                 lambda3: float = 0.2, lambda4: float = 0.2,
                 base_window_length: int = 500, min_window_length: int = 50,
                 lambda_decay: float = 0.3, coupling_threshold: float = 0.7):
        self.strategy = strategy
        self.freq_threshold = freq_threshold
        self.keyword_retention_rate = keyword_retention_rate
        self.adaptive_threshold = adaptive_threshold
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.lambda4 = lambda4

        # Window parameters for adaptive (single-layer only)
        self.base_window_length = base_window_length
        self.min_window_length = min_window_length
        self.lambda_decay = lambda_decay
        self.coupling_threshold = coupling_threshold
        self.current_window_start = 0
        self.current_window_end = base_window_length
        self.window_events: List[Dict] = []  # only used by adaptive

        # Global statistics
        self.event_signatures: Dict[str, Tuple[str, int]] = {}
        self.event_frequency: Dict[str, int] = defaultdict(int)
        self.event_window_appearances: Dict[str, List[int]] = defaultdict(list)
        self.generated_node_ids: Set[str] = set()
        self.global_node_counter = 0

        self.detail_log = {
            "strategy": strategy,
            "freq_threshold": freq_threshold,
            "adaptive_threshold": adaptive_threshold,
            "lambda_weights": [lambda1, lambda2, lambda3, lambda4],
            "filtered_events": []
        }

    def _get_event_signature(self, event: Dict, event_type: str) -> str:
        if event_type == "compression":
            center = event.get('center', '')
            related = tuple(sorted(event.get('related_nodes', [])))
            return f"compression|{center}|{related}"
        elif event_type == "migration":
            principle = event.get('principle_node', '')
            from_node = event.get('from_node', '')
            to_node = event.get('to_node', '')
            return f"migration|{principle}|{from_node}|{to_node}"
        return f"{event_type}|{str(event)}"

    def _compute_adaptive_score(self, event: Dict, event_type: str,
                                current_iteration: int, window_idx: int) -> float:
        """Scoring for individual event (used in single-layer adaptive)."""
        sig = self._get_event_signature(event, event_type)
        global_freq = self.event_frequency.get(sig, 0)
        freq_norm = min(1.0, global_freq / 100.0)

        if event_type == "compression":
            phi = event.get('emergence_strength', 0.5)
        else:
            phi = event.get('efficiency_gain', 0.3)

        appearances = self.event_window_appearances.get(sig, [])
        unique_windows = len(set(appearances))
        stab = min(1.0, unique_windows / max(1, window_idx))

        candidate_name = event.get('center') if event_type == "compression" else event.get('principle_node', '')
        max_sim = 0.0
        for ec in self.generated_node_ids:
            sim = len(set(candidate_name) & set(ec)) / max(1, len(set(candidate_name) | set(ec)))
            max_sim = max(max_sim, sim)
        novelty = 1.0 - max_sim

        score = (self.lambda1 * freq_norm +
                 self.lambda2 * phi +
                 self.lambda3 * stab +
                 self.lambda4 * novelty)
        return score

    def _adaptive_decision(self, iteration: int, total_nodes: int) -> bool:
        """Window-end decision for adaptive (only in single-layer)."""
        if not self.window_events:
            self._reset_window(iteration)
            return False

        # Composite score based on window content
        unique_sigs = set(e['signature'] for e in self.window_events)
        freq = len(self.window_events)
        cohesion = 0.0
        sync = 0.0
        for e in self.window_events:
            if e['type'] == 'compression':
                cohesion += e['event'].get('cohesion', 0)
                sync += e['event'].get('energy_synergy', 0)
        if cohesion > 0:
            cohesion /= max(1, len([e for e in self.window_events if e['type'] == 'compression']))
        if sync > 0:
            sync /= max(1, len([e for e in self.window_events if e['type'] == 'compression']))

        phi = (0.4 * min(1.0, freq / 10) +
               0.3 * cohesion +
               0.2 * sync +
               0.1 * 0.0)   # stability placeholder
        should_generate = phi > self.coupling_threshold

        # Adjust next window length
        new_nodes_in_window = len([1 for sig in unique_sigs if sig not in self.event_signatures])
        next_length = self.base_window_length * math.exp(
            -self.lambda_decay * new_nodes_in_window / max(1, total_nodes))
        next_length = max(self.min_window_length, next_length)
        self.current_window_start = iteration
        self.current_window_end = iteration + int(next_length)
        self.window_events.clear()

        # Remember generated signatures
        for e in self.window_events:
            if e['signature'] not in self.event_signatures:
                self.event_signatures[e['signature']] = (e['type'], e['iteration'])
        return should_generate

    def _reset_window(self, iteration: int):
        self.current_window_start = iteration
        self.current_window_end = iteration + self.base_window_length
        self.window_events.clear()

    def should_generate(self, event: Dict, event_type: str,
                        current_iteration: int, total_nodes: int,
                        is_multilayer: bool = False) -> bool:
        """Decision logic. For full/first/freq: immediate. For adaptive: window-based."""
        sig = self._get_event_signature(event, event_type)
        self.event_frequency[sig] += 1

        if self.strategy == self.STRATEGY_FULL:
            return True
        elif self.strategy == self.STRATEGY_FIRST:
            if sig not in self.event_signatures:
                self.event_signatures[sig] = (event_type, current_iteration)
                return True
            return False
        elif self.strategy == self.STRATEGY_FREQ:
            return self.event_frequency[sig] >= self.freq_threshold
        elif self.strategy == self.STRATEGY_ADAPTIVE:
            # Only used in single-layer with window accumulation
            self.window_events.append({
                'signature': sig,
                'event': event,
                'type': event_type,
                'iteration': current_iteration
            })
            if current_iteration >= self.current_window_end:
                return self._adaptive_decision(current_iteration, total_nodes)
            return False
        return False

    def generate_node_id(self) -> str:
        self.global_node_counter += 1
        return f"概念{self.global_node_counter}"

    def extract_keywords_from_event(self, event: Dict, event_type: str,
                                    semantic_network) -> List[str]:
        if event_type == "compression":
            center = event['center']
            related = event['related_nodes']
            nodes = [center] + related
            weights = {}
            emergence = event.get('emergence_strength', 0.5)
            weights[center] = emergence
            for r in related:
                energy_drop = event.get('avg_connection_strength', 0.3)
                weights[r] = energy_drop
        elif event_type == "migration":
            path = event.get('path', [])
            nodes = list(set(path))
            eff_gain = event.get('efficiency_gain', 0.3)
            weights = {n: eff_gain for n in nodes}
        else:
            return []

        total_w = sum(weights.values()) if weights else 1.0
        if total_w == 0:
            total_w = 1.0
        norm_weights = {n: w / total_w for n, w in weights.items()}

        all_keywords = []
        for node in nodes:
            if node in semantic_network.concept_keywords:
                all_keywords.extend(semantic_network.concept_keywords[node])

        total_keywords = len(all_keywords)
        L_total = int(total_keywords * self.keyword_retention_rate)
        if L_total < 1:
            L_total = 1

        selected = set()
        for node in nodes:
            if node in semantic_network.concept_keywords:
                kw_list = semantic_network.concept_keywords[node]
                if kw_list:
                    selected.add(random.choice(kw_list))
        remaining = L_total - len(selected)
        if remaining > 0:
            pool = [kw for kw in all_keywords if kw not in selected]
            if pool:
                selected.update(random.sample(pool, min(remaining, len(pool))))
        return list(selected)

    def save_detail_log(self, output_dir: Path, suffix: str = ""):
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = output_dir / f"dynamic_gen_single_{self.strategy}_{suffix}_{timestamp}.json"
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.detail_log, f, ensure_ascii=False, indent=2)
        print(f"Single-layer dynamic gen log saved: {filename}")


# ============================================================================
# Multilayer Adaptive Strategy — completely independent
# ============================================================================
class MultilayerStrategy:
    """Multilayer strategy with its own window management and decision making."""

    def __init__(self, universe, initial_window=5000, min_window=500,
                 alpha=0.3, beta=0.2, base_window=5000,
                 rate_threshold=0.01, fixed_strategy: Optional[str] = None,
                 enable_edge_pruning: bool = True, pruning_threshold: float = 1.95):
        self.universe = universe
        self.initial_window = initial_window
        self.min_window = min_window
        self.alpha = alpha
        self.beta = beta
        self.base_window = base_window
        self.rate_threshold = rate_threshold
        self.fixed_strategy = fixed_strategy
        self.enable_edge_pruning = enable_edge_pruning
        self.pruning_threshold = pruning_threshold

        # Window state
        self.window_idx = 0
        self.current_window_start = 0
        self.current_window_length = initial_window
        self.window_end = initial_window

        # History
        self.total_nodes_history = []
        self.energy_history = []
        self.new_nodes_per_window = []
        self.energy_drops = []

        # Event buffers
        self.window_compressions = []
        self.window_migrations = []

        # Baseline
        self.initial_nodes_count = None
        self.initial_energy = None

        # Multilayer's own global event signatures and frequency counters
        self.global_event_signatures = set()
        self.global_event_freq: Dict[str, int] = defaultdict(int)

        # Log
        self.detail_log = {
            "initial_window": initial_window,
            "min_window": min_window,
            "alpha": alpha,
            "beta": beta,
            "base_window": base_window,
            "rate_threshold": rate_threshold,
            "fixed_strategy": fixed_strategy,
            "enable_edge_pruning": enable_edge_pruning,
            "pruning_threshold": pruning_threshold,
            "windows": []
        }

    def _select_strategy(self, Vk: int, Ek: float, new_rate: float,
                         comp_density: float) -> str:
        if self.initial_nodes_count is None:
            return "first"
        ratio = Vk / self.initial_nodes_count
        if ratio < 1.2:
            return "full"
        elif 1.2 <= ratio < 2.0:
            return "first"
        elif ratio >= 2.0 and new_rate > self.rate_threshold:
            return "freq"
        else:
            return "adaptive"

    def record_compression(self, event: Dict):
        self.window_compressions.append(event)

    def record_migration(self, event: Dict):
        self.window_migrations.append(event)

    def _get_event_signature(self, event: Dict, event_type: str) -> str:
        if event_type == "compression":
            center = event.get('center', '')
            related = tuple(sorted(event.get('related_nodes', [])))
            return f"compression|{center}|{related}"
        elif event_type == "migration":
            principle = event.get('principle_node', '')
            from_node = event.get('from_node', '')
            to_node = event.get('to_node', '')
            return f"migration|{principle}|{from_node}|{to_node}"
        return f"{event_type}|{str(event)}"

    def _should_generate(self, event: Dict, event_type: str, strategy: str) -> bool:
        sig = self._get_event_signature(event, event_type)
        self.global_event_freq[sig] += 1

        if strategy == "full":
            return True
        elif strategy == "first":
            if sig not in self.global_event_signatures:
                self.global_event_signatures.add(sig)
                return True
            return False
        elif strategy == "freq":
            return self.global_event_freq[sig] >= 3   # fixed threshold as in original
        elif strategy == "adaptive":
            # Simplified adaptive: use emergence_strength/efficiency_gain and frequency
            if event_type == "compression":
                score = event.get('emergence_strength', 0.5)
            else:
                score = event.get('efficiency_gain', 0.3)
            freq = self.global_event_freq[sig]
            score *= (1.0 + min(freq, 10) * 0.1)   # frequency bonus
            return score > 0.7
        return False

    def process_window(self, iteration: int) -> bool:
        if self.initial_nodes_count is None:
            self.initial_nodes_count = self.universe.G.number_of_nodes()
        if self.initial_energy is None:
            self.initial_energy = self.universe.calculate_network_energy()

        Vk_before = self.universe.G.number_of_nodes()
        Ek_before = self.universe.calculate_network_energy()

        window_len = self.current_window_length
        if window_len > 0:
            if self.new_nodes_per_window:
                new_rate = self.new_nodes_per_window[-1] / window_len
            else:
                new_rate = 0.0
            comp_density = len(self.window_compressions) / window_len
        else:
            new_rate = 0.0
            comp_density = 0.0

        if self.fixed_strategy is not None:
            strategy = self.fixed_strategy
        else:
            strategy = self._select_strategy(Vk_before, Ek_before, new_rate, comp_density)
        print(f"  [Window {self.window_idx}] Strategy: {strategy}")

        generated_nodes = []
        for comp in self.window_compressions:
            if self._should_generate(comp, "compression", strategy):
                node_id = self.universe._add_generated_concept(comp, "compression", iteration, bypass_check=True)
                if node_id:
                    generated_nodes.append(node_id)

        for mig in self.window_migrations:
            if self._should_generate(mig, "migration", strategy):
                node_id = self.universe._add_generated_concept(mig, "migration", iteration, bypass_check=True)
                if node_id:
                    generated_nodes.append(node_id)

        self.window_compressions.clear()
        self.window_migrations.clear()

        Vk_after = self.universe.G.number_of_nodes()
        Ek_after = self.universe.calculate_network_energy()
        N_new = len(generated_nodes)
        delta_E = max(0, Ek_before - Ek_after)

        self.total_nodes_history.append(Vk_after)
        self.energy_history.append(Ek_after)
        self.new_nodes_per_window.append(N_new)
        self.energy_drops.append(delta_E)

        self.detail_log["windows"].append({
            "window_idx": self.window_idx,
            "strategy": strategy,
            "total_events": len(self.window_compressions) + len(self.window_migrations),
            "generated": N_new,
            "Vk_before": Vk_before,
            "Vk_after": Vk_after,
            "Ek_before": Ek_before,
            "Ek_after": Ek_after
        })

        if Vk_before > 0 and self.initial_energy > 0:
            growth_factor = np.exp(-self.alpha * N_new / Vk_before)
            energy_factor = np.exp(-self.beta * delta_E / self.initial_energy)
        else:
            growth_factor = 1.0
            energy_factor = 1.0
        next_length = self.current_window_length * growth_factor * energy_factor
        next_length = max(self.min_window, next_length)

        if N_new == 0 and delta_E < 1e-6:
            print(f"  [Window {self.window_idx}] No new concepts and negligible energy drop, stopping.")
            return False

        if self.enable_edge_pruning:
            self._prune_high_weight_edges()

        self.window_idx += 1
        self.current_window_start = iteration
        self.current_window_length = int(next_length)
        self.window_end = iteration + self.current_window_length
        print(f"  [Window {self.window_idx}] Next window length: {self.current_window_length}")
        return True

    def _prune_high_weight_edges(self):
        G = self.universe.G
        edges_to_remove = [(u, v) for u, v, data in G.edges(data=True)
                           if data['weight'] > self.pruning_threshold]
        if edges_to_remove:
            print(f"  [Window {self.window_idx}] Pruning {len(edges_to_remove)} high-weight edges (weight > {self.pruning_threshold}).")
            G.remove_edges_from(edges_to_remove)

    def save_detail_log(self, output_dir: Path, suffix: str = ""):
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = output_dir / f"multilayer_detail_{suffix}_{timestamp}.json"
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.detail_log, f, ensure_ascii=False, indent=2)
        print(f"Multilayer detail log saved: {filename}")


# ============================================================================
# Enhanced Universe
# ============================================================================
class CognitiveUniverseEnhanced(CognitiveUniverse):
    def __init__(self, individual_params: Optional[Dict[str, Any]] = None,
                 network_seed: int = 42, num_concepts: Optional[int] = None,
                 dynamic_strategy: Optional[str] = None,
                 keyword_retention_rate: float = 0.6,
                 enable_multilayer: bool = False,
                 multilayer_params: Optional[Dict] = None,
                 multilayer_fixed_strategy: Optional[str] = None,
                 enable_edge_pruning: bool = True,
                 pruning_threshold: float = 1.95):
        super().__init__(individual_params, network_seed)
        self.emergence_detector = EmergenceDetectorFixed()
        self.num_concepts = num_concepts
        self.semantic_network = None
        self.initial_snapshot = {}
        self.observations = {
            'natural_compressions': [],
            'natural_migrations': [],
            'energy_convergence_phases': [],
            'generated_concepts': []
        }

        self.enable_multilayer = enable_multilayer
        self.multilayer_strategy = None
        self.dynamic_gen = None

        if dynamic_strategy is not None:
            self.dynamic_gen = DynamicConceptGenerator(
                strategy=dynamic_strategy,
                keyword_retention_rate=keyword_retention_rate
            )
            if enable_multilayer:
                params = multilayer_params or MULTILAYER_CONFIG.copy()
                self.multilayer_strategy = MultilayerStrategy(
                    universe=self,
                    initial_window=params.get('initial_window', 5000),
                    min_window=params.get('min_window', 500),
                    alpha=params.get('alpha', 0.3),
                    beta=params.get('beta', 0.2),
                    base_window=params.get('base_window', 5000),
                    rate_threshold=params.get('rate_threshold', 0.01),
                    fixed_strategy=multilayer_fixed_strategy,
                    enable_edge_pruning=enable_edge_pruning,
                    pruning_threshold=pruning_threshold
                )

    def initialize_semantic_network(self) -> None:
        from core.semantic_network import SemanticConceptNetwork
        semantic_net = SemanticConceptNetwork()
        semantic_net.build_comprehensive_network(num_concepts=self.num_concepts)
        self.semantic_network = semantic_net

        nodes = list(semantic_net.concept_definitions.keys())
        self.G.add_nodes_from(nodes)

        initial_edges = []
        for i, node1 in enumerate(nodes):
            for j, node2 in enumerate(nodes[i+1:], i+1):
                similarity = semantic_net.calculate_semantic_similarity(node1, node2)
                if similarity > 0.1:
                    energy = 2.0 - similarity * 1.5
                    energy = max(0.3, min(2.0, energy))
                    initial_edges.append((node1, node2, {
                        'weight': energy,
                        'traversal_count': 0,
                        'original_weight': energy,
                        'similarity': similarity
                    }))
                    self.last_activation_time[(node1, node2)] = 0
                    self.initial_snapshot[(node1, node2)] = energy

        for u, v, attr in initial_edges:
            self.G.add_edge(u, v, **attr)
        print(f"Semantic network: {len(nodes)} nodes, {len(initial_edges)} edges")
        print(f"Initial global energy: {self.calculate_network_energy():.3f}")

    def _add_generated_concept(self, event: Dict, event_type: str,
                               iteration: int, bypass_check=False) -> Optional[str]:
        if self.dynamic_gen is None:
            return None
        if not bypass_check:
            total_nodes = self.G.number_of_nodes()
            if not self.dynamic_gen.should_generate(event, event_type, iteration, total_nodes):
                return None

        new_id = self.dynamic_gen.generate_node_id()
        keywords = self.dynamic_gen.extract_keywords_from_event(event, event_type, self.semantic_network)
        if not keywords:
            if event_type == "compression":
                keywords = [event['center']]
            else:
                keywords = [event.get('principle_node', '新概念')]

        definition = f"动态生成的概念，关键词：{', '.join(keywords)}"
        self.semantic_network.add_concept_with_keywords(new_id, definition, keywords, source="dynamic")
        self.semantic_network.update_network_for_new_concept(new_id, threshold=0.08)

        self.G.add_node(new_id)

        existing_nodes = [n for n in self.G.nodes() if n != new_id]
        for u in existing_nodes:
            sim = self.semantic_network.semantic_network.get(new_id, {}).get(u, 0.0)
            if sim == 0.0:
                kw_new = set(keywords)
                kw_u = set(self.semantic_network.concept_keywords.get(u, []))
                if kw_new and kw_u:
                    sim = len(kw_new & kw_u) / len(kw_new | kw_u)
            weight = 2.0 - sim * 1.5
            weight = max(0.3, min(2.0, weight))
            self.G.add_edge(new_id, u,
                           weight=weight,
                           traversal_count=0,
                           original_weight=weight,
                           similarity=sim)
            self.last_activation_time[(new_id, u)] = iteration
            self.initial_snapshot[(new_id, u)] = weight

        gen_info = {
            'node_id': new_id,
            'event_type': event_type,
            'source_event': event,
            'keywords': keywords,
            'definition': definition,
            'iteration': iteration,
            'num_edges': len(existing_nodes)
        }
        self.observations['generated_concepts'].append(gen_info)
        print(f"✨ Iteration {iteration}: Generated new concept node '{new_id}' from {event_type} event")
        return new_id

    def evolve_with_emergence_detection(self, iterations: int = 1000,
                                        detection_interval: int = 200) -> Dict[str, list]:
        print(f"Starting enhanced evolution: {iterations} iterations")
        if self.dynamic_gen is None:
            print("Dynamic concept generation: DISABLED")
            return self._evolve_basic(iterations)
        else:
            if self.enable_multilayer:
                print("Dynamic concept generation: ENABLED (Multilayer Adaptive Strategy)")
                print(f"  Initial window: {self.multilayer_strategy.initial_window}")
                print(f"  Min window: {self.multilayer_strategy.min_window}")
                print(f"  α={self.multilayer_strategy.alpha}, β={self.multilayer_strategy.beta}")
                if self.multilayer_strategy.fixed_strategy is not None:
                    print(f"  Fixed strategy: {self.multilayer_strategy.fixed_strategy}")
                else:
                    print(f"  Strategy selection: dynamic (full/first/freq/adaptive)")
                return self._evolve_multilayer(iterations)
            else:
                print(f"Dynamic concept generation: {self.dynamic_gen.strategy} (fixed interval)")
                return self._evolve_fixed_interval(iterations, detection_interval)

    def _evolve_basic(self, iterations: int) -> Dict[str, list]:
        initial_energy = self.calculate_network_energy()
        self.energy_history = [initial_energy]
        for i in range(iterations):
            self.iteration_count += 1
            self.basic_energy_optimization()
            if random.random() < 0.3:
                self._random_traversal()
            if i % 10 == 0:
                self.apply_basic_forgetting()
            current_energy = self.calculate_network_energy()
            self.energy_history.append(current_energy)
            if i % 500 == 0:
                improvement = ((initial_energy - current_energy) / initial_energy * 100) if initial_energy > 0 else 0
                print(f"Iteration {i}: energy = {current_energy:.3f} (improvement: {improvement:.1f}%)")
        return self.observations

    def _evolve_fixed_interval(self, iterations: int, detection_interval: int) -> Dict[str, list]:
        initial_energy = self.energy_history[0] if self.energy_history else self.calculate_network_energy()
        for i in range(iterations):
            self.iteration_count += 1
            self.basic_energy_optimization()
            if random.random() < 0.3:
                self._random_traversal()
            if i % 10 == 0:
                self.apply_basic_forgetting()
            current_energy = self.calculate_network_energy()
            self.energy_history.append(current_energy)
            if i % detection_interval == 0 and i > 200:
                self._detect_and_generate(i)
            if i % 500 == 0 and i > 0:
                improvement = ((initial_energy - current_energy) / initial_energy * 100) if initial_energy > 0 else 0
                print(f"Iteration {i}: energy = {current_energy:.3f} (improvement: {improvement:.1f}%)")
                print(f"  Detected compressions: {len(self.observations['natural_compressions'])}")
                print(f"  Detected migrations: {len(self.observations['natural_migrations'])}")
                print(f"  Generated concepts: {len(self.observations['generated_concepts'])}")
        return self.observations

    def _evolve_multilayer(self, iterations: int) -> Dict[str, list]:
        initial_energy = self.calculate_network_energy()
        self.energy_history = [initial_energy]
        strategy = self.multilayer_strategy

        print(f"Initial accumulation window: {strategy.initial_window} iterations (no concept generation)")
        for i in range(strategy.initial_window):
            self.iteration_count += 1
            self.basic_energy_optimization()
            if random.random() < 0.3:
                self._random_traversal()
            if i % 10 == 0:
                self.apply_basic_forgetting()
            current_energy = self.calculate_network_energy()
            self.energy_history.append(current_energy)
            self._detect_and_accumulate(self.iteration_count, strategy)
            if i % 500 == 0:
                improvement = ((initial_energy - current_energy) / initial_energy * 100) if initial_energy > 0 else 0
                print(f"Iteration {i}: energy = {current_energy:.3f} (improvement: {improvement:.1f}%)")
                print(f"  Compressions in window: {len(strategy.window_compressions)}")

        continue_evolve = strategy.process_window(self.iteration_count)
        if not continue_evolve:
            return self.observations

        while continue_evolve and self.iteration_count < iterations:
            window_end = min(strategy.window_end, iterations)
            for i in range(self.iteration_count, window_end):
                self.iteration_count += 1
                self.basic_energy_optimization()
                if random.random() < 0.3:
                    self._random_traversal()
                if self.iteration_count % 10 == 0:
                    self.apply_basic_forgetting()
                current_energy = self.calculate_network_energy()
                self.energy_history.append(current_energy)
                self._detect_and_accumulate(self.iteration_count, strategy)
                if self.iteration_count % 500 == 0:
                    improvement = ((initial_energy - current_energy) / initial_energy * 100) if initial_energy > 0 else 0
                    print(f"Iteration {self.iteration_count}: energy = {current_energy:.3f} (improvement: {improvement:.1f}%)")
                    print(f"  Generated concepts so far: {len(self.observations['generated_concepts'])}")
            continue_evolve = strategy.process_window(self.iteration_count)
            if not continue_evolve:
                break

        return self.observations

    def _detect_and_generate(self, iteration: int):
        compressions = self.emergence_detector.detect_spontaneous_compression(
            self.G, self.energy_history, self.traversal_history)
        for compression in compressions:
            if not self._is_duplicate_compression(compression):
                compression['detection_iteration'] = iteration
                self.observations['natural_compressions'].append(compression)
                print(f"🎯 Iteration {iteration}: Concept compression discovered!")
                print(f"   Center: {compression['center']}, cluster size: {compression['cluster_size']}")
                if self.dynamic_gen:
                    self._add_generated_concept(compression, "compression", iteration, bypass_check=False)

        migrations = self.emergence_detector.detect_emergent_migration(
            self.G, self.traversal_history, iteration, self.semantic_network)
        for migration in migrations:
            if not self._is_duplicate_migration(migration):
                migration['detection_iteration'] = iteration
                self.observations['natural_migrations'].append(migration)
                print(f"🌉 Iteration {iteration}: Principle migration discovered!")
                print(f"   Principle: {migration['principle_node']}")
                if self.dynamic_gen:
                    self._add_generated_concept(migration, "migration", iteration, bypass_check=False)

    def _detect_and_accumulate(self, iteration: int, strategy: MultilayerStrategy):
        compressions = self.emergence_detector.detect_spontaneous_compression(
            self.G, self.energy_history, self.traversal_history)
        for comp in compressions:
            if not self._is_duplicate_compression(comp):
                comp['detection_iteration'] = iteration
                self.observations['natural_compressions'].append(comp)
                strategy.record_compression(comp)

        migrations = self.emergence_detector.detect_emergent_migration(
            self.G, self.traversal_history, iteration, self.semantic_network)
        for mig in migrations:
            if not self._is_duplicate_migration(mig):
                mig['detection_iteration'] = iteration
                self.observations['natural_migrations'].append(mig)
                strategy.record_migration(mig)

    def _is_duplicate_compression(self, new_compression: Dict) -> bool:
        for existing in self.observations['natural_compressions']:
            if (existing.get('center') == new_compression.get('center') and
                    set(existing.get('related_nodes', [])) == set(new_compression.get('related_nodes', []))):
                return True
        return False

    def _is_duplicate_migration(self, new_migration: Dict) -> bool:
        principle = new_migration.get('principle_node')
        from_node = new_migration.get('from_node')
        to_node = new_migration.get('to_node')
        for existing in self.observations['natural_migrations']:
            if (existing.get('principle_node') == principle and
                    existing.get('from_node') == from_node and
                    existing.get('to_node') == to_node):
                return True
            if (existing.get('principle_node') == principle and
                    existing.get('from_node') == to_node and
                    existing.get('to_node') == from_node):
                return True
        recent = [e for e in self.observations['natural_migrations'][-10:] if e.get('principle_node') == principle]
        if len(recent) >= 3:
            return True
        return False

    def save_detailed_logs(self, output_dir: Path, suffix: str = ""):
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if self.observations['generated_concepts']:
            concepts_file = output_dir / f"generated_concepts_{suffix}_{timestamp}.json"
            with open(concepts_file, 'w', encoding='utf-8') as f:
                json.dump(self.observations['generated_concepts'], f, ensure_ascii=False, indent=2)
            print(f"Generated concepts saved: {concepts_file}")
        if self.dynamic_gen and not self.enable_multilayer:
            self.dynamic_gen.save_detail_log(output_dir, suffix)
        if self.multilayer_strategy:
            self.multilayer_strategy.save_detail_log(output_dir, suffix)

    def compute_generated_keywords_zipf(self) -> Dict[str, Any]:
        all_keywords = []
        for gen in self.observations['generated_concepts']:
            all_keywords.extend(gen.get('keywords', []))
        if len(all_keywords) < 2:
            return {'slope': 0.0, 'r2': 0.0, 'p_value': None,
                    'total_keywords': len(all_keywords), 'unique_keywords': len(set(all_keywords)), 'top_keywords': {}}
        freq_counter = Counter(all_keywords)
        sorted_items = sorted(freq_counter.items(), key=lambda x: x[1], reverse=True)
        freqs = [f for _, f in sorted_items]
        ranks = np.arange(1, len(freqs) + 1)
        log_ranks = np.log(ranks)
        log_freqs = np.log(freqs)
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_ranks, log_freqs)
        top_keywords = {word: freq for word, freq in sorted_items[:10]}
        return {'slope': slope, 'r2': r_value**2, 'p_value': p_value,
                'total_keywords': len(all_keywords), 'unique_keywords': len(freq_counter), 'top_keywords': top_keywords}


if __name__ == "__main__":
    # Quick test for single-layer adaptive
    uni = CognitiveUniverseEnhanced(num_concepts=51, dynamic_strategy="adaptive", enable_multilayer=False)
    uni.initialize_semantic_network()
    uni.evolve_with_emergence_detection(iterations=10000)
    print("Test completed")