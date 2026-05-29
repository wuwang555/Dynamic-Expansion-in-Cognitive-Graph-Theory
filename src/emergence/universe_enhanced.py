# universe_enhanced.py
"""
Enhanced Cognitive Universe Module (with optional Dynamic Concept Generation)
-----------------
Inherits from CognitiveUniverse, adds EmergenceDetectorFixed for real-time emergence detection,
and optionally supports dynamic generation of new concept nodes.

Supports both fixed-interval and multilayer adaptive strategy (as per the paper).
Now supports single-layer (fixed-interval) with correct adaptive/frequency logic from previous version.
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


# ========== Dynamic Concept Generator (internal class) ==========
class DynamicConceptGenerator:
    """
    动态概念生成器，实现论文中的四种基础新增策略：
    - full: 全量新增（每个事件都生成）
    - first: 首现新增（仅首次出现）
    - freq: 频次阈值新增（达到频次阈值）
    - adaptive: 自适应综合判断（基于公式(3)的评分函数）

    支持两种模式：
    - 单层模式（固定间隔检测）：每次检测到事件时立即判定，不使用窗口累积。
    - 多层模式（窗口管理）：窗口内累积事件，窗口结束时批量判定。
    """

    STRATEGY_FULL = "full"
    STRATEGY_FIRST = "first"
    STRATEGY_FREQ = "frequency"
    STRATEGY_ADAPTIVE = "adaptive"

    def __init__(self, strategy: str = "first", freq_threshold: int = 3,
                 keyword_retention_rate: float = 0.6,
                 adaptive_threshold: float = 0.7,
                 lambda1: float = 0.4, lambda2: float = 0.2,
                 lambda3: float = 0.2, lambda4: float = 0.2,
                 base_window_length: int = 5000, min_window_length: int = 500,
                 lambda_decay: float = 0.3, coupling_threshold: float = 0.7):
        """
        :param strategy: 基础策略类型
        :param freq_threshold: 频次阈值（用于 freq 策略）
        :param keyword_retention_rate: 新概念关键词保留率 ρ
        :param adaptive_threshold: 自适应策略评分阈值 θ_adaptive
        :param lambda1~lambda4: 公式(3)中的权重系数，和为1
        :param base_window_length: 多层模式的基础窗口长度
        :param min_window_length: 多层模式的最小窗口长度
        :param lambda_decay: 窗口长度衰减系数
        :param coupling_threshold: 多层模式自适应耦合阈值
        """
        self.strategy = strategy
        self.freq_threshold = freq_threshold
        self.keyword_retention_rate = keyword_retention_rate
        self.adaptive_threshold = adaptive_threshold
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.lambda4 = lambda4

        # 用于多层模式的窗口管理
        self.base_window_length = base_window_length
        self.min_window_length = min_window_length
        self.lambda_decay = lambda_decay
        self.coupling_threshold = coupling_threshold
        self.current_window_start = 0
        self.current_window_end = base_window_length
        self.window_events: List[Dict] = []

        # 全局统计（所有模式共用）
        self.event_signatures: Dict[str, Tuple[str, int]] = {}      # 签名 -> (类型, 首次迭代)
        self.event_frequency: Dict[str, int] = defaultdict(int)     # 签名 -> 全局出现次数
        self.event_window_appearances: Dict[str, List[int]] = defaultdict(list)  # 签名 -> 窗口索引列表
        self.generated_node_ids: Set[str] = set()
        self.global_node_counter = 0

        # 详细日志
        self.detail_log = {
            "strategy": strategy,
            "freq_threshold": freq_threshold,
            "adaptive_threshold": adaptive_threshold,
            "lambda_weights": [lambda1, lambda2, lambda3, lambda4],
            "window_log": [],
            "filtered_events": []
        }
        self.current_window_idx = 0

    def _get_event_signature(self, event: Dict, event_type: str) -> str:
        """生成事件唯一签名。"""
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
        """
        计算自适应策略的综合评分 Ψ(e) —— 论文公式(3)
        Ψ(e) = λ1·freq_global(e) + λ2·Φ(e) + λ3·stab(e) + λ4·novelty(e)
        """
        sig = self._get_event_signature(event, event_type)

        # freq_global: 全局出现次数归一化（假设最大频次为100，可调整）
        global_freq = self.event_frequency.get(sig, 0)
        freq_norm = min(1.0, global_freq / 100.0)

        # Φ(e): 压缩势（若为压缩事件）或迁移效率（若为迁移事件）
        if event_type == "compression":
            phi = event.get('emergence_strength', 0.5)
        else:  # migration
            phi = event.get('efficiency_gain', 0.3)

        # stab(e): 跨窗口稳定性 = 出现过的窗口数 / 当前窗口索引（窗口索引从1开始，避免除零）
        appearances = self.event_window_appearances.get(sig, [])
        unique_windows = len(set(appearances))
        stab = min(1.0, unique_windows / max(1, window_idx))

        # novelty(e): 新颖性 = 1 - max_similarity (与已有概念的最大相似度补集)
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
        """
        多层模式的自适应决策（窗口结束时调用）。
        根据窗口内累积事件计算综合评分，决定是否生成新概念，并更新窗口长度。
        """
        if not self.window_events:
            self._reset_window(iteration)
            return False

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
               0.1 * 0.0)  # stability placeholder
        should = phi > self.coupling_threshold

        new_nodes_in_window = len([1 for sig in unique_sigs if sig not in self.event_signatures])
        next_length = self.base_window_length * math.exp(-self.lambda_decay * new_nodes_in_window / max(1, total_nodes))
        next_length = max(self.min_window_length, next_length)
        self.current_window_start = iteration
        self.current_window_end = iteration + int(next_length)
        self.window_events.clear()

        for e in self.window_events:
            if e['signature'] not in self.event_signatures:
                self.event_signatures[e['signature']] = (e['type'], e['iteration'])
        return should

    def _reset_window(self, iteration: int):
        """重置窗口参数（多层模式使用）。"""
        self.current_window_start = iteration
        self.current_window_end = iteration + self.base_window_length
        self.window_events.clear()

    def should_generate(self, event: Dict, event_type: str,
                        current_iteration: int, total_nodes: int,
                        is_multilayer: bool = False) -> bool:
        """
        根据当前策略决定是否生成新概念节点。

        :param event: 检测到的涌现事件
        :param event_type: "compression" 或 "migration"
        :param current_iteration: 当前迭代次数
        :param total_nodes: 当前网络节点总数
        :param is_multilayer: 是否为多层模式（True=窗口管理，False=单层固定间隔）
        :return: True 表示应该生成新概念
        """
        sig = self._get_event_signature(event, event_type)

        # ========== 单层模式（旧版本正确逻辑） ==========
        if not is_multilayer:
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
                # 单层 adaptive：使用窗口索引 0（稳定性项为 0）
                self.event_window_appearances[sig].append(0)
                score = self._compute_adaptive_score(event, event_type, current_iteration, 0)
                return score > self.adaptive_threshold
            return False

        # ========== 多层模式（窗口管理逻辑） ==========
        else:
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
                # 多层 adaptive：窗口累积，窗口结束时统一判断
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
        """生成唯一的新概念节点 ID。"""
        self.global_node_counter += 1
        return f"概念{self.global_node_counter}"

    def extract_keywords_from_event(self, event: Dict, event_type: str,
                                    semantic_network) -> List[str]:
        """
        从涌现事件中提取关键词，生成新概念的定义文本。
        依据论文第4节：按贡献权重 ω_i 分配关键词数量。
        """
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

    def start_new_window(self, window_idx: int, window_start_iter: int,
                         window_length: int, selected_strategy: str,
                         network_state: Dict):
        """开始一个新窗口时记录信息（多层模式专用）。"""
        self.current_window_idx = window_idx
        self.detail_log["window_log"].append({
            "window_idx": window_idx,
            "start_iteration": window_start_iter,
            "window_length": window_length,
            "selected_strategy": selected_strategy,
            "network_state_before": network_state
        })

    def record_window_end(self, window_idx: int, end_iteration: int,
                          generated_nodes: List[str],
                          filtered_count: int, total_events: int,
                          final_network_state: Dict):
        """记录窗口结束时的信息（多层模式专用）。"""
        for w in self.detail_log["window_log"]:
            if w["window_idx"] == window_idx:
                w["end_iteration"] = end_iteration
                w["generated_nodes"] = generated_nodes
                w["filtered_count"] = filtered_count
                w["total_events"] = total_events
                w["filter_ratio"] = filtered_count / total_events if total_events > 0 else 0
                w["network_state_after"] = final_network_state
                break

    def save_detail_log(self, output_dir: Path, suffix: str = ""):
        """保存详细日志到 JSON 文件。"""
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = output_dir / f"dynamic_gen_detail_{self.strategy}_{suffix}_{timestamp}.json"
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.detail_log, f, ensure_ascii=False, indent=2)
        print(f"动态生成详细日志已保存: {filename}")


# ========== Multilayer Adaptive Strategy (paper section 3) ==========
class MultilayerStrategy:
    """多层自适应概念生成策略（修正版，实现论文公式4，支持边权剪枝和自然终止）"""

    def __init__(self, universe, initial_window=5000, min_window=500,
                 alpha=0.3, beta=0.2, base_window=5000,
                 rate_threshold=0.01, fixed_strategy: Optional[str] = None,
                 enable_edge_pruning: bool = True, pruning_threshold: float = 1.95):
        """
        :param fixed_strategy: 如果提供（如'full','first','frequency','adaptive'），
                               则窗口结束时不动态选择策略，而是始终使用该固定策略。
                               若为None，则根据公式(2)动态选择。
        :param enable_edge_pruning: 是否启用边权剪枝（删除高能耗边）
        :param pruning_threshold: 剪枝阈值，边权大于此值的边将被永久删除
        """
        self.universe = universe
        self.initial_window = initial_window
        self.min_window = min_window
        self.alpha = alpha          # 概念增长率敏感度
        self.beta = beta            # 能量下降敏感度
        self.base_window = base_window
        self.rate_threshold = rate_threshold   # 新增速率阈值 τ_rate
        self.fixed_strategy = fixed_strategy
        self.enable_edge_pruning = enable_edge_pruning
        self.pruning_threshold = pruning_threshold

        self.window_idx = 0
        self.current_window_start = 0
        self.current_window_length = initial_window
        self.window_end = initial_window

        # 历史记录
        self.total_nodes_history = []      # 每个窗口结束时的节点数
        self.energy_history = []           # 每个窗口结束时的能量
        self.new_nodes_per_window = []     # 每个窗口内新增节点数
        self.energy_drops = []             # 每个窗口内能量下降量

        # 窗口内累积的事件（未经过滤）
        self.window_compressions = []
        self.window_migrations = []

        # 初始网络节点数 V0（用于公式2中的比例）
        self.initial_nodes_count = None
        self.initial_energy = None

        # 详细日志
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
            "windows": []      # 每个窗口的详细记录
        }

    def _select_strategy(self, Vk: int, Ek: float, new_rate: float,
                         comp_density: float) -> str:
        """
        根据论文公式(2)选择当前窗口的判断准则 S_k。
        """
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
        """记录一个压缩事件（窗口内）。"""
        self.window_compressions.append(event)

    def record_migration(self, event: Dict):
        """记录一个迁移事件（窗口内）。"""
        self.window_migrations.append(event)

    def process_window(self, iteration: int) -> bool:
        """
        窗口结束时调用。处理窗口内积累的所有候选事件，
        根据当前策略进行过滤，生成新概念，然后更新窗口长度。
        返回 True 表示继续演化，False 表示终止。
        """
        # 首次调用时初始化基准值
        if self.initial_nodes_count is None:
            self.initial_nodes_count = self.universe.G.number_of_nodes()
        if self.initial_energy is None:
            self.initial_energy = self.universe.calculate_network_energy()

        # 当前状态（在生成之前）
        Vk_before = self.universe.G.number_of_nodes()
        Ek_before = self.universe.calculate_network_energy()

        # 计算窗口内的新增速率和压缩事件密度（用于策略选择）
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

        # 选择策略：若 fixed_strategy 不为 None，则固定使用之；否则动态选择
        if self.fixed_strategy is not None:
            strategy = self.fixed_strategy
            print(f"  [Window {self.window_idx}] Fixed strategy: {strategy}")
        else:
            strategy = self._select_strategy(Vk_before, Ek_before, new_rate, comp_density)
            print(f"  [Window {self.window_idx}] Dynamic selected strategy: {strategy}")

        # 获取 DynamicConceptGenerator
        generator = self.universe.dynamic_gen
        if generator is None:
            return True  # 无动态生成，继续

        # 开始新窗口记录
        network_state_before = {
            "num_nodes": Vk_before,
            "num_edges": self.universe.G.number_of_edges(),
            "global_energy": Ek_before
        }
        generator.start_new_window(self.window_idx, iteration - window_len,
                                   window_len, strategy, network_state_before)

        original_strategy = generator.strategy
        generator.strategy = strategy

        generated_nodes = []
        total_events = len(self.window_compressions) + len(self.window_migrations)
        filtered_count = 0

        # 处理压缩事件
        for comp in self.window_compressions:
            if generator.should_generate(comp, "compression", iteration,
                                         Vk_before, is_multilayer=True):
                node_id = self.universe._add_generated_concept(comp, "compression",
                                                               iteration, bypass_check=True)
                if node_id:
                    generated_nodes.append(node_id)
            else:
                filtered_count += 1

        # 处理迁移事件
        for mig in self.window_migrations:
            if generator.should_generate(mig, "migration", iteration,
                                         Vk_before, is_multilayer=True):
                node_id = self.universe._add_generated_concept(mig, "migration",
                                                               iteration, bypass_check=True)
                if node_id:
                    generated_nodes.append(node_id)
            else:
                filtered_count += 1

        # 恢复原始策略
        generator.strategy = original_strategy

        # 清空窗口缓冲区
        self.window_compressions.clear()
        self.window_migrations.clear()

        # 获取生成后的节点数和能量
        Vk_after = self.universe.G.number_of_nodes()
        Ek_after = self.universe.calculate_network_energy()
        N_new = len(generated_nodes)
        delta_E = max(0, Ek_before - Ek_after)

        # 记录历史
        self.total_nodes_history.append(Vk_after)
        self.energy_history.append(Ek_after)
        self.new_nodes_per_window.append(N_new)
        self.energy_drops.append(delta_E)

        # 记录窗口结束信息
        network_state_after = {
            "num_nodes": Vk_after,
            "num_edges": self.universe.G.number_of_edges(),
            "global_energy": Ek_after
        }
        generator.record_window_end(self.window_idx, iteration,
                                    generated_nodes, filtered_count, total_events,
                                    network_state_after)

        # 保存多层策略自身的窗口日志
        self.detail_log["windows"].append({
            "window_idx": self.window_idx,
            "start_iteration": iteration - window_len,
            "end_iteration": iteration,
            "window_length": window_len,
            "selected_strategy": strategy,
            "total_events": total_events,
            "filtered_count": filtered_count,
            "generated_count": N_new,
            "filter_ratio": filtered_count / total_events if total_events > 0 else 0,
            "Vk_before": Vk_before,
            "Vk_after": Vk_after,
            "Ek_before": Ek_before,
            "Ek_after": Ek_after,
            "delta_E": delta_E,
            "new_rate": new_rate,
            "compression_density": comp_density
        })

        # ========== 修正的窗口长度递推公式 (论文公式4) ==========
        if Vk_before > 0 and self.initial_energy > 0:
            growth_factor = np.exp(-self.alpha * N_new / Vk_before)
            energy_factor = np.exp(-self.beta * delta_E / self.initial_energy)
        else:
            growth_factor = 1.0
            energy_factor = 1.0
        next_length = self.current_window_length * growth_factor * energy_factor
        next_length = max(self.min_window, next_length)   # 保留 min_window 作为安全下界

        # ========== 终止条件：无新增概念，且能量下降极小 ==========
        if N_new == 0 and delta_E < 1e-6:
            print(f"  [Window {self.window_idx}] No new concepts and negligible energy drop, stopping.")
            return False

        # ========== 边权剪枝（在窗口结束时执行） ==========
        if self.enable_edge_pruning:
            self._prune_high_weight_edges()

        # 更新窗口
        self.window_idx += 1
        self.current_window_start = iteration
        self.current_window_length = int(next_length)
        self.window_end = iteration + self.current_window_length
        print(f"  [Window {self.window_idx}] Next window length: {self.current_window_length}")
        return True

    def _prune_high_weight_edges(self):
        """删除权重大于 pruning_threshold 的边（永久移除）"""
        G = self.universe.G
        edges_to_remove = [(u, v) for u, v, data in G.edges(data=True)
                           if data['weight'] > self.pruning_threshold]
        if edges_to_remove:
            print(f"  [Window {self.window_idx}] Pruning {len(edges_to_remove)} high-weight edges (weight > {self.pruning_threshold}).")
            G.remove_edges_from(edges_to_remove)

    def save_detail_log(self, output_dir: Path, suffix: str = ""):
        """保存多层策略的详细日志。"""
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = output_dir / f"multilayer_detail_{suffix}_{timestamp}.json"
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.detail_log, f, ensure_ascii=False, indent=2)
        print(f"多层策略详细日志已保存: {filename}")


# ========== Enhanced Universe ==========
class CognitiveUniverseEnhanced(CognitiveUniverse):
    """增强的认知宇宙，支持可选的动态概念生成和多层策略。"""

    def __init__(self, individual_params: Optional[Dict[str, Any]] = None,
                 network_seed: int = 42, num_concepts: Optional[int] = None,
                 dynamic_strategy: Optional[str] = None,
                 keyword_retention_rate: float = 0.6,
                 enable_multilayer: bool = False,
                 multilayer_params: Optional[Dict] = None,
                 multilayer_fixed_strategy: Optional[str] = None,
                 enable_edge_pruning: bool = True,
                 pruning_threshold: float = 1.95):
        """
        :param multilayer_fixed_strategy: 当 enable_multilayer=True 时，
               若提供此参数（如'full','first','frequency','adaptive'），则窗口使用固定策略；
               若为 None，则窗口动态选择策略（全自适应模式 B5）。
        :param enable_edge_pruning: 是否启用边权剪枝（删除高能耗边）
        :param pruning_threshold: 剪枝阈值
        """
        super().__init__(individual_params, network_seed)
        self.emergence_detector = EmergenceDetectorFixed()
        self.num_concepts = num_concepts
        self.semantic_network = None
        self.initial_snapshot = {}
        self.observations = {
            'natural_compressions': [],
            'natural_migrations': [],
            'energy_convergence_phases': [],
            'generated_concepts': []   # 每个元素包含节点ID、关键词、来源事件等
        }

        self.enable_multilayer = enable_multilayer
        self.multilayer_strategy = None
        self.dynamic_gen = None
        self.multilayer_fixed_strategy = multilayer_fixed_strategy
        self.enable_edge_pruning = enable_edge_pruning
        self.pruning_threshold = pruning_threshold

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

        print(f"Semantic network initialization: {len(nodes)} nodes, {len(initial_edges)} edges")
        print(f"Initial global energy: {self.calculate_network_energy():.3f}")

    def _add_generated_concept(self, event: Dict, event_type: str,
                               iteration: int, bypass_check=False) -> Optional[str]:
        """
        根据涌现事件生成新概念节点，并记录详细信息（关键词、来源等）。
        返回生成的概念节点 ID，如果未生成则返回 None。
        """
        if self.dynamic_gen is None:
            return None
        if not bypass_check:
            total_nodes = self.G.number_of_nodes()
            # 根据是否启用多层决定 is_multilayer 标志
            is_ml = self.enable_multilayer
            window_idx = self.multilayer_strategy.window_idx if self.multilayer_strategy else 0
            if not self.dynamic_gen.should_generate(event, event_type, iteration,
                                                    total_nodes, is_multilayer=is_ml):
                return None

        new_id = self.dynamic_gen.generate_node_id()
        keywords = self.dynamic_gen.extract_keywords_from_event(event, event_type, self.semantic_network)
        if not keywords:
            if event_type == "compression":
                keywords = [event['center']]
            else:
                keywords = [event.get('principle_node', '新概念')]

        definition = f"由涌现事件动态生成的概念，关键词：{', '.join(keywords)}"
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
                if self.multilayer_fixed_strategy is not None:
                    print(f"  Fixed strategy: {self.multilayer_fixed_strategy}")
                else:
                    print(f"  Strategy selection: dynamic (full/first/freq/adaptive)")
                if self.enable_edge_pruning:
                    print(f"  Edge pruning: ENABLED (threshold = {self.pruning_threshold})")
                else:
                    print("  Edge pruning: DISABLED")
                return self._evolve_multilayer(iterations)
            else:
                print(f"Dynamic concept generation: {self.dynamic_gen.strategy} (fixed interval)")
                return self._evolve_fixed_interval(iterations, detection_interval)

    def _evolve_basic(self, iterations: int) -> Dict[str, list]:
        """无动态生成，仅基础演化。"""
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
        """多层策略演化：按窗口驱动，窗口结束时检测并批量生成。"""
        initial_energy = self.calculate_network_energy()
        self.energy_history = [initial_energy]
        strategy = self.multilayer_strategy

        # 初始积累窗口：只积累事件，不生成任何概念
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
            # 检测事件并记录到窗口缓冲区（不生成）
            self._detect_and_accumulate(self.iteration_count, strategy)
            if i % 500 == 0:
                improvement = ((initial_energy - current_energy) / initial_energy * 100) if initial_energy > 0 else 0
                print(f"Iteration {i}: energy = {current_energy:.3f} (improvement: {improvement:.1f}%)")
                print(f"  Detected compressions so far: {len(strategy.window_compressions)}")
                print(f"  Detected migrations so far: {len(strategy.window_migrations)}")

        # 初始窗口结束，处理积累的事件（此时 strategy.window_idx == 0）
        continue_evolve = strategy.process_window(self.iteration_count)
        if not continue_evolve:
            return self.observations

        # 主循环：按自适应窗口长度进行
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
                    print(f"Iteration {self.iteration_count}: energy = {current_energy:.3f} "
                          f"(improvement: {improvement:.1f}%)")
                    print(f"  Generated concepts so far: {len(self.observations['generated_concepts'])}")

            # 窗口结束，批量处理
            continue_evolve = strategy.process_window(self.iteration_count)
            if not continue_evolve:
                break

        return self.observations

    def _detect_and_generate(self, iteration: int):
        """固定间隔模式下的检测与生成。"""
        compressions = self.emergence_detector.detect_spontaneous_compression(
            self.G, self.energy_history, self.traversal_history
        )
        for compression in compressions:
            if not self._is_duplicate_compression(compression):
                compression['detection_iteration'] = iteration
                self.observations['natural_compressions'].append(compression)
                print(f"🎯 Iteration {iteration}: Natural concept compression discovered!")
                print(f"   Center: {compression['center']}, cluster size: {compression['cluster_size']}")
                print(f"   Strength: {compression['emergence_strength']:.3f}")
                if self.dynamic_gen:
                    self._add_generated_concept(compression, "compression", iteration, bypass_check=False)

        migrations = self.emergence_detector.detect_emergent_migration(
            self.G, self.traversal_history, iteration, self.semantic_network
        )
        for migration in migrations:
            if not self._is_duplicate_migration(migration):
                migration['detection_iteration'] = iteration
                self.observations['natural_migrations'].append(migration)
                print(f"🌉 Iteration {iteration}: Natural principle migration discovered!")
                print(f"   Principle: {migration['principle_node']}")
                print(f"   Path: {migration['from_node']} -> {migration['to_node']}")
                print(f"   Efficiency: {migration['efficiency_gain']:.3f}")
                if self.dynamic_gen:
                    self._add_generated_concept(migration, "migration", iteration, bypass_check=False)

    def _detect_and_accumulate(self, iteration: int, strategy: MultilayerStrategy):
        """使用原有检测器检测事件，并存入多层策略的窗口缓冲区。"""
        compressions = self.emergence_detector.detect_spontaneous_compression(
            self.G, self.energy_history, self.traversal_history
        )
        for comp in compressions:
            if not self._is_duplicate_compression(comp):
                comp['detection_iteration'] = iteration
                self.observations['natural_compressions'].append(comp)
                strategy.record_compression(comp)

        migrations = self.emergence_detector.detect_emergent_migration(
            self.G, self.traversal_history, iteration, self.semantic_network
        )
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
        """保存所有详细日志（动态生成器、多层策略、生成的概念列表）。"""
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # 保存生成的概念列表（包含关键词、来源事件等）
        if self.observations['generated_concepts']:
            concepts_file = output_dir / f"generated_concepts_{suffix}_{timestamp}.json"
            with open(concepts_file, 'w', encoding='utf-8') as f:
                json.dump(self.observations['generated_concepts'], f, ensure_ascii=False, indent=2)
            print(f"生成概念列表已保存: {concepts_file}")

        if self.dynamic_gen:
            self.dynamic_gen.save_detail_log(output_dir, suffix)
        if self.multilayer_strategy:
            self.multilayer_strategy.save_detail_log(output_dir, suffix)

    # ========== 新增：对动态生成概念的关键词进行 Zipf 检验 ==========
    def compute_generated_keywords_zipf(self) -> Dict[str, Any]:
        """
        统计所有动态生成的概念节点中的关键词出现频率，拟合 Zipf 幂律分布。
        返回字典，包含：
            - slope: 幂律指数（负值）
            - r2: 拟合优度
            - p_value: 显著性（如果可用）
            - total_keywords: 总关键词出现次数（含重复）
            - unique_keywords: 不同关键词数量
            - top_keywords: 频率最高的前10个关键词及其频次
        """
        # 收集所有生成概念的关键词
        all_keywords = []
        for gen in self.observations['generated_concepts']:
            keywords = gen.get('keywords', [])
            all_keywords.extend(keywords)

        if len(all_keywords) < 2:
            return {
                'slope': 0.0,
                'r2': 0.0,
                'p_value': None,
                'total_keywords': len(all_keywords),
                'unique_keywords': len(set(all_keywords)),
                'top_keywords': {}
            }

        # 统计词频
        freq_counter = Counter(all_keywords)
        # 按频次降序排序
        sorted_items = sorted(freq_counter.items(), key=lambda x: x[1], reverse=True)
        freqs = [f for _, f in sorted_items]
        ranks = np.arange(1, len(freqs) + 1)

        # 取对数（避免零值）
        log_ranks = np.log(ranks)
        log_freqs = np.log(freqs)

        # 线性回归
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_ranks, log_freqs)

        top_keywords = {word: freq for word, freq in sorted_items[:10]}

        return {
            'slope': slope,
            'r2': r_value ** 2,
            'p_value': p_value,
            'total_keywords': len(all_keywords),
            'unique_keywords': len(freq_counter),
            'top_keywords': top_keywords
        }


if __name__ == "__main__":
    # 简单测试
    enhanced = CognitiveUniverseEnhanced(num_concepts=51, dynamic_strategy="first", enable_multilayer=True)
    enhanced.initialize_semantic_network()
    enhanced.evolve_with_emergence_detection(iterations=10000)
    # 输出关键词 Zipf 统计
    zipf_stats = enhanced.compute_generated_keywords_zipf()
    print("\n=== Generated Keywords Zipf Statistics ===")
    for k, v in zipf_stats.items():
        if k != 'top_keywords':
            print(f"{k}: {v}")
    print(f"top_keywords: {zipf_stats['top_keywords']}")
    print("Test completed")