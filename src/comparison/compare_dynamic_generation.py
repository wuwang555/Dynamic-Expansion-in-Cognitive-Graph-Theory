#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compare_dynamic_generation.py

对比实验：无动态生成 (dynamic_strategy=None) vs 有动态生成 (dynamic_strategy="first")
记录完整的网络演化数据，并进行多维度对比分析，包括复杂系统指标（小世界性、度分布幂律、结构熵、相变检测）。
"""

import sys
import os
import json
import random
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Any, Optional, Tuple
from scipy import stats

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emergence.universe_enhanced import CognitiveUniverseEnhanced
from utils.individual_variation import IndividualVariation, create_enhanced_individual_params
from config import BASE_PARAMETERS, VARIATION_RANGES

# ========== 实验配置 ==========
NUM_CONCEPTS = 111           # 概念规模 (51,71,91,111)
MAX_ITERATIONS = 20000       # 总迭代次数
RECORD_INTERVAL = 10         # 每10帧记录一次（降低存储压力）
DETECTION_INTERVAL = 200     # 涌现检测间隔
RANDOM_SEED_BASE = 42
# ============================

OUTPUT_BASE = Path("../../results/comparison/comparison")
OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def compute_zipf_from_counter(counter: Counter) -> Dict[str, float]:
    """从计数器计算 Zipf 分布的幂律斜率"""
    if not counter:
        return {'slope': 0.0, 'r2': 0.0, 'size': 0}
    items = sorted(counter.items(), key=lambda x: x[1], reverse=True)
    freqs = [f for _, f in items]
    ranks = np.arange(1, len(freqs) + 1)
    log_ranks = np.log(ranks)
    log_freqs = np.log(freqs)
    slope, intercept, r_value, _, _ = stats.linregress(log_ranks, log_freqs)
    return {'slope': slope, 'r2': r_value**2, 'size': len(freqs)}


class RecordingUniverse(CognitiveUniverseEnhanced):
    """
    扩展 CognitiveUniverseEnhanced，支持记录每帧的网络状态。
    补充缺失的 can_traverse_edge 和 traverse_path 方法，并正确维护历史记录。
    """

    def __init__(self, individual_params, network_seed, num_concepts,
                 dynamic_strategy=None, record_interval=RECORD_INTERVAL,
                 enable_multilayer=False, multilayer_fixed_strategy=None):
        super().__init__(individual_params, network_seed, num_concepts,
                         dynamic_strategy=dynamic_strategy,
                         enable_multilayer=enable_multilayer,
                         multilayer_fixed_strategy=multilayer_fixed_strategy)
        self.record_interval = record_interval
        self.records = []
        self.current_traversal_info = None
        self.iteration_count = 0
        self.subjective_energy = 1.5
        self.hard_traversal_energy_ratio = 0.6
        self.soft_traversal_energy_ratio = 0.4
        self.energy_history = []
        self.traversal_history = []

    # ========== 补充缺失的方法 ==========
    def can_traverse_edge(self, edge_energy: float, traversal_type: str) -> Tuple[bool, float]:
        """判断当前主观能量是否足够遍历该边"""
        if traversal_type == "hard":
            required = edge_energy * 0.8
            available = self.subjective_energy * self.hard_traversal_energy_ratio
        else:
            required = edge_energy * 0.6
            available = self.subjective_energy * self.soft_traversal_energy_ratio
        return available >= required, available - required

    def traverse_path(self, path: List[str], traversal_type: str = "hard") -> None:
        """遍历路径，更新边权（学习效果）并记录遍历历史"""
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            if self.G.has_edge(u, v):
                self.last_activation_time[(u, v)] = self.iteration_count
                current = self.G[u][v]['weight']
                learning_rate = 0.1 if traversal_type == "hard" else 0.05
                new_weight = max(0.05, current * (1 - learning_rate))
                self.G[u][v]['weight'] = new_weight
        self.traversal_history.append({
            'path': path.copy(),
            'iteration': self.iteration_count,
            'type': traversal_type
        })

    def _record_traversal_info(self, path, traversal_type, attempted_edges=None):
        self.current_traversal_info = {
            'type': traversal_type,
            'path': path.copy(),
            'attempted_edges': attempted_edges or [],
            'iteration': self.iteration_count
        }

    def _find_hard_traversal_path(self, start_node, max_length):
        path = [start_node]
        current = start_node
        attempted = []
        for _ in range(max_length - 1):
            neighbors = list(self.G.neighbors(current))
            if not neighbors:
                break
            neighbors.sort(key=lambda n: self.G[current][n]['weight'])
            found = False
            for nb in neighbors[:3]:
                attempted.append((current, nb))
                if nb not in path:
                    can, _ = self.can_traverse_edge(self.G[current][nb]['weight'], "hard")
                    if can:
                        path.append(nb)
                        current = nb
                        found = True
                        break
            if not found:
                break
        return path if len(path) >= 2 else None, attempted

    def _find_soft_traversal_path(self, start_node, max_length):
        path = [start_node]
        current = start_node
        attempted = []
        for _ in range(max_length - 1):
            neighbors = list(self.G.neighbors(current))
            if not neighbors:
                break
            random.shuffle(neighbors)
            found = False
            for nb in neighbors:
                attempted.append((current, nb))
                if nb not in path:
                    can, _ = self.can_traverse_edge(self.G[current][nb]['weight'], "soft")
                    if can:
                        path.append(nb)
                        current = nb
                        found = True
                        break
            if not found:
                break
        return path if len(path) >= 2 else None, attempted

    def _state_based_hard_traversal(self):
        nodes = list(self.G.nodes())
        if not nodes:
            return
        start = random.choice(nodes)
        path, attempted = self._find_hard_traversal_path(start, 3)
        if path and len(path) >= 2:
            self.traverse_path(path, "hard")
            self._record_traversal_info(path, "hard", attempted)

    def _state_based_soft_traversal(self):
        nodes = list(self.G.nodes())
        if not nodes:
            return
        start = random.choice(nodes)
        path, attempted = self._find_soft_traversal_path(start, 2)
        if path and len(path) >= 2:
            self.traverse_path(path, "soft")
            self._record_traversal_info(path, "soft", attempted)

    def evolve_with_recording(self, iterations=MAX_ITERATIONS,
                              detection_interval=DETECTION_INTERVAL):
        print(f"开始演化 (dynamic_strategy={self.dynamic_gen.strategy if self.dynamic_gen else 'None'})")
        if self.enable_multilayer:
            print(f"多层策略模式：实际终止由窗口长度决定，安全上限迭代次数={iterations}")
        else:
            print(f"固定迭代次数={iterations}, 记录间隔={self.record_interval}")

        self.initialize_semantic_network()
        self.records = []
        self.iteration_count = 0
        self.energy_history = []
        self.traversal_history = []

        if self.enable_multilayer:
            self._evolve_multilayer_with_recording(iterations, detection_interval)
        else:
            self._evolve_fixed_interval_with_recording(iterations, detection_interval)

        return self.records

    def _evolve_fixed_interval_with_recording(self, iterations, detection_interval):
        """原有的固定间隔演化（保留帧记录）"""
        initial_energy = self.calculate_network_energy()
        self.energy_history.append(initial_energy)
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

            if i % self.record_interval == 0:
                self._record_frame(current_energy)

            if (i+1) % 1000 == 0:
                improvement = ((initial_energy - current_energy) / initial_energy * 100) if initial_energy > 0 else 0
                print(f"  迭代 {i+1}/{iterations}, 能量: {current_energy:.3f} (改进: {improvement:.1f}%)")

    def _evolve_multilayer_with_recording(self, max_iterations, detection_interval):
        """多层策略演化，支持帧记录和自然终止。"""
        initial_energy = self.calculate_network_energy()
        self.energy_history.append(initial_energy)
        strategy = self.multilayer_strategy

        # 初始积累窗口
        print(f"初始积累窗口: {strategy.initial_window} 次迭代 (不生成概念)")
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

            if i % self.record_interval == 0:
                self._record_frame(current_energy)

            if (i+1) % 1000 == 0:
                improvement = ((initial_energy - current_energy) / initial_energy * 100) if initial_energy > 0 else 0
                print(f"  迭代 {i+1}/{strategy.initial_window}, 能量: {current_energy:.3f} (改进: {improvement:.1f}%)")

        continue_evolve = strategy.process_window(self.iteration_count)

        while continue_evolve and self.iteration_count < max_iterations:
            window_end = min(strategy.window_end, max_iterations)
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

                if self.iteration_count % self.record_interval == 0:
                    self._record_frame(current_energy)

                if self.iteration_count % 1000 == 0:
                    improvement = ((initial_energy - current_energy) / initial_energy * 100) if initial_energy > 0 else 0
                    print(f"  迭代 {self.iteration_count}, 能量: {current_energy:.3f} (改进: {improvement:.1f}%)")

            continue_evolve = strategy.process_window(self.iteration_count)
            if not continue_evolve:
                print(f"窗口长度小于 {strategy.min_window}，演化自然终止于迭代 {self.iteration_count}")
                break

    def _record_frame(self, current_energy):
        """记录当前帧的网络快照"""
        frame = {
            'iteration': self.iteration_count,
            'global_energy': current_energy,
            'nodes': list(self.G.nodes()),
            'edge_weights': {(u, v): self.G[u][v]['weight'] for u, v in self.G.edges()},
            'traversal': self.current_traversal_info,
            'compression_events': len(self.observations['natural_compressions']),
            'migration_events': len(self.observations['natural_migrations']),
            'generated_concepts': len(self.observations['generated_concepts']),
        }
        self.records.append(frame)

def compute_network_metrics(network: nx.Graph) -> Dict:
    """计算单个网络的各种指标"""
    metrics = {}
    metrics['num_nodes'] = network.number_of_nodes()
    metrics['num_edges'] = network.number_of_edges()
    if metrics['num_edges'] > 0:
        weights = [network[u][v]['weight'] for u, v in network.edges()]
        metrics['avg_weight'] = np.mean(weights)
        metrics['std_weight'] = np.std(weights)
        metrics['min_weight'] = np.min(weights)
        metrics['max_weight'] = np.max(weights)
    else:
        metrics['avg_weight'] = metrics['std_weight'] = metrics['min_weight'] = metrics['max_weight'] = 0.0

    # 图结构指标
    if metrics['num_nodes'] > 1:
        metrics['density'] = nx.density(network)
        metrics['avg_clustering'] = nx.average_clustering(network)
        # 只考虑最大连通分量
        largest_cc = max(nx.connected_components(network), key=len)
        sub = network.subgraph(largest_cc)
        if sub.number_of_nodes() > 1:
            metrics['avg_shortest_path'] = nx.average_shortest_path_length(sub)
        else:
            metrics['avg_shortest_path'] = float('inf')
    else:
        metrics['density'] = 0.0
        metrics['avg_clustering'] = 0.0
        metrics['avg_shortest_path'] = float('inf')

    return metrics


def run_single_experiment(dynamic_strategy: Optional[str],
                          num_concepts: int,
                          max_iterations: int,
                          seed_offset: int,
                          label: str,
                          enable_multilayer: bool = False,
                          multilayer_fixed_strategy: Optional[str] = None,
                          output_dir: Optional[Path] = None) -> Tuple[List[Dict], Dict]:
    """
    运行单个实验配置。
    """
    print(f"\n{'='*60}")
    print(f"运行实验: {label} (dynamic_strategy={dynamic_strategy}, enable_multilayer={enable_multilayer})")
    if enable_multilayer and multilayer_fixed_strategy:
        print(f"  multilayer_fixed_strategy = {multilayer_fixed_strategy}")
    print('='*60)

    base_params = BASE_PARAMETERS.copy()
    individual_params = create_enhanced_individual_params(base_params)

    universe = RecordingUniverse(
        individual_params=individual_params,
        network_seed=RANDOM_SEED_BASE + seed_offset,
        num_concepts=num_concepts,
        dynamic_strategy=dynamic_strategy,
        record_interval=RECORD_INTERVAL,
        enable_multilayer=enable_multilayer,
        multilayer_fixed_strategy=multilayer_fixed_strategy
    )
    actual_iterations = max_iterations if not enable_multilayer else 10**6
    records = universe.evolve_with_recording(iterations=actual_iterations)

    if output_dir is not None:
        suffix = f"scale_{num_concepts}_strategy_{dynamic_strategy}_multilayer_{enable_multilayer}"
        if multilayer_fixed_strategy:
            suffix += f"_fixed_{multilayer_fixed_strategy}"
        universe.save_detailed_logs(output_dir, suffix=suffix)

    # === 原有统计（压缩势、Zipf中心节点等）===
    compressions = universe.observations['natural_compressions']
    potentials = [c.get('compression_potential') for c in compressions if c.get('compression_potential') is not None]
    if potentials:
        pot_mean = float(np.mean(potentials))
        pot_median = float(np.median(potentials))
        pot_std = float(np.std(potentials))
    else:
        pot_mean = pot_median = pot_std = 0.0

    center_counter = Counter()
    for comp in compressions:
        center = comp.get('center')
        if center:
            center_counter[center] += 1
    zipf_center = compute_zipf_from_counter(center_counter)

    G_final = universe.G
    final_metrics = compute_network_metrics(G_final)
    degree_zipf_slope = compute_degree_distribution_zipf_slope(G_final)
    small_world_sigma = compute_small_world_index(G_final)
    degrees = [d for n, d in G_final.degree()]
    if degrees:
        deg_counts = np.bincount(degrees)
        prob = deg_counts / np.sum(deg_counts)
        structural_entropy = -np.sum(prob * np.log(prob + 1e-10))
    else:
        structural_entropy = 0.0

    # === 新增：动态生成概念关键词的 Zipf 检验 ===
    keyword_zipf = {}
    if dynamic_strategy is not None and universe.dynamic_gen is not None:
        keyword_zipf = universe.compute_generated_keywords_zipf()
    else:
        keyword_zipf = {
            'slope': 0.0,
            'r2': 0.0,
            'p_value': None,
            'total_keywords': 0,
            'unique_keywords': 0,
            'top_keywords': {}
        }

    final_stats = {
        'final_energy': universe.calculate_network_energy(),
        'total_compressions': len(compressions),
        'total_migrations': len(universe.observations['natural_migrations']),
        'generated_concepts': len(universe.observations['generated_concepts']),
        'num_nodes_final': universe.G.number_of_nodes(),
        'num_edges_final': universe.G.number_of_edges(),
        'compression_potential_mean': pot_mean,
        'compression_potential_median': pot_median,
        'compression_potential_std': pot_std,
        'zipf_center_slope': zipf_center['slope'],
        'zipf_center_r2': zipf_center['r2'],
        'degree_zipf_slope': degree_zipf_slope,
        'small_world_sigma': small_world_sigma,
        'structural_entropy': structural_entropy,
        'avg_clustering': final_metrics.get('avg_clustering', 0),
        'avg_shortest_path': final_metrics.get('avg_shortest_path', float('inf')),
        'density': final_metrics.get('density', 0),
        # === 新增字段 ===
        'keyword_zipf_slope': keyword_zipf['slope'],
        'keyword_zipf_r2': keyword_zipf['r2'],
        'keyword_zipf_p': keyword_zipf['p_value'],
        'total_keywords': keyword_zipf['total_keywords'],
        'unique_keywords': keyword_zipf['unique_keywords'],
        'top_keywords': keyword_zipf['top_keywords'],   # 注意：JSON序列化可能需要特殊处理，可保留或剔除
    }
    if dynamic_strategy is not None:
        final_stats['generated_nodes_list'] = [g['node_id'] for g in universe.observations['generated_concepts']]

    return records, final_stats

def compute_complex_system_metrics(records: List[Dict]) -> Tuple[List[Dict], List[float], List[float], List[float]]:
    """
    计算每帧的复杂系统指标。
    注意：records 中的 'edge_weights' 可能是字典（内存中）或列表（JSON 恢复后），需兼容。
    """
    sigma_seq = []
    zipf_seq = []
    entropy_seq = []
    metrics_seq = []

    for frame in records:
        ew = frame['edge_weights']
        # 兼容两种格式：字典 {(u,v): w} 或列表 [[u, v, w]]
        if isinstance(ew, dict):
            edges = ew.items()
        else:  # list
            edges = [((u, v), w) for u, v, w in ew]

        G = nx.Graph()
        for (u, v), w in edges:
            G.add_edge(u, v, weight=w)

        # 小世界性
        sigma = compute_small_world_index(G)
        sigma_seq.append(sigma)

        # 度分布 Zipf 斜率
        zipf_slope = compute_degree_distribution_zipf_slope(G)
        zipf_seq.append(zipf_slope)

        # 结构熵
        degrees = [d for n, d in G.degree()]
        if degrees:
            deg_counts = np.bincount(degrees)
            prob = deg_counts / np.sum(deg_counts)
            entropy = -np.sum(prob * np.log(prob + 1e-10))
        else:
            entropy = 0
        entropy_seq.append(entropy)

        metrics_seq.append({
            'small_world_sigma': sigma,
            'zipf_slope': zipf_slope,
            'structural_entropy': entropy
        })

    return metrics_seq, sigma_seq, zipf_seq, entropy_seq


def compute_small_world_index(network: nx.Graph) -> float:
    """计算小世界指数 sigma = (C/C_rand) / (L/L_rand)"""
    if network.number_of_nodes() < 3:
        return 0.0
    C = nx.average_clustering(network)
    largest_cc = max(nx.connected_components(network), key=len)
    sub = network.subgraph(largest_cc)
    if sub.number_of_nodes() < 2:
        L = float('inf')
    else:
        L = nx.average_shortest_path_length(sub)
    n = network.number_of_nodes()
    m = network.number_of_edges()
    if n < 2 or m == 0:
        return 0.0
    C_rand = m / (n * (n-1)) if n>1 else 0
    if m > 0 and (2*m/n) > 1:
        L_rand = np.log(n) / np.log(2*m/n)
    else:
        L_rand = float('inf')
    if L_rand == 0 or L == 0 or C_rand == 0:
        return 0.0
    return (C / C_rand) / (L / L_rand)


def compute_degree_distribution_zipf_slope(network: nx.Graph) -> float:
    degrees = [d for n, d in network.degree()]
    if not degrees:
        return 0.0
    freq = np.bincount(degrees)
    x = np.arange(len(freq))[freq > 0]
    y = freq[freq > 0]
    if len(x) < 2:
        return 0.0
    log_x = np.log(x)
    log_y = np.log(y)
    slope, _, _, _, _ = stats.linregress(log_x, log_y)
    return slope if not np.isnan(slope) else 0.0


def detect_phase_transitions(records: List[Dict], window_size: int = 200) -> Dict:
    iterations = [r['iteration'] for r in records]
    energies = np.array([r['global_energy'] for r in records])
    comp_cum = np.array([r['compression_events'] for r in records])

    # 能量衰减速率
    rates = []
    for i in range(len(energies) - window_size):
        rate = (energies[i] - energies[i + window_size]) / window_size
        rates.append(rate)
    if len(rates) > 2:
        rate_diff = np.diff(rates)
        rate_change_peak = np.argmax(np.abs(rate_diff))
        phase_transition_iter = iterations[rate_change_peak + window_size//2] if rate_change_peak + window_size//2 < len(iterations) else None
    else:
        phase_transition_iter = None

    # 压缩事件爆发点
    if len(comp_cum) > 2:
        comp_diff = np.diff(comp_cum)
        burst_idx = np.argmax(comp_diff)
        compression_burst_iter = iterations[burst_idx] if burst_idx < len(iterations) else None
    else:
        compression_burst_iter = None

    # 结构熵突变（需重建度分布）
    entropy_seq = []
    for frame in records:
        ew = frame['edge_weights']
        if isinstance(ew, dict):
            edges = ew.items()
        else:
            edges = [((u, v), w) for u, v, w in ew]
        degrees = {}
        for (u, v), w in edges:
            degrees[u] = degrees.get(u, 0) + 1
            degrees[v] = degrees.get(v, 0) + 1
        deg_vals = list(degrees.values())
        if deg_vals:
            deg_counts = np.bincount(deg_vals)
            prob = deg_counts / np.sum(deg_counts)
            entropy = -np.sum(prob * np.log(prob + 1e-10))
        else:
            entropy = 0
        entropy_seq.append(entropy)
    entropy_seq = np.array(entropy_seq)
    if len(entropy_seq) > 2:
        entropy_std = np.std(entropy_seq)
        entropy_mean = np.mean(entropy_seq)
        anomaly_indices = np.where(np.abs(entropy_seq - entropy_mean) > 2 * entropy_std)[0]
        entropy_phase_iter = iterations[anomaly_indices[0]] if len(anomaly_indices) > 0 else None
    else:
        entropy_phase_iter = None

    return {
        'phase_transition_iter': phase_transition_iter,
        'compression_burst_iter': compression_burst_iter,
        'entropy_phase_iter': entropy_phase_iter,
        'energy_rates': rates,
        'entropy_sequence': entropy_seq.tolist()
    }


def plot_complex_system_comparison(static_records: List[Dict], dynamic_records: List[Dict],
                                   static_iterations: List[int], dynamic_iterations: List[int],
                                   out_dir: Path):
    # 计算指标
    _, static_sigma, static_zipf, static_entropy = compute_complex_system_metrics(static_records)
    _, dynamic_sigma, dynamic_zipf, dynamic_entropy = compute_complex_system_metrics(dynamic_records)

    # 能量衰减速率
    static_energy = [r['global_energy'] for r in static_records]
    dynamic_energy = [r['global_energy'] for r in dynamic_records]
    static_rate = np.diff(static_energy) / (static_iterations[1] - static_iterations[0]) if len(static_energy) > 1 else []
    dynamic_rate = np.diff(dynamic_energy) / (dynamic_iterations[1] - dynamic_iterations[0]) if len(dynamic_energy) > 1 else []
    iter_rate_static = static_iterations[1:] if len(static_iterations) > 1 else []
    iter_rate_dynamic = dynamic_iterations[1:] if len(dynamic_iterations) > 1 else []

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0,0].plot(static_iterations, static_sigma, label='无动态生成')
    axes[0,0].plot(dynamic_iterations, dynamic_sigma, label='动态生成')
    axes[0,0].set_xlabel('迭代次数'); axes[0,0].set_ylabel('小世界指数 σ'); axes[0,0].legend(); axes[0,0].grid(True, alpha=0.3)

    axes[0,1].plot(static_iterations, static_zipf, label='无动态生成')
    axes[0,1].plot(dynamic_iterations, dynamic_zipf, label='动态生成')
    axes[0,1].set_xlabel('迭代次数'); axes[0,1].set_ylabel('度分布 Zipf 斜率'); axes[0,1].legend(); axes[0,1].grid(True, alpha=0.3)

    axes[1,0].plot(static_iterations, static_entropy, label='无动态生成')
    axes[1,0].plot(dynamic_iterations, dynamic_entropy, label='动态生成')
    axes[1,0].set_xlabel('迭代次数'); axes[1,0].set_ylabel('结构熵'); axes[1,0].legend(); axes[1,0].grid(True, alpha=0.3)

    axes[1,1].plot(iter_rate_static, static_rate, label='无动态生成')
    axes[1,1].plot(iter_rate_dynamic, dynamic_rate, label='动态生成')
    axes[1,1].set_xlabel('迭代次数'); axes[1,1].set_ylabel('能量衰减速率'); axes[1,1].legend(); axes[1,1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / 'complex_system_metrics.png', dpi=150)
    plt.close()


def plot_basic_comparison(static_data: Dict, dynamic_data: Dict, final_static: Dict, final_dynamic: Dict, out_dir: Path):
    # 能量曲线
    plt.figure(figsize=(10,6))
    plt.plot(static_data['iterations'], static_data['energies'], label='无动态生成')
    plt.plot(dynamic_data['iterations'], dynamic_data['energies'], label='动态生成')
    plt.xlabel('迭代次数'); plt.ylabel('平均认知能耗'); plt.title('能量演化曲线对比'); plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig(out_dir / 'energy_curve_comparison.png', dpi=150); plt.close()

    # 压缩累积
    plt.figure(figsize=(10,6))
    plt.plot(static_data['iterations'], static_data['compression_events'], label='无动态生成')
    plt.plot(dynamic_data['iterations'], dynamic_data['compression_events'], label='动态生成')
    plt.xlabel('迭代次数'); plt.ylabel('累积压缩事件数'); plt.title('概念压缩事件累积对比'); plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig(out_dir / 'compression_cumulative.png', dpi=150); plt.close()

    # 迁移累积
    plt.figure(figsize=(10,6))
    plt.plot(static_data['iterations'], static_data['migration_events'], label='无动态生成')
    plt.plot(dynamic_data['iterations'], dynamic_data['migration_events'], label='动态生成')
    plt.xlabel('迭代次数'); plt.ylabel('累积迁移事件数'); plt.title('原理迁移事件累积对比'); plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig(out_dir / 'migration_cumulative.png', dpi=150); plt.close()

    # 最终网络指标条形图
    metrics_keys = ['num_nodes', 'num_edges', 'density', 'avg_clustering', 'avg_shortest_path']
    static_vals = [final_static.get(k, 0) for k in metrics_keys]
    dynamic_vals = [final_dynamic.get(k, 0) for k in metrics_keys]
    x = np.arange(len(metrics_keys))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12,6))
    ax.bar(x - width/2, static_vals, width, label='无动态生成')
    ax.bar(x + width/2, dynamic_vals, width, label='动态生成')
    ax.set_xticks(x); ax.set_xticklabels(metrics_keys, rotation=45)
    ax.set_ylabel('数值'); ax.set_title('最终网络结构指标对比'); ax.legend()
    plt.tight_layout(); plt.savefig(out_dir / 'final_network_metrics.png', dpi=150); plt.close()

    # 边权分布演化（三帧）
    frames_idx = [0, len(static_data['iterations'])//2, -1]
    static_frames = static_data['weight_stats']
    dynamic_frames = dynamic_data['weight_stats']
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    titles = ['初始帧', '中间帧', '最终帧']
    for i, idx in enumerate(frames_idx):
        s = static_frames[idx]
        axes[0,i].hist(np.random.normal(s['mean'], s['std'], 1000), bins=30, alpha=0.7, color='blue')
        axes[0,i].set_title(f'无动态生成 - {titles[i]}')
        axes[0,i].set_xlabel('边权'); axes[0,i].set_ylabel('频次')
        d = dynamic_frames[idx]
        axes[1,i].hist(np.random.normal(d['mean'], d['std'], 1000), bins=30, alpha=0.7, color='red')
        axes[1,i].set_title(f'动态生成 - {titles[i]}')
        axes[1,i].set_xlabel('边权'); axes[1,i].set_ylabel('频次')
    plt.tight_layout(); plt.savefig(out_dir / 'edge_weight_distribution_evolution.png', dpi=150); plt.close()


def save_records(records: List[Dict], filename: Path):
    def convert(obj):
        if isinstance(obj, dict):
            if 'edge_weights' in obj and isinstance(obj['edge_weights'], dict):
                new_weights = [[u, v, w] for (u, v), w in obj['edge_weights'].items()]
                obj['edge_weights'] = new_weights
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(i) for i in obj]
        elif isinstance(obj, tuple):
            return list(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        else:
            return obj
    serializable = convert(records)
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"记录已保存: {filename}")


def analyze_records(records: List[Dict]) -> Dict:
    iterations = [r['iteration'] for r in records]
    energies = [r['global_energy'] for r in records]
    comp_counts = [r['compression_events'] for r in records]
    mig_counts = [r['migration_events'] for r in records]
    gen_counts = [r['generated_concepts'] for r in records]
    weight_stats = []
    for frame in records:
        ew = frame['edge_weights']
        if isinstance(ew, dict):
            wlist = list(ew.values())
        else:
            wlist = [w for _, _, w in ew]
        if wlist:
            weight_stats.append({
                'mean': np.mean(wlist),
                'std': np.std(wlist),
                'min': np.min(wlist),
                'max': np.max(wlist)
            })
        else:
            weight_stats.append({'mean': 0, 'std': 0, 'min': 0, 'max': 0})
    return {
        'iterations': iterations,
        'energies': energies,
        'compression_events': comp_counts,
        'migration_events': mig_counts,
        'generated_concepts': gen_counts,
        'weight_stats': weight_stats,
    }


def generate_report(static_records: List[Dict], dynamic_records: List[Dict],
                    static_stats: Dict, dynamic_stats: Dict,
                    static_phase: Dict, dynamic_phase: Dict,
                    out_dir: Path):
    report_lines = []
    report_lines.append("="*80)
    report_lines.append("动态概念生成对比实验报告")
    report_lines.append("="*80)
    report_lines.append(f"实验时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"概念规模: {NUM_CONCEPTS}")
    report_lines.append(f"最大迭代次数: {MAX_ITERATIONS}")
    report_lines.append(f"记录间隔: {RECORD_INTERVAL}")
    report_lines.append("")

    report_lines.append("【最终网络指标对比】")
    report_lines.append(f"{'指标':<25} {'无动态生成':<15} {'动态生成':<15}")
    report_lines.append("-"*55)
    base_keys = ['num_nodes_final', 'num_edges_final', 'final_energy', 'total_compressions', 'total_migrations', 'generated_concepts']
    for key in base_keys:
        val_static = static_stats.get(key, 0)
        val_dynamic = dynamic_stats.get(key, 0)
        report_lines.append(f"{key:<25} {val_static:<15} {val_dynamic:<15}")
    report_lines.append("")

    report_lines.append("【压缩势统计】")
    report_lines.append(f"{'指标':<25} {'无动态生成':<15} {'动态生成':<15}")
    report_lines.append("-"*55)
    for key in ['compression_potential_mean', 'compression_potential_median', 'compression_potential_std']:
        val_static = static_stats.get(key, 0)
        val_dynamic = dynamic_stats.get(key, 0)
        report_lines.append(f"{key:<25} {val_static:<15.4f} {val_dynamic:<15.4f}")
    report_lines.append("")

    report_lines.append("【结构指标对比】")
    report_lines.append(f"{'指标':<25} {'无动态生成':<15} {'动态生成':<15}")
    report_lines.append("-"*55)
    struct_keys = ['density', 'avg_clustering', 'avg_shortest_path', 'small_world_sigma', 'structural_entropy']
    for key in struct_keys:
        val_static = static_stats.get(key, 0)
        val_dynamic = dynamic_stats.get(key, 0)
        if isinstance(val_static, float) and np.isinf(val_static):
            val_static = "inf"
        if isinstance(val_dynamic, float) and np.isinf(val_dynamic):
            val_dynamic = "inf"
        report_lines.append(f"{key:<25} {str(val_static):<15} {str(val_dynamic):<15}")
    report_lines.append("")

    report_lines.append("【Zipf 幂律拟合】")
    report_lines.append(f"{'指标':<25} {'无动态生成':<15} {'动态生成':<15}")
    report_lines.append("-"*55)
    zipf_keys = ['zipf_center_slope', 'zipf_center_r2', 'degree_zipf_slope']
    for key in zipf_keys:
        val_static = static_stats.get(key, 0)
        val_dynamic = dynamic_stats.get(key, 0)
        report_lines.append(f"{key:<25} {val_static:<15.4f} {val_dynamic:<15.4f}")
    report_lines.append("")

    # 能量优化效果（使用原始记录中的首末能量）
    static_energies = [r['global_energy'] for r in static_records]
    dynamic_energies = [r['global_energy'] for r in dynamic_records]
    if static_energies:
        imp_static = (static_energies[0] - static_energies[-1]) / static_energies[0] * 100
        report_lines.append(f"无动态生成能量优化: {static_energies[0]:.3f} -> {static_energies[-1]:.3f} (降低 {imp_static:.1f}%)")
    if dynamic_energies:
        imp_dynamic = (dynamic_energies[0] - dynamic_energies[-1]) / dynamic_energies[0] * 100
        report_lines.append(f"动态生成能量优化:   {dynamic_energies[0]:.3f} -> {dynamic_energies[-1]:.3f} (降低 {imp_dynamic:.1f}%)")
    report_lines.append("")

    if dynamic_stats.get('generated_nodes_list'):
        report_lines.append(f"动态生成概念列表: {dynamic_stats['generated_nodes_list']}")
        report_lines.append("")

    report_lines.append("【复杂系统相变分析】")
    report_lines.append(f"无动态生成:")
    report_lines.append(f"  能量衰减速率突变点迭代 ≈ {static_phase['phase_transition_iter']}")
    report_lines.append(f"  压缩事件爆发点迭代 ≈ {static_phase['compression_burst_iter']}")
    report_lines.append(f"  结构熵突变点迭代 ≈ {static_phase['entropy_phase_iter']}")
    report_lines.append(f"动态生成:")
    report_lines.append(f"  能量衰减速率突变点迭代 ≈ {dynamic_phase['phase_transition_iter']}")
    report_lines.append(f"  压缩事件爆发点迭代 ≈ {dynamic_phase['compression_burst_iter']}")
    report_lines.append(f"  结构熵突变点迭代 ≈ {dynamic_phase['entropy_phase_iter']}")
    report_lines.append("")

    report_lines.append("="*80)
    with open(out_dir / "comparison_report.txt", 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))
    print("\n".join(report_lines))


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = OUTPUT_BASE / f"comparison_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    print(f"实验输出目录: {exp_dir}")

    # ---------- 1. 无动态生成（基准）----------
    print("\n" + "="*80)
    print("运行条件: 无动态生成 (dynamic_strategy=None)")
    print("="*80)
    static_records, static_stats = run_single_experiment(
        dynamic_strategy=None,
        num_concepts=NUM_CONCEPTS,
        max_iterations=MAX_ITERATIONS,
        seed_offset=0,
        label="无动态生成",
        enable_multilayer=False,
        output_dir=exp_dir / "static_detail"   # 保存详细日志到子目录
    )

    # ---------- 2. 动态生成（单层：first 策略）----------
    print("\n" + "="*80)
    print("运行条件: 动态生成 - 单层 (dynamic_strategy='first', enable_multilayer=False)")
    print("="*80)
    dynamic_single_records, dynamic_single_stats = run_single_experiment(
        dynamic_strategy="first",
        num_concepts=NUM_CONCEPTS,
        max_iterations=MAX_ITERATIONS,
        seed_offset=100,
        label="动态生成 (单层, first)",
        enable_multilayer=False,
        output_dir=exp_dir / "dynamic_single_detail"
    )

    # ---------- 3. 动态生成（多层：first + 多层自适应策略）----------
    print("\n" + "="*80)
    print("运行条件: 动态生成 - 多层 (dynamic_strategy='first', enable_multilayer=True)")
    print("="*80)
    dynamic_multi_records, dynamic_multi_stats = run_single_experiment(
        dynamic_strategy="first",
        num_concepts=NUM_CONCEPTS,
        max_iterations=MAX_ITERATIONS,
        seed_offset=200,
        label="动态生成 (多层, first)",
        enable_multilayer=True,
        output_dir=exp_dir / "dynamic_multi_detail"
    )

    # ---------- 保存原始记录和统计 ----------
    save_records(static_records, exp_dir / "static_records.json")
    save_records(dynamic_single_records, exp_dir / "dynamic_single_records.json")
    save_records(dynamic_multi_records, exp_dir / "dynamic_multi_records.json")

    with open(exp_dir / "static_stats.json", 'w') as f:
        json.dump(static_stats, f, indent=2)
    with open(exp_dir / "dynamic_single_stats.json", 'w') as f:
        json.dump(dynamic_single_stats, f, indent=2)
    with open(exp_dir / "dynamic_multi_stats.json", 'w') as f:
        json.dump(dynamic_multi_stats, f, indent=2)

    # ---------- 分析记录，提取序列数据 ----------
    static_analysis = analyze_records(static_records)
    dynamic_single_analysis = analyze_records(dynamic_single_records)
    dynamic_multi_analysis = analyze_records(dynamic_multi_records)

    # ---------- 相变检测 ----------
    static_phase = detect_phase_transitions(static_records)
    dynamic_single_phase = detect_phase_transitions(dynamic_single_records)
    dynamic_multi_phase = detect_phase_transitions(dynamic_multi_records)

    # 保存相变信息
    phase_info = {
        'static': static_phase,
        'dynamic_single': dynamic_single_phase,
        'dynamic_multi': dynamic_multi_phase
    }
    with open(exp_dir / "complex_phase_info.json", 'w') as f:
        json.dump(phase_info, f, indent=2)

    # ---------- 绘制基础对比图（能量曲线、压缩累积、迁移累积、边权分布）----------
    plot_triple_comparison(static_analysis, dynamic_single_analysis, dynamic_multi_analysis,
                           static_stats, dynamic_single_stats, dynamic_multi_stats, exp_dir)

    # ---------- 绘制复杂系统指标对比（小世界性、Zipf斜率、结构熵、能量衰减速率）----------
    plot_complex_system_comparison_triple(static_records, dynamic_single_records, dynamic_multi_records,
                                          static_analysis['iterations'],
                                          dynamic_single_analysis['iterations'],
                                          dynamic_multi_analysis['iterations'],
                                          exp_dir)

    # ---------- 生成文本报告 ----------
    generate_triple_report(static_stats, dynamic_single_stats, dynamic_multi_stats,
                           static_phase, dynamic_single_phase, dynamic_multi_phase,
                           static_analysis, dynamic_single_analysis, dynamic_multi_analysis,
                           exp_dir)

    print(f"\n对比实验全部完成！结果保存至: {exp_dir}")


def run_single_config(num_concepts: int,
                      dynamic_strategy: Optional[str],
                      seed_offset: int,
                      output_dir: Path,
                      max_iterations: int = MAX_ITERATIONS,
                      record_interval: int = RECORD_INTERVAL,
                      detection_interval: int = DETECTION_INTERVAL,
                      enable_multilayer: bool = False,
                      multilayer_fixed_strategy: Optional[str] = None) -> Dict:
    """
    运行单个配置（高层封装），保存结果并返回摘要。

    Args:
        num_concepts: 概念规模
        dynamic_strategy: 动态生成策略
        seed_offset: 随机种子偏移
        output_dir: 输出根目录
        max_iterations: 最大迭代次数
        record_interval: 记录间隔
        detection_interval: 检测间隔（仅用于非多层模式，此处未使用但保留接口）
        enable_multilayer: 是否启用多层策略
        multilayer_fixed_strategy: 多层固定策略（仅当 enable_multilayer=True 时有效）

    Returns:
        摘要字典
    """
    strategy_name = dynamic_strategy if dynamic_strategy is not None else "none"
    multilayer_suffix = "_multilayer" if enable_multilayer else ""
    fixed_suffix = f"_fixed_{multilayer_fixed_strategy}" if (enable_multilayer and multilayer_fixed_strategy) else ""
    exp_subdir = output_dir / f"strategy_{strategy_name}{multilayer_suffix}{fixed_suffix}" / f"scale_{num_concepts}"
    exp_subdir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'#'*60}")
    print(f"运行实验: 规模={num_concepts}, 策略={strategy_name}, 多层={enable_multilayer}, 固定策略={multilayer_fixed_strategy}")
    print(f"输出目录: {exp_subdir}")
    print(f"{'#'*60}")

    records, final_stats = run_single_experiment(
        dynamic_strategy=dynamic_strategy,
        num_concepts=num_concepts,
        max_iterations=max_iterations,
        seed_offset=seed_offset,
        label=f"scale_{num_concepts}_strategy_{strategy_name}_multilayer_{enable_multilayer}_fixed_{multilayer_fixed_strategy}",
        enable_multilayer=enable_multilayer,
        multilayer_fixed_strategy=multilayer_fixed_strategy,
        output_dir=exp_subdir / "detail_logs"
    )

    analysis = analyze_records(records)
    phase_info = detect_phase_transitions(records)

    save_records(records, exp_subdir / "records.json")
    with open(exp_subdir / "final_stats.json", 'w') as f:
        json.dump(final_stats, f, indent=2)
    with open(exp_subdir / "phase_info.json", 'w') as f:
        json.dump(phase_info, f, indent=2)

    plt.figure(figsize=(8,5))
    plt.plot(analysis['iterations'], analysis['energies'])
    plt.xlabel('Iteration')
    plt.ylabel('Global Energy')
    plt.title(f'Energy Evolution (Scale={num_concepts}, Strategy={strategy_name}, Multilayer={enable_multilayer})')
    plt.grid(True, alpha=0.3)
    plt.savefig(exp_subdir / 'energy_curve.png', dpi=150)
    plt.close()

    summary = {
        'num_concepts': num_concepts,
        'dynamic_strategy': strategy_name,
        'enable_multilayer': enable_multilayer,
        'multilayer_fixed_strategy': multilayer_fixed_strategy,
        'seed_offset': seed_offset,
        'final_energy': final_stats.get('final_energy'),
        'total_compressions': final_stats.get('total_compressions'),
        'total_migrations': final_stats.get('total_migrations'),
        'generated_concepts': final_stats.get('generated_concepts', 0),
        'num_nodes_final': final_stats.get('num_nodes_final'),
        'num_edges_final': final_stats.get('num_edges_final'),
        'density': final_stats.get('density'),
        'avg_clustering': final_stats.get('avg_clustering'),
        'avg_shortest_path': final_stats.get('avg_shortest_path'),
        'small_world_sigma': final_stats.get('small_world_sigma'),
        'structural_entropy': final_stats.get('structural_entropy'),
        'degree_zipf_slope': final_stats.get('degree_zipf_slope'),
        'phase_transition_iter': phase_info.get('phase_transition_iter'),
        'compression_burst_iter': phase_info.get('compression_burst_iter'),
        'entropy_phase_iter': phase_info.get('entropy_phase_iter'),
        'keyword_zipf_slope': final_stats.get('keyword_zipf_slope', 0.0),
        'keyword_zipf_r2': final_stats.get('keyword_zipf_r2', 0.0),
        'keyword_zipf_p': final_stats.get('keyword_zipf_p', None),
        'total_keywords': final_stats.get('total_keywords', 0),
        'unique_keywords': final_stats.get('unique_keywords', 0),


    }
    with open(exp_subdir / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"实验完成，结果保存至 {exp_subdir}")
    return summary

# ========== 辅助绘图函数（三组对比）==========
def plot_triple_comparison(static_analysis, dynamic_single_analysis, dynamic_multi_analysis,
                           static_stats, dynamic_single_stats, dynamic_multi_stats, out_dir):
    """绘制三组实验的基础对比图：能量曲线、压缩累积、迁移累积、边权分布演化。"""
    # 1. 能量曲线
    plt.figure(figsize=(12, 7))
    plt.plot(static_analysis['iterations'], static_analysis['energies'], label='无动态生成', linewidth=2)
    plt.plot(dynamic_single_analysis['iterations'], dynamic_single_analysis['energies'], label='动态生成 (单层)', linewidth=2)
    plt.plot(dynamic_multi_analysis['iterations'], dynamic_multi_analysis['energies'], label='动态生成 (多层)', linewidth=2)
    plt.xlabel('迭代次数')
    plt.ylabel('平均认知能耗')
    plt.title('能量演化曲线对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / 'energy_curve_comparison.png', dpi=150)
    plt.close()

    # 2. 压缩事件累积
    plt.figure(figsize=(12, 7))
    plt.plot(static_analysis['iterations'], static_analysis['compression_events'], label='无动态生成', linewidth=2)
    plt.plot(dynamic_single_analysis['iterations'], dynamic_single_analysis['compression_events'], label='动态生成 (单层)', linewidth=2)
    plt.plot(dynamic_multi_analysis['iterations'], dynamic_multi_analysis['compression_events'], label='动态生成 (多层)', linewidth=2)
    plt.xlabel('迭代次数')
    plt.ylabel('累积压缩事件数')
    plt.title('概念压缩事件累积对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / 'compression_cumulative.png', dpi=150)
    plt.close()

    # 3. 迁移事件累积
    plt.figure(figsize=(12, 7))
    plt.plot(static_analysis['iterations'], static_analysis['migration_events'], label='无动态生成', linewidth=2)
    plt.plot(dynamic_single_analysis['iterations'], dynamic_single_analysis['migration_events'], label='动态生成 (单层)', linewidth=2)
    plt.plot(dynamic_multi_analysis['iterations'], dynamic_multi_analysis['migration_events'], label='动态生成 (多层)', linewidth=2)
    plt.xlabel('迭代次数')
    plt.ylabel('累积迁移事件数')
    plt.title('原理迁移事件累积对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / 'migration_cumulative.png', dpi=150)
    plt.close()

    # 4. 最终网络指标条形图
    metrics_keys = ['num_nodes', 'num_edges', 'density', 'avg_clustering', 'avg_shortest_path']
    static_vals = [static_stats.get(k, 0) for k in metrics_keys]
    single_vals = [dynamic_single_stats.get(k, 0) for k in metrics_keys]
    multi_vals = [dynamic_multi_stats.get(k, 0) for k in metrics_keys]

    x = np.arange(len(metrics_keys))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, static_vals, width, label='无动态生成')
    ax.bar(x, single_vals, width, label='动态生成 (单层)')
    ax.bar(x + width, multi_vals, width, label='动态生成 (多层)')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_keys, rotation=45)
    ax.set_ylabel('数值')
    ax.set_title('最终网络结构指标对比')
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / 'final_network_metrics.png', dpi=150)
    plt.close()

    # 5. 边权分布演化（三组各自的三帧：初、中、末）
    frames_idx = [0, len(static_analysis['iterations'])//2, -1]
    static_ws = static_analysis['weight_stats']
    single_ws = dynamic_single_analysis['weight_stats']
    multi_ws = dynamic_multi_analysis['weight_stats']
    titles = ['初始帧', '中间帧', '最终帧']
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    for i, idx in enumerate(frames_idx):
        # 无动态生成
        s = static_ws[idx]
        axes[0, i].hist(np.random.normal(s['mean'], s['std'], 1000), bins=30, alpha=0.7, color='blue')
        axes[0, i].set_title(f'无动态生成 - {titles[i]}')
        axes[0, i].set_xlabel('边权'); axes[0, i].set_ylabel('频次')
        # 单层动态
        d = single_ws[idx]
        axes[1, i].hist(np.random.normal(d['mean'], d['std'], 1000), bins=30, alpha=0.7, color='orange')
        axes[1, i].set_title(f'动态生成(单层) - {titles[i]}')
        axes[1, i].set_xlabel('边权'); axes[1, i].set_ylabel('频次')
        # 多层动态
        m = multi_ws[idx]
        axes[2, i].hist(np.random.normal(m['mean'], m['std'], 1000), bins=30, alpha=0.7, color='red')
        axes[2, i].set_title(f'动态生成(多层) - {titles[i]}')
        axes[2, i].set_xlabel('边权'); axes[2, i].set_ylabel('频次')
    plt.tight_layout()
    plt.savefig(out_dir / 'edge_weight_distribution_evolution.png', dpi=150)
    plt.close()


def plot_complex_system_comparison_triple(static_records, dynamic_single_records, dynamic_multi_records,
                                          static_iters, single_iters, multi_iters, out_dir):
    """计算三组实验的复杂系统指标并绘图。"""
    _, static_sigma, static_zipf, static_entropy = compute_complex_system_metrics(static_records)
    _, single_sigma, single_zipf, single_entropy = compute_complex_system_metrics(dynamic_single_records)
    _, multi_sigma, multi_zipf, multi_entropy = compute_complex_system_metrics(dynamic_multi_records)

    # 能量衰减速率
    static_energy = [r['global_energy'] for r in static_records]
    single_energy = [r['global_energy'] for r in dynamic_single_records]
    multi_energy = [r['global_energy'] for r in dynamic_multi_records]
    static_rate = np.diff(static_energy) / (static_iters[1] - static_iters[0]) if len(static_energy) > 1 else []
    single_rate = np.diff(single_energy) / (single_iters[1] - single_iters[0]) if len(single_energy) > 1 else []
    multi_rate = np.diff(multi_energy) / (multi_iters[1] - multi_iters[0]) if len(multi_energy) > 1 else []
    iter_rate_static = static_iters[1:] if len(static_iters) > 1 else []
    iter_rate_single = single_iters[1:] if len(single_iters) > 1 else []
    iter_rate_multi = multi_iters[1:] if len(multi_iters) > 1 else []

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes[0,0].plot(static_iters, static_sigma, label='无动态生成')
    axes[0,0].plot(single_iters, single_sigma, label='动态生成 (单层)')
    axes[0,0].plot(multi_iters, multi_sigma, label='动态生成 (多层)')
    axes[0,0].set_xlabel('迭代次数')
    axes[0,0].set_ylabel('小世界指数 σ')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    axes[0,1].plot(static_iters, static_zipf, label='无动态生成')
    axes[0,1].plot(single_iters, single_zipf, label='动态生成 (单层)')
    axes[0,1].plot(multi_iters, multi_zipf, label='动态生成 (多层)')
    axes[0,1].set_xlabel('迭代次数')
    axes[0,1].set_ylabel('度分布 Zipf 斜率')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)

    axes[1,0].plot(static_iters, static_entropy, label='无动态生成')
    axes[1,0].plot(single_iters, single_entropy, label='动态生成 (单层)')
    axes[1,0].plot(multi_iters, multi_entropy, label='动态生成 (多层)')
    axes[1,0].set_xlabel('迭代次数')
    axes[1,0].set_ylabel('结构熵')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)

    axes[1,1].plot(iter_rate_static, static_rate, label='无动态生成')
    axes[1,1].plot(iter_rate_single, single_rate, label='动态生成 (单层)')
    axes[1,1].plot(iter_rate_multi, multi_rate, label='动态生成 (多层)')
    axes[1,1].set_xlabel('迭代次数')
    axes[1,1].set_ylabel('能量衰减速率')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / 'complex_system_metrics.png', dpi=150)
    plt.close()


def generate_triple_report(static_stats, dynamic_single_stats, dynamic_multi_stats,
                           static_phase, single_phase, multi_phase,
                           static_analysis, single_analysis, multi_analysis,
                           out_dir):
    """生成三组实验的文本报告。"""
    lines = []
    lines.append("="*80)
    lines.append("动态概念生成对比实验报告（单层 vs 多层）")
    lines.append("="*80)
    lines.append(f"实验时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"概念规模: {NUM_CONCEPTS}")
    lines.append(f"最大迭代次数: {MAX_ITERATIONS}")
    lines.append(f"记录间隔: {RECORD_INTERVAL}")
    lines.append("")

    # 能量优化效果
    static_energies = static_analysis['energies']
    single_energies = single_analysis['energies']
    multi_energies = multi_analysis['energies']
    if static_energies:
        imp_static = (static_energies[0] - static_energies[-1]) / static_energies[0] * 100
        lines.append(f"无动态生成能量优化: {static_energies[0]:.3f} -> {static_energies[-1]:.3f} (降低 {imp_static:.1f}%)")
    if single_energies:
        imp_single = (single_energies[0] - single_energies[-1]) / single_energies[0] * 100
        lines.append(f"动态生成(单层)能量优化: {single_energies[0]:.3f} -> {single_energies[-1]:.3f} (降低 {imp_single:.1f}%)")
    if multi_energies:
        imp_multi = (multi_energies[0] - multi_energies[-1]) / multi_energies[0] * 100
        lines.append(f"动态生成(多层)能量优化: {multi_energies[0]:.3f} -> {multi_energies[-1]:.3f} (降低 {imp_multi:.1f}%)")
    lines.append("")

    # 最终网络指标对比表
    lines.append("【最终网络指标对比】")
    lines.append(f"{'指标':<25} {'无动态生成':<20} {'动态生成(单层)':<20} {'动态生成(多层)':<20}")
    lines.append("-"*85)
    keys = ['num_nodes_final', 'num_edges_final', 'final_energy', 'total_compressions', 'total_migrations', 'generated_concepts']
    for key in keys:
        v0 = static_stats.get(key, 0)
        v1 = dynamic_single_stats.get(key, 0)
        v2 = dynamic_multi_stats.get(key, 0)
        lines.append(f"{key:<25} {v0:<20} {v1:<20} {v2:<20}")
    lines.append("")

    # 压缩势统计
    lines.append("【压缩势统计】")
    lines.append(f"{'指标':<25} {'无动态生成':<20} {'动态生成(单层)':<20} {'动态生成(多层)':<20}")
    lines.append("-"*85)
    for key in ['compression_potential_mean', 'compression_potential_median', 'compression_potential_std']:
        v0 = static_stats.get(key, 0)
        v1 = dynamic_single_stats.get(key, 0)
        v2 = dynamic_multi_stats.get(key, 0)
        lines.append(f"{key:<25} {v0:<20.4f} {v1:<20.4f} {v2:<20.4f}")
    lines.append("")

    # 结构指标
    lines.append("【结构指标对比】")
    lines.append(f"{'指标':<25} {'无动态生成':<20} {'动态生成(单层)':<20} {'动态生成(多层)':<20}")
    lines.append("-"*85)
    struct_keys = ['density', 'avg_clustering', 'avg_shortest_path', 'small_world_sigma', 'structural_entropy']
    for key in struct_keys:
        v0 = static_stats.get(key, 0)
        v1 = dynamic_single_stats.get(key, 0)
        v2 = dynamic_multi_stats.get(key, 0)
        if isinstance(v0, float) and np.isinf(v0):
            v0 = "inf"
        if isinstance(v1, float) and np.isinf(v1):
            v1 = "inf"
        if isinstance(v2, float) and np.isinf(v2):
            v2 = "inf"
        lines.append(f"{key:<25} {str(v0):<20} {str(v1):<20} {str(v2):<20}")
    lines.append("")

    # Zipf 幂律拟合
    lines.append("【Zipf 幂律拟合】")
    lines.append(f"{'指标':<25} {'无动态生成':<20} {'动态生成(单层)':<20} {'动态生成(多层)':<20}")
    lines.append("-"*85)
    zipf_keys = ['zipf_center_slope', 'zipf_center_r2', 'degree_zipf_slope']
    for key in zipf_keys:
        v0 = static_stats.get(key, 0)
        v1 = dynamic_single_stats.get(key, 0)
        v2 = dynamic_multi_stats.get(key, 0)
        lines.append(f"{key:<25} {v0:<20.4f} {v1:<20.4f} {v2:<20.4f}")
    lines.append("")

    # 相变分析
    lines.append("【复杂系统相变分析】")
    lines.append("无动态生成:")
    lines.append(f"  能量衰减速率突变点迭代 ≈ {static_phase.get('phase_transition_iter')}")
    lines.append(f"  压缩事件爆发点迭代 ≈ {static_phase.get('compression_burst_iter')}")
    lines.append(f"  结构熵突变点迭代 ≈ {static_phase.get('entropy_phase_iter')}")
    lines.append("动态生成(单层):")
    lines.append(f"  能量衰减速率突变点迭代 ≈ {single_phase.get('phase_transition_iter')}")
    lines.append(f"  压缩事件爆发点迭代 ≈ {single_phase.get('compression_burst_iter')}")
    lines.append(f"  结构熵突变点迭代 ≈ {single_phase.get('entropy_phase_iter')}")
    lines.append("动态生成(多层):")
    lines.append(f"  能量衰减速率突变点迭代 ≈ {multi_phase.get('phase_transition_iter')}")
    lines.append(f"  压缩事件爆发点迭代 ≈ {multi_phase.get('compression_burst_iter')}")
    lines.append(f"  结构熵突变点迭代 ≈ {multi_phase.get('entropy_phase_iter')}")
    lines.append("")

    # 生成的概念节点列表（如果有）
    if dynamic_single_stats.get('generated_nodes_list'):
        lines.append(f"动态生成(单层)概念列表: {dynamic_single_stats['generated_nodes_list']}")
    if dynamic_multi_stats.get('generated_nodes_list'):
        lines.append(f"动态生成(多层)概念列表: {dynamic_multi_stats['generated_nodes_list']}")

    lines.append("="*80)
    with open(out_dir / "comparison_report.txt", 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()