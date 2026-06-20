#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
batch_compare.py

批量对比实验：遍历不同的概念规模（51,71,91,111）、动态生成策略（first, full, frequency, adaptive, none）
以及多层策略开关（True/False）和多层固定策略。调用 compare_dynamic_generation 中的 run_single_config 执行实验，
收集结果并生成汇总报告。
"""

import sys
import json
import time

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).parent))
from compare_dynamic_generation import run_single_config

# ========== 实验配置 ==========
SCALES = [51, 71, 91, 111]
STRATEGIES = ["first", "full", "frequency", "adaptive", None]   # None = 无动态生成
MULTILAYER_OPTIONS = [False, True]                               # 是否启用多层策略
BASE_SEED_OFFSET = 0
MAX_ITERATIONS = 20000
RECORD_INTERVAL = 10
DETECTION_INTERVAL = 200
# =============================

OUTPUT_BASE = Path("../../results/comparison/batch_comparison")
OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_output_dir = OUTPUT_BASE / f"batch_{timestamp}"
    batch_output_dir.mkdir(parents=True)

    all_summaries = []
    offset_counter = 0

    for scale in SCALES:
        for enable_multilayer in MULTILAYER_OPTIONS:
            for strategy in STRATEGIES:
                # 当无动态生成时，多层策略参数无意义，跳过
                if strategy is None and enable_multilayer:
                    continue
                # 对于多层模式，固定策略等于当前策略（用于 B1-B4）
                if enable_multilayer:
                    fixed_strategy = strategy
                else:
                    fixed_strategy = None
                seed_offset = BASE_SEED_OFFSET + offset_counter
                offset_counter += 0   # 确保每个配置不同种子
                try:
                    summary = run_single_config(
                        num_concepts=scale,
                        dynamic_strategy=strategy,
                        seed_offset=seed_offset,
                        output_dir=batch_output_dir,
                        max_iterations=MAX_ITERATIONS,
                        record_interval=RECORD_INTERVAL,
                        detection_interval=DETECTION_INTERVAL,
                        enable_multilayer=enable_multilayer,
                        multilayer_fixed_strategy=fixed_strategy
                    )
                    all_summaries.append(summary)
                except Exception as e:
                    print(f"实验失败: scale={scale}, strategy={strategy}, multilayer={enable_multilayer}, 错误: {e}")
                    all_summaries.append({
                        'num_concepts': scale,
                        'dynamic_strategy': str(strategy),
                        'enable_multilayer': enable_multilayer,
                        'seed_offset': seed_offset,
                        'error': str(e)
                    })

    # 确保每个 summary 都有 error 字段
    for s in all_summaries:
        if 'error' not in s:
            s['error'] = None

    df = pd.DataFrame(all_summaries)
    df.to_csv(batch_output_dir / "all_results.csv", index=False)
    with open(batch_output_dir / "all_results.json", 'w') as f:
        json.dump(all_summaries, f, indent=2)

    generate_summary_plots(df, batch_output_dir)
    generate_text_report(df, batch_output_dir)

    print(f"\n所有批量实验完成！结果保存在: {batch_output_dir}")


def generate_summary_plots(df: pd.DataFrame, out_dir: Path):
    if 'error' not in df.columns:
        df['error'] = None
    df_valid = df[df['error'].isna()].copy()
    if df_valid.empty:
        print("无有效数据，跳过绘图")
        return

    # 创建组合标签
    df_valid['config_label'] = df_valid.apply(
        lambda row: f"{row['dynamic_strategy'] if row['dynamic_strategy'] else 'none'}" +
                    (" (multilayer)" if row.get('enable_multilayer') else ""),
        axis=1
    )

    # 1. 最终能量对比
    plt.figure(figsize=(14,7))
    sns.barplot(data=df_valid, x='num_concepts', y='final_energy', hue='config_label')
    plt.title('Final Energy vs. Scale and Configuration')
    plt.xlabel('Number of Concepts')
    plt.ylabel('Final Global Energy')
    plt.legend(title='Config', bbox_to_anchor=(1.05, 1))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / 'final_energy_comparison.png', dpi=150)
    plt.close()

    # 2. 生成的概念数量（仅动态策略）
    df_dynamic = df_valid[df_valid['dynamic_strategy'] != 'none']
    if not df_dynamic.empty:
        plt.figure(figsize=(14,7))
        sns.barplot(data=df_dynamic, x='num_concepts', y='generated_concepts', hue='config_label')
        plt.title('Number of Generated Concepts')
        plt.xlabel('Number of Concepts')
        plt.ylabel('Generated Concepts Count')
        plt.legend(title='Config', bbox_to_anchor=(1.05, 1))
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / 'generated_concepts.png', dpi=150)
        plt.close()

    # 3. 小世界指数
    plt.figure(figsize=(12,6))
    sns.lineplot(data=df_valid, x='num_concepts', y='small_world_sigma', hue='config_label', marker='o')
    plt.title('Small-World Sigma vs. Scale')
    plt.xlabel('Number of Concepts')
    plt.ylabel('Small-World Sigma')
    plt.legend(title='Config', bbox_to_anchor=(1.05, 1))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / 'small_world_sigma.png', dpi=150)
    plt.close()

    # 4. 结构熵
    plt.figure(figsize=(12,6))
    sns.lineplot(data=df_valid, x='num_concepts', y='structural_entropy', hue='config_label', marker='o')
    plt.title('Structural Entropy vs. Scale')
    plt.xlabel('Number of Concepts')
    plt.ylabel('Structural Entropy')
    plt.legend(title='Config', bbox_to_anchor=(1.05, 1))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / 'structural_entropy.png', dpi=150)
    plt.close()

    # 5. 压缩事件总数
    plt.figure(figsize=(14,7))
    sns.barplot(data=df_valid, x='num_concepts', y='total_compressions', hue='config_label')
    plt.title('Total Compression Events')
    plt.xlabel('Number of Concepts')
    plt.ylabel('Compression Count')
    plt.legend(title='Config', bbox_to_anchor=(1.05, 1))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / 'total_compressions.png', dpi=150)
    plt.close()


def generate_text_report(df: pd.DataFrame, out_dir: Path):
    if 'error' not in df.columns:
        df['error'] = None
    lines = []
    lines.append("# Batch Comparison Report (with Multilayer Fixed Strategy)")
    lines.append(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## Experiment Configurations")
    lines.append(f"- Concept Scales: {SCALES}")
    lines.append(f"- Dynamic Strategies: {[s if s else 'none' for s in STRATEGIES]}")
    lines.append(f"- Multilayer Options: {MULTILAYER_OPTIONS}")
    lines.append(f"- Max Iterations: {MAX_ITERATIONS}")
    lines.append("")
    lines.append("## Results Summary")

    df_valid = df[df['error'].isna()].copy()
    if df_valid.empty:
        lines.append("No successful experiments.")
    else:
        # 按配置分组展示平均值
        for (strategy, multilayer), group in df_valid.groupby(['dynamic_strategy', 'enable_multilayer']):
            strat_label = strategy if strategy else 'none'
            ml_label = "multilayer" if multilayer else "single-layer"
            lines.append(f"\n### Config: {strat_label} - {ml_label}")
            avg_metrics = {
                'Final Energy': group['final_energy'].mean(),
                'Total Compressions': group['total_compressions'].mean(),
                'Generated Concepts': group['generated_concepts'].mean(),
                'Small-World Sigma': group['small_world_sigma'].mean(),
                'Structural Entropy': group['structural_entropy'].mean(),
                'Degree Zipf Slope': group['degree_zipf_slope'].mean(),
            }
            for k, v in avg_metrics.items():
                lines.append(f"- {k}: {v:.4f}")

        # 最佳性能（最低最终能量）
        best_idx = df_valid['final_energy'].idxmin()
        best = df_valid.loc[best_idx]
        lines.append("\n## Best Performance (Lowest Final Energy)")
        lines.append(f"- Scale: {best['num_concepts']}")
        lines.append(f"- Strategy: {best['dynamic_strategy']}")
        lines.append(f"- Multilayer: {best['enable_multilayer']}")
        lines.append(f"- Final Energy: {best['final_energy']:.4f}")

    report_path = out_dir / "report.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
    print(f"文本报告已保存: {report_path}")


if __name__ == "__main__":
    start_time=time.time()
    main()
    end_time=time.time()
    print(f"耗时{end_time-start_time}秒")