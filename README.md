# 🧠 CognitiveGraph-Incremental: Adaptive Concept Generation and Dynamic Expansion in Cognitive Graph Theory

> This repository is a direct continuation and functional enhancement of the [Cognitive Graph Theory](https://github.com/your-original-repo) project.  
> On top of the original framework (energy minimization, graph + group theory), we add a **dynamic concept addition mechanism**, enabling the cognitive network to autonomously generate new concept nodes during evolution, and automatically adjust the existing structure to accommodate incremental knowledge.  
> —— This simulates the human cognitive growth process from known to unknown, from coarse to fine.

---

## 📖 Project Introduction

Cognitive Graph Theory starts from two fundamental postulates:

1. **Cognitive Spacetime**: Cognitive states are represented as dynamic networks \(G(V,E,t)\), where nodes are concepts, edges are associations, and edge weights represent cognitive energy costs.
2. **Energy Dynamics**: Network evolution is driven by the principle of energy minimization; the system spontaneously moves toward globally optimal energy consumption.

In the **static context**, the original theory has verified that **Conceptual Compression** and **First‑Principles Transfer** naturally emerge as consequences of energy optimization.

**This extension** addresses a core question: **When the system detects compression or transfer events, can it automatically generate new concept nodes and embed them organically into the existing cognitive network?**  
By introducing a **candidate event judgment mechanism**, **keyword inheritance algorithm**, **edge weight initialization rules**, and **multilayer adaptive strategies**, we endow the system with "concept growth" capability, thereby extending cognitive graph theory to **dynamic, open knowledge spaces**.

---

## ✨ Major Improvements and New Mechanisms

Compared to the original repository, the key upgrades in this version include:

- **🎯 Dynamic Concept Addition**  
  During evolution, the system detects candidate compression and transfer events in real time. Based on preset strategies (full, first‑occurrence, frequency, adaptive scoring), it decides whether to generate new concept nodes and assigns them unique identifiers.

- **📦 Semantic Inheritance and Network Embedding**  
  Keywords of new nodes are inherited from parent events according to contribution weights. Initial edge weights are computed using semantic similarity, and the global semantic network and initial snapshot tables are automatically updated to maintain coherence for subsequent energy calculations.

- **🧩 Multilayer Adaptive Strategy**  
  Provides a high‑level scheduling framework: evolution is divided into variable‑length detection windows, whose lengths are dynamically adjusted based on **concept growth rate** and **energy decrease**. Each window can independently choose a base judgment criterion (full/first/frequency/adaptive), enabling a self‑organizing process from "rapid expansion" to "fine convergence". The window length naturally decays below a threshold, causing the system to terminate without a preset total iteration count.

- **✂️ Edge Pruning**  
  At the end of each window, edges with overly high weights (e.g., \(>1.95\)) are removed, reducing graph density and accelerating subsequent traversals – serving as an engineering supplement to forgetting.

- **📊 New Evaluation Metrics**  
  Supports recording Zipf distributions of keywords of generated concepts, distributions of **Compression Potential**, window length sequences, etc., facilitating quantitative analysis of statistical laws governing concept growth.

---

## 🧠 Core Ideas and Methods

This extension **does not alter** the two postulates of the original theory. All new decision‑making and embedding processes **do not actively optimize energy**; they only change the network topology and initial weight distribution. Subsequent energy evolution is still driven by inherent mechanisms such as traversal, forgetting, and compression. Thus, the framework preserves the original "passive emergence" stance while equipping the model with adaptive growth capability in open environments.

### Basic Judgment Strategies for Concept Addition

Given candidate events (compression or transfer), the system offers four basic criteria:

| Strategy | Description | Cognitive Analogy |
|----------|-------------|-------------------|
| **Full** | Every detected event generates a new concept | Extremely fine‑grained, suitable for extreme tracking |
| **First** | Generates only when the event type appears for the first time | Early exploration, ignoring repetitions |
| **Frequency** | Generates only after the event occurs \(\tau_f\) times | Repeated structures solidify into stable concepts |
| **Adaptive** | Uses a composite score \(\Psi(e) = \lambda_1 \cdot \text{freq} + \lambda_2 \cdot \phi + \lambda_3 \cdot \text{stab} + \lambda_4 \cdot \text{novelty}\); generates if above threshold | Dynamically balances frequency, intensity, stability, and novelty |

### Multilayer Adaptive Strategy (Advanced)

Evolution is divided into multiple **variable‑length windows** (the initial window \(L_0\) only accumulates events, no concept generation). At the end of each window:

1. Based on the current network state (concept scale, energy, growth rate, etc.), **dynamically select** the base judgment criterion for that window;
2. Filter all accumulated candidate events in the window according to the chosen criterion, and generate new concept nodes;
3. Compute the next window length based on the number of new concepts \(n_{\text{new}}\) in the window and the energy decrease \(\Delta E\):
   \[
   L_{k+1} = L_k \cdot \exp\left(-\alpha \frac{n_{\text{new},k}}{N_k}\right) \cdot \exp\left(-\beta \frac{\Delta E_k}{E_0}\right)
   \]
4. If \(n_{\text{new},k} = 0\) (and energy change is negligible), the system terminates.

This mechanism simulates metacognitive monitoring of "self‑regulated learning pace", allowing natural convergence without a preset number of iterations.

### Embedding and Initialization of New Nodes

- **Keyword Extraction**: From the parent event’s involved nodes, keywords are extracted proportionally based on contribution weights (compression strength / efficiency gain), forming the new concept’s definition.
- **Edge Weight Initialization**: Initial weights between the new node and all existing nodes are set as \( E_{v_{\text{new}},u}^{(0)} = 2.0 - \text{sim}(v_{\text{new}},u) \times 1.5 \), clipped to \([0.3, 2.0]\).
- **Semantic Recording**: The global semantic table is updated, storing keywords, birth time, parent events, and other metadata.
- **Initial Snapshot Table**: All initial edge weights of the new node are recorded for later calculation of energy decrease ratios.

---

## 🔬 Key Findings and Experimental Results

This extension has been systematically tested on multiple concept scales (51/71/91/111) and compared with the original fixed‑scale model. Key results (based on the paper *A Formal Framework for Dynamic Concept Generation and Cognitive Graph Expansion*):

- **Energy optimization remains significant**: With dynamic generation enabled, the system still achieves comparable or even better energy reduction (e.g., \(>80\%\) at 51 concepts) as the original model.
- **Self‑regulation of concept growth**: Under the multilayer strategy, window lengths automatically shorten from the initial window (e.g., 10,000 iterations) and naturally terminate when no new concepts appear, embodying the convergence of lifelong learning.
- **Stable compression potential distribution**: Even as concept count increases, the mean **Compression Potential** (\(\Phi = E_{\text{internal}} / \bar{E}_{\text{external}}\)) of compressed clusters remains stable at ~0.8, indicating that the system maintains a consistent standard for "good compression".
- **Keywords of generated concepts follow Zipf distribution**: The frequency of keywords from all dynamically generated nodes exhibits a power‑law exponent of about \(-1.3\), closely matching natural language word frequency distributions, further supporting self‑organized statistical laws driven by energy minimization.
- **Edge pruning significantly improves long‑range efficiency**: In a 111‑concept network, pruning reduces neighborhood search overhead by about 40%, with only a slight decrease in transfer events, validating the engineering optimization.

Detailed experimental data, visualizations, and analyses are available in the `results/` directory and the accompanying paper.

---

## ⚠️ Current Experimental Observations and Reflections

After conducting multiple rounds of experiments with the dynamic concept generation mechanism, we identified several issues worthy of deeper attention. These are not failures of the mechanism design but rather reveal tensions between the original project’s underlying assumptions and the added complexity, pointing the way toward further optimization.

### 1. Insufficient Differentiation Among Single‑Layer Strategies

- **`first` and `full` perform almost identically**: The original project’s emergence detector (`EmergenceDetectorFixed`) already incorporates deduplication logic – identical event types, same central node, and same set of related nodes are not recorded repeatedly. Thus, even with the `full` strategy (“generate a new concept for every event”), many repeated events are filtered out before reaching the dynamic generator, effectively reducing `full` to `first` in practice.
- **`frequency` performs like “no mechanism at all”**: Current concept definitions are too concise (each concept has only a short sentence). Keyword sets lack sufficient distinctiveness. Even if an event recurs many times, the new concept generated from it cannot be semantically distinguished from existing ones; the system therefore tends not to produce actual additions.
- **`adaptive` is partially effective but limited**: The composite scoring function can indeed select some worthwhile events, but due to impoverished semantic information, the “novelty” dimension is nearly useless – new concepts heavily overlap in keyword sets with existing ones, so novelty scores remain persistently low.

### 2. Window Collapse in the Multilayer Strategy

The core design of the multilayer strategy is: the initial window accumulates events only; at the end of the window, all events are judged together, and the next window length is adjusted based on new additions. In practice, however:

- **Hundreds of concept compressions are detected within the first window** – again because concept definitions are too simple, semantic similarity between nodes is overestimated, triggering many “false” compression detections.
- **At the end of the first window, dozens or even hundreds of new concept nodes are generated at once**. These new nodes have keyword sets heavily overlapping with existing ones, causing almost no “novel” events to be detected in subsequent windows.
- The number of new concepts \(n_{\text{new},k}\) quickly drops to zero, and the system terminates early based on the stopping condition. **The core advantage of the multilayer strategy – achieving adaptive regulation from rapid expansion to fine convergence through variable windows – is completely lost under such coarse semantic granularity.**

### 3. Root Cause: Coarse Semantic Granularity

The root of all these issues is consistent: **the original project’s semantic network is overly simplistic**. In the current `config.py`, `CORE_CONCEPT_DEFINITIONS` provides only one short definition per concept, and keyword extraction heavily relies on limited vocabulary, leading to:

- High Jaccard similarity among different concepts’ keyword sets;
- Extremely low semantic distinctiveness between new and existing concepts, rendering `novelty` scores useless;
- Inability to distinguish true positives from false positives in compression detection;
- The multilayer window is “flooded” in its very first cycle, invalidating subsequent adaptive adjustments.

This essentially reveals that the original project indeed kept concept definitions very simple – which was reasonable in a static context, but **coarse semantic granularity becomes a critical bottleneck once dynamic concept generation is introduced**.

---

## 🔮 Next Steps: Small Iterations, Not Giant Leaps

Facing the above problems, a natural thought is to “introduce knowledge graphs” or “integrate large language models” to enrich semantics. However, such approaches carry high risks – they introduce alignment, disambiguation, real‑time performance, and other new issues, and may also conflict with the research stance of “first‑principles‑based” modeling.

A more pragmatic path is **small‑step iteration**: progressively enhance the semantic representation layer without altering the core architecture. Referring to another project built on the same original paper – [A-personalized-learning-experiment-based-cognitive-science](https://github.com/wuwang555/A-personalized-learning-experiment-based-cognitive-science) – that project is also based on the cognitive graph theory framework, but it made several subtle improvements to concept definitions and semantic computation, **all confined to configuration and utility functions without touching the core graph evolution logic**:

1. **Multi‑definition fusion**: Expand each concept’s single‑sentence definition into multiple definitions (separated by semicolons or line breaks), extract keywords from each, then merge and weight them, significantly increasing keyword diversity and distinctiveness.
2. **Special handling for Chinese semantics**: Given the characteristics of Chinese concepts (fuzzy associations, holistic nature), introduce character‑level (rather than word‑level) similarity computation as a supplement, improving sensitivity to conceptual relationships in Chinese contexts.
3. **Adaptive semantic weights**: Based on the concept’s domain (e.g., “physics” vs. “computer science”), dynamically adjust the ratio of keyword weight to domain weight in similarity computation, avoiding cross‑domain concepts being misjudged as highly similar.
4. **Hierarchical organization of concept definitions**: Equip core concepts with “hypernym–hyponym” hierarchy information, allowing similarity computation to distinguish “same category but different levels” concepts.

The common characteristic of these improvements is: **they do not change the core graph evolution logic; they only optimize the quality of “inputs”** – richer concept definitions, more precise similarity computation, and better utilization of domain information. This is precisely our next direction: extend the concept definition format in `config.py`, enhance similarity computation in `semantic_network.py`, and introduce stricter compression trigger conditions in `detector_fixed.py`. Each step is controllable, reversible, and independently verifiable.

---

## 🚀 Quick Start

### Environment Dependencies

- Python 3.9+
- Required libraries: `numpy`, `pandas`, `networkx`, `matplotlib`, `scipy`, `jieba`, `openpyxl`, etc. (see `requirements.txt`)

```bash
pip install -r requirements.txt
```

### Run a Single Experiment (Interactive)

```bash
python run_experiments.py
```

The program will prompt you to select a run mode (four‑model comparison, emergence study, algebraic verification, etc.) and allow you to enable dynamic concept generation and the multilayer strategy.

### Batch Comparison Experiments (Four Scales + Multiple Models)

```bash
python -m experiments.batch_experiments
```

You can choose to run all or selected configurations; results are automatically saved to `results/batch_experiments/`.

### Run Only the Natural Emergence Model (with Dynamic Generation)

```python
from emergence.universe_enhanced import CognitiveUniverseEnhanced
from experiments.emergence_study_fixed import EmergenceStudyFixed

study = EmergenceStudyFixed()
results = study.run_pure_emergence_experiment(
    num_individuals=1,
    max_iterations=10000,
    num_concepts=91,
    enable_dynamic=True,          # enable concept generation
    enable_multilayer=True,       # enable multilayer adaptation
    multilayer_fixed_strategy=None # or 'full'/'first'/'frequency'/'adaptive'
)
```

### View Results

- Logs: `logs/` directory
- Batch experiment results: `results/batch_experiments/`
- Emergence detection details: `results/emergence/`
- Visualizations: `results/visualizations/`

---

## 📁 Project Structure

```
CognitiveGraph-Incremental/
├── .gitignore
├── README.md                      # This file
├── requirements.txt
├── config.py                      # Global config (concept sets, thresholds, parameters)
├── run_experiments.py             # One‑click entry point
│
├── logs/                          # Run logs (reproducibility checks)
│   └── reproducibility_*.log
│
├── paper/                         # Paper‑related files
│   ├── DynamiCcognitiveGraph.pdf  # Dynamic concept generation paper (under review)
│   └── CognitiveGraph_en.pdf      # Original paper (English)
│
├── results/                       # All experiment outputs
│   ├── batch_experiments/         # Batch comparison summaries (charts/configs/aggregates)
│   ├── algebra/                   # Algebraic verification results
│   ├── analysis/                  # Objective metric analyses (threshold scans, compression potential, Zipf, etc.)
│   ├── comparison/                # Dynamic generation comparison results
│   ├── emergence/                 # Detailed emergence detection logs (including Excel)
│   ├── population/                # Population energy trajectories
│   ├── semantic_network/          # Semantic network visualizations
│   └── visualizations/            # Cognitive network evolution diagrams
│
└── src/                           # Core source code
    ├── main.py                    # Program entry (interactive menu)
    ├── algebra/                   # Algebraic structures (group theory, semigroups, etc.)
    ├── analysis/                  # Objective metric analysis tools
    ├── comparison/                # Comparison experiment scripts
    ├── core/                      # Core cognitive graph model (cognitive state, semantic network)
    ├── emergence/                 # Emergence detection, observers, enhanced universe (universe_enhanced)
    ├── experiments/               # Experiment workflow scripts (batch, emergence_study_fixed)
    ├── figure_maker/              # Visualization tools (3D, animations, etc.)
    ├── models/                    # Baseline models (random, Q‑learning, heuristic)
    └── utils/                     # General utilities (individual mutations, visualization helpers)
```

---

## 📜 Citation and Acknowledgements

This work builds upon the original cognitive graph theory framework and extends it with dynamic concept generation. If you use this code in your research, please cite the following two papers (DOIs to be updated upon official publication):

```bibtex
@article{zeng2026dynamic,
  title={A Formal Framework for Dynamic Concept Generation and Cognitive Graph Expansion},
  author={Zeng, Mingjia},
  journal={(TBD)},
  year={2026}
}

@article{zeng2026cognitive,
  title={The Geometry, Algebra, and Dynamics of Cognition: A Unified Graph Theory Model Based on the Principle of Minimum Energy Consumption},
  author={Zeng, Mingjia},
  journal={(TBD)},
  year={2026}
}
```

We thank the original authors for their open‑source contributions, and all researchers who participated in discussions and testing.

---

## 📬 Contact and Feedback

- **Author**: Mingjia Zeng
- **Email**: 2024100846@qq.com
- **Project Homepage**: [https://github.com/your-username/CognitiveGraph-Incremental](https://github.com/your-username/CognitiveGraph-Incremental)

Issues and Pull Requests are welcome – together we can advance the theory of cognitive computation.

---

> **Core Philosophy**: Cognition is a continuous process of embracing new concepts, not a one‑time optimization of a closed system.  
> This repository aims to provide a computational experimentation platform for this dynamic process, and we look forward to exploring the deep principles of intelligence emergence with fellow researchers.

---

~~*Last updated: June 2026*~~