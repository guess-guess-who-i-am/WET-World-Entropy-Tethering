# 🌏WET: Mitigating World-Conditioned Knowledge Conflicts via World Entropy Tethering

## 🌟Highlights

✨WET（World Entropy Tethering）is a lightweight inference-time framework that detects and mitigates LLM hallucinations by **monitoring world entropy** and **geometrically tethering generation trajectories to the target discourse world** — achieving up to **21% higher** consistency with **extremely low overhead**.

## 🧠 Core Idea

WET redefines **knowledge conflicts** as **geometric drift** in the representation space, and corrects it through lightweight inference-time intervention:

1. **Monitor uncertainty via World Entropy** extracted from prefix activations.
2. **Guide the trajectory** using **learned World Geometry** from conditional score matching.
3. Anchor generation by **dynamically scaling critical attention heads.**

---

## Why WET?

### 📊 Performance Highlights

| Metric                                      | Improvement               |
| ------------------------------------------- | ------------------------- |
| **Character-Scope Consistency (CSC)** | ↑**+22.4%**        |
| **Target-World Consistency (TWCC)**   | ↑**+11.4%**        |
| **Accuracy on NeoQA**                 | ↑**+5.9%**         |
| **Exact Match on TriviaQA**           | ↑**+5.0%**         |
| **Inference Overhead**                | 🟢**Extremely low** |

WET doesn’t just reduce hallucinations — it **anchors generation to the correct world**.

---

## 🏗️ Architecture Overview

```
LLM_hallucination-ours-linear-flow-PH3-neoqa/
├─ README.md                 # 📝 Project overview (method, pipeline, usage)
├─ environment.yml           # 🌍 Project conda environment
│
├─ data/                     # 📦 Data directory (inputs + generated artifacts)
│  └─ prompts/               # 🧾 Prepared prompt datasets（original data set can be downloaded from the url below and placed here)
│
├─ scripts/                  # 🧰 Training & inference entry scripts
│  ├─ extract_hidden_states.py   # 🧠 Hidden-state extraction + generation (main inference)
│  ├─ run_analysis.py            # 🔍 Train linear probes (world attribution)
│  ├─ train_world_score.py       # 📈 Train score model (world geometry)
│  └─ compute_head_importance_score.py # 🧮 Compute head importance (tethering heads)
│
└─ src/                      # 🧩 Core algorithm modules
   ├─ model_utils.py             # 🛠️ Model loading, layer access, span utilities
   ├─ probe_steering.py          # 🎯 Probe steering (entropy-gated delta)
   ├─ head_modulation.py         # 🎚️ Head scaling (top‑K + normalization)
   └─ world_score.py             # 🧭 Score network definition + checkpoint I/O

```

---

## 🔬 Methodological Innovations

### 🧮 1. World Entropy Monitoring

* **Lightweight Uncertainty Detection** – Uses **prefix activations** to predict cross-world drift
* **Anchor States** – Extracts hidden representations from **critical prompt positions** 
* **Entropy-Based Gating** – **Dynamically triggers intervention** only when uncertainty is **high**

### 🧭 2. World Geometry via Conditional Score Matching

* **Manifold-Aware Guidance** – Learns **gradient fields** pointing toward **high-density regions of target worlds**
* **Geometric Sensitivity Analysis** – Measures how **attention heads** affect representation alignment
* **Norm-Based Head Selection** – **Robustly identifies** world-critical heads using **gradient shift magnitude**

### 🔗 3. Sparse Head Tethering

* **Minimal Intervention** – Scales only **top-K influential attention heads** during generation
* **Entropy-Gated Scaling** – Applies stronger correction **when** **world confusion is detected**
* **Trajectory Anchoring** – Keeps the decoding path constrained within the target world manifold

---

## 📊 Performance Summary

WET achieves **state-of-the-art world consistency** across diverse hallucination benchmarks:

| Dataset                                     |                                                  Consistency (TWCC) ↑ |       Accuracy / F1 ↑       |
| :------------------------------------------ | ---------------------------------------------------------------------: | :--------------------------: |
| **TimeChara** (Multi-World Role-Play) |    **+11.4%**                                  |     **CSC +22.4%**     |
| **NeoQA** (Fictional Timelines)       | **+9.0%**                                     |   **Accuracy +5.9%**   |
| **TriviaQA** (Open-Domain QA)         | **+5.6%**                                     | **EM +5.0%, F1 +4.0%** |

***With** **only inference-time intervention**, **WET significantly improves target-world adherence while preserving answer quality.***

---

## 💡 Key Features

| Feature                                              | Description                                                                                              |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| **🌡️World Entropy Monitoring**               | Detects uncertainty via **prefix activations** to predict **cross‑world drift** during decoding.      |
| 🧭**World Geometry Learning**                  | Learns gradient fields pointing toward the **target world’s manifold** via conditional score matching. |
| 🔧**Sparse Head Tethering**                    | Scales **only critical attention heads** to anchor the generation trajectory with minimal intervention. |
| ⚡**Lightweight Inference‑Time Intervention** | **No retraining**—intervenes only when entropy is high, preserving base model behavior.                |
| 🔄**Cross‑World Drift Detection**             | Formalizes hallucinations as **geometric drift** in the representation space.                           |
| 🌐**Multi‑Domain Consistency**                | Tested on role‑play, fictional timelines, and open‑domain QA, **with consistent gains**.              |

---

## 🧭 Example Command

Extract hidden states to build training subset for linear probe:

```bash
COND="SWC"  # condition
  # extract hidden  # training subset
python scripts/extract_hidden_states.py \
  --dataset "$DATASET" \  # dataset
  --conditions "$COND" \  # condition
  --prompts_dir data/prompts \  # prompt folder
  --output_dir "$HIDDEN_DIR" \  # hidden output
  --model_name "$MODEL_NAME" \  # model
  --max_prompts 100 \  # count
  --prompt_slice head  # take head
```

Train the linear probe:

```bash
  # train linear probe
python scripts/run_analysis.py \
  --dataset "$DATASET" \  # dataset
  --hidden_dir "$HIDDEN_DIR" \  # hidden input
  --save_probe \  # save probe
  --probe_pos Pques \  # probe position
  --probe_label_key world_label \  # label key
  --probe_train_cond "$COND" \  # condition
  --probe_out_dir "$PROBE_DIR"  # probe output
```

Train the score model:

```bash
  # train score model  
python scripts/train_world_score.py \
  --hidden_path "${HIDDEN_DIR}/${DATASET}_${COND}_hidden.pt" \  # hidden path
  --pos Pques \  # position
  --label_key world_label \  # label
  --out_dir "$SCORE_DIR" \  # score output
  --epochs 20 \  # epochs
  --batch_size 256  # batch size
```

Compute head scores:

```bash

  #compute head importance  # head scores
python scripts/compute_head_importance_score.py \
  --hidden_path "${HIDDEN_DIR}/${DATASET}_${COND}_hidden.pt" \  # hidden path
  --prompts_path "$PROMPTS_PATH" \  # prompts
  --model_name "$MODEL_NAME" \  # model
  --score_model_path "${SCORE_DIR}/score_model.pt" \  # score model
  --out_path "${RESULTS_DIR}/${DATASET}_head_importance_score.npz" \  # output
  --max_prompts 100 \  # count
  --prompt_slice head \  # take head
  --max_samples 100 \  # max samples
  --mean_samples 100  # mean samples

```


Data sets can be found in these urls:

timechara:[ahnjaewoo/timechara: 🧙🏻 Code and benchmark for our Findings of ACL 2024 paper - TimeChara: Evaluating Point-in-Time Character Hallucination of Role-Playing Large Language Models](https://github.com/ahnjaewoo/timechara)

NeoQA:[amazon-science/NeoQA](https://github.com/amazon-science/neoqa)

TriviaQA:[mandarjoshi90/triviaqa: Code for the TriviaQA reading comprehension dataset](https://github.com/mandarjoshi90/triviaqa)

Build the environment:
```bash
conda env create -f environment.yml
```
---

## 🧠 Research Significance

WET is the first inference‑time framework to:

* Formalize hallucinations as **cross‑world geometric drift** in the representation space
* Unify **entropy‑based uncertainty monitoring** with **manifold‑aware trajectory tethering**
* Achieve consistent world adherence **without retraining** and with **extremely low overhead**

---

## 💎 Final Words

🎯 **WET = Entropy × Geometry × Tethering**
It doesn’t just detect hallucinations — it **anchors generation to the correct world.**

> “From passive correction to active trajectory anchoring — WET is how language models stay grounded in their intended world.”🌏🧭
