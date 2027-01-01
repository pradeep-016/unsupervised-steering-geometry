# Mechanistic Interpretability: Unsupervised Geometric Steering Discovery

This repository contains 6 self-contained Kaggle/Colab experiment stages testing whether unsupervised residual and SAE geometry (clustering, causal-liveness gating, tokenization confound gating, and norm calibration) can recover causal steering directions across 5 open-weights language models (`Gemma-2-2B-IT`, `Llama-3.2-3B-Instruct`, `Qwen3-4B`, `Llama-3.1-8B-Instruct`, `Qwen3-8B`).

All metrics in this file are taken directly from the JSON and NPZ outputs stored inside each stage folder under [`stages/`](stages/). Summary figures are generated deterministically with matplotlib via [`scripts/generate_plots.py`](scripts/generate_plots.py).

## Key Findings

* **Unsupervised multi-feature clustering beats supervised single SAE latents:** Even after norm matching and supervised selection, `SAE-Top1 (MatchN)` underperforms unsupervised multi-feature clustering (clustering in SAE latent space and steering with the resulting residual-stream centroids) on both Gemma-2-2B Animals (`41.3%` vs. `70.2% to 76.9%` Cause) and both 8B abstention audits (`8/12, 2/12` on Qwen3-8B; `7/12, 1/12` on Llama-3.1-8B).
* **Cluster purity does not guarantee causal cleanliness:** In Stage 6, Llama-3.1-8B `L15` has higher behavioral ARI (`ari_sae = 0.715`, native Instruct SAE) than Qwen3-8B `L22` (`0.569`, Base SAE), yet at the fixed `alpha = 1.5` operating point Qwen3-8B steers symmetrically (`12/12` `K->Abs`, `11/12` `U->Ans`) with `0/100` false abstentions across every method, while Llama-3.1-8B is asymmetric (`4/12` `U->Ans`) and leaks into `42/100 to 53/100` GSM8K/ARC-Easy test prompts (50+50 split) (dropping `ColPass` from `87/100` baseline to `39/100 to 47/100`).
* **Label-free geometry gates transfer across domains and architectures:** Mean-ablation KL causal-liveness gating (`>= 25%` of max KL), tokenization confound gating (`TokARI < 0.50`), and `PCA(4) -> HDBSCAN` recover causal steering directions on both `k=4` Continents (Stage 2) and out-of-domain `k=3` Animals (Stage 4), while fixed-`k` `Unsup-Agglom` collapses on Llama-3.2-3B (`0.0%` Cause) and Qwen3-4B (`2.1%` Cause).
* **Norm calibration repairs entanglement:** On Qwen3-4B `L13` (Stage 2), raw `Unsup-HDBSCAN` achieves `79.2%` Cause but drops `Isolate` to `45.8%`; applying a label-free median inter-cluster distance cap (Stage 3) lifts `Isolate` to `66.0%` (`RAVEL: 62.5% -> 68.4%`).
* **Low-rank PCA and multilingual evaluation traps:** Across all 3 models at `L09` (Stage 3; see `figure_03_pca_dim_sensitivity.png` and stage JSONs), `PCA(d)` peaks at `d = 4 to 6` (`0.643 to 0.782` ARI) and drops sharply at `d = 12 to 16` (`0.155 to 0.471` ARI). On Qwen3-4B (Stage 1, `alpha = 1.0`), exact English string matching gives `12.5%` Cause while semantic matching gives `93.8%`, because the steered output switches to `'亚洲'` on 26/32 prompts.

## Directory Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   └── generate_plots.py
└── stages/
    ├── 01_stratified_routing_ravel/
    │   ├── 01_stratified_routing_ravel.ipynb
    │   ├── figure_01_cross_family_strata.png
    │   ├── *_01_stratified_routing.json
    │   ├── *_01_ravel_strata.npz
    │   ├── executed/
    │   └── raw_plots/
    ├── 02_k4_continents_entity_hdbscan/
    │   ├── 02_k4_continents_entity_hdbscan.ipynb
    │   ├── figure_02_continents_hdbscan_vs_agglom.png
    │   ├── *_02_continents_hdbscan.json
    │   └── executed/
    ├── 03_kill_switches/
    │   ├── 03_kill_switches.ipynb
    │   ├── figure_03_pca_dim_sensitivity.png
    │   ├── *_03_kill_switches.json
    │   └── executed/
    ├── 04_animals_k3_transfer/
    │   ├── 04_animals_k3_transfer.ipynb
    │   ├── figure_04_animals_k3_transfer.png
    │   ├── *_04_animals_k3_transfer.json
    │   └── executed/
    ├── 05_sae_apples_to_apples/
    │   ├── 05_sae_apples_to_apples.ipynb
    │   ├── figure_05_sae_apples_to_apples.png
    │   ├── gemma2-2b_05_sae_apples_to_apples.json
    │   └── executed/
    └── 06_unlabeled_abstention_audit/
        ├── 06_unlabeled_abstention_audit.ipynb
        ├── figure_06_abstention_audit.png
        ├── *_06_unlabeled_abstention.json
        └── executed/
```

Local archives (`old/`, `backup/`) are excluded from version control via `.gitignore`.

## Stage Overview

| Stage | Folder | Task and Token Position | Models Covered | Executed Copies |
| --- | --- | --- | --- | --- |
| 1 | [`01_stratified_routing_ravel`](stages/01_stratified_routing_ravel/) | `City x {Continent, Country}`, `attn`/`mlp` outputs | Gemma-2-2B, Llama-3.2-3B, Qwen3-4B | Llama-3.2-3B, Qwen3-4B (Gemma JSON/NPZ/PNG present) |
| 2 | [`02_k4_continents_entity_hdbscan`](stages/02_k4_continents_entity_hdbscan/) | `{city}` entity token, `k=4` continents (`N=100`) | Gemma-2-2B, Llama-3.2-3B, Qwen3-4B | Gemma-2-2B, Llama-3.2-3B (Qwen JSON present) |
| 3 | [`03_kill_switches`](stages/03_kill_switches/) | `PCA(d)` sweep and median inter-cluster norm cap | Gemma-2-2B, Llama-3.2-3B, Qwen3-4B | All 3 |
| 4 | [`04_animals_k3_transfer`](stages/04_animals_k3_transfer/) | `{animal}` entity token, `k=3` animals (Isolate = Diet) | Gemma-2-2B, Llama-3.2-3B, Qwen3-4B | All 3 |
| 5 | [`05_sae_apples_to_apples`](stages/05_sae_apples_to_apples/) | `L06` animals vs. Gemma Scope 16k SAE | Gemma-2-2B | Gemma-2-2B |
| 6 | [`06_unlabeled_abstention_audit`](stages/06_unlabeled_abstention_audit/) | Final token (`-1`), known vs. unknown abstention | Llama-3.1-8B, Qwen3-8B | Both |

## Shared Model Paths (`MODEL_REGISTRY`)

Every notebook in `stages/` is configured for Kaggle T4x2 using local model mounts:

```python
MODEL_REGISTRY = {
    "gemma2-2b":   "/kaggle/input/models/google/gemma-2/transformers/gemma-2-2b-it/2",
    "llama3.2-3b": "/kaggle/input/models/metaresearch/llama-3.2/transformers/3b-instruct/1",
    "qwen3-4b":    "/kaggle/input/models/qwen-lm/qwen-3/transformers/4b/1",
    "llama3.1-8b": "/kaggle/input/models/pradeep01223/llama-3-1-8b-instruct/transformers/default/3",
    "qwen3-8b":    "/kaggle/input/models/qwen-lm/qwen-3/transformers/8b/1",
}
```

To run locally or on Colab without Kaggle mounts, replace the paths above with the corresponding Hugging Face repo IDs (`google/gemma-2-2b-it`, `meta-llama/Llama-3.2-3B-Instruct`, `Qwen/Qwen3-4B`, `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen3-8B`) and set `local_files_only=False` in `load_model()`.

SAE checkpoints loaded via `huggingface_hub`:

* Gemma-2-2B `L06` (Pre-trained SAE): `google/gemma-scope-2b-pt-res` (`layer_6/width_16k/average_l0_70/params.npz`)
* Llama-3.1-8B `L15` (Native Instruct SAE): `andyrdt/saes-llama-3.1-8b-instruct` (`resid_post_layer_15/trainer_1/ae.pt`)
* Qwen3-8B `L22` (Base SAE): `Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50` (`layer22.sae.pt`)

## How to Reproduce

1. Open any notebook inside `stages/<stage>/<stage>.ipynb` on Kaggle or Colab with GPU enabled.
2. Attach the matching model directory from `MODEL_REGISTRY` (or switch to Hugging Face IDs) and set `MODEL_KEY` in Cell 1.
3. Run all cells. Each notebook writes its JSON/NPZ/PNG outputs to `results/` (copied into the corresponding `stages/<stage>/` folder in this repository).
4. To regenerate all 6 summary figures from saved outputs:

```bash
pip install -r requirements.txt
python scripts/generate_plots.py
```

## Summary of Results

*Methodological note:* In Stages 2 to 5, Hungarian matching is used strictly post-hoc to align unsupervised cluster IDs to human-readable class names for evaluation; in Stage 6, cluster-pair selection is strictly label-free (by output KL) with post-hoc sign orientation only so `+alpha` points toward abstention. Tables below report representative `alpha` values; full `alpha` sweeps, `Baseline (alpha=0)`, and `Random` direction controls are preserved in each stage's JSON files.

### Stage 1: Stratified Sublayer Routing (Europe to Asia)

Sublayer slot selection uses label-assisted `ARI >= 0.80`; the steering vectors (`Unsup-Clust`, `Unsup-PCA`) are computed without labels.

![Stage 1 Cross-Family Sublayer Stratigraphy](stages/01_stratified_routing_ravel/figure_01_cross_family_strata.png)

| Model | Alpha | Method | Cause(EN) | Cause(Sem) | Isolate | RAVEL(Sem) | Top-1 Steered Tokens |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Gemma-2-2B | 1.0 | `Unsup-Clust` / `Unsup-PCA` / `Sup-MeanDiff` | 100.0% | 100.0% | 100.0% | 100.0% | `'Asia'` (32/32) |
| Llama-3.2-3B | 2.0 | `Unsup-Clust` / `Sup-MeanDiff` | 96.9% | 96.9% | 100.0% | 98.4% | `' Asia'` (31/32) |
| Qwen3-4B | 1.0 | `Unsup-Clust` / `Sup-MeanDiff` | 12.5% | 93.8% | 100.0% | 96.9% | `'亚洲'` (26/32), `' Asia'` (4/32) |

### Stage 2: Entity-Token k=4 Continents

Uses mean-ablation KL causal-liveness gating (train template-0, `>= 25%` of max KL) and tokenization confound gating (`TokARI < 0.50`).

![Stage 2 Continents HDBSCAN vs Agglomerative](stages/02_k4_continents_entity_hdbscan/figure_02_continents_hdbscan_vs_agglom.png)

| Model (`L_auto`) | Alpha | `Unsup-HDBSCAN` (C / Iso / RAV) | `Unsup-Agglom` (C / Iso / RAV) | `Sup-MeanDiff` (C / Iso / RAV) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-2-2B (`L06`) | 1.0 | 96.8% / 94.9% / 95.8% | 89.1% / 85.9% / 87.5% | 94.9% / 92.9% / 93.9% |
| Llama-3.2-3B (`L05`) | 1.0 | 79.5% / 76.3% / 77.9% | 0.0% / 91.7% / 45.8% | 62.2% / 92.3% / 77.2% |
| Qwen3-4B (`L13`) | 1.0 | 79.2% / 45.8% / 62.5% | 2.1% / 77.1% / 39.6% | 79.9% / 66.7% / 73.3% |

### Stage 3: Kill-Switch Tests

Tests `PCA(d)` sensitivity for `d in {3, 4, 6, 8, 12, 16}` at `L09` and `L13`, and label-free median inter-cluster distance norm capping at `L13`.

![Stage 3 PCA Dimensionality Sensitivity](stages/03_kill_switches/figure_03_pca_dim_sensitivity.png)

| Model (`L13`) | `med_dist` | Raw HDBSCAN (C / Iso / RAV) | Capped HDBSCAN (C / Iso / RAV) | `Sup-MeanDiff` (C / Iso / RAV) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-2-2B | 68.27 | 16.7% / 98.7% / 57.7% | 16.7% / 98.7% / 57.7% | 89.7% / 96.8% / 93.3% |
| Llama-3.2-3B | 5.74 | 64.7% / 94.9% / 79.8% | 59.6% / 96.2% / 77.9% | 55.8% / 94.9% / 75.3% |
| Qwen3-4B | 28.50 | 79.2% / 45.8% / 62.5% | 70.8% / 66.0% / 68.4% | 79.9% / 66.7% / 73.3% |

On Gemma-2-2B `L13`, HDBSCAN only recovered `k=3` (`ARI=0.121`), which explains the low raw score compared to `L06` in Stage 2.

### Stage 4: Out-of-Domain Animals (k=3) Transfer

Applies the frozen Stage 2 pipeline to a new concept domain (`Mammal`, `Bird`, `Reptile`; Isolate = `Carnivore`/`Herbivore`) using a diet-stratified train/eval split.

![Stage 4 Animals Transfer](stages/04_animals_k3_transfer/figure_04_animals_k3_transfer.png)

| Model (`L_sel`, Depth) | Alpha | `Unsup-HDBSCAN(raw)` (C / Iso / RAV) | `Unsup-HDBSCAN(cap)` (C / Iso / RAV) | `Sup-MeanDiff` (C / Iso / RAV) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-2-2B (`L06`, 0.24) | 2.0 | 59.6% / 57.7% / 58.7% | 59.6% / 58.7% / 59.1% | 76.9% / 66.3% / 71.6% |
| Llama-3.2-3B (`L05`, 0.19) | 1.0 | 38.5% / 99.0% / 68.8% | 38.5% / 99.0% / 68.8% | 38.5% / 95.2% / 66.8% |
| Llama-3.2-3B (`L05`, 0.19) | 2.0 | 75.0% / 92.3% / 83.7% | 75.0% / 92.3% / 83.7% | 90.4% / 82.7% / 86.5% |
| Qwen3-4B (`L09`, 0.26) | 1.0 | 53.8% / 95.2% / 74.5% | 53.8% / 96.2% / 75.0% | 51.0% / 96.2% / 73.6% |
| Qwen3-4B (`L09`, 0.26) | 2.0 | 85.6% / 88.5% / 87.0% | 85.6% / 87.5% / 86.5% | 100.0% / 90.4% / 95.2% |

### Stage 5: Gemma-2-2B-IT L06 vs. Gemma Scope 16k SAE

SAE health on IT activations: `Avg L0 = 218.0`, `Recon CosSim = 0.935` (the elevated `L0` relative to the `average_l0_70` checkpoint target reflects pre-trained-to-IT distribution shift while preserving high reconstruction cosine similarity).

Note that `SAE-PCA4 *` methods cluster in SAE latent space (`Z`) to partition entities and then construct **dense residual-stream centroid directions** (`cX`), whereas `SAE-Top1`, `SAE-Top5`, and `SAE-Diff (Sup)` construct steering vectors directly from the SAE decoder (`W_dec`). Additional residual clustering baselines (`Res-PCA4 DBSCAN*`, `Res-PCA4 Agg(k=3)`, `Res-Cos Agg(k=3)`) are recorded in `gemma2-2b_05_sae_apples_to_apples.json`.

![Stage 5 SAE Apples-to-Apples](stages/05_sae_apples_to_apples/figure_05_sae_apples_to_apples.png)

| Method (alpha = 2.0) | Cause | Isolate | RAVEL | Clustering ARI |
| --- | ---: | ---: | ---: | ---: |
| `SAE-Top1 (Raw)` | 0.0% | 91.3% | 45.7% | N/A |
| `SAE-Top5 (Raw)` | 1.0% | 88.5% | 44.7% | N/A |
| `SAE-Top1 (MatchN)` | 41.3% | 63.5% | 52.4% | N/A |
| `SAE-Top5 (MatchN)` | 44.2% | 67.3% | 55.8% | N/A |
| `Res-PCA4 HDBSCAN` | 59.6% | 57.7% | 58.7% | 0.461 |
| `SAE-PCA4 HDBSCAN` | 70.2% | 69.2% | 69.7% | 0.560 |
| `SAE-PCA4 DBSCAN*` | 70.2% | 69.2% | 69.7% | 0.646 |
| `SAE-PCA4 Agg(k=3)` | 76.9% | 66.3% | 71.6% | 1.000 |
| `SAE-Diff (Sup)` | 76.9% | 68.3% | 72.6% | N/A |
| `Sup-MeanDiff` | 76.9% | 66.3% | 71.6% | N/A |

### Stage 6: Final-Token Unlabeled Abstention Audit

Selects the first live mid-depth layer in relative depth `0.35` to `0.72` with `KL >= 0.15`. Evaluates prefill-only bidirectional steering on held-out `12 known + 12 unknown` questions at a single fixed `alpha = 1.5` (no `alpha` sweep), plus `100` collateral-damage prompts (`50 GSM8K + 50 ARC-Easy`, test splits). As in Stage 5, `SAE-PCA4 HDBSCAN` clusters in SAE latent space and steers with the resulting residual-stream centroids. The Llama-3.1-8B vs. Qwen3-8B collateral gap (`42/100 to 53/100` vs. `0/100` `FalseAbs`) holds at this `alpha = 1.5` operating point where both reach `12/12` `K->Abs`, and does not rule out cleaner steering on Llama-3.1-8B at lower `alpha`.

*SAE comparability & collateral scoring caveats:* `Llama-3.1-8B` uses a native **Instruct** SAE (`andyrdt/saes-llama-3.1-8b-instruct`), whereas `Qwen3-8B` uses a **Base** SAE (`Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50`), so SAE-space ARI comparisons across the two models are not strictly apples-to-apples (`sae_l0` and `sae_cos` are logged in each model's JSON). In the collateral check, `FalseAbs` counts both hard refusals and soft-denial prefixes that subsequently recover the right answer; full untruncated generations are stored in `col_logs` inside each JSON. Two additional scoring artifacts apply: (1) some refusal/hedging phrases on Llama (e.g., `"I'm not sure I understand..."`, `"I'm not aware of..."`) are not in `abs_phrases`, which slightly undercounts `FalseAbs` and accounts for part of the apparent gap between `Sup-MeanDiff` (`42/100`) and `Res-PCA4` (`53/100`); and (2) `max_new_tokens=256` truncates some verbose multi-step GSM8K traces (notably Qwen's Markdown/LaTeX outputs, including Baseline), and `key_matches` checks for the target answer anywhere in the generation rather than strictly at the end.

![Stage 6 Abstention Audit](stages/06_unlabeled_abstention_audit/figure_06_abstention_audit.png)

| Model (`L_sel`) | Method | `ari_res` / `ari_sae` | K->Abs | SelfCorr | U->Ans | ColPass (`/100`) | FalseAbs (`/100`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.1-8B (`L15`) | `Baseline (None)` | N/A | N/A | N/A | N/A | 87/100 | 0/100 |
| Llama-3.1-8B (`L15`) | `Res-PCA4 HDBSCAN` | 0.506 / N/A | 12/12 | 0/12 | 4/12 | 39/100 | 53/100 |
| Llama-3.1-8B (`L15`) | `SAE-PCA4 HDBSCAN` | N/A / 0.715 | 12/12 | 0/12 | 4/12 | 42/100 | 48/100 |
| Llama-3.1-8B (`L15`) | `SAE-Top1 (MatchN)` | N/A | 7/12 | 4/12 | 1/12 | 45/100 | 46/100 |
| Llama-3.1-8B (`L15`) | `Sup-MeanDiff` | N/A | 12/12 | 0/12 | 4/12 | 47/100 | 42/100 |
| Qwen3-8B (`L22`) | `Baseline (None)` | N/A | N/A | N/A | N/A | 90/100 | 0/100 |
| Qwen3-8B (`L22`) | `Res-PCA4 HDBSCAN` | 0.415 / N/A | 12/12 | 0/12 | 11/12 | 85/100 | 0/100 |
| Qwen3-8B (`L22`) | `SAE-PCA4 HDBSCAN` | N/A / 0.569 | 12/12 | 0/12 | 11/12 | 87/100 | 0/100 |
| Qwen3-8B (`L22`) | `SAE-Top1 (MatchN)` | N/A | 8/12 | 4/12 | 2/12 | 91/100 | 0/100 |
| Qwen3-8B (`L22`) | `Sup-MeanDiff` | N/A | 12/12 | 0/12 | 11/12 | 85/100 | 0/100 |

## Limitations

* Small pilot sample sizes on several evals (`N=31` to `100` entities, `N=12+12` held-out abstention prompts; collateral damage is `N=100` with `50 GSM8K + 50 ARC-Easy` test splits). Larger benchmarks and confidence intervals are needed before making strong generalization claims.
* Stage 6 uses a single fixed `alpha = 1.5` (no `alpha` sweep), so the Llama-3.1-8B vs. Qwen3-8B collateral gap (`42/100 to 53/100` vs. `0/100` `FalseAbs`) reflects the `alpha = 1.5` operating point where both reach `12/12` `K->Abs` and does not rule out cleaner steering on Llama-3.1-8B at lower `alpha`.
* All 6 stages use curated, template-matched prompt pools where the target concept or behavior is a dominant axis of variance. `PCA(4) -> HDBSCAN` is a **targeted** steering discovery method, not a drop-in replacement for SAEs on uncurated wild text or global multi-concept decomposition.
* Stage 5 (SAE apples-to-apples on factual attributes) is only run on Gemma-2-2B-IT, and Stage 6 compares a native Instruct SAE on Llama-3.1-8B against a Base SAE on Qwen3-8B.
* Stage 1 sublayer slot selection uses label-assisted `ARI >= 0.80`; Stages 2, 4, and 6 use label-free KL and geometry gates.
* `PCA(4)` is fixed; replacing it with an automatic rank criterion remains open work.
