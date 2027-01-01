"""Regenerate all summary plots directly from saved JSON and NPZ files in stages/."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGES = {
    "01": os.path.join("stages", "01_stratified_routing_ravel"),
    "02": os.path.join("stages", "02_k4_continents_entity_hdbscan"),
    "03": os.path.join("stages", "03_kill_switches"),
    "04": os.path.join("stages", "04_animals_k3_transfer"),
    "05": os.path.join("stages", "05_sae_apples_to_apples"),
    "06": os.path.join("stages", "06_unlabeled_abstention_audit"),
}

plt.rcParams.update({
    "figure.dpi": 160,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "legend.frameon": True,
    "legend.framealpha": 0.9,
})

COLORS = {
    "gemma2-2b": "#2563EB",
    "llama3.2-3b": "#D97706",
    "qwen3-4b": "#059669",
    "llama3.1-8b": "#DC2626",
    "qwen3-8b": "#0891B2",
}
LABELS = {
    "gemma2-2b": "Gemma-2-2B",
    "llama3.2-3b": "Llama-3.2-3B",
    "qwen3-4b": "Qwen3-4B",
    "llama3.1-8b": "Llama-3.1-8B",
    "qwen3-8b": "Qwen3-8B",
}


def plot_01_strata():
    sdir = STAGES["01"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for m in ["gemma2-2b", "llama3.2-3b", "qwen3-4b"]:
        d = np.load(os.path.join(sdir, f"{m}_01_ravel_strata.npz"))
        ax1.plot(d["rel_depth"], d["attn_aris"], marker="o", ms=3.5, lw=2, color=COLORS[m], label=LABELS[m])
        ax2.plot(d["rel_depth"], d["mlp_aris"], marker="s", ms=3.5, lw=2, color=COLORS[m], label=LABELS[m])
    for ax, title in [(ax1, "Attention Output ARI vs. Depth"), (ax2, "MLP Output ARI vs. Depth")]:
        ax.axhline(0.80, color="#6B7280", ls="--", lw=1.2, label="Threshold (0.80)")
        ax.set_title(title)
        ax.set_xlabel("Relative Depth (l / (L - 1))")
        ax.set_ylim(-0.1, 1.1)
    ax1.set_ylabel("Agglomerative ARI (Europe vs. Asia)")
    ax2.legend(loc="upper left", fontsize=9)
    fig.suptitle("Stage 1: Cross-Family Sublayer Stratigraphy (City x Continent)", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(sdir, "figure_01_cross_family_strata.png"), bbox_inches="tight")
    plt.close()


def plot_02_continents():
    sdir = STAGES["02"]
    models = ["gemma2-2b", "llama3.2-3b", "qwen3-4b"]
    methods = ["Unsup-HDBSCAN", "Unsup-Agglom", "Unsup-PCA1", "Sup-MeanDiff"]
    m_colors = ["#059669", "#9CA3AF", "#F59E0B", "#1D4ED8"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    x = np.arange(len(models))
    w = 0.19

    for i, m in enumerate(methods):
        causes, ravels = [], []
        for mk in models:
            with open(os.path.join(sdir, f"{mk}_02_continents_hdbscan.json"), "r", encoding="utf-8") as f:
                d = json.load(f)
            rec = next(r for r in d["records"] if r["alpha"] == 1.0 and r["method"] == m)
            causes.append(rec["cause_avg"])
            ravels.append(rec["ravel"])
        b1 = ax1.bar(x + (i - 1.5) * w, causes, w, color=m_colors[i], label=m)
        b2 = ax2.bar(x + (i - 1.5) * w, ravels, w, color=m_colors[i], label=m)
        for bars, ax in [(b1, ax1), (b2, ax2)]:
            for bar in bars:
                v = bar.get_height()
                if v >= 5:
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)

    for ax, title in [(ax1, "Cause Score (%) at alpha = 1.0"), (ax2, "RAVEL Score (%) at alpha = 1.0")]:
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[mk] for mk in models])
        ax.set_ylim(0, 112)
    ax1.set_ylabel("Score (%)")
    ax2.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Stage 2: Entity-Token k=4 Continents (HDBSCAN vs. Agglomerative vs. Oracle)", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(sdir, "figure_02_continents_hdbscan_vs_agglom.png"), bbox_inches="tight")
    plt.close()


def plot_03_pca():
    sdir = STAGES["03"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for mk in ["gemma2-2b", "llama3.2-3b", "qwen3-4b"]:
        with open(os.path.join(sdir, f"{mk}_03_kill_switches.json"), "r", encoding="utf-8") as f:
            d = json.load(f)
        for ax, layer_key in [(ax1, "9"), (ax2, "13")]:
            rows = d["pca_sweep"][layer_key]
            ax.plot([r["d"] for r in rows], [r["hdb_ari"] for r in rows], marker="o", lw=2, color=COLORS[mk], label=LABELS[mk])
    for ax, title in [(ax1, "Layer L09 (PCA(d) -> HDBSCAN)"), (ax2, "Layer L13 (PCA(d) -> HDBSCAN)")]:
        ax.axvspan(3.7, 6.3, color="#10B981", alpha=0.10, label="Sweet spot (d=4 to 6)")
        ax.set_title(title)
        ax.set_xlabel("PCA Dimensions (d)")
        ax.set_xticks([3, 4, 6, 8, 12, 16])
        ax.set_ylim(0, 0.90)
    ax1.set_ylabel("HDBSCAN ARI (true k=4 continents)")
    ax1.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Stage 3: Cross-Architecture PCA Dimensionality Sensitivity", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(sdir, "figure_03_pca_dim_sensitivity.png"), bbox_inches="tight")
    plt.close()


def plot_04_animals():
    sdir = STAGES["04"]
    models = ["gemma2-2b", "llama3.2-3b", "qwen3-4b"]
    methods = ["Unsup-HDBSCAN(raw)", "Unsup-HDBSCAN(cap)", "Sup-MeanDiff"]
    m_colors = ["#059669", "#34D399", "#1D4ED8"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    x = np.arange(len(models))
    w = 0.25

    tick_labels = []
    for mk in models:
        with open(os.path.join(sdir, f"{mk}_04_animals_k3_transfer.json"), "r", encoding="utf-8") as f:
            l_sel = json.load(f)["l_sel"]
        tick_labels.append(f"{LABELS[mk]}\n(L{l_sel:02d})")

    for i, m in enumerate(methods):
        for ax, alpha in [(ax1, 1.0), (ax2, 2.0)]:
            vals = []
            for mk in models:
                with open(os.path.join(sdir, f"{mk}_04_animals_k3_transfer.json"), "r", encoding="utf-8") as f:
                    d = json.load(f)
                rec = next(r for r in d["records"] if r["alpha"] == alpha and r["method"] == m)
                vals.append(rec["ravel"])
            bars = ax.bar(x + (i - 1) * w, vals, w, color=m_colors[i], label=m)
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

    for ax, title in [(ax1, "RAVEL (%) at alpha = 1.0"), (ax2, "RAVEL (%) at alpha = 2.0")]:
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels)
        ax.set_ylim(0, 108)
    ax1.set_ylabel("RAVEL Score (%)")
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Stage 4: Out-of-Domain Animals (k=3) Transfer (Frozen Pipeline)", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(sdir, "figure_04_animals_k3_transfer.png"), bbox_inches="tight")
    plt.close()


def plot_05_sae():
    sdir = STAGES["05"]
    with open(os.path.join(sdir, "gemma2-2b_05_sae_apples_to_apples.json"), "r", encoding="utf-8") as f:
        d = json.load(f)
    order = [
        "SAE-Top1 (Raw)",
        "SAE-Top5 (Raw)",
        "SAE-Top1 (MatchN)",
        "SAE-Top5 (MatchN)",
        "Res-PCA4 HDBSCAN",
        "SAE-PCA4 HDBSCAN",
        "SAE-PCA4 Agg(k=3)",
        "SAE-Diff (Sup)",
        "Sup-MeanDiff",
    ]
    recs = {r["method"]: r for r in d["records"] if r["alpha"] == 2.0}
    causes = [recs[m]["cause_avg"] for m in order]
    ravels = [recs[m]["ravel"] for m in order]

    y = np.arange(len(order))
    h = 0.36
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    b1 = ax.barh(y + h / 2, causes, h, color="#2563EB", label="Cause (%)")
    b2 = ax.barh(y - h / 2, ravels, h, color="#059669", label="RAVEL (%)")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_width()
            ax.text(v + 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlim(0, 92)
    ax.set_xlabel("Score (%) at alpha = 2.0")
    ax.set_title("Stage 5: Gemma-2-2B-IT L06 Animals vs. Gemma Scope 16k SAE (L0=218.0, CosSim=0.935)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(sdir, "figure_05_sae_apples_to_apples.png"), bbox_inches="tight")
    plt.close()


def plot_06_abstention():
    sdir = STAGES["06"]
    methods = ["Res-PCA4 HDBSCAN", "SAE-PCA4 HDBSCAN", "SAE-Top1 (MatchN)", "Sup-MeanDiff"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), sharey=True)
    x = np.arange(len(methods))
    w = 0.19

    legend_handles = legend_labels = None
    for ax, mk in zip(axes, ["llama3.1-8b", "qwen3-8b"]):
        with open(os.path.join(sdir, f"{mk}_06_unlabeled_abstention.json"), "r", encoding="utf-8") as f:
            d = json.load(f)
        n_col = d.get("n_col", 100)
        metrics = [
            ("k_to_abs", 12, "K->Abs (/12)", "#2563EB"),
            ("u_to_ans", 12, "U->Ans (/12)", "#059669"),
            ("col_pass", n_col, f"ColPass (/{n_col})", "#D97706"),
            ("col_false_abs", n_col, f"FalseAbs (/{n_col}, lower better)", "#DC2626"),
        ]
        recs = {r["method"]: r for r in d["records"]}
        for i, (key, denom, label, color) in enumerate(metrics):
            pcts = [recs[m][key] / denom * 100.0 for m in methods]
            raws = [f"{recs[m][key]}/{denom}" if denom == 12 else f"{recs[m][key]}%" for m in methods]
            bars = ax.bar(x + (i - 1.5) * w, pcts, w, color=color, label=label)
            for bar, raw in zip(bars, raws):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, raw, ha="center", va="bottom", fontsize=7)
        ax.set_title(f"{LABELS[mk]} L{d['l_sel']:02d} (ari_res={d['ari_res']:.2f}, ari_sae={d['ari_sae']:.2f})")
        ax.set_xticks(x)
        ax.set_xticklabels(["Res-HDB", "SAE-HDB", "SAE-Top1\n(MatchN)", "Sup-Mean\nDiff"], fontsize=9)
        ax.set_ylim(0, 118)
        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()
    axes[0].set_ylabel("Rate (%)")
    fig.legend(legend_handles, legend_labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.94), fontsize=8.5)
    fig.suptitle("Stage 6: Final-Token Unlabeled Abstention Audit (alpha = 1.5, Prefill-Only, N=100 Collateral)", fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(os.path.join(sdir, "figure_06_abstention_audit.png"), bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    plot_01_strata()
    plot_02_continents()
    plot_03_pca()
    plot_04_animals()
    plot_05_sae()
    plot_06_abstention()
    print("Regenerated all 6 figures into their stage folders.")
