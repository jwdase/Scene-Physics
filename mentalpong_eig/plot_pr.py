import pickle, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
src, out = sys.argv[1], sys.argv[2]
df = pickle.load(open(src, "rb"))["df"]
df["arch"] = df["rnn_type"].str.upper() + "-" + df["n_hidden"].astype(int).astype(str)
metrics = [("weights_W_PR_h", "Recurrent weights W_h"),
           ("weights_W_PR_x", "Input weights W_x"),
           ("geom_sim_state_PR", "Hidden-state covariance")]
losses = ["mov", "vis-mov", "sim-mov", "vis-sim-mov"]
archs = ["GRU-10", "GRU-20", "LSTM-10", "LSTM-20"]
colors = dict(zip(archs, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
markers = dict(zip(archs, ["o", "s", "^", "D"]))
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
fig, axes = plt.subplots(1, 3, figsize=(14, 5.0), sharey=False)
rng = np.random.default_rng(0)
for ax, (col, title) in zip(axes, metrics):
    for i, L in enumerate(losses):
        for j, a in enumerate(archs):
            v = df.loc[(df.loss_weight_type == L) & (df.arch == a), col].dropna().values
            x = i + (j - 1.5) * 0.18
            ax.scatter(x + rng.uniform(-0.04, 0.04, len(v)), v, s=22, c=colors[a], marker=markers[a],
                       edgecolors="white", linewidths=0.8, alpha=0.9, label=a if i == 0 else None, zorder=3)
            if len(v): ax.hlines(np.median(v), x - 0.07, x + 0.07, color="#191919", lw=2, zorder=4)
    ax.set_xticks(range(len(losses))); ax.set_xticklabels(losses)
    ax.set_xlabel("Training loss"); ax.set_title(title, color="#191919", loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_ylabel("Participation ratio  (Σλ)² / Σλ²")
fig.legend(*axes[0].get_legend_handles_labels(), title=None, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.035))
fig.suptitle("Eigenvalue-spectrum dimensionality of the 192 MentalPong RNNs  (dots = networks, bars = medians)",
             x=0.01, ha="left", color="#191919")
fig.text(0.01, 0.005, "λ = PCA eigenvalues of each matrix (weights: mean over gates). Raw per-network eigenvalues/weights are not in the public release; "
         "only these summaries are (Zenodo 10.5281/zenodo.13952210, offline_rnn_neural_responses_reliable_50.pkl).",
         fontsize=8, color="#666666")
fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(out + "/rnn_eigen_PR.png", dpi=200)
keep = ["name", "rnn_type", "n_hidden", "loss_weight_type", "input_representation", "random_seed"] + [m for m, _ in metrics]
df[keep].to_csv(out + "/rnn_eigen_PR.csv", index=False)
print(df.groupby(["arch"])[[m for m, _ in metrics]].median().round(2))
print(df.groupby(["loss_weight_type"])[[m for m, _ in metrics]].median().round(2))
