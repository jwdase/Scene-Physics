"""PCA eigenvalue spectrum of DMFC population activity (MentalPong, Rajalingham, Sohn & Jazayeri 2024).
Mirrors code/figure3b.ipynb: neural_responses_reliable['occ'], mask 'start_end_pad0',
conditions x time bins pooled as samples, units as features; shuffle control = global permutation."""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, sys.argv[3]); from loadold import load
src, out = sys.argv[1], sys.argv[2]
d = load(src)
x_nxcxt = np.asarray(d['neural_responses_reliable']['occ'], float)
mask_cxt = np.asarray(d['masks']['occ']['start_end_pad0'], float)
X = np.transpose(x_nxcxt, (1, 2, 0)).reshape(-1, x_nxcxt.shape[0])
X = X[np.isfinite(mask_cxt.reshape(-1))]
print("samples x units:", X.shape, "nan frac:", np.isnan(X).mean())
X = X[:, np.all(np.isfinite(X), axis=0)]

def spectrum(A):
    A = A - A.mean(0)
    s = np.linalg.svd(A, compute_uv=False)
    ev = s**2 / (A.shape[0] - 1)
    return ev, ev / ev.sum(), ev.sum()**2 / (ev**2).sum()

ev, frac, pr = spectrum(X)
rng = np.random.default_rng(0)
shuf = []
for _ in range(10):
    Xs = rng.permutation(X.ravel()).reshape(X.shape); shuf.append(spectrum(Xs))
sh_frac = np.array([s[1] for s in shuf]); sh_pr = np.mean([s[2] for s in shuf])
ndim = int(np.argmax(frac <= sh_frac.mean(0)))  # first PC not above shuffle (Lehky criterion, as in the notebook)
cum = np.cumsum(frac); n80, n90 = int(np.searchsorted(cum, .8)) + 1, int(np.searchsorted(cum, .9)) + 1
print(f"PR={pr:.2f}  shuffle PR={sh_pr:.1f}  PCs above shuffle={ndim}  PCs for 80%={n80} 90%={n90}")
print("top-10 % var:", np.round(100 * frac[:10], 2))

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
K = 40; k = np.arange(1, K + 1)
ax = axes[0]
ax.plot(k, 100 * frac[:K], "-o", color="#257de0", ms=4, lw=2, label="DMFC")
ax.plot(k, 100 * sh_frac.mean(0)[:K], "--", color="#8c8c8c", lw=2, label="Shuffled control")
ax.axvline(ndim + .5, color="#bfbfbf", lw=1, zorder=0)
ax.text(ndim - 0.5, 100 * frac[0] * .5, f"{ndim} PCs\nabove shuffle", color="#666666", fontsize=9, ha="right")
ax.set(xlabel="Principal component", ylabel="Variance explained (%)", title="Scree (first 40 PCs)")
ax = axes[1]
n = len(ev); kk = np.arange(1, n + 1)
ax.loglog(kk, ev, color="#257de0", lw=2, label="DMFC")
ax.loglog(kk, np.mean([s[0] for s in shuf], 0), "--", color="#8c8c8c", lw=2, label="Shuffled control")
ax.set(xlabel="Rank", ylabel="Eigenvalue (variance, dataset units)" , title="Full eigenspectrum (log–log)")
ax = axes[2]
ax.plot(kk, 100 * cum, color="#257de0", lw=2, label="DMFC")
ax.plot(kk, 100 * np.cumsum(sh_frac.mean(0)), "--", color="#8c8c8c", lw=2, label="Shuffled control")
for v, nn in ((80, n80), (90, n90)):
    ax.hlines(v, 0, nn, color="#bfbfbf", lw=1, zorder=0); ax.vlines(nn, 0, v, color="#bfbfbf", lw=1, zorder=0)
    ax.text(nn * 1.15, v - 6, f"{v}% at {nn} PCs", color="#666666", fontsize=9)
ax.set_xscale("log"); ax.set_ylim(0, 101)
ax.set(xlabel="Number of PCs", ylabel="Cumulative variance (%)", title="Cumulative variance")
for a in axes:
    a.grid(color="#e6e6e6", lw=0.8); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
axes[0].legend(frameon=False, loc="upper center")
fig.suptitle(f"DMFC population eigenvalue spectrum — {X.shape[1]} reliable units, {X.shape[0]} condition×time samples "
             f"(occlusion task, start→end, 50 ms bins).  Participation ratio = {pr:.1f}  (shuffle {sh_pr:.0f})",
             x=0.01, ha="left", fontsize=11)
fig.text(0.01, 0.005, "Units pooled across both monkeys (all_hand_dmfc_dataset_50ms.pkl, Zenodo 10.5281/zenodo.13952210). "
         "Method follows code/figure3b.ipynb; shuffle = global permutation of the data matrix (mean of 10).", fontsize=8, color="#666666")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out + "/dmfc_eigenspectrum.png", dpi=200)
np.savetxt(out + "/dmfc_eigenvalues.csv", np.c_[kk, ev, frac, sh_frac.mean(0)], delimiter=",",
           header="rank,eigenvalue,frac_var,frac_var_shuffle_mean", comments="", fmt=["%d", "%.6g", "%.6g", "%.6g"])
