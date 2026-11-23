"""Figure for results/tx_test: combining, loop averaging, channel differences, beat consistency. Reads deep_all.json and channels.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parents[1] / "results" / "tx_test"
deep = json.loads((out / "deep_all.json").read_text(encoding="utf-8"))
chan = json.loads((out / "channels.json").read_text(encoding="utf-8"))
col = {"3TX": "#2a78d6", "1TX": "#eb6834"}
fig, ax = plt.subplots(2, 2, figsize=(14, 9))

keys = [("best_single", "best single\nchannel"), ("all_principal_vector", "all channels\nprincipal vector"),
        ("ideal_sum", "ideal sum\n(independent noise)"), ("all_optimal", "all channels\nnoise-whitened")]
for i, tag in enumerate(("3TX", "1TX")):
    S = [r for r in deep if r["config"] == tag]
    m = [np.mean([r["combine_db"][k] for r in S]) for k, _ in keys]
    s = [np.std([r["combine_db"][k] for r in S], ddof=1) for k, _ in keys]
    ax[0, 0].bar(np.arange(len(keys)) + (i - 0.5) * 0.38, m, 0.38, yerr=s, color=col[tag], label=f"{tag} (n={len(S)})", capsize=3)
ax[0, 0].set_xticks(range(len(keys)))
ax[0, 0].set_xticklabels([n for _, n in keys], fontsize=8)
ax[0, 0].set(ylim=(40, 56), ylabel="SNR of the moving chest signal (dB)", title="Combining the channels (48 chirp-channels per frame in both)")
ax[0, 0].legend(fontsize=8)

for tag in ("3TX", "1TX"):
    S = [r for r in deep if r["config"] == tag]
    ax[0, 1].plot(S[0]["lag_us"], np.mean([r["lag_ratio"] for r in S], 0), "o-", color=col[tag], label=f"{tag}: noise of two chirps, ratio to the 1st lag")
ax[0, 1].axhline(1.0, color="k", lw=0.8)
ax[0, 1].set(xlabel="time between the two chirps (us)", ylabel="D(lag) / D(1st lag)", ylim=(0.9, 1.3), title="Is the noise white from chirp to chirp?")
for i, tag in enumerate(("3TX", "1TX")):
    S = [r for r in deep if r["config"] == tag]
    g = [r["avg_gain_db"]["median"] for r in S]
    ax[0, 1].text(0.97, 0.9 - 0.1 * i, f"{tag}: averaging {S[0]['L']} loops gives {np.mean(g):.2f} dB (expected {S[0]['avg_gain_db']['expected']:.2f})",
                  transform=ax[0, 1].transAxes, ha="right", fontsize=9, color=col[tag])
ax[0, 1].legend(fontsize=8, loc="lower right")

for tag, key, mk, lab in (("3TX", "same_tx_pair_hb_um", "o", "3TX, channels of one TX (RX pairs)"),
                          ("3TX", "cross_tx_pair_hb_um", "s", "3TX, channels of different TX"),
                          ("1TX", "same_tx_pair_hb_um", "^", "1TX, RX pairs")):
    S = [r for r in chan if r["config"] == tag]
    ax[1, 0].loglog([r["full_breath_um"] for r in S], [r[key] for r in S], mk, color=col[tag], ms=8, label=lab,
                    mfc=col[tag] if key != "cross_tx_pair_hb_um" else "none")
ax[1, 0].set(xlabel="breathing displacement rms 0.1-0.5 Hz (um)", ylabel="difference of two channels, 0.8-3 Hz (um)",
             title="Single-channel waveforms differ more when the body moves more")
ax[1, 0].legend(fontsize=8)
ax[1, 0].grid(alpha=0.3, which="both")

labels = ["beat r\n(median)", "share of beats\nr > 0.7", "azimuth SD\n(deg / 10)", "elevation SD\n(deg / 10)"]
vals = {t: [] for t in ("3TX", "1TX")}
errs = {t: [] for t in ("3TX", "1TX")}
for tag in vals:
    S = [r for r in deep if r["config"] == tag]
    for f in (lambda r: r["beats_full"]["r_median"], lambda r: r["beats_full"]["share_r_gt_0.7"],
              lambda r: r["az_sd"] / 10, lambda r: r["el_sd"] / 10):
        v = [f(r) for r in S]
        vals[tag].append(np.mean(v)); errs[tag].append(np.std(v, ddof=1))
for i, tag in enumerate(vals):
    ax[1, 1].bar(np.arange(4) + (i - 0.5) * 0.38, vals[tag], 0.38, yerr=errs[tag], color=col[tag], label=tag, capsize=3)
ax[1, 1].set_xticks(range(4))
ax[1, 1].set_xticklabels(labels, fontsize=8)
ax[1, 1].set(title="Beat consistency and direction spread (mean +- sd of 5 recordings)")
ax[1, 1].legend(fontsize=8)
for a in ax.ravel():
    a.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(out / "tx_test_summary.png", dpi=130)
print("ok")
