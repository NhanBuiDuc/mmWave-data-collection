"""Second figure for results/tx_test (reads extra_all.json): radar against person over the session, eigenvalues of the chest
bin, heart rate from all channels against a third of the data, calm against moving windows."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parents[1] / "results" / "tx_test"
E = json.loads((out / "extra_all.json").read_text(encoding="utf-8"))
col = {"3TX": "#2a78d6", "1TX": "#eb6834"}
fig, ax = plt.subplots(2, 2, figsize=(14, 9))

x = np.arange(1, len(E) + 1)
t = [r["tx1"] for r in E]
ax[0, 0].axvspan(0.5, 5.5, color=col["3TX"], alpha=0.08)
ax[0, 0].axvspan(5.5, 10.5, color=col["1TX"], alpha=0.08)
ax[0, 0].plot(x, [a["leak_4cm_db"] - a["noise_far_db"] for a in t], "s-", color="#52514e", label="TX-to-RX leakage at 4.5 cm (no person in it)")
ax[0, 0].plot(x, [a["fixed_207cm_db"] - a["noise_far_db"] for a in t], "^-", color="#8e44ad", label="fixed echo at 207 cm")
ax[0, 0].plot(x, [a["chest_moving_db"] - a["noise_far_db"] for a in t], "o-", color="#c0392b", lw=2, label="chest, moving part")
ax[0, 0].set_xticks(x)
ax[0, 0].set_xticklabels([r["folder"][9:13] for r in E], fontsize=8)
ax[0, 0].set(xlabel="recording (start time hhmm); blue = 3TX, orange = 1TX", ylabel="TX1 power over the receiver noise at 3-5 m (dB)",
             title="Radar or person? TX1 alone, in the order of recording")
ax[0, 0].legend(fontsize=8, loc="center right")

for tag, key, ls, lab in (("3TX", "eig_all_db", "o-", "3TX, 12 channels"), ("3TX", "eig_tx1_db", "s--", "3TX, the 4 channels of TX1"),
                          ("1TX", "eig_all_db", "^-", "1TX, 4 channels")):
    S = [r for r in E if r["config"] == tag]
    n = 4 if "tx1" in key or tag == "1TX" else 6
    v = np.array([r[key][:n] for r in S])
    ax[0, 1].errorbar(np.arange(1, n + 1), v.mean(0), v.std(0, ddof=1), fmt=ls, color=col[tag], capsize=3, label=lab,
                      mfc="none" if "tx1" in key else col[tag])
ax[0, 1].axhline(np.mean([r["noise_rel_first_db"] for r in E]), color="k", ls=":", label="receiver noise of one loop-averaged channel")
ax[0, 1].set(xlabel="component of the moving chest signal (largest first)", ylabel="power relative to the first (dB)",
             title="Is the chest one reflector? Eigenvalues at the chest bin")
ax[0, 1].legend(fontsize=8)

for tag in ("3TX", "1TX"):
    S = [r for r in E if r["config"] == tag]
    ax[1, 0].plot([r["heart_rate"]["all"]["bpm"] for r in S], [r["heart_rate"]["third"]["bpm"] for r in S], "o", ms=9, color=col[tag],
                  label=f"{tag}: all data against " + ("TX1 alone" if tag == "3TX" else "the first 4 loops"), alpha=0.8)
ax[1, 0].plot([58, 78], [58, 78], "k", lw=0.8)
ax[1, 0].set(xlabel="heart rate from all the data (/min)", ylabel="heart rate from a third of the data (/min)",
             title="Project heart-rate tracker: all channels against a third")
ax[1, 0].legend(fontsize=8)

pos, lab = [], []
for i, tag in enumerate(("3TX", "1TX")):
    W = [w for r in E if r["config"] == tag for w in r["windows"]]
    slow = np.array([w["slow_um"] for w in W])
    med = np.median(slow)
    for j, (name, m) in enumerate((("calm", slow <= med), ("moving", slow > med))):
        for kk, (key, hatch) in enumerate((("acf_all", None), ("acf_third", "//"))):
            v = np.array([w[key] for w in W])[m]
            p = i * 5 + j * 2 + kk * 0.8
            ax[1, 1].bar(p, v.mean(), 0.8, yerr=v.std(ddof=1), color=col[tag], alpha=1.0 if kk == 0 else 0.5, hatch=hatch, capsize=3)
        pos.append(i * 5 + j * 2 + 0.4); lab.append(f"{tag}\n{name}")
ax[1, 1].set_xticks(pos)
ax[1, 1].set_xticklabels(lab, fontsize=8)
ax[1, 1].set(ylabel="autocorrelation peak in the heart band (10 s windows)",
             title="Calm and moving windows: all data (solid) against a third (hatched)")
for a in ax.ravel():
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out / "tx_test_summary2.png", dpi=130)
print("ok")
