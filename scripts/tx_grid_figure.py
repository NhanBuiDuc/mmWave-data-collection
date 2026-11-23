"""Figure for results/tx_grid (reads all.json): gain against chirp-channels, loop averaging, fewer loops, packet loss."""
import collections
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parents[1] / "results" / "tx_grid"
R = json.loads((out / "all.json").read_text(encoding="utf-8"))
col = {1: "#eb6834", 2: "#1baf7a", 3: "#2a78d6"}
mk = {1: "o", 2: "s", 3: "^"}
G = collections.defaultdict(list)
for r in R:
    G[(r["tx"], r["loops"])].append(r)
fig, ax = plt.subplots(2, 2, figsize=(14, 9.5))

n = np.array([16, 32, 48, 96, 144])
ax[0, 0].plot(n, 10 * np.log10(n), "k-", lw=1, label="ideal: 10 log(channels x loops)")
for (t, l), S in sorted(G.items()):
    ok = [r for r in S if r["loop_gain_db"] > 0.6 * r["loop_gain_expected_db"]]
    short = np.mean([r["loop_gain_db"] - r["loop_gain_expected_db"] for r in ok])
    g = np.mean([r["gain_db"] for r in S])
    ax[0, 0].plot(t * 4 * l, g + short, mk[t], color=col[t], ms=10, label=f"{t} TX" if l == min(k[1] for k in G if k[0] == t) else None)
    ax[0, 0].annotate(f"{t}TX x {l}", (t * 4 * l, g + short), textcoords="offset points", xytext=(6, -12 if t == 1 else 6), fontsize=8)
ax[0, 0].set(xscale="log", xlabel="chirp-channels per frame (TX x RX x loops)", ylabel="gain from one chirp of one channel (dB)",
             title="Combined SNR grows with the number of chirp-channels as theory says")
ax[0, 0].set_xticks(n); ax[0, 0].set_xticklabels([str(v) for v in n])
ax[0, 0].legend(fontsize=8)

L = np.array([4, 8, 12, 24, 36])
ax[0, 1].plot(L, 10 * np.log10(L), "k-", lw=1, label="10 log(loops): independent noise")
ax[0, 1].plot(L, -10 * np.log10(1 / L + 0.009), "k--", lw=1, label="with a part that does not average, 0.9 % of a chirp's noise")
for r in R:
    ax[0, 1].plot(r["loops"] * (1 + 0.03 * (r["tx"] - 2)), r["loop_gain_db"], mk[r["tx"]], color=col[r["tx"]], ms=6, alpha=0.7)
ax[0, 1].set(xscale="log", xlabel="loops averaged", ylabel="noise reduction measured at 3-5 m (dB)", ylim=(2, 16.5),
             title="Averaging loops: every recording (two 36-loop outliers at 3-4 dB)")
ax[0, 1].set_xticks(L); ax[0, 1].set_xticklabels([str(v) for v in L])
ax[0, 1].legend(fontsize=8, loc="lower right")

for (t, l), ls in (((1, 36), "-"), ((1, 24), "--"), ((3, 12), ":")):
    S = G[(t, l)]
    xs = [k for k in (4, 8, 12, 24) if str(k) in S[0]["fewer_loops"]]
    v = np.array([[r["fewer_loops"][str(k)]["diff_hb_um"] for k in xs] for r in S])
    ax[1, 0].errorbar(xs, np.median(v, 0), [np.median(v, 0) - v.min(0), v.max(0) - np.median(v, 0)], fmt=mk[t] + ls, color=col[t], capsize=3,
                      label=f"{t}TX x {l}: middle loops against all {l}")
heart = np.median([r["heart_um"] for r in R]); floor = np.median([r["floor_6_10_um"] for r in R])
ax[1, 0].axhline(heart, color="#c0392b", lw=1); ax[1, 0].text(4.1, heart * 1.15, f"heart-band displacement, median {heart:.0f} um", color="#c0392b", fontsize=8)
ax[1, 0].axhline(floor, color="#8e44ad", lw=1); ax[1, 0].text(4.1, floor * 1.15, f"measured 6-10 Hz floor (body), median {floor:.0f} um", color="#8e44ad", fontsize=8)
ax[1, 0].set(xscale="log", yscale="log", xlabel="loops used", ylabel="difference to the full recording, 0.8-3 Hz (um rms)", ylim=(0.03, 600),
             title="Fewer loops in the same recording: what the radar itself adds")
ax[1, 0].set_xticks([4, 8, 12, 24]); ax[1, 0].set_xticklabels(["4", "8", "12", "24"])
ax[1, 0].legend(fontsize=8, loc="center right")

for r in R:
    rate = r["chirps"] * 4 * 1024 * 200 / 1e6
    ax[1, 1].plot(rate * (1 + 0.02 * (r["tx"] - 2)), max(r["loss_percent"], 0.0005), mk[r["tx"]], color=col[r["tx"]], ms=7, alpha=0.7)
ax[1, 1].set(yscale="log", xlabel="data rate (MB/s)", ylabel="bytes missing (%); 0 drawn at 0.0005", ylim=(0.0003, 3),
             title="Packet loss of each 60 s recording against the data rate")
ax[1, 1].set_xticks([3.3, 6.6, 9.8, 19.7, 29.5])
for a in ax.ravel():
    a.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(out / "tx_grid_summary.png", dpi=130)
print("ok")
