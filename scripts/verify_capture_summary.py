"""One table of the verify_capture.py results of several people (results/verify_capture/<person>.json)."""
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/verify_capture")
for f in sorted(root.glob("*.json")):
    if f.name == "summary.json":
        continue
    j = json.loads(f.read_text(encoding="utf-8"))
    q1, q2 = j["q1"], j["q2"]
    s, tr, m = q1["structure"], q1["transfer"], q1["mapping"]
    adc = q2["adc"]
    print(f"\n=== {j['person']}  ({j['recording']})")
    print(f" structure: file {s['file_frames']} frames, remainder {s['remainder_bytes']} B, meta {s['meta_frames_complete']}, "
          f"clock rows {s['clock_rows']}, meta seconds {s['meta_seconds']}, frames by pc clock {s['meta_frames_by_pc_clock']}")
    print(f" transfer: missing bytes {tr['missing_bytes']} in {tr['frames_with_missing_bytes']} frames, consecutive {tr['frame_numbers_consecutive']}, "
          f"zero frames {tr['zero_frames']}, zero chirps {tr['zero_chirps']}, same frame {tr['frames_identical_to_previous']}, "
          f"same chirp {tr['chirps_identical_to_previous']}")
    print(f" timing: {q1['timing']['period_on_pc_clock_s']} s, radar-pc {q1['timing']['radar_minus_pc_ppm']} ppm, "
          f"arrival delay {q1['timing']['delay_above_smallest_us']}")
    print(f" bits: low4 zero {q1['bits']['samples_low4_zero_percent']} %")
    best = max(m['coherence_by_tx_slot_order'], key=m['coherence_by_tx_slot_order'].get)
    bestc = max(m['chest_coherence_by_tx_slot_order'], key=m['chest_coherence_by_tx_slot_order'].get)
    print(f" mapping: peak {m['chest_region_peak_m']} m over mirror {m['peak_over_mirror_db']} dB; static {m['static_reflector_m']} m "
          f"coherence cfg {m['coherence_by_tx_slot_order']['slot0/slot1/slot2']} best {best} "
          f"{m['coherence_by_tx_slot_order'][best]}; chest cfg {m['chest_coherence_by_tx_slot_order']['slot0/slot1/slot2']} best {bestc} "
          f"{m['chest_coherence_by_tx_slot_order'][bestc]}; others chest {sorted(m['chest_coherence_by_tx_slot_order'].values())}")
    print(f" adc: rms I {min(a['rms_I'] for a in adc)}-{max(a['rms_I'] for a in adc)}, p99 {min(a['p99'] for a in adc)}-{max(a['p99'] for a in adc)}, "
          f"p99.99 max {max(a['p99_99'] for a in adc)}, max {max(a['max_abs'] for a in adc)}, at limit {sum(a['at_int16_limit'] for a in adc)}, "
          f">=30000 {sum(a['ge_30000'] for a in adc)}, flat {sum(a['flat_top_pairs'] for a in adc)}")
    print("   per channel max: " + ", ".join(f"{a['channel']} {a['max_abs']}" for a in adc))
    ttb = q2["target_to_background_db_per_channel"]
    print(f" chest bin {q2['chest_bin']} ({q2['chest_m']} m), per 10 s {q2['chest_bin_per_10s']}")
    print(f" target-to-background per channel {min(ttb.values())}..{max(ttb.values())} dB; per 10 s {q2['target_to_background_db_per_10s_all_channels']}")
    iq = [r for r in q2["iq"] if r["bin_offset"] == 0]
    print(f" chest bin: fades {sum(r['fades'] for r in iq)} (per channel {[r['fades'] for r in iq]}), phase steps "
          f"{sum(r['phase_steps'] for r in iq)} (per channel {[r['phase_steps'] for r in iq]})"
          + (f", while moving {[r.get('phase_steps_while_moving') for r in iq]}" if 'phase_steps_while_moving' in iq[0] else ""))
    times = sorted({tt for r in iq for tt in r['phase_step_times_s']})
    print(f"   step times {times[:20]}; fade times {sorted({tt for r in iq for tt in r['fade_times_s']})[:20]}")
    nb = [r for r in q2["iq"] if r["bin_offset"] != 0]
    print(f" neighbours: fades {sum(r['fades'] for r in nb)}, steps {sum(r['phase_steps'] for r in nb)}; radius/amp chest {[r['circle_radius_over_median_amp'] for r in iq]}")
    ic = q2["in_chirp"]
    first = np.array([r["first8_mean_abs_over_rest"] for r in ic])
    sp = np.array([r["first8_spread_over_rest"] for r in ic])
    co = np.array([r["first8_coherent_over_rest"] for r in ic])
    print(f" in-chirp first 8 samples: mean|x|/rest max per sample {first.max(0).round(2).tolist()}, spread {sp.max(0).round(2).tolist()}, "
          f"coherent {co.max(0).round(2).tolist()}")
