"""Watch the PC while a capture runs: when does the network card discard packets, and what is the PC doing then?

    python scripts/udp_loss_probe.py --seconds 200 [--nic "Realtek PCIe GbE Family Controller"]

Start it, then start the capture (for example `python scripts/hw_test_lit.py h2`) in another window.
About every 10 ms it reads, through Windows' own counters (standard library only, no administrator rights,
nothing on the PC is changed):
  * the card's "received packets discarded" counter: packets the card had no free receive buffer for;
  * per CPU core the time spent in interrupts and in deferred procedure calls (DPC: the part of the
    drivers that, among other things, empties the card's receive buffers), and how busy the core was;
  * how late the sample itself is: a late sample means this program was not scheduled;
  * every 0.1 s the CPU time of every process.
For every moment the discard counter moved it prints what the cores did from 0.3 s before to the end,
and which processes used the most CPU around it.
"""
import argparse
import ctypes
import json
import time
from ctypes import wintypes
from pathlib import Path

STEP_S = 0.010


class MIB_IFROW(ctypes.Structure):
    _fields_ = [("wszName", wintypes.WCHAR * 256), ("dwIndex", wintypes.DWORD), ("dwType", wintypes.DWORD),
                ("dwMtu", wintypes.DWORD), ("dwSpeed", wintypes.DWORD), ("dwPhysAddrLen", wintypes.DWORD),
                ("bPhysAddr", ctypes.c_ubyte * 8), ("dwAdminStatus", wintypes.DWORD), ("dwOperStatus", wintypes.DWORD),
                ("dwLastChange", wintypes.DWORD), ("dwInOctets", wintypes.DWORD), ("dwInUcastPkts", wintypes.DWORD),
                ("dwInNUcastPkts", wintypes.DWORD), ("dwInDiscards", wintypes.DWORD), ("dwInErrors", wintypes.DWORD),
                ("dwInUnknownProtos", wintypes.DWORD), ("dwOutOctets", wintypes.DWORD), ("dwOutUcastPkts", wintypes.DWORD),
                ("dwOutNUcastPkts", wintypes.DWORD), ("dwOutDiscards", wintypes.DWORD), ("dwOutErrors", wintypes.DWORD),
                ("dwOutQLen", wintypes.DWORD), ("dwDescrLen", wintypes.DWORD), ("bDescr", ctypes.c_ubyte * 256)]


class CPU_TIMES(ctypes.Structure):                       # SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION, 100 ns units
    _fields_ = [("idle", ctypes.c_longlong), ("kernel", ctypes.c_longlong), ("user", ctypes.c_longlong),
                ("dpc", ctypes.c_longlong), ("interrupt", ctypes.c_longlong), ("interrupts", wintypes.ULONG)]


iphlpapi, ntdll = ctypes.WinDLL("iphlpapi"), ctypes.WinDLL("ntdll")


def find_interface(description: str) -> int:
    """Index of the adapter with exactly this description (the row with the most received packets)."""
    size = wintypes.ULONG(0)
    iphlpapi.GetIfTable(None, ctypes.byref(size), False)
    buf = ctypes.create_string_buffer(size.value)
    if iphlpapi.GetIfTable(buf, ctypes.byref(size), False):
        raise SystemExit("GetIfTable failed")
    count = ctypes.cast(buf, ctypes.POINTER(wintypes.DWORD))[0]
    rows = ctypes.cast(ctypes.byref(buf, ctypes.sizeof(wintypes.DWORD)), ctypes.POINTER(MIB_IFROW * count))[0]
    hits = [r for r in rows if bytes(r.bDescr[:r.dwDescrLen]).rstrip(b"\0").decode(errors="replace") == description]
    if not hits:
        names = sorted({bytes(r.bDescr[:r.dwDescrLen]).rstrip(b"\0").decode(errors="replace") for r in rows})
        raise SystemExit(f"no adapter described as {description!r}; there are:\n  " + "\n  ".join(names))
    return max(hits, key=lambda r: r.dwInUcastPkts).dwIndex


def process_times() -> dict:
    """{pid: (image name, CPU seconds)} of every process (NtQuerySystemInformation, class 5; 64-bit layout)."""
    size = wintypes.ULONG(1 << 20)
    while True:
        buf = ctypes.create_string_buffer(size.value)
        status = ntdll.NtQuerySystemInformation(5, buf, size, ctypes.byref(size))
        if status == 0:
            break
        size = wintypes.ULONG(size.value * 2)
    out, offset, raw = {}, 0, buf.raw
    while True:
        nxt = int.from_bytes(raw[offset:offset + 4], "little")
        user = int.from_bytes(raw[offset + 40:offset + 48], "little")
        kernel = int.from_bytes(raw[offset + 48:offset + 56], "little")
        length = int.from_bytes(raw[offset + 56:offset + 58], "little")
        pointer = int.from_bytes(raw[offset + 64:offset + 72], "little")
        pid = int.from_bytes(raw[offset + 80:offset + 88], "little")
        name = ctypes.wstring_at(pointer, length // 2) if pointer and length else ("Idle" if pid == 0 else "?")
        out[pid] = (name, (user + kernel) / 1e7)
        if not nxt:
            return out
        offset += nxt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=200.0)
    ap.add_argument("--nic", default="Realtek PCIe GbE Family Controller")
    ap.add_argument("--out", default="results/udp_loss")
    a = ap.parse_args()

    row = MIB_IFROW()
    row.dwIndex = find_interface(a.nic)
    cores = ctypes.windll.kernel32.GetActiveProcessorCount(0xFFFF)
    cpu = (CPU_TIMES * cores)()

    samples = []                                         # (t, discards, received, [(busy, interrupt, dpc) seconds per core])
    procs, next_procs = [], 0.0                          # (t, process_times()) every 0.1 s
    begun = time.perf_counter()
    while (now := time.perf_counter() - begun) < a.seconds:
        if now >= next_procs:
            next_procs = now + 0.1
            procs.append((now, process_times()))
        iphlpapi.GetIfEntry(ctypes.byref(row))
        ntdll.NtQuerySystemInformation(8, ctypes.byref(cpu), ctypes.sizeof(cpu), None)
        samples.append((now, row.dwInDiscards, row.dwInUcastPkts,
                        [((c.kernel + c.user - c.idle) / 1e7, c.interrupt / 1e7, c.dpc / 1e7) for c in cpu]))
        time.sleep(max(0.0, STEP_S - ((time.perf_counter() - begun) - now)))

    events = []
    for i in range(1, len(samples)):
        lost = (samples[i][1] - samples[i - 1][1]) & 0xFFFFFFFF
        if lost > 0:
            if events and samples[i][0] - events[-1]["end_s"] < 0.5:
                events[-1]["end_s"], events[-1]["packets"] = samples[i][0], events[-1]["packets"] + lost
            else:
                events.append({"start_s": samples[i - 1][0], "end_s": samples[i][0], "packets": lost})
    gaps = [(samples[i][0] - samples[i - 1][0]) * 1e3 for i in range(1, len(samples))]
    total = (samples[-1][1] - samples[0][1]) & 0xFFFFFFFF
    received = (samples[-1][2] - samples[0][2]) & 0xFFFFFFFF
    print(f"{a.nic}: {received} packets received, {total} discarded by the card in {samples[-1][0]:.0f} s; "
          f"{len(events)} discard events")
    print(f"sample gaps: median {sorted(gaps)[len(gaps) // 2]:.1f} ms, longest {max(gaps):.0f} ms, "
          f"{sum(g > 50 for g in gaps)} longer than 50 ms")

    def window(t0, t1):
        i0 = max(1, next(i for i, s in enumerate(samples) if s[0] >= max(t0, samples[1][0])))
        i1 = max(i0, next((i for i, s in enumerate(samples) if s[0] >= t1), len(samples) - 1))
        span = samples[i1][0] - samples[i0 - 1][0]
        per_core = [tuple((samples[i1][3][c][k] - samples[i0 - 1][3][c][k]) / span for k in range(3)) for c in range(cores)]
        return per_core, max(gaps[i0 - 1:i1])

    def top(t0, t1, n=5):
        """Processes by CPU use between the process samples nearest to t0 and t1, % of one core."""
        before, after = min(procs, key=lambda q: abs(q[0] - t0)), min(procs, key=lambda q: abs(q[0] - t1))
        span = max(after[0] - before[0], 1e-3)
        used = sorted(((cpu - before[1].get(pid, (name, cpu))[1], name) for pid, (name, cpu) in after[1].items()
                       if pid != 0), reverse=True)
        return [f"{name} {100 * cpu / span:.0f}" for cpu, name in used[:n] if cpu > 0], sum(c for c, _ in used) / span

    whole, _ = window(samples[1][0], samples[-1][0])
    names, load = top(procs[0][0], procs[-1][0], 8)
    print(f"whole run, processes, % of one core: {', '.join(names)}; all processes together {100 * load:.0f} %")
    print("whole run, share of each core's time, %:")
    print("   DPC      ", " ".join(f"{100 * c[2]:5.1f}" for c in whole))
    print("   interrupt", " ".join(f"{100 * c[1]:5.1f}" for c in whole))
    print("   busy     ", " ".join(f"{100 * c[0]:5.1f}" for c in whole))
    # the 0.3 s stretches with the most DPC time on one core, whether or not packets were discarded
    worst = []
    step = max(1, int(0.3 / STEP_S))
    for i in range(step, len(samples), step):
        span = samples[i][0] - samples[i - step][0]
        share = max((samples[i][3][c][2] - samples[i - step][3][c][2]) / span for c in range(cores))
        worst.append((share, samples[i - step][0]))
    print("0.3 s stretches with the most DPC time on one core:",
          ", ".join(f"{100 * s:.0f} % at {t:.1f} s" for s, t in sorted(worst, reverse=True)[:6]))
    for e in events:
        per_core, gap = window(e["start_s"] - 0.3, e["end_s"])
        dpc = max(range(cores), key=lambda c: per_core[c][2])
        irq = max(range(cores), key=lambda c: per_core[c][1])
        e.update({"dpc_share_per_core": [round(c[2], 3) for c in per_core],
                  "interrupt_share_per_core": [round(c[1], 3) for c in per_core],
                  "busy_share_per_core": [round(c[0], 3) for c in per_core], "longest_sample_gap_ms": round(gap, 1)})
        print(f"\ndiscard at {e['start_s']:.2f}-{e['end_s']:.2f} s: {e['packets']} packets; longest sample gap {gap:.0f} ms")
        print(f"   most DPC time: core {dpc}, {100 * per_core[dpc][2]:.0f} %; most interrupt time: core {irq}, "
              f"{100 * per_core[irq][1]:.0f} %")
        print("   DPC %      ", " ".join(f"{100 * c[2]:5.0f}" for c in per_core))
        print("   interrupt %", " ".join(f"{100 * c[1]:5.0f}" for c in per_core))
        print("   busy %     ", " ".join(f"{100 * c[0]:5.0f}" for c in per_core))
        names, load = top(e["start_s"] - 0.3, e["end_s"] + 0.1)
        e["top_processes_percent_of_one_core"], e["all_processes_percent"] = names, round(100 * load)
        print(f"   processes, % of one core: {', '.join(names)}; all together {100 * load:.0f} %")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = out / f"probe_{time.strftime('%Y%m%d_%H%M%S')}.json"
    name.write_text(json.dumps({"nic": a.nic, "seconds": samples[-1][0], "received": received, "discarded": total,
                                "events": events, "longest_sample_gap_ms": max(gaps),
                                "whole_run_per_core": {"dpc": [round(c[2], 4) for c in whole],
                                                       "interrupt": [round(c[1], 4) for c in whole],
                                                       "busy": [round(c[0], 4) for c in whole]}}, indent=2))
    print(f"\nwrote {name}")


if __name__ == "__main__":
    main()
