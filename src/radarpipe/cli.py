"""Command line: radarpipe <command>.

  radarpipe check [--reset-test]
  radarpipe record --cfg configs/base_line.cfg --frames 12000
  radarpipe process recordings/<name> --pipeline vitals|pointcloud|bp-ptt|bp-morphology|...
  radarpipe export recordings/<name> --adc-csv adc.csv
  radarpipe live --cfg configs/base_line.cfg      (or --replay recordings/<name>)
  radarpipe recorder [--replay recordings/sessions/<name>] [--h10 on]  session plan + Omron readings; Polar H10 heart rate beside it
  radarpipe review [recordings/sessions/<name>]                       a session on one time axis; Omron numbers typed after it
  radarpipe datarec [--cfg configs/hpf_test/HPF_test_A.cfg] [--h10 on]    raw ADC + pictures, any cfg, no BP; Polar H10 heart rate beside it
  radarpipe h10 check | record --out <folder> | sync <recording>      Polar H10 belt alone: link and clock, its heart rate, the tables again
  radarpipe pose [--replay recordings/<name>]     3-D board, TX (red) -> reflectors -> RX (blue), where the board points; records nothing
  radarpipe bp prepare --session recordings/sessions/<name> --calib calibration/<id>.json     wavebp_sbpdbp
  radarpipe bp-list
  radarpipe bp-eval sessions.csv --algorithm bp-ptt
  radarpipe bp-fit sessions.csv --algorithm bp-ptt --subject S01 --out models/S01_bp-ptt.json

Each command is a function registered with @command; its arguments are declared next to it.
Heavy modules are imported inside the commands so `radarpipe --help` stays instant.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Callable

import numpy as np

BP_NAMES = ("bp-ptt", "bp-morphology", "bp-timing", "bp-trccbp", "bp-rfbp", "bp-dualstage", "bp-wavebp")
PIPELINE_NAMES = ("pointcloud", "vitals", *BP_NAMES)
BUILTIN_PLAN_NAMES = ("calib", "step", "rest", "handgrip", "5min", "b1")    # recorder.plan.BUILTIN_PLANS, without importing it
DEFAULT_BP_MODEL = Path("models/wavebp_erlangen_v2.pt")      # exported checkpoint, see docs/tfda/10
DEFAULT_BP_PRIOR = Path("models/bp_prior_zenodo.json")
COLORS = {"PASS": "\033[32m", "WARN": "\033[33m", "FAIL": "\033[31m"}


# ------------------------------------------------------------------ command registry
@dataclass(frozen=True)
class Command:
    name: str
    help: str
    arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], int]
    heavy: bool = False      # declaring the arguments needs a slow import: done only when this command is asked for


COMMANDS: dict[str, Command] = {}


def command(name: str, help: str, arguments: Callable[[argparse.ArgumentParser], None] = lambda p: None,
            heavy: bool = False):
    def register(run):
        COMMANDS[name] = Command(name, help, arguments, run, heavy)
        return run
    return register


# ------------------------------------------------------------------ hardware
def _check_args(p):
    p.add_argument("--reset-test", action="store_true", help="reset the radar through the 60-pin cable")


def _print_checks(results) -> int:
    """Print CheckResults; exit code 1 if any failed."""
    from radarpipe.io.diagnostics import FAIL
    for r in results:
        print(f"{COLORS[r.status]}[{r.status}]\033[0m {r.name}: {r.detail}")
        if r.hint and r.status != "PASS":
            print(f"         -> {r.hint}")
    return 1 if any(r.status == FAIL for r in results) else 0


@command("check", "check USB, radar CLI, Ethernet and DCA1000", _check_args)
def _check(args) -> int:
    from radarpipe.io.diagnostics import run_all
    return _print_checks(run_all(reset_test=args.reset_test))


def _reset_args(p):
    p.add_argument("--check", action="store_true", help="run the full connection check afterwards")
    p.add_argument("--admin", action="store_true",
                   help="if the network is Public, launch scripts/reset_admin.ps1 (UAC prompt) and continue")


@command("reset", "stop port hogs, reset DCA1000 FPGA and the radar (Admin part: scripts/reset_admin.ps1)",
         _reset_args)
def _reset(args) -> int:
    from radarpipe.io.diagnostics import run_all
    from radarpipe.io.reset import run_reset
    results = run_reset(admin=args.admin)
    if args.check:
        results += run_all()
    return _print_checks(results)


def _record_args(p):
    p.add_argument("--cfg", type=Path, required=True)
    p.add_argument("--frames", type=int, required=True)
    p.add_argument("--out", type=Path, default=Path("recordings"))
    p.add_argument("--port", default="COM4", help="radar CLI port (CP2105 Enhanced)")
    p.add_argument("--packet-delay", type=int, default=25, help="us between UDP packets")
    p.add_argument("--process", choices=PIPELINE_NAMES, help="run a pipeline right after recording")
    p.add_argument("--results", type=Path, default=Path("results"))


@command("record", "capture raw ADC through the DCA1000", _record_args)
def _record(args) -> int:
    from radarpipe.config import RadarConfig
    from radarpipe.io.capture import CaptureOptions, record
    rec = record(RadarConfig.from_file(args.cfg), args.frames, args.out,
                 CaptureOptions(cli_port=args.port, packet_delay_us=args.packet_delay))
    if args.process:
        return _run_pipeline(rec.path, args.process, args.results, None, {})
    complete = rec.meta["frames_complete"] == args.frames and rec.meta["bytes_missing"] == 0
    return 0 if complete else 2


def _calibrate_args(p):
    src = p.add_mutually_exclusive_group()
    src.add_argument("--cfg", type=Path, help="record 10 s with this radar config and calibrate on it")
    src.add_argument("--recording", type=Path, help="calibrate on an existing recording instead")
    p.add_argument("--distance", type=float, help="true distance antenna -> target surface (m): sets the range bias")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--port", default="COM4")
    p.add_argument("--out", type=Path, default=Path("recordings"))
    p.add_argument("--save", type=Path, help="where to write the calibration (default ./calibration.json)")
    p.add_argument("--clear", action="store_true", help="delete the stored calibration and exit")


@command("calibrate", "angle and range calibration from ONE target exactly on boresight", _calibrate_args)
def _calibrate(args) -> int:
    """The target (a person sitting still, chest centred on the antenna face, 0.4-1 m, or a corner
    reflector moved a little) must be the only moving thing in 0.2-2 m and exactly in front."""
    from radarpipe import calibration
    from radarpipe.bp import signal as sig
    from radarpipe.config import RadarConfig
    from radarpipe.dsp import angle, spectral
    from radarpipe.io.recording import Recording
    path = args.save or calibration.DEFAULT_PATH
    if args.clear:
        Path(path).unlink(missing_ok=True)
        print(f"removed {path}")
        return 0
    if args.recording:
        rec = Recording.load(args.recording)
    elif args.cfg is None:
        print("give --cfg (record now) or --recording (use an existing one)")
        return 2
    else:
        from radarpipe.io.capture import CaptureOptions, record
        cfg = RadarConfig.from_file(args.cfg)
        print("Sit still, chest centred on the antenna face. Recording ...")
        rec = record(cfg, int(args.seconds * cfg.frame_rate_hz), args.out, CaptureOptions(cli_port=args.port))
    cfg = rec.config
    channels = sig.virtual_channels(spectral.range_fft(rec.cube(), cfg.num_range_bins), cfg.chirps_per_loop)
    cal, report = calibration.estimate(channels[int(cfg.frame_rate_hz):], cfg, args.distance)
    print(f"Target: range {report['measured_range_m']:.3f} m, {report['snr_db']:.0f} dB above the median bin, "
          f"plane-wave coherence {report['coherence']:.2f}")
    print(f"Before calibration it read azimuth {report['azimuth_before_deg']:+.1f}, "
          f"elevation {report['elevation_before_deg']:+.1f} deg (now defined as 0, 0)")
    if report["snr_db"] < 15 or report["coherence"] < 0.8:
        print("NOT saved: the target is too weak or not a single reflector (coherence < 0.8). Sit closer / stiller.")
        return 2
    if args.distance is not None:
        print(f"Range bias {cal.range_bias_m * 100:+.1f} cm (measured - true)")
    cal = calibration.Calibration(cal.range_bias_m, cal.phase_deg, f"from {rec.path.name}, target assumed on boresight")
    cal.save(path)
    calibration.use(cal)
    weights = sig.principal_vector((channels - channels.mean(axis=0))[:, :, report["bin"]])
    az, el, _ = angle.array_direction(weights, cfg.tx_order, cfg.rx_channels)
    print(f"Saved {path}; the same data now reads azimuth {az:+.1f}, elevation {el:+.1f} deg. "
          "Delete with: radarpipe calibrate --clear")
    return 0


# ------------------------------------------------------------------ offline processing
def _process_args(p):
    p.add_argument("recording", type=Path)
    p.add_argument("--pipeline", choices=PIPELINE_NAMES, required=True)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--frame", type=int, help="frame shown in per-frame figures (default: middle)")
    p.add_argument("--range-min", type=float, help="search the chest from (m)")
    p.add_argument("--range-max", type=float, help="search the chest up to (m)")
    p.add_argument("--bp-model", type=Path, help="bp-*: model from bp-fit or a training script (.json / .pt)")


@command("process", "run a pipeline and save one figure per stage", _process_args)
def _process(args) -> int:
    if args.pipeline.startswith("bp-"):
        from radarpipe.bp.estimators import load_model
        params = {"bp_model": load_model(args.bp_model)}
        if args.range_min is not None or args.range_max is not None:
            from radarpipe.pipeline.bp import FRONT_PARAMS
            lo, hi = FRONT_PARAMS["sites"]["target"]                  # defaults live in one place
            params["sites"] = {"target": (lo if args.range_min is None else args.range_min,
                                          hi if args.range_max is None else args.range_max)}
            params["target_follow_person"] = False
    else:
        params = {k: v for k, v in (("range_min_m", args.range_min), ("range_max_m", args.range_max)) if v is not None}
    return _run_pipeline(args.recording, args.pipeline, args.results, args.frame, params)


def _run_pipeline(recording_dir: Path, pipeline: str, results_root: Path, frame: int | None, params: dict) -> int:
    from radarpipe.io.recording import Recording
    from radarpipe.pipeline import bp as bp_pipelines, stages
    from radarpipe.pipeline.stage import run_pipeline

    rec = Recording.load(recording_dir)
    out_dir = Path(results_root) / rec.path.name / pipeline
    print(f"{rec.path.name}: {rec.config.summary()}, {rec.num_frames} frames")
    if pipeline in bp_pipelines.ALGORITHMS:
        alg = bp_pipelines.ALGORITHMS[pipeline]
        if rec.config.frame_rate_hz < alg.min_fs_hz:
            print(f"{pipeline} needs >= {alg.min_fs_hz:.0f} Hz slow time ({alg.papers}); this recording has "
                  f"{rec.config.frame_rate_hz:.0f} Hz. Record with configs/base_line.cfg.")
            return 2
        ctx = run_pipeline(alg.stages, bp_pipelines.initial_context(rec, pipeline, params, frame), out_dir)
    else:
        ctx = run_pipeline(stages.PIPELINES[pipeline], stages.initial_context(rec, params, frame), out_dir)
    OUTPUT_WRITERS.get(pipeline if not pipeline.startswith("bp-") else "bp", lambda c, o: None)(ctx, out_dir)
    print(f"Figures and summary: {out_dir}")
    return 0


def _write_vitals(ctx: dict, out_dir: Path) -> None:
    table = np.column_stack([ctx["time_s"], ctx["displacement_mm"], ctx["breath_mm"], ctx["heart_mm"]])
    np.savetxt(out_dir / "vitals.csv", table, fmt="%.5f", delimiter=",",
               header="time_s,displacement_mm,breath_mm,heart_mm", comments="")
    print(f"Breathing {ctx['breath'].bpm:.1f}/min (confidence {ctx['breath'].confidence:.2f}), "
          f"heart {ctx['heart'].bpm:.1f}/min (confidence {ctx['heart'].confidence:.2f}), "
          f"target at {ctx['chest_range_m']:.2f} m")


def _write_points(ctx: dict, out_dir: Path) -> None:
    pts = ctx["points"]
    np.savetxt(out_dir / "points.csv", np.column_stack([pts[k] for k in pts.dtype.names]),
               fmt=["%d"] + ["%.4f"] * 5, delimiter=",", header=",".join(pts.dtype.names), comments="")
    print(f"{len(pts)} points over {len(np.unique(pts['frame']))} frames")


def _write_bp(ctx: dict, out_dir: Path) -> None:
    from radarpipe.pipeline.bp import for_site
    for name, decision in ctx.get("site_types", {}).items():
        fits = ", ".join(a.name for a in for_site(decision.kind)) if decision.kind != "unknown" else "-"
        print(f"Site '{name}': {decision.explain()}\n  algorithms for this site: {fits}")
    feats = ctx.get("bp_features", {})
    print("Features: " + ", ".join(f"{k}={v:.4g}" for k, v in feats.items()))
    if ctx.get("site_warning"):
        print(f"WARNING: {ctx['site_warning']}")
    if ctx.get("bp"):
        print(f"BP: SBP {ctx['bp']['sbp']:.0f} / DBP {ctx['bp']['dbp']:.0f} mmHg  [{ctx['bp']['label']}]")
    else:
        print("No BP value: no model given (--bp-model). Record cuff readings and run bp-fit.")


OUTPUT_WRITERS = {"vitals": _write_vitals, "pointcloud": _write_points, "bp": _write_bp}


def _export_args(p):
    p.add_argument("recording", type=Path)
    p.add_argument("--adc-csv", type=Path, required=True)


@command("export", "export decoded ADC samples to CSV", _export_args)
def _export(args) -> int:
    from radarpipe.io.recording import Recording
    rec = Recording.load(args.recording)
    adc, cfg = rec.cube(), rec.config
    idx = np.indices(adc.shape).reshape(4, -1)
    tx = np.array(cfg.tx_per_chirp)[idx[1] % cfg.chirps_per_loop]
    rx = np.array(cfg.rx_channels)[idx[2]]
    table = np.column_stack([idx[0], idx[1], tx, rx, idx[3],
                             adc.real.ravel().astype(np.int32), adc.imag.ravel().astype(np.int32)])
    np.savetxt(args.adc_csv, table, fmt="%d", delimiter=",", header="frame,chirp,tx,rx,sample,i,q", comments="")
    print(f"Wrote {len(table):,} ADC samples to {args.adc_csv}")
    return 0


# ------------------------------------------------------------------ live
def _live_args(p):
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--cfg", type=Path, help="radar config (e.g. configs/base_line.cfg)")
    src.add_argument("--replay", type=Path, help="replay a recording instead of the radar")
    p.add_argument("--speed", type=float, default=1.0, help="replay speed factor")
    p.add_argument("--port", default="COM4")
    p.add_argument("--packet-delay", type=int, default=25)
    p.add_argument("--save", action="store_true", help="also save the live stream as a recording")
    p.add_argument("--out", type=Path, default=Path("recordings"))
    p.add_argument("--no-check", action="store_true", help="skip the device check before starting the radar")
    p.add_argument("--subject", help="subject CODE for the audit log (never a name)")
    p.add_argument("--audit-dir", type=Path, default=Path("logs"), help="where the tamper-evident audit log goes")
    p.add_argument("--no-audit", action="store_true", help="do not write an audit log (bench tests only)")
    p.add_argument("--range-min", type=float, default=0.05, help="closest tracked distance (m)")
    p.add_argument("--range-max", type=float, default=4.0)
    p.add_argument("--snr-db", type=float, default=8.0, help="motion power above the median bin to count as a point")
    p.add_argument("--room", default="-1.5,1.5,0,2.5,-1,1.2", help="room box x0,x1,y0,y1,z0,z1 (m, radar at origin)")
    p.add_argument("--bp-algorithm", choices=BP_NAMES, help="BP pipeline run every 5 s (default bp-wavebp)")
    p.add_argument("--bp-model", type=Path, help=f"BP model; default {DEFAULT_BP_MODEL} if it exists")
    p.add_argument("--cuff", help="one cuff reading taken now, e.g. 120/80: 1-point calibration of the BP model")
    p.add_argument("--level", choices=("model", "prior"), default="model",
                   help="where the BP LEVEL comes from when there is no --cuff: 'model' (default) shows the "
                        "model's own output, nothing added; 'prior' replaces the level by a population prior "
                        "(not a measurement)")
    p.add_argument("--profile", help="with --level prior: age,sex,height_cm,weight_kg (e.g. 30,m,170,65)")
    p.add_argument("--bp-prior", type=Path, default=DEFAULT_BP_PRIOR, help="prior model (scripts/train_bp_prior.py)")
    p.add_argument("--headless", action="store_true", help="print once per second instead of a window")
    p.add_argument("--duration", type=float, default=30.0, help="headless / snapshot run time (s)")
    p.add_argument("--snapshot", type=Path, help="save a window screenshot after --duration and exit")


def _parse_cuff(text: str | None) -> tuple[float, float] | None:
    """'120/80' -> (120.0, 80.0); anything else is a usage error."""
    if not text:
        return None
    parts = text.split("/")
    if len(parts) != 2:
        raise SystemExit("--cuff needs SBP/DBP, e.g. 125/80")
    sbp, dbp = float(parts[0]), float(parts[1])
    if not 60 <= dbp < sbp <= 260:
        raise SystemExit(f"--cuff {text}: expected SBP > DBP in mmHg, e.g. 125/80")
    return sbp, dbp


@command("live", "real-time 3-D view: person, breathing, heart rate, blood pressure", _live_args)
def _live(args) -> int:
    from radarpipe.bp.estimators import load_model
    from radarpipe.config import RadarConfig
    from radarpipe.io.recording import Recording
    from radarpipe.live.engine import LiveEngine, LiveParams
    from radarpipe.live.tracking import TrackingParams
    from radarpipe.live.stream import LiveOptions, RadarSource, ReplaySource

    if args.bp_model is None and args.bp_algorithm in (None, "bp-wavebp") and DEFAULT_BP_MODEL.exists():
        args.bp_model, args.bp_algorithm = DEFAULT_BP_MODEL, "bp-wavebp"       # the default model is a WaveBP one
        print(f"BP: {DEFAULT_BP_MODEL} (bp-wavebp, population model)")
    from radarpipe import audit, integrity, labeling
    print(f"{labeling.identification()} | {labeling.SHORT_NOTICE}")
    model_id = None
    if args.bp_model is not None:
        verdict = integrity.verify(args.bp_model)
        print(verdict.describe(str(args.bp_model)))
        if not verdict.usable:
            print("Refusing to use a model that differs from its registered version. Re-register it "
                  "(radarpipe model-register) only if the change was intended and reviewed.")
            return 3
        model_id = {"file": str(args.bp_model), "sha256": verdict.sha256, "integrity": verdict.status}
    bp_model = load_model(args.bp_model)
    if bp_model and not args.bp_algorithm:
        print("--bp-model needs --bp-algorithm (the algorithm the model was fitted for)")
        return 2
    if not args.replay and not args.no_check:
        # a live view without a working device only shows an empty or frozen room: refuse instead
        from radarpipe.io.diagnostics import run_all
        print("Checking the device (USB, radar CLI, Ethernet, DCA1000) ...")
        if _print_checks(run_all()):
            print("Device not ready: fix the FAIL items above (try: python -m radarpipe reset --check). "
                  "Nothing was started.")
            return 1
    source = (ReplaySource(Recording.load(args.replay), speed=args.speed, loop=not args.headless) if args.replay
              else RadarSource(RadarConfig.from_file(args.cfg),
                               LiveOptions(cli_port=args.port, packet_delay_us=args.packet_delay,
                                           save_root=args.out if args.save else None)))
    cuff = _parse_cuff(args.cuff)
    tracking = TrackingParams(range_min_m=args.range_min, range_max_m=args.range_max, floor_db=args.snr_db)
    profile = bp_prior = None
    if args.profile and args.level != "prior":
        print("--profile only has an effect with --level prior")
        return 2
    if cuff is not None:
        print("BP level: cuff reading (1-point calibration)")
    elif args.level == "prior":
        import json
        from radarpipe.bp.prior import Profile, describe
        if not args.bp_prior.exists():
            print(f"--level prior needs {args.bp_prior}: run scripts/train_bp_prior.py")
            return 2
        profile = Profile.parse(args.profile) if args.profile else None
        bp_prior = json.loads(args.bp_prior.read_text(encoding="utf-8"))
        print(f"BP level: {describe(bp_prior, profile)}")
    else:
        print("BP level: the model's own output, nothing added")
    from radarpipe import __version__, calibration
    log = None if args.no_audit else audit.AuditLog(audit.default_path(args.audit_dir))
    engine = LiveEngine(source, LiveParams(tracking=tracking), args.bp_algorithm, bp_model, cuff,
                        profile=profile, bp_prior=bp_prior, audit=log)
    if log is not None:
        log.write("session_start", software=__version__, regulatory_status=labeling.REGULATORY_STATUS,
                  source=source.label, subject=args.subject, config=str(args.cfg or args.replay),
                  bp_algorithm=args.bp_algorithm, model=model_id, bp_level="cuff" if cuff else args.level,
                  cuff=cuff, calibration=not calibration.active().identity)
    try:
        source.start()
    except Exception as exc:                          # serial / UDP / boot errors from the radar
        print(f"Could not start the {'replay' if args.replay else 'radar'}: {exc}\n"
              "Check the device with: python -m radarpipe check")
        source.stop()
        if log is not None:
            log.write("session_end", outcome="start_failed", error=str(exc))
        return 1
    engine.start()
    try:
        if args.headless:
            return _print_live(engine, source, args.duration, bool(args.replay))
        from radarpipe.live.viewer import run
        room = tuple(float(v) for v in args.room.split(","))
        return run(engine, source, args.snapshot, args.duration if args.snapshot else None, room)
    finally:
        engine.stop()
        source.stop()
        if log is not None:
            log.write("session_end", outcome="ok", frames=engine.count, stream=getattr(source, "stats", None))


def _print_live(engine, source, duration_s: float, replay: bool) -> int:
    import time
    end = time.monotonic() + duration_s
    while time.monotonic() < end and not (replay and source.finished and source.queue.empty()):
        time.sleep(1.0)
        s = engine.snapshot()
        if s.no_data_s is not None:
            print(f"t={s.time_s:5.1f}s NO DATA for {s.no_data_s:.0f} s: radar / DCA1000 unplugged, off or "
                  "stopped (check: python -m radarpipe check)")
            continue
        who = (f"{len(s.people)} people, #{s.person.id} {s.person.state} nearest {s.person.nearest_m:.2f} m "
               f"(centre {s.person.range_m:.2f} m), "
               f"az {s.person.azimuth_deg:+.0f}, {s.person.side}, movement {s.person.motion_level} "
               f"{s.person.motion_mm_s:.0f} mm/s") if s.person else "empty"
        who += ", NEAR RADAR" if s.near_radar else ""
        who += f", sees {s.site.kind} {s.site.confidence:.0%}" if s.site else ""
        vit = f", breath {s.breath_bpm:.0f}/min, heart {s.heart_bpm:.0f}/min" if s.breath_bpm else ""
        bp = f", BP (experimental) {s.bp['sbp']:.0f}/{s.bp['dbp']:.0f}" if s.bp else ""
        if s.data_loss > engine.p.max_data_loss:
            bp += f"  DATA LOSS {s.data_loss:.0%}: vital signs and BP withheld"
        print(f"t={s.time_s:5.1f}s {s.fps:4.0f} fps {len(s.points):2d} points  {who}{vit}{bp}")
    return 0


# ------------------------------------------------------------------ blood pressure
@command("bp-list", "list the blood-pressure algorithms")
def _bp_list(args) -> int:
    from radarpipe.pipeline.bp import ALGORITHMS
    for a in sorted(ALGORITHMS.values(), key=lambda a: (a.site, a.name)):
        inputs = ", ".join(a.features) if a.kind == "regression" else f"network {a.arch}"
        print(f"{a.name:<14} {a.site:<6} >= {a.min_fs_hz:>3.0f} Hz  {a.title}")
        print(f"{'':<32}{a.papers}; model input: {inputs}")
    return 0


def _bp_common_args(p, fit: bool = False):
    p.add_argument("sessions", type=Path, help="CSV: recording,subject,sbp,dbp,role[,condition]")
    p.add_argument("--algorithm", choices=BP_NAMES, required=True)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--features", help="regression inputs, e.g. ptt_s:inverse_square,hr_bpm")
    p.add_argument("--alpha", type=float, default=1.0, help="ridge penalty on the slopes")
    p.add_argument("--refine-slopes", action="store_true",
                   help="also fit slopes per subject (needs >= 2 calibration readings)")
    p.add_argument("--epochs", type=int, default=50, help="networks only")
    p.add_argument("--lr", type=float, default=1e-3, help="networks only")
    p.add_argument("--batch", type=int, default=32, help="networks only")
    if fit:
        p.add_argument("--subject", required=True)
        p.add_argument("--out", type=Path, required=True)


def _parse_features(text: str | None) -> tuple[list[str] | None, list[str] | None]:
    """'ptt_s:inverse_square,hr_bpm' -> (['ptt_s', 'hr_bpm'], ['inverse_square', 'identity'])."""
    if not text:
        return None, None
    pairs = [item.strip().partition(":") for item in text.split(",")]
    return [n for n, _, _ in pairs], [t or "identity" for _, _, t in pairs]


def _net_config(args):
    from radarpipe.bp.nets import TrainConfig
    return TrainConfig(epochs=args.epochs, lr=args.lr, batch=args.batch)


@command("bp-eval", "leave-one-subject-out evaluation with baselines", _bp_common_args)
def _bp_eval(args) -> int:
    from radarpipe.bp import workflow
    from radarpipe.pipeline.bp import ALGORITHMS
    from radarpipe.viz.bp_plots import evaluation
    rows = workflow.extract(workflow.read_sessions(args.sessions), args.algorithm, args.results)
    names, transforms = _parse_features(args.features)
    net = ALGORITHMS[args.algorithm].kind == "net"
    report, pred = workflow.evaluate(rows, args.algorithm, names, transforms, args.alpha, args.refine_slopes,
                                     _net_config(args) if net else None)
    out = Path(args.results) / "evaluation" / args.algorithm
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    methods = [m for m in pred if m != "reference"]
    header = ["reference_sbp", "reference_dbp"] + [f"{m} {t}" for m in methods for t in ("sbp", "dbp")]
    table = np.column_stack([pred["reference"]["sbp"], pred["reference"]["dbp"]] +
                            [pred[m][t] for m in methods for t in ("sbp", "dbp")])
    np.savetxt(out / "predictions.csv", table, fmt="%.2f", delimiter=",", header=",".join(header), comments="")
    import matplotlib
    matplotlib.use("Agg")
    fig = evaluation(pred, pred["reference"], methods, f"{args.algorithm}: leave-one-subject-out, "
                     f"{report['subjects']} subjects, {report['test_pairs']} test readings")
    fig.savefig(out / "evaluation.png", dpi=150, facecolor=fig.get_facecolor())
    print(f"{'method':<46} {'SBP ME+-SD':>13} {'MAE':>5} {'DBP ME+-SD':>13} {'MAE':>5}")
    for name, m in report["methods"].items():
        s, d = m["sbp"], m["dbp"]
        if "me" in s and "me" in d:
            print(f"{name:<46} {s['me']:+6.1f}+-{s['sd']:<5.1f} {s['mae']:5.1f} "
                  f"{d['me']:+6.1f}+-{d['sd']:<5.1f} {d['mae']:5.1f}")
        else:
            print(f"{name:<46} (no estimate)")
    print(report["note"])
    print(f"Report, predictions and figure: {out}")
    return 0


@command("bp-fit", "fit a subject-calibrated BP model", lambda p: _bp_common_args(p, fit=True))
def _bp_fit(args) -> int:
    from radarpipe.bp import workflow
    from radarpipe.pipeline.bp import ALGORITHMS
    alg = ALGORITHMS[args.algorithm]
    if alg.arch == "wavebp":
        print("WaveBP trains on continuous BP waveforms, not cuff readings: use scripts/train_wavebp.py")
        return 2
    rows = workflow.extract(workflow.read_sessions(args.sessions), args.algorithm, args.results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if alg.kind == "regression":
        names, transforms = _parse_features(args.features)
        model = workflow.fit_subject(rows, args.subject, names or list(alg.features),
                                     transforms or list(alg.transforms), args.alpha, args.refine_slopes)
        args.out.write_text(json.dumps(model, indent=2, default=float), encoding="utf-8")
    else:
        import torch
        bundle = workflow.train_net([r for r in rows if r["subject"] != args.subject], alg.arch, _net_config(args))
        cal = [r for r in rows if r["subject"] == args.subject and r["role"] == "cal"]
        est = workflow.recording_estimates(bundle, cal)
        ok = np.all(np.isfinite(est), axis=1)
        offset = {t: float(np.mean([r[t] for r, k in zip(cal, ok) if k] - est[ok, j])) if ok.any() else 0.0
                  for j, t in enumerate(("sbp", "dbp"))}
        torch.save({"kind": "net", "subject": args.subject, "bundle": bundle, "offset": offset}, args.out)
    print(f"Model for {args.subject} saved to {args.out}")
    return 0


# ------------------------------------------------------------------ integrity and audit
def _model_register_args(p):
    p.add_argument("model", type=Path)
    p.add_argument("--note", default="", help="what this model is (training data, evaluation)")


@command("model-register", "record a model's SHA-256 as the released version (models/manifest.json)",
         _model_register_args)
def _model_register(args) -> int:
    from radarpipe import integrity
    verdict = integrity.register(args.model, args.note)
    print(f"registered {args.model.name}: sha256 {verdict.sha256}")
    return 0


@command("audit-verify", "check that an audit log has not been altered",
         lambda p: p.add_argument("log", type=Path))
def _audit_verify(args) -> int:
    from radarpipe import audit
    intact, _, message = audit.verify(args.log)
    print(f"{args.log}: {message}")
    return 0 if intact else 1


# ------------------------------------------------------------------ regulatory
def _dossier_args(p):
    p.add_argument("--out", type=Path, default=Path("docs/tfda"))
    p.add_argument("--no-tests", action="store_true", help="regenerate without running the test suite")


@command("dossier", "regenerate the TFDA software dossier documents that follow the code", _dossier_args)
def _dossier(args) -> int:
    from radarpipe.regulatory import dossier
    outcome = dossier.generate(args.out, run=not args.no_tests)
    if outcome is not None:
        bad = [t for t, r in outcome.items() if r in ("FAIL", "ERROR")]
        print(f"{len(outcome) - len(bad)} of {len(outcome)} tests passed")
        for t in bad:
            print(f"  {outcome[t]}: {t}")
        if bad:
            return 1
    print(f"wrote hazard analysis, SRS, traceability, verification results and SBOM to {args.out}")
    return 0


def _bench_args(p):
    p.add_argument("sheet", type=Path, help="CSV: recording,present,true_range_m,true_azimuth_deg,true_movement,"
                                            "ref_heart_bpm,ref_breath_bpm")
    p.add_argument("--out", type=Path, help="write the report (markdown) here")


@command("bench", "score recordings of the real device against operator-measured truth", _bench_args)
def _bench(args) -> int:
    from radarpipe.regulatory import bench
    checks = bench.run(args.sheet)
    text = bench.report(checks)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if checks and all(c.passed for c in checks) else 1


def _collect_args(p):
    p.add_argument("--subject", required=True, help="subject CODE such as S012 (never a name)")
    p.add_argument("--role", choices=("cal", "test"), default="test")
    p.add_argument("--condition", choices=("rest", "exercise", "recovery", "other"), default="rest")
    p.add_argument("--seconds", type=float, default=60.0, help="length of the radar recording")
    p.add_argument("--sheet", type=Path, default=Path("recordings/session.csv"))
    p.add_argument("--before", help="reference reading before the recording, SBP/DBP (asked when omitted)")
    p.add_argument("--after", help="reference reading after the recording, SBP/DBP (asked when omitted)")
    p.add_argument("--device", default="", help="reference device, e.g. 'Omron HEM-7156'")
    p.add_argument("--bp-model", type=Path, default=DEFAULT_BP_MODEL,
                   help="model whose own estimate (no reference used) is stored beside the reference")
    p.add_argument("--bp-algorithm", default="bp-wavebp", help="algorithm the model belongs to")
    p.add_argument("--exercise-stop", help="clock time HH:MM[:SS] today at which the exercise stopped "
                                           "(recovery: the sheet then holds the minutes after it)")
    p.add_argument("--cfg", type=Path, default=Path("configs/base_line.cfg"))
    p.add_argument("--out", type=Path, default=Path("recordings"))
    p.add_argument("--port", default="COM4")
    p.add_argument("--packet-delay", type=int, default=25)
    p.add_argument("--no-check", action="store_true", help="skip the device check")
    p.add_argument("--audit-dir", type=Path, default=Path("logs"))


def _model_estimate(rec, model_path: Path | None, algorithm: str) -> dict | None:
    """What the BP model says for a recording on its own: the same stages as `process`, no
    reference reading, no calibration. None when there is no model or no usable window."""
    if model_path is None or not Path(model_path).exists():
        return None
    from radarpipe.bp.estimators import load_model
    from radarpipe.pipeline import bp as bp_pipelines
    from radarpipe.pipeline.stage import run_pipeline
    try:
        ctx = run_pipeline(bp_pipelines.ALGORITHMS[algorithm].stages, bp_pipelines.initial_context(
            rec, algorithm, {"bp_model": load_model(model_path)}, None), None, log=lambda _: None)
    except Exception as exc:
        print(f"BP model failed on this recording: {exc!r}")
        return None
    bp = ctx.get("bp")
    return {"model": Path(model_path).name, "sbp": float(bp["sbp"]), "dbp": float(bp["dbp"])} if bp else None


def _bp_error_args(p):
    p.add_argument("sheet", type=Path, nargs="?", default=Path("recordings/session.csv"))


@command("bp-error", "error of the BP model on the paired measurements of a session sheet", _bp_error_args)
def _bp_error(args) -> int:
    from radarpipe.bp import session
    result = session.model_error(args.sheet)
    print(f"{args.sheet}: {result['pairs']} accepted pairs with a model estimate, {result['subjects']} subjects")
    for target in ("sbp", "dbp"):
        if target not in result:
            return 1
        r = result[target]
        print(f"  {target.upper()}: error {r['mean_error']:+.1f} +- {r['sd']:.1f} mmHg, mean absolute error {r['mae']:.1f} "
              f"(always saying the mean reference: {r['mae_constant']:.1f}); reference {r['reference_range'][0]:.0f}-"
              f"{r['reference_range'][1]:.0f}, model {r['estimate_range'][0]:.0f}-{r['estimate_range'][1]:.0f} mmHg")
    return 0


def _ask_reading(given: str | None, prompt: str):
    from datetime import datetime
    from radarpipe.bp import session
    while True:
        try:
            reading = session.parse_reading(given if given else input(prompt))
            return session.Reading(reading.sbp, reading.dbp, datetime.now(), reading.pr)
        except ValueError as exc:
            if given:
                raise SystemExit(str(exc)) from None
            print(f"  {exc}")


@command("collect", "one paired measurement: cuff reading, radar recording, cuff reading -> session sheet",
         _collect_args)
def _collect(args) -> int:
    """Protocol of docs/tfda/16_measurement_setup.md. Exit code 0 = pair accepted, 3 = rejected."""
    from datetime import datetime
    from radarpipe import audit
    from radarpipe.bp import session
    from radarpipe.config import RadarConfig
    from radarpipe.io.capture import CaptureOptions, record
    from radarpipe.live import offline
    stop = None
    try:
        session.check_subject(args.subject)
        if args.exercise_stop:
            stop = datetime.combine(datetime.now().date(), datetime.strptime(
                args.exercise_stop, "%H:%M:%S" if args.exercise_stop.count(":") == 2 else "%H:%M").time())
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if not args.no_check:
        from radarpipe.io.diagnostics import run_all
        if _print_checks(run_all()):
            print("Device check failed: nothing was recorded.")
            return 1
    config = RadarConfig.from_file(args.cfg)
    frames = int(round(args.seconds * config.frame_rate_hz))
    if args.condition == "rest":
        print("1. Subject seated, back supported, feet flat, cuff at heart level, 5 min rest. Take the cuff reading.")
    else:
        print("1. Subject seated again on the marked position, cuff at heart level. Take the cuff reading now.")
    before = _ask_reading(args.before, "   reading before (SBP/DBP/PR, e.g. 128/82/71): ")
    print(f"2. Recording {args.seconds:.0f} s: sit still, do not talk, do NOT inflate the cuff ...")
    started = datetime.now()
    rec = record(config, frames, args.out, CaptureOptions(cli_port=args.port, packet_delay_us=args.packet_delay))
    mid = started + (datetime.now() - started) / 2
    complete = rec.meta["frames_complete"] == frames and rec.meta["bytes_missing"] == 0
    summary = offline.summarise(rec)
    print("3. Take the cuff reading again now.")
    after = _ask_reading(args.after, "   reading after (SBP/DBP/PR): ")
    entry = session.row(rec.path.name, args.subject, args.role, args.condition, before, after, summary,
                        complete, args.device, mid, stop, _model_estimate(rec, args.bp_model, args.bp_algorithm))
    session.append(args.sheet, entry)
    audit.AuditLog(audit.default_path(args.audit_dir)).write("paired_measurement", **{
        k: entry[k] for k in ("recording", "subject", "role", "condition", "accepted", "reason", "sbp", "dbp")})
    done = session.progress(args.sheet)
    if entry["accepted"] == "yes":
        print(f"ACCEPTED: {rec.path.name}, reference {entry['sbp']}/{entry['dbp']} mmHg ({entry['label']}, "
              f"readings {entry['sbp_spread']}/{entry['dbp_spread']} apart), "
              f"distance {entry['range_m']} m, movement {entry['motion_level']}")
    else:
        print(f"REJECTED ({entry['reason']}): kept in the sheet as excluded, repeat the measurement")
    if entry["hr_minus_pr"]:
        print(f"HEART RATE: radar {entry['heart_bpm']} /min, monitor {entry['pr']} /min "
              f"(radar - monitor {entry['hr_minus_pr']} /min)")
    if entry["model_sbp"]:
        print(f"MODEL alone (radar only, no reference used): {entry['model_sbp']}/{entry['model_dbp']} mmHg -> "
              f"error {entry['error_sbp']}/{entry['error_dbp']} mmHg against the reference")
    else:
        print("MODEL: no estimate for this recording (no model file, or no usable window)")
    print(f"Session sheet {args.sheet}: {done['accepted']} accepted pairs of {done['subjects']} subjects, "
          f"{done['rejected']} rejected; by condition {done['by_condition']}")
    return 0 if entry["accepted"] == "yes" else 3


def _bp_validate_args(p):
    p.add_argument("pairs", type=Path, help="CSV, one row per paired determination: subject,sex,sbp_ref,dbp_ref,"
                                            "sbp_test,dbp_test")


@command("bp-validate", "ISO 81060-2: check the clinical data set, then criteria 1 and 2", _bp_validate_args)
def _bp_validate(args) -> int:
    import csv
    from radarpipe.bp import clinical, evaluate as ev
    with args.pairs.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    subjects = [r["subject"] for r in rows]
    column = lambda k: np.array([float(r[k]) for r in rows])
    findings = clinical.check_iso_81060_2(subjects, [r["sex"] for r in rows], column("sbp_ref"), column("dbp_ref"))
    print("ISO 81060-2 population requirements:")
    print(clinical.report(findings))
    fit = all(f.passed for f in findings)
    ok = True
    for t in ("sbp", "dbp"):
        m = ev.metrics(column(f"{t}_test"), column(f"{t}_ref"), np.array(subjects), t)
        c2 = m["iso_criterion2"]
        print(f"{t.upper()}: criterion 1 mean {m['me']:+.2f} (limit +-5), SD {m['sd']:.2f} (limit 8): "
              f"{'pass' if m['aami_criterion1'] else 'FAIL'}; criterion 2 SD of subject means {c2['sd']:.2f} "
              f"(limit {c2['sd_max']:.2f}): {'pass' if c2['pass'] else 'FAIL'}")
        ok &= m["aami_criterion1"] and c2["pass"]
    if not fit:
        print("RESULT: not an ISO 81060-2 result (the data set does not meet the protocol); the numbers above are "
              "feasibility figures only.")
        return 2
    print(f"RESULT: {'PASS' if ok else 'FAIL'} (ISO 81060-2 criteria 1 and 2)")
    return 0 if ok else 1


def _recorder_args(p):
    p.add_argument("--cfg", type=Path, default=Path("configs/IWR6843AOP_BP_RawADC_v2_candidate.cfg"),
                   help="radar config. Default: configs/IWR6843AOP_BP_RawADC_v2_candidate.cfg, raw-ADC configuration v2 "
                        "(config_sha256 fa96862d..., the default since 2026-10-14); configs/wave_bp.cfg is the WaveBP "
                        "configuration (the default until then), configs/base_line.cfg the baseline")
    p.add_argument("--settings", type=Path, default=Path("recorder_settings.json"),
                   help="settings file with the radar configurations (config_sha256) a session may be recorded "
                        "with; a cfg that is not listed, or no readable file, and nothing is recorded")
    p.add_argument("--phase-calib", type=Path,
                   help="phase-calibration file the session names in meta.json (made by `radarpipe bp calibrate`); "
                        "default: the newest file in calibration/ measured with the radar configuration of --cfg. "
                        "A file of another configuration stops the start")
    p.add_argument("--no-live-qc", action="store_true",
                   help="do not check the frames of every radar step right after it (no qc_segments.csv)")
    p.add_argument("--out", type=Path, help="where session folders go (default: the folder chosen last time in the "
                                            "window, else recordings/sessions); changeable on the set-up page")
    p.add_argument("--plan", type=Path, help="plan.csv (step,name,type,duration_s,prompt); default: built-in plans")
    p.add_argument("--subject", default="S001", help="who is measured (a code is better than a name); editable "
                                                     "in the window")
    p.add_argument("--omron", default="HEM-7157T", help="Omron model written to session.json; editable in the window")
    p.add_argument("--folder", default="{date}_{subject}_lan{n}",
                   help="template of the session folder name: {date} {time} {subject} {n} (= run number, counts up)")
    p.add_argument("--lang", choices=("en", "vi"), default="en", help="language of prompts and buttons")
    p.add_argument("--port", default="COM4")
    p.add_argument("--packet-delay", type=int, default=25)
    p.add_argument("--no-check", action="store_true", help="skip the device check before starting the radar")
    p.add_argument("--no-sound", action="store_true")
    p.add_argument("--replay", type=Path, help="open a recorded session for review instead of recording")
    p.add_argument("--distance-cm", type=float, nargs=2, default=(40.0, 50.0), metavar=("MIN", "MAX"),
                   help="set-up check: radar-to-chest distance that is accepted")
    p.add_argument("--angle-deg", type=float, default=3.0,
                   help="set-up check: how far from straight ahead the chest may be, sideways and up / down")
    p.add_argument("--no-position", action="store_true", help="built-in plans without the set-up check")
    p.add_argument("--h10", choices=("on", "off", "last"), default="last",
                   help="Polar H10 belt (its heart rate, not the radar's): connect it when the window opens; its packets go "
                        "to <session>/h10: on, off, or as it was when the window was closed (default)")
    p.add_argument("--builtin", choices=BUILTIN_PLAN_NAMES, help="built-in plan offered first (5min: Omron, 5 minutes "
                                                                 "of radar, Omron; b1: 9 radar positions in random order, "
                                                                 "Omron and 4 minutes of radar at each, a last Omron)")
    p.add_argument("--operator", default="", help="who collects the data (default: the last one typed); editable in the window")
    p.add_argument("--omron-now", action="store_true",
                   help="type the Omron numbers at the second Space, as before 2026-10-29 (default: on paper, typed after "
                        "the session; the radar step after a reading then starts by itself 5 s after the second Space)")


@command("recorder", "run a measurement-session plan: background radar recording, Omron readings, pipeline explorer",
         _recorder_args)
def _recorder(args) -> int:
    """Radar BP Recorder (radarpipe.recorder). It never estimates or shows blood pressure."""
    from radarpipe import labeling
    print(f"{labeling.identification()} | {labeling.SHORT_NOTICE}")
    from radarpipe.recorder.process import GATE_M
    (lo, hi), (near, far) = sorted(args.distance_cm), (100 * GATE_M[0], 100 * GATE_M[1])
    if not (near <= lo and lo + 2 <= hi <= far and 0.5 <= abs(args.angle_deg) <= 90):      # also catches nan
        print(f"--distance-cm needs two distances in centimetres, at least 2 cm apart, inside the {near:g}-{far:g} cm "
              "where a chest is looked for; --angle-deg an angle from 0.5 to 90 degrees")
        return 2
    from radarpipe.recorder.app import run
    return run(args)


def _review_args(p):
    p.add_argument("session", type=Path, nargs="?", help="session folder to open first (default: the newest)")
    p.add_argument("--out", type=Path, default=Path("recordings/sessions"), help="folder of the sessions listed")
    p.add_argument("--lang", choices=("en", "vi"), default="en", help="language of the texts")


@command("review", "review recorded sessions: radar, Polar H10 and Omron on one time axis; type the Omron numbers",
         _review_args)
def _review(args) -> int:
    """radarpipe.recorder.review. It shows no blood pressure but the Omron's."""
    from radarpipe.recorder.review import run
    return run(args)


def _datarec_args(p):
    p.add_argument("--cfg", type=Path, default=Path("configs/IWR6843AOP_BP_RawADC_v2_candidate.cfg"),      # v2, since 2026-10-14
                   help="radar config shown first; any .cfg file can be chosen in the window")
    p.add_argument("--out", type=Path, default=Path("recordings/datarec"), help="where recording folders go")
    p.add_argument("--port", default="COM4")
    p.add_argument("--packet-delay", type=int, default=25)
    p.add_argument("--range-min-cm", type=float, default=45.0, help="alignment: nearest chest distance shown green")
    p.add_argument("--range-max-cm", type=float, default=50.0, help="alignment: farthest chest distance shown green")
    p.add_argument("--tol-deg", type=float, default=3.0, help="alignment: azimuth and elevation each within +- this count as square")
    p.add_argument("--seconds", type=int, default=60, help="recording length; 0 = until Stop")
    p.add_argument("--note", default="", help="added to the folder name")
    p.add_argument("--person", default="", help="name of the person recorded, put in front of the folder name (default: the last one typed)")
    p.add_argument("--autostart", action="store_true", help="press Start when the window opens")
    p.add_argument("--close-when-done", action="store_true", help="close the window after the recording is saved")
    p.add_argument("--h10", choices=("on", "off", "last"), default="last",
                   help="Polar H10 belt: connect it when the window opens, so that its heart rate packets go into "
                        "<recording>/h10 of every recording: on, off, or as it was when the window was closed (default); "
                        "the button 'Connect + check H10' does the same at any time")


@command("datarec", "Data Recorder: raw ADC to disk with a few pictures, any cfg, for trying radar configurations (no BP)",
         _datarec_args)
def _datarec(args) -> int:
    """radarpipe.datarec. It shows no vital signs and no blood pressure."""
    from radarpipe.datarec.app import run
    return run(args)


def _cfgverify_args(p):
    p.add_argument("--cfg", type=Path, help="radar config shown first; any .cfg file can be chosen in the window")
    p.add_argument("--port", default="COM4", help="CLI UART (CP2105 Enhanced COM Port)")
    p.add_argument("--data-port", default="COM5", help="data UART (CP2105 Standard COM Port), 921600 baud")
    p.add_argument("--seconds", type=float, default=20.0, help="how long the frame headers are read")
    p.add_argument("--no-window", action="store_true",
                   help="no window: analyse, compare with TI's code and measure on the radar, print the report")
    p.add_argument("--stats", action="store_true", help="with --no-window: guiMonitor -1 0 0 0 0 0 1 (stats TLV)")
    p.add_argument("--offline", action="store_true", help="with --no-window: do not touch the radar")
    p.add_argument("--dca", action="store_true",
                   help="with --no-window: measure the LVDS stream with TI's DCA1000 CLI instead of the data UART "
                        "(needed above ~125 Hz, where the demo writes no frame headers)")


@command("cfgverify", "Config Verify: does the radar run the cfg? TI firmware's frame headers + TI Visualizer's own code",
         _cfgverify_args)
def _cfgverify(args) -> int:
    """radarpipe.cfgverify: evidence from the firmware and from TI's code, not from radarpipe's own arithmetic."""
    if not args.no_window:
        from radarpipe.cfgverify.app import main
        return main(args)
    from radarpipe.cfgverify import session, ti_reference
    from radarpipe.config import RadarConfig, read_commands
    cfg_path = args.cfg or Path("configs/IWR6843AOP_BP_RawADC_v2_candidate.cfg")
    cfg = RadarConfig.from_commands(read_commands(cfg_path))
    print("\n".join(session.describe(cfg)) + "\n")
    print("\n".join(ti_reference.compare(cfg_path).lines()) + "\n")
    if args.offline:
        return 0
    if args.dca:
        from datetime import datetime
        from radarpipe.cfgverify import ti_dca
        folder = session.ROOT / "verify" / f"{datetime.now():%Y%m%d_%H%M%S}_dca"     # short: TI's CLI cuts long paths
        dres = ti_dca.measure(Path(cfg_path), folder, args.port, args.seconds)
        text = "\n".join(dres.lines())
        (folder / "report_dca.txt").write_text(text + "\n\n" + dres.log_text, encoding="utf-8")
        print(text + f"\nVERDICT  {'PASS' if dres.ok else 'FAIL'}   ({folder})")
        return 0 if dres.ok else 1
    res = session.run(cfg_path, args.port, args.data_port, args.seconds, stats_on=args.stats)
    print((res.folder / "report.txt").read_text(encoding="utf-8"))
    return 0 if res.verdict.startswith("PASS") else 1


def _pose_args(p):
    p.add_argument("--cfg", type=Path, default=Path("configs/IWR6843AOP_BP_RawADC_v2_candidate.cfg"),
                   help="radar config (the direction needs 3 TX and 4 RX)")
    p.add_argument("--replay", type=Path, help="a recording folder (adc_data.bin, config_used.cfg) played in a loop "
                                               "instead of the radar")
    p.add_argument("--port", default="COM4")
    p.add_argument("--packet-delay", type=int, default=25)
    p.add_argument("--range-m", type=float, nargs=2, default=(0.30, 3.0), metavar=("NEAR", "FAR"),
                   help="distances where reflectors are looked for")
    p.add_argument("--angle-zero", default="none",
                   help="an angle zero file to apply (e.g. recordings/datarec/angle_zero.json of the Data Recorder); "
                        "default none: the one of 2026-10-14 15:04 bends the directions (pose/app.py)")
    p.add_argument("--autostart", action="store_true", help="start the radar when the window opens")


@command("pose", "Radar Pose: 3-D board with TX (red) -> reflectors -> RX (blue) and where the board points, from the "
                 "fixed reflectors around it (records nothing)", _pose_args)
def _pose(args) -> int:
    """radarpipe.pose: the pose is relative to 'Set reference'; the board has no orientation sensor."""
    from radarpipe.pose.app import run
    return run(args)


# ------------------------------------------------------------------ wavebp_sbpdbp
def _bp_args(p):
    from radarpipe.bp import prepare
    prepare.add_arguments(p)


@command("bp", "wavebp_sbpdbp: prepare (session -> segment files), calibrate (phase calibration), geometry-check",
         _bp_args, heavy=True)
def _bp(args) -> int:
    """`radarpipe bp <action> ...` is `python -m radarpipe.bp.prepare <action> ...`. It shows no
    blood-pressure estimate: SBP / DBP in its files are Omron readings and the labels made from them."""
    from radarpipe.bp import prepare
    return prepare.run(args)


# ------------------------------------------------------------------ Polar H10
def _h10_args(p):
    from radarpipe.h10 import tool
    tool.add_arguments(p)


@command("h10", "Polar H10 belt, heart rate only: check the link and the clock, record it alone, build h10/hr.csv of a recording again",
         _h10_args, heavy=True)
def _h10(args) -> int:
    """`radarpipe h10 check | record | sync` (radarpipe.h10.tool)."""
    from radarpipe.h10 import tool
    return tool.run(args)


# ------------------------------------------------------------------ entry point
def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(prog="radarpipe", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in COMMANDS.values():
        p = sub.add_parser(cmd.name, help=cmd.help)
        if not cmd.heavy or argv[:1] == [cmd.name]:      # a heavy declaration only for the command that is asked for
            cmd.arguments(p)
        p.set_defaults(func=cmd.run)
    args = parser.parse_args(argv)
    if args.command not in ("calibrate", "bp"):          # neither uses calibration.json (bp has its own phase calibration)
        from radarpipe import calibration
        cal = calibration.load_default()
        if cal is not None and args.command in ("live", "process", "record"):
            print(f"Calibration: range bias {cal.range_bias_m * 100:+.1f} cm, antenna phases corrected ({cal.note})")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
