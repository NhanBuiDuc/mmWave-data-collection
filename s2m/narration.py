"""English voice-over for the Remotion walkthrough.

Each step is told the same way: what we do, what comes out, what it means, and a number only when it matters.
The numbers come from the exported run (remotion/public/run/data.json). Each sentence is one cue: it is synthesised
to its own MP3 (Microsoft Edge neural TTS via the `edge-tts` package, needs internet; only this narration text is
sent) and the scenes time their animations on the cues.

    python -m s2m.narration            # -> remotion/public/voice/*.mp3 + voice.json
    python -m s2m.narration --voice en-US-AriaNeural --rate +10%
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUB = HERE / "remotion" / "public"
VOICE_DIR = PUB / "voice"

LEAD, GAP, TAIL = 0.35, 0.25, 0.8      # seconds: before the first cue, between cues, after the last cue


def script(D: dict) -> list[tuple[str, list[str]]]:
    s9, s11, s15, iq = D["s9"], D["s11"], D["s15"], D["iq"]
    chest = s9["chest_cm"]
    o = s15["omron"]
    band = [(f, v) for f, v in zip(iq["spec_f"], iq["spec"]) if 0.08 <= f <= 0.6]
    br_pm = max(band, key=lambda fv: fv[1])[0] * 60
    hband = [(f, v) for f, v in zip(iq["spec_f"], iq["spec"]) if 0.75 <= f <= 2.5]
    hr_pm = max(hband, key=lambda fv: fv[1])[0] * 60                    # same peak as the spectrum on screen
    mae = s15.get("mae") or {"sbp": abs(s15["sbp"] - o["sbp"]), "dbp": abs(s15["dbp"] - o["dbp"])}
    return [
        ("intro", [
            "Radar blood pressure, end to end: one real thirty-second recording, from raw A D C samples to systolic "
            "and diastolic pressure.",
            "First the whole chain on one page, then each stage: what it does, what it outputs, and why it matters.",
        ]),
        ("overview", [
            "The chain has two halves: a signal front end that turns raw chirps into chest motion, "
            "and the models that turn that motion into pressure.",
            "Front end: decode I Q, range F F T on three grids, twelve virtual channels at 200 frames a second, "
            "and the chest bin chosen by breathing power.",
            "At the chest bin, a circle fit and phase unwrapping give displacement in millimetres; "
            "from it come breathing, heart rate and individual beats.",
            "Model side: ten-second windows become multitaper range by frequency maps and beat tokens, "
            "feeding nine networks of twelve members each.",
            "A fixed ensemble outputs one S B P and D B P per measurement. The front end matches the deployed code "
            "bit for bit, and the chain runs in about 28 seconds of C P U per recording.",
        ]),
        # ---------------------------------------------------------------- part 1: physics
        ("p1", [
            "F M C W: each chirp sweeps 60 to 63 gigahertz in 32 microseconds.",
            "The echo is a delayed copy of the sweep.",
            "Mixing echo and chirp leaves a beat tone at their frequency difference.",
            f"Beat frequency is proportional to range, 6.7 kilohertz per centimetre: the chest at {chest:.0f} "
            f"centimetres sits near {chest * 6.67:.0f} kilohertz.",
        ]),
        ("p2", [
            "Each chirp is sampled 256 times with a complex mixer, I and Q.",
            "Each sample is a phasor; I and Q are its projections.",
            f"Complex sampling separates positive from negative frequencies. Note: on our data the deployed byte order "
            f"fails this mirror test, minus {abs(D['s1']['mirror_dep']):.0f} versus plus {D['s1']['mirror_two']:.0f} "
            f"decibels for the two-lane order; the models were trained on it, so it is kept.",
            "Phase is the quantity of interest: 0.1 millimetre of chest motion rotates it by about 15 degrees.",
        ]),
        ("p3", [
            "Range F F T over the 256 samples.",
            "Output: the range profile in 4.7 centimetre bins; odd bins of 1024 and 2048-point F F Ts add "
            "one-eighth-bin sampling.",
            "The strongest return is near-field leakage; the body sits between 60 and 80 centimetres.",
            "Each bin integrates a 4.7 centimetre shell: chest, clothing and chair together.",
        ]),
        ("p4", [
            "Three T X in time division, four R X: twelve virtual channels, one frame every 5 milliseconds.",
            "Profiles over frames give a range-time map: fast time is range, slow time is motion.",
            "Static clutter is constant in slow time; the chest is the time-varying band.",
        ]),
        ("p5", [
            "Target selection uses motion, not amplitude: breathing-band power per bin.",
            f"Peak plus parabolic sub-bin refinement: chest at {chest:.0f} centimetres.",
            "Only a few bins behind the chest go to the models, and the selection is redone per ten-second window.",
        ]),
        ("p6", [
            "Slow-time samples of the chest bin, frame by frame.",
            "They trace a circle: phase is four pi d over lambda, about 150 degrees per millimetre.",
            "The circle centre is static clutter, so amplitude is unusable; phase is measured around the fitted centre.",
            "Without the circle fit, the static offset distorts the phase and the displacement.",
        ]),
        ("p7", [
            "Unwrap, then scale by lambda over four pi: 0.38 millimetres per radian.",
            f"Result: chest displacement, breathing about {iq['disp_pp']:.1f} millimetres peak to peak.",
            "The cardiac component is a few tenths of a millimetre. Any body motion exceeds both, "
            "so motion artefacts dominate the error budget.",
        ]),
        ("p8", [
            "Band-pass filters and a spectrum on the displacement.",
            f"Breathing {br_pm:.0f} per minute; heart {hr_pm:.0f} per minute.",
            "Breathing harmonics overlap the cardiac band. In our recordings the most robust heart rate used the "
            "18 to 35 hertz vibration envelope: about 0.5 per minute against a chest strap.",
        ]),
        ("p9", [
            "Beat segmentation: autocorrelation period, peaks snapped, each beat resampled to 64 points.",
            "Beat timing maps onto haemodynamics: ejection, then exponential diastolic decay over T d.",
            "Windkessel: D B P over S B P equals e to the minus T d over tau. In our fifteen-subject study, this "
            "radar-timed decay was the first feature to beat the population mean for D B P.",
        ]),
        # ---------------------------------------------------------------- part 2: models
        ("m1", [
            "Model front end: ten-second windows per range bin and channel.",
            "Multitaper spectra, 3 tapers for D B P and 5 for S B P, pooled into 40 log cells from 0.1 to 50 hertz.",
            "Output: an 18 by 40 range-frequency map per channel, plus D B P extras: beat shape, coherence with "
            "the chest and with neighbours, and 50 to 100 hertz noise.",
            "It is an image representation, and the map networks are C N Ns over it.",
        ]),
        ("m2", [
            "Nine networks. S B P map C N Ns take 14 by 9 by 40: twelve channels plus two position channels.",
            "D B P map C N Ns stack the extras, up to 53 by 5 by 40.",
            "Beat Transformers take up to 48 beat tokens of 33 channels by 64 points.",
            "Each network is a twelve-member ensemble, and member outputs are averaged.",
        ]),
        ("m3", [
            "Map C N N: three convolution and pooling stages, global pooling to 128, then two dense layers.",
            "Ensemble: S B P is 85 percent map C N Ns and 15 percent beat model, scaled 1.1 about the training mean; "
            "D B P blends a ridge on the D B P map nets with the beat model, scaled 1.3.",
            f"This measurement: {s15['sbp']:.0f} over {s15['dbp']:.0f}, against a cuff reading of "
            f"{o['sbp']:.0f} over {o['dbp']:.0f}.",
            f"All nine positions read high, mean error {mae['sbp']:.0f} systolic and {mae['dbp']:.0f} diastolic. "
            f"Chest range, {chest:.0f} centimetres against about 42 in the reference training example, "
            "is the leading suspect.",
        ]),
        ("end", [
            "Takeaways. Radar timing is solid: breathing, heart rate and beat timing.",
            "Cross-subject absolute pressure is not: in our fifteen-subject study, most deep models did not beat "
            "the population mean.",
            "Gains came from physiology, the decay-time model, and from one-point cuff calibration, "
            "around 3 millimetres of mercury.",
            "Next steps: calibration in the protocol, more subjects, and range-robust inputs for the deployed models.",
        ]),
    ]


async def tts(text: str, path: Path, voice: str, rate: str):
    import edge_tts
    await edge_tts.Communicate(text, voice, rate=rate).save(str(path))


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def build(voice: str, rate: str):
    D = json.loads((PUB / "run" / "data.json").read_text(encoding="utf-8"))
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    scenes, keep = [], set()
    for sid, sentences in script(D):
        t = LEAD
        cues = []
        for k, text in enumerate(sentences):
            h = hashlib.md5(f"{voice}|{rate}|{text}".encode()).hexdigest()[:10]
            f = VOICE_DIR / f"{sid}_{k}_{h}.mp3"
            if not f.exists():
                asyncio.run(tts(text, f, voice, rate))
            keep.add(f.name)
            d = duration(f)
            cues.append({"text": text, "file": f"voice/{f.name}", "start": round(t, 3), "dur": round(d, 3)})
            t += d + GAP
        total = t - GAP + TAIL
        scenes.append({"id": sid, "duration": round(total, 3), "cues": cues})
        print(f"{sid:6s} {total:5.1f} s  {len(cues)} cues")
    for f in VOICE_DIR.glob("*.mp3"):                    # drop clips of older script versions
        if f.name not in keep:
            f.unlink()
    (VOICE_DIR / "voice.json").write_text(json.dumps({"voice": voice, "rate": rate, "scenes": scenes}, indent=1),
                                          encoding="utf-8")
    print(f"total {sum(s['duration'] for s in scenes):.0f} s -> {VOICE_DIR / 'voice.json'}")


def main():
    ap = argparse.ArgumentParser(prog="python -m s2m.narration")
    ap.add_argument("--voice", default="en-US-AndrewNeural")
    ap.add_argument("--rate", default="+15%")
    a = ap.parse_args()
    build(a.voice, a.rate)


if __name__ == "__main__":
    main()
