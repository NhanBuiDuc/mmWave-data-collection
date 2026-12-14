// Part 1 (physics): chirp -> I/Q -> range FFT -> frames -> chest bin -> I/Q circle -> displacement -> rhythms -> beats.
// Concept animations are computed here; real data come from data.json. Timing follows the narration cues.
import React from "react";
import { interpolate } from "remotion";
import { BG, BIN_CM, C, Caption, FONT, GRID, INK, INK2, Label, Legend, MONO, MUTED, PANEL, Plot, Scene, pathOf, range, useCue, useData } from "./kit";

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const TAU = Math.PI * 2;
const db = (v: number) => 20 * Math.log10(Math.max(v, 1e-6));

// ---------------------------------------------------------------------------------------------------------- intro
export const Intro: React.FC = () => {
  const c = useCue();
  const p1 = ["The chirp", "I and Q", "Range FFT", "Antennas & frames", "Finding the chest", "The I/Q circle", "Angle → millimetres", "Breathing & heartbeat", "One beat, up close"];
  const p2 = ["Spectral pictures", "Model inputs", "Inside & ensemble", "What we learned"];
  const chip = (s: string, i: number, k: number, d: number, col: string) => (
    <div key={s} style={{ fontSize: 27, padding: "10px 18px", borderRadius: 10, background: PANEL, borderLeft: `5px solid ${col}`, opacity: c.p(k, d, d + 0.12) }}>
      {s}
    </div>
  );
  return (
    <div style={{ position: "absolute", inset: 0, background: BG, color: INK, fontFamily: FONT }}>
      <div style={{ position: "absolute", left: 120, top: 120, fontSize: 30, color: C[0], fontWeight: 700, letterSpacing: 2, opacity: c.p(0, 0, 0.15) }}>MMWAVE RADAR → BLOOD PRESSURE</div>
      <div style={{ position: "absolute", left: 120, top: 170, fontSize: 90, fontWeight: 700, opacity: c.p(0, 0.05, 0.25) }}>From radio waves to blood pressure</div>
      <div style={{ position: "absolute", left: 120, top: 300, fontSize: 34, color: INK2, opacity: c.p(0, 0.2, 0.45) }}>30 seconds of real radar data, a person sitting half a metre away</div>
      <div style={{ position: "absolute", left: 120, top: 400, fontSize: 26, color: C[0], fontWeight: 700, letterSpacing: 1.5, opacity: c.p(1, 0, 0.1) }}>PART 1 · PHYSICS</div>
      <div style={{ position: "absolute", left: 120, top: 445, width: 1680, display: "flex", flexWrap: "wrap", gap: 14 }}>{p1.map((s, i) => chip(s, i, 1, 0.02 + i * 0.035, C[0]))}</div>
      <div style={{ position: "absolute", left: 120, top: 620, fontSize: 26, color: C[3], fontWeight: 700, letterSpacing: 1.5, opacity: c.p(1, 0.45, 0.55) }}>PART 2 · MODELS</div>
      <div style={{ position: "absolute", left: 120, top: 665, width: 1680, display: "flex", flexWrap: "wrap", gap: 14 }}>{p2.map((s, i) => chip(s, i, 1, 0.5 + i * 0.06, C[3]))}</div>
      <Caption />
    </div>
  );
};

// ---------------------------------------------------------------------------------------------------------- overview
type OBox = { tag: string; title: string; op: string; out: string; cue: number };

export const Overview: React.FC = () => {
  const c = useCue();
  const D = useData();
  const nets: { params: number }[] = D.s13;
  const params = nets.reduce((a, n) => a + n.params, 0) / 1e6;
  const s15 = D.s15;
  const rows: [string, string, OBox[]][] = [
    [
      "FRONT END",
      C[0],
      [
        { tag: "1–2", title: "ADC → I/Q", op: "int16 pairs → complex", out: "(N, 4, 3, 4, 256)", cue: 1 },
        { tag: "3", title: "Range FFT", op: "512 + odd 1024 / 2048", out: "(N, 12, 42)", cue: 1 },
        { tag: "4", title: "Channels × frames", op: "12 virtual ch · 200 fps", out: "6000 frames / 30 s", cue: 1 },
        { tag: "5", title: "Chest bin", op: "max breathing power", out: `${D.s9.chest_cm.toFixed(0)} cm`, cue: 1 },
      ],
    ],
    [
      "MOTION",
      C[2],
      [
        { tag: "6", title: "Circle fit", op: "remove static clutter", out: "phase (rad)", cue: 2 },
        { tag: "7", title: "Unwrap × λ/4π", op: "0.38 mm / rad", out: "displacement (mm)", cue: 2 },
        { tag: "8", title: "Vitals", op: "band-pass + spectrum", out: "breathing · heart rate", cue: 2 },
        { tag: "9", title: "Beats", op: "segment · resample 64", out: "(24, 48, 2, 64)", cue: 2 },
      ],
    ],
    [
      "MODELS",
      C[3],
      [
        { tag: "M1", title: "Spectral maps", op: "10-s windows · multitaper", out: "(12, 18, 40)", cue: 3 },
        { tag: "M2", title: "Input blocks", op: "maps + extras + position", out: "(14,9,40) … (53,5,40)", cue: 3 },
        { tag: "M2", title: "9 networks", op: "6 CNN + 3 Transf. · ×12 each", out: `${params.toFixed(1)} M params`, cue: 3 },
        { tag: "M3", title: "Ensemble", op: "fixed weights", out: "SBP · DBP", cue: 4 },
        { tag: "", title: "Result", op: `cuff ${s15.omron.sbp.toFixed(0)} / ${s15.omron.dbp.toFixed(0)}`, out: `${s15.sbp.toFixed(0)} / ${s15.dbp.toFixed(0)} mmHg`, cue: 4 },
      ],
    ],
  ];
  const X0 = 300;
  const W = 1540;
  const GAPX = 40;
  const H = 150;
  const Y = [30, 250, 470];
  return (
    <Scene part="OVERVIEW" title="The whole chain on one page">
      <svg width={1920} height={750} style={{ position: "absolute", left: 0, top: 0 }}>
        {rows.map(([, col, boxes], r) => {
          const n = boxes.length;
          const bw = (W - (n - 1) * GAPX) / n;
          return (
            <g key={r}>
              {boxes.slice(0, -1).map((b, i) => {
                const x = X0 + (i + 1) * bw + i * GAPX;
                const o = c.p(boxes[i + 1].cue, 0, 0.2) * clamp(c.p(b.cue, 0, 1, false) * n - i - 0.5);
                return <path key={i} d={`M${x + 4},${Y[r] + H / 2} h${GAPX - 14} m-10,-8 l10,8 l-10,8`} stroke={col} strokeWidth={3} fill="none" opacity={o} />;
              })}
              {r < 2 ? (
                <path
                  d={`M${X0 + W - bw / 2},${Y[r] + H + 4} v24 H${X0 + 60} v26 m-8,-10 l8,10 l8,-10`}
                  stroke={rows[r + 1][1]}
                  strokeWidth={2.5}
                  fill="none"
                  opacity={c.p(rows[r + 1][2][0].cue, 0, 0.2)}
                />
              ) : null}
            </g>
          );
        })}
      </svg>
      {rows.map(([name, col, boxes], r) => {
        const n = boxes.length;
        const bw = (W - (n - 1) * GAPX) / n;
        return (
          <React.Fragment key={name}>
            <div style={{ position: "absolute", left: 80, top: Y[r] + 50, width: 200, fontSize: 26, fontWeight: 700, letterSpacing: 1.5, color: col, opacity: c.p(0, 0.1 + r * 0.25, 0.3 + r * 0.25) }}>{name}</div>
            {boxes.map((b, i) => {
              const sameCue = boxes.filter((x) => x.cue === b.cue);
              const j = sameCue.indexOf(b);
              const o = clamp(c.p(b.cue, 0, 0.85, false) * sameCue.length - j);
              const active = c.idx === b.cue;
              return (
                <div
                  key={i}
                  style={{
                    position: "absolute",
                    left: X0 + i * (bw + GAPX),
                    top: Y[r],
                    width: bw,
                    height: H,
                    boxSizing: "border-box",
                    padding: "12px 16px",
                    background: PANEL,
                    borderRadius: 12,
                    border: `2px solid ${active ? col : GRID}`,
                    opacity: 0.15 + 0.85 * o,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
                    <div style={{ fontSize: 27, fontWeight: 700 }}>{b.title}</div>
                    <div style={{ fontSize: 18, color: MUTED, fontFamily: MONO }}>{b.tag}</div>
                  </div>
                  <div style={{ fontSize: 21, color: INK2, marginTop: 6, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{b.op}</div>
                  <div style={{ fontSize: 23, color: col, fontFamily: MONO, fontWeight: 700, marginTop: 10, whiteSpace: "nowrap" }}>{b.out}</div>
                </div>
              );
            })}
          </React.Fragment>
        );
      })}
      <div style={{ position: "absolute", left: 300, top: 670, display: "flex", gap: 22, fontSize: 23, opacity: c.p(4, 0.4, 0.7) }}>
        <div style={{ padding: "8px 18px", background: PANEL, borderRadius: 10, borderLeft: `5px solid ${C[2]}` }}>front end = deployed code, bit for bit</div>
        <div style={{ padding: "8px 18px", background: PANEL, borderRadius: 10, borderLeft: `5px solid ${C[0]}` }}>≈ 28 s CPU per 30-s recording</div>
        <div style={{ padding: "8px 18px", background: PANEL, borderRadius: 10, borderLeft: `5px solid ${MUTED}` }}>numbers in the boxes link to the detail sections</div>
      </div>
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------------------- 1 chirp
export const P1: React.FC = () => {
  const c = useCue();
  const R = interpolate(c.p(3, 0, 1, false), [0, 0.3, 0.65, 1], [0.68, 0.35, 1.0, 0.68]);
  const fb = (2 * R * 100e12) / 299792458; // Hz
  const tau = R * 6; // µs, exaggerated for the picture
  const q0 = c.p(0, 0, 0.7, false);
  const q1 = c.p(1, 0, 0.7, false);
  const q2 = c.p(2, 0, 0.5);
  const wave = (sx: (v: number) => number, sy: (v: number) => number, n: number) => {
    const ts = range(600, 0, 32 / 600);
    return pathOf(ts, ts.map((t) => Math.cos(TAU * fb * t * 1e-6)), sx as never, sy as never, n);
  };
  // little scene: radar -> waves -> person at distance R
  const px = 260 + R * 900;
  const ph = (c.s * 1.2) % 1;
  return (
    <Scene part="PHYSICS" num={1} title="The chirp: distance becomes frequency" card={{ do: ["Send a frequency sweep: a chirp", 0], get: ["Echo × chirp → one steady beat tone", 2], means: ["Farther reflector → higher beat tone", 3], key: ["1 cm of distance", "6.7 kHz", 3] }}>
      <svg width={1380} height={130} style={{ position: "absolute", left: 0, top: 0 }}>
        <rect x={130} y={40} width={70} height={56} rx={8} fill={PANEL} stroke={C[0]} strokeWidth={2} />
        <text x={165} y={118} fill={INK2} fontSize={20} textAnchor="middle" fontFamily={FONT}>
          radar
        </text>
        {[0, 1, 2].map((k) => {
          const f = (ph + k / 3) % 1;
          const x = 205 + f * (px - 230);
          return <path key={k} d={`M${x},40 Q${x + 18},68 ${x},96`} stroke={C[0]} strokeWidth={3} fill="none" opacity={(1 - f) * q0} />;
        })}
        {[0, 1].map((k) => {
          const f = (ph + k / 2 + 0.25) % 1;
          const x = px - 25 - f * (px - 230);
          return <path key={"e" + k} d={`M${x},46 Q${x - 14},68 ${x},90`} stroke={C[1]} strokeWidth={3} fill="none" opacity={(1 - f) * q1} />;
        })}
        <circle cx={px} cy={50} r={14} fill={INK2} />
        <rect x={px - 16} y={66} width={32} height={50} rx={10} fill={INK2} />
        <line x1={200} x2={px - 18} y1={20} y2={20} stroke={MUTED} strokeWidth={1.5} strokeDasharray="6 6" />
        <text x={(200 + px) / 2} y={14} fill={INK} fontSize={22} textAnchor="middle" fontFamily={MONO}>
          R = {R.toFixed(2)} m
        </text>
      </svg>
      <Plot x={170} y={200} w={560} h={420} xd={[0, 42]} yd={[59.8, 63.8]} title="Frequency over time" xlabel="time (µs)" ylabel="GHz">
        {(sx, sy) => (
          <>
            <line x1={sx(0)} y1={sy(60)} x2={sx(32 * q0)} y2={sy(60 + 3.2 * q0)} stroke={C[0]} strokeWidth={4} />
            <g opacity={q1 > 0 ? 1 : 0}>
              <line x1={sx(tau)} y1={sy(60)} x2={sx(tau + 32 * q1)} y2={sy(60 + 3.2 * q1)} stroke={C[1]} strokeWidth={4} />
            </g>
            {[14, 22, 30].map((t) => (
              <g key={t} opacity={q2}>
                <line x1={sx(t)} x2={sx(t)} y1={sy(60 + 0.1 * t)} y2={sy(60 + 0.1 * (t - tau))} stroke={C[3]} strokeWidth={3} />
                <circle cx={sx(t)} cy={sy(60 + 0.1 * t)} r={5} fill={C[3]} />
              </g>
            ))}
            <text x={sx(31)} y={sy(60 + 0.1 * (31 - tau)) + 34} fill={C[3]} fontSize={22} textAnchor="end" opacity={q2}>
              Δf = beat tone
            </text>
          </>
        )}
      </Plot>
      <Legend x={180} y={210} items={[[C[0], "sent"], [C[1], "echo (delay exaggerated)"]]} o={q1} />
      <Plot x={850} y={200} w={520} h={420} xd={[0, 32]} yd={[-1.3, 1.3]} yticks={[-1, 0, 1]} o={q2} title="Beat tone after mixing" xlabel="time (µs)">
        {(sx, sy) => <path d={wave(sx, sy, Math.floor(c.p(2, 0, 0.8, false) * 600) + (c.idx >= 3 ? 600 : 0))} stroke={C[3]} strokeWidth={2.5} fill="none" />}
      </Plot>
      <Label x={870} y={700} size={26} mono color={C[3]} o={q2}>
        {(fb / 1e3).toFixed(0)} kHz ↔ {(R * 100).toFixed(0)} cm
      </Label>
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------------------- 2 I/Q
export const P2: React.FC = () => {
  const c = useCue();
  const w = TAU * 0.45; // rad per second of video
  const dir = c.idx === 2 && c.p(2, 0.45, 0.5) > 0 && c.p(2, 0.45, 0.9) < 1 ? -1 : 1;
  const th = (t: number) => w * t;
  const now = th(c.s);
  const small = c.idx >= 3 ? 0.26 * Math.sin(c.s * 3) : 0;
  const ang = dir * now + small * (c.idx >= 3 ? 1 : 0);
  const hist = range(160).map((i) => c.s - i * 0.03);
  const q0 = c.p(0, 0, 0.4);
  const q1 = c.p(1, 0, 0.4);
  const freeze = c.idx >= 3;
  const base = freeze ? th(c.cue(3).start) : ang;
  const arrow = freeze ? base + small : ang;
  return (
    <Scene part="PHYSICS" num={2} title="I and Q: one rotating arrow" card={{ do: ["Sample with two mixers, I and Q", 0], get: ["A complex number: a rotating arrow", 1], means: ["Its angle will carry the chest motion", 3], key: ["0.1 mm of chest motion", "≈ 15° turn", 3] }}>
      <Plot x={190} y={40} w={560} h={560} xd={[-1.35, 1.35]} yd={[-1.35, 1.35]} xticks={[-1, 0, 1]} yticks={[-1, 0, 1]} title="I Q plane" xlabel="I" ylabel="Q" o={q0}>
        {(sx, sy) => (
          <>
            <circle cx={sx(0)} cy={sy(0)} r={sx(1) - sx(0)} fill="none" stroke={GRID} strokeWidth={2} />
            {hist.map((t, i) => (
              <circle key={i} cx={sx(Math.cos(dir * th(t)))} cy={sy(Math.sin(dir * th(t)))} r={3} fill={C[0]} opacity={freeze ? 0 : (1 - i / 160) * 0.6} />
            ))}
            <line x1={sx(Math.cos(arrow))} x2={sx(Math.cos(arrow))} y1={sy(Math.sin(arrow))} y2={sy(0)} stroke={C[0]} strokeWidth={2} strokeDasharray="6 5" opacity={q1} />
            <line x1={sx(Math.cos(arrow))} x2={sx(0)} y1={sy(Math.sin(arrow))} y2={sy(Math.sin(arrow))} stroke={C[1]} strokeWidth={2} strokeDasharray="6 5" opacity={q1} />
            {freeze ? <line x1={sx(0)} y1={sy(0)} x2={sx(Math.cos(base))} y2={sy(Math.sin(base))} stroke={MUTED} strokeWidth={3} strokeDasharray="8 6" /> : null}
            <line x1={sx(0)} y1={sy(0)} x2={sx(Math.cos(arrow))} y2={sy(Math.sin(arrow))} stroke={INK} strokeWidth={5} />
            <circle cx={sx(Math.cos(arrow))} cy={sy(Math.sin(arrow))} r={11} fill={C[3]} />
            {c.idx === 2 ? (
              <text x={sx(0)} y={sy(-1.18)} fill={dir > 0 ? C[2] : C[4]} fontSize={26} textAnchor="middle">
                {dir > 0 ? "↺ positive frequency: real echo" : "↻ negative: the mirror image"}
              </text>
            ) : null}
            {freeze ? (
              <text x={sx(0)} y={sy(-1.18)} fill={C[3]} fontSize={26} textAnchor="middle">
                chest ±0.1 mm → arrow ±15°
              </text>
            ) : null}
          </>
        )}
      </Plot>
      <Plot x={860} y={60} w={510} h={230} xd={[0, 4.8]} yd={[-1.2, 1.2]} yticks={[-1, 0, 1]} o={q1} title="I = shadow on the horizontal axis" titleColor={C[0]} xlabel="seconds ago">
        {(sx, sy) => <path d={pathOf(hist.map((_, i) => i * 0.03), hist.map((t) => Math.cos(dir * th(t))), sx, sy)} stroke={C[0]} strokeWidth={3} fill="none" />}
      </Plot>
      <Plot x={860} y={400} w={510} h={230} xd={[0, 4.8]} yd={[-1.2, 1.2]} yticks={[-1, 0, 1]} o={q1} title="Q = shadow on the vertical axis" titleColor={C[1]} xlabel="seconds ago">
        {(sx, sy) => <path d={pathOf(hist.map((_, i) => i * 0.03), hist.map((t) => Math.sin(dir * th(t))), sx, sy)} stroke={C[1]} strokeWidth={3} fill="none" />}
      </Plot>
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------------------- 3 range FFT
export const P3: React.FC = () => {
  const c = useCue();
  const d = useData().s4;
  const tones: [number, number, string][] = [
    [2, 1.0, C[0]],
    [9, 0.45, C[2]],
    [14, 0.7, C[1]],
  ];
  const ts = range(400, 0, 1 / 400);
  const q0 = c.p(0, 0, 0.5, false);
  const sum = ts.map((t) => tones.reduce((a, [f, A]) => a + A * Math.cos(TAU * f * t), 0));
  const bars = c.p(0, 0.5, 1);
  const pos: number[] = d.g512.pos;
  const v: number[] = (d.g512.v as number[]).map((x, i) => (i === 0 ? NaN : db(x)));
  const fin = v.filter((x) => !Number.isNaN(x));
  const lo = Math.min(...fin) - 3;
  const hi = Math.max(...fin) + 6;
  const k1 = Math.floor(c.p(1, 0, 0.8, false) * 42);
  const q2 = c.p(2, 0, 0.3);
  const q3 = c.p(3, 0, 0.4);
  let pk = 1;
  for (let i = 2; i < 10; i++) if (v[i] > v[pk]) pk = i;
  return (
    <Scene part="PHYSICS" num={3} title="Range FFT: tones become distances" card={{ do: ["FFT over the 256 samples", 0], get: ["Range profile: strength per distance", 1], means: ["Radar sees shells, not pixels", 3], key: ["one range bin", "4.7 cm", 1] }}>
      <Plot x={170} y={40} w={560} h={220} xd={[0, 1]} xticks={[]} yd={[-2.4, 2.4]} yticks={[]} title="A chirp = a sum of tones">
        {(sx, sy) => (
          <>
            {tones.map(([f, A, col], j) => (
              <path key={j} d={pathOf(ts, ts.map((t) => A * Math.cos(TAU * f * t) * 0.9), sx, sy)} stroke={col} strokeWidth={2} fill="none" opacity={0.7 * (1 - q0)} />
            ))}
            <path d={pathOf(ts, sum, sx, sy)} stroke={INK} strokeWidth={2.5} fill="none" opacity={q0} />
          </>
        )}
      </Plot>
      <svg width={120} height={60} style={{ position: "absolute", left: 740, top: 120, opacity: bars }}>
        <path d="M10,30 L90,30 M75,15 L95,30 L75,45" stroke={C[3]} strokeWidth={4} fill="none" />
        <text x={50} y={18} fill={C[3]} fontSize={22} textAnchor="middle" fontFamily={MONO}>
          FFT
        </text>
      </svg>
      <Plot x={870} y={40} w={500} h={220} xd={[0, 18]} yd={[0, 1.15]} yticks={[]} xticks={[0, 6, 12, 18]} o={bars} title="One peak per tone" xlabel="frequency → distance">
        {(sx, sy) =>
          tones.map(([f, A, col], j) => {
            const y1 = sy(A * clamp(bars * 3 - j));
            return <rect key={j} x={sx(f) - 12} width={24} y={y1} height={sy(0) - y1} rx={4} fill={col} />;
          })
        }
      </Plot>
      <Plot x={170} y={380} w={1200} h={260} xd={[0, (41 * BIN_CM) / 2]} yd={[lo, hi]} o={c.p(1, 0, 0.15)} title="Real range profile (one frame, mean of 12 antennas)" xlabel="distance from radar (cm)" ylabel="dB">
        {(sx, sy) => (
          <>
            {q3 > 0 ? range(20).map((i) => <rect key={i} x={sx(i * BIN_CM)} width={sx(BIN_CM) - sx(0)} y={0} height={260} fill={i % 2 ? INK : "transparent"} opacity={0.06 * q3} />) : null}
            <rect x={sx(58)} width={sx(82) - sx(58)} y={0} height={260} fill={C[2]} opacity={0.15 * q2} />
            <path d={pathOf(pos, v, sx, sy, k1)} stroke={C[0]} strokeWidth={3} fill="none" />
            {v.slice(0, k1).map((y, i) => (Number.isNaN(y) ? null : <circle key={i} cx={sx(pos[i])} cy={sy(y)} r={4.5} fill={C[0]} />))}
            <g opacity={q2}>
              <text x={sx(pos[pk]) + 14} y={sy(v[pk]) + 8} fill={INK} fontSize={23}>
                ← leakage at the radar (tallest)
              </text>
              <text x={sx(70)} y={30} fill={C[2]} fontSize={23} textAnchor="middle">
                body
              </text>
            </g>
          </>
        )}
      </Plot>
      <Label x={970} y={334} size={22} color={INK2} o={q3} w={400} align="right">
        each shade = one 4.7-cm shell
      </Label>
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------------------- 4 antennas & frames
export const P4: React.FC = () => {
  const c = useCue();
  const d = useData().s4;
  const q0 = c.p(0, 0, 0.6);
  const tx = [C[0], C[1], C[2]];
  return (
    <Scene part="PHYSICS" num={4} title="12 antennas, 200 frames a second" card={{ do: ["Repeat every chirp, every antenna", 0], get: ["A distance × time picture", 1], means: ["Steady lines = objects; changing band = chest", 2], key: ["new frame every", "5 ms", 0] }}>
      <div style={{ position: "absolute", left: 120, top: 30, width: 520 }}>
        <div style={{ fontSize: 26, fontWeight: 600, marginBottom: 14 }}>3 transmitters × 4 receivers</div>
        {["TX1", "TX3", "TX2"].map((t, r) => (
          <div key={t} style={{ display: "flex", gap: 10, alignItems: "center", marginBottom: 10 }}>
            <div style={{ width: 64, color: tx[r], fontWeight: 700, fontSize: 22 }}>{t}</div>
            {range(4).map((k) => (
              <div key={k} style={{ width: 70, height: 70, borderRadius: 10, border: `2px solid ${tx[r]}`, background: tx[r] + "44", textAlign: "center", lineHeight: "66px", fontFamily: MONO, fontSize: 24, opacity: clamp(q0 * 12 - (r * 4 + k)) }}>
                {r * 4 + k + 1}
              </div>
            ))}
          </div>
        ))}
        <div style={{ fontSize: 24, color: INK2, marginTop: 6, opacity: q0 }}>= 12 virtual antennas, each a slightly different view</div>
        <div style={{ marginTop: 40, opacity: c.p(0, 0.5, 0.8) }}>
          <div style={{ fontSize: 24, color: INK2, marginBottom: 8 }}>frames over time</div>
          <svg width={500} height={60}>
            {range(25).map((i) => (
              <rect key={i} x={i * 20} y={10} width={14} height={40} rx={3} fill={C[0]} opacity={clamp(((c.s * 8) % 25) - i + 1) > 0 ? 0.9 : 0.25} />
            ))}
          </svg>
          <div style={{ fontSize: 22, color: MUTED }}>one block = one frame = 48 chirps, every 5 ms</div>
        </div>
      </div>
      <Plot x={760} y={40} w={610} h={600} xd={[0, (41 * BIN_CM) / 2]} yd={[d.seconds, 0]} o={c.p(1, 0, 0.15)} title="Distance × time (30 s)" xlabel="fast time → distance (cm)" ylabel="slow time (s)" img={{ src: d.rt, reveal: c.p(1, 0.1, 0.9, false) }}>
        {(sx) => (
          <g opacity={c.p(2, 0, 0.3)}>
            <rect x={sx(0)} width={sx(12) - sx(0)} y={0} height={600} fill="none" stroke={INK} strokeWidth={3} strokeDasharray="10 6" />
            <text x={sx(13)} y={40} fill={INK} fontSize={22}>
              steady
            </text>
            <rect x={sx(60)} width={sx(78) - sx(60)} y={0} height={600} fill="none" stroke={C[3]} strokeWidth={3} />
            <text x={sx(59)} y={80} fill={C[3]} fontSize={22} textAnchor="end">
              changing: chest
            </text>
          </g>
        )}
      </Plot>
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------------------- 5 finding the chest
export const P5: React.FC = () => {
  const c = useCue();
  const D = useData();
  const s5 = D.s5;
  const s9 = D.s9;
  const cm512 = range(42, 0, BIN_CM / 2);
  const stat: number[] = (s5.after as number[]).map((x, i) => (i === 0 ? NaN : x));
  const fin = stat.filter((x) => !Number.isNaN(x));
  let pk = 1;
  for (let i = 1; i < 42; i++) if (stat[i] > stat[pk]) pk = i;
  const r: number[] = s9.r[0];
  const cm: number[] = s9.bins_cm;
  const lo = Math.min(...r) - 0.3;
  const hi = Math.max(...r) + 0.4;
  let j = 0;
  for (let i = 0; i < r.length; i++) if (r[i] > r[j]) j = i;
  const [y0, y1, y2] = [r[j - 1], r[j], r[j + 1]];
  const a = (y0 + y2 - 2 * y1) / 2;
  const b = (y2 - y0) / 2;
  const parab = range(41, -1.2, 0.06).map((u) => [cm[j] + u * BIN_CM, y1 + b * u + a * u * u]);
  const q1 = c.p(1, 0, 0.5);
  const q2 = c.p(2, 0, 0.4);
  const dbins: number[] = s9.dbp_crop_cm;
  return (
    <Scene part="PHYSICS" num={5} title="Finding the chest: look for motion" card={{ do: ["Ask which distance moves, not which is bright", 0], get: ["Breathing hump → chest bin", 1], means: ["Only a few bins near the chest are kept", 2], key: ["chest at", `${s9.chest_cm.toFixed(0)} cm`, 1] }}>
      <Plot x={170} y={40} w={1200} h={220} xd={[0, 96]} yd={[Math.min(...fin) * 0.7, Math.max(...fin) * 2]} ylog title="Brightness: how strong the echo is" xlabel="distance (cm)" o={c.p(0, 0, 0.2)}>
        {(sx, sy) => (
          <>
            <path d={pathOf(cm512, stat, sx, sy)} stroke={MUTED} strokeWidth={3} fill="none" />
            <circle cx={sx(cm512[pk])} cy={sy(stat[pk])} r={9} fill="none" stroke={C[4]} strokeWidth={3} opacity={c.p(0, 0.3, 0.5)} />
            <text x={sx(cm512[pk]) + 16} y={sy(stat[pk]) + 8} fill={C[4]} fontSize={23} opacity={c.p(0, 0.3, 0.5)}>
              brightest: not the person
            </text>
          </>
        )}
      </Plot>
      <Plot x={170} y={370} w={1200} h={270} xd={[0, 96]} yd={[lo, hi]} title="Motion: breathing power at each distance" xlabel="distance (cm)" o={c.p(0, 0.5, 0.8)}>
        {(sx, sy) => (
          <>
            <rect x={sx(6 * BIN_CM)} width={sx(16 * BIN_CM) - sx(6 * BIN_CM)} y={0} height={270} fill={C[2]} opacity={0.08} />
            <rect x={sx(dbins[0] - BIN_CM / 2)} width={sx(dbins[dbins.length - 1] + BIN_CM / 2) - sx(dbins[0] - BIN_CM / 2)} y={0} height={270} fill={C[3]} opacity={0.2 * q2} />
            <path d={pathOf(cm, r, sx, sy, Math.floor(c.p(0, 0.5, 1, false) * 18) + (c.idx > 0 ? 18 : 0))} stroke={C[0]} strokeWidth={3.5} fill="none" />
            {r.map((y, i) => (
              <circle key={i} cx={sx(cm[i])} cy={sy(y)} r={6} fill={C[0]} opacity={c.idx > 0 || i < c.p(0, 0.5, 1, false) * 18 ? 1 : 0} />
            ))}
            <path d={pathOf(parab.map((p) => p[0]), parab.map((p) => p[1]), sx, sy)} stroke={C[1]} strokeWidth={3} fill="none" opacity={q1} />
            <line x1={sx(s9.chest_cm)} x2={sx(s9.chest_cm)} y1={0} y2={270} stroke={C[3]} strokeWidth={4} opacity={q1} />
            <text x={sx(s9.chest_cm) + 12} y={32} fill={C[3]} fontSize={24} opacity={q1}>
              chest {s9.chest_cm.toFixed(1)} cm (parabola peak)
            </text>
            <text x={sx(dbins[0] - BIN_CM / 2) + 8} y={250} fill={C[3]} fontSize={21} opacity={q2}>
              kept for the models
            </text>
          </>
        )}
      </Plot>
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------------------- 6 I/Q circle
export const P6: React.FC = () => {
  const c = useCue();
  const iq = useData().iq;
  const re: number[] = iq.re;
  const im: number[] = iq.im;
  const n = re.length;
  const m = Math.max(2, Math.floor(c.p(0, 0.1, 2.2, false) * n));
  const [cx, cy] = iq.cen;
  const span = Math.max(...re.map(Math.abs), ...im.map(Math.abs)) * 1.12;
  const q2 = c.p(2, 0, 0.3);
  const t = range(n, 0, 1 / iq.fs);
  const amp: number[] = iq.amp;
  const angw: number[] = iq.ang_w;
  const cur = m - 1;
  return (
    <Scene part="PHYSICS" num={6} title="The I/Q circle of the chest" card={{ do: ["Follow the chest bin, frame by frame", 0], get: ["Points on a circle; centre = what does not move", 2], means: ["Motion is in the angle, not the strength", 3], key: ["1 mm of chest motion", "≈ 150°", 1] }}>
      <Plot x={170} y={30} w={610} h={610} xd={[-span, span]} yd={[-span, span]} xticks={[]} yticks={[]} title="Chest bin in the I Q plane (10 s)" xlabel="I" ylabel="Q">
        {(sx, sy) => (
          <>
            <line x1={sx(-span)} x2={sx(span)} y1={sy(0)} y2={sy(0)} stroke={GRID} strokeWidth={1.5} />
            <line x1={sx(0)} x2={sx(0)} y1={sy(-span)} y2={sy(span)} stroke={GRID} strokeWidth={1.5} />
            {re.slice(0, m).map((x, i) => (
              <circle key={i} cx={sx(x)} cy={sy(im[i])} r={3} fill={C[0]} opacity={0.25 + 0.6 * (i / m)} />
            ))}
            <circle cx={sx(cx)} cy={sy(cy)} r={sx(cx + iq.rad) - sx(cx)} fill="none" stroke={C[1]} strokeWidth={3} opacity={q2} />
            <line x1={sx(0)} y1={sy(0)} x2={sx(cx)} y2={sy(cy)} stroke={C[3]} strokeWidth={5} opacity={q2} />
            <path d={`M${sx(cx) - 14},${sy(cy)} h28 M${sx(cx)},${sy(cy) - 14} v28`} stroke={C[3]} strokeWidth={3} opacity={q2} />
            <line x1={sx(cx)} y1={sy(cy)} x2={sx(re[cur])} y2={sy(im[cur])} stroke={INK} strokeWidth={3} opacity={q2} />
            <circle cx={sx(re[cur])} cy={sy(im[cur])} r={10} fill={C[3]} />
            <text x={sx(cx) + 16} y={sy(cy) + 34} fill={C[3]} fontSize={22} opacity={q2}>
              centre = static clutter
            </text>
          </>
        )}
      </Plot>
      <div style={{ position: "absolute", left: 200, top: 52, fontSize: 23, color: C[3], opacity: c.p(1, 0.2, 0.5), fontFamily: MONO }}>
        angle = 4π·d / λ → 1 mm ≈ 150°
      </div>
      <Plot x={900} y={40} w={470} h={250} xd={[0, 10]} yd={[0, Math.max(...amp) * 1.1]} o={q2} title="Strength |z|: wobbles" titleColor={MUTED} xlabel="time (s)">
        {(sx, sy) => <path d={pathOf(t, amp, sx, sy, m)} stroke={MUTED} strokeWidth={2} fill="none" />}
      </Plot>
      <Plot x={900} y={390} w={470} h={250} xd={[0, 10]} yd={[-3.4, 3.4]} yticks={[-3.14, 0, 3.14]} o={c.p(2, 0.4, 0.7)} title="Angle around the centre: the motion" titleColor={C[0]} xlabel="time (s)">
        {(sx, sy) => <path d={pathOf(t, angw.map((v, i) => (i > 0 && Math.abs(v - angw[i - 1]) > 3 ? null : v)), sx, sy, m)} stroke={C[0]} strokeWidth={2.5} fill="none" />}
      </Plot>
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------------------- 7 angle -> mm
export const P7: React.FC = () => {
  const c = useCue();
  const iq = useData().iq;
  const n = iq.ang.length;
  const t = range(n, 0, 1 / iq.fs);
  const angw: number[] = iq.ang_w;
  const ang: number[] = iq.ang;
  const disp: number[] = iq.disp;
  const heart: number[] = iq.heart;
  const k0 = Math.floor(c.p(0, 0, 0.5, false) * n);
  const k0b = Math.floor(c.p(0, 0.4, 0.9, false) * n);
  const k1 = Math.floor(c.p(1, 0, 0.8, false) * n);
  const k2 = Math.floor(c.p(2, 0, 0.6, false) * n);
  const al = Math.min(...ang) - 0.5;
  const ah = Math.max(...ang) + 0.5;
  const dl = Math.min(...disp) * 1.15;
  const dh = Math.max(...disp) * 1.15;
  const hv = Math.max(...heart.map(Math.abs)) * 1.2;
  return (
    <Scene part="PHYSICS" num={7} title="From angle to millimetres" card={{ do: ["Unwrap the angle, scale by λ/4π", 0], get: ["Chest displacement in millimetres", 1], means: ["Breathing: mm · heartbeat: tenths of mm", 2], key: ["scale", "0.38 mm / rad", 0] }}>
      <Plot x={170} y={40} w={560} h={220} xd={[0, 10]} yd={[-3.6, 3.6]} yticks={[-3.14, 0, 3.14]} title="Wrapped angle: jumps at ±180°" xlabel="time (s)" ylabel="rad">
        {(sx, sy) => <path d={pathOf(t, angw.map((v, i) => (i > 0 && Math.abs(v - angw[i - 1]) > 3 ? null : v)), sx, sy, k0)} stroke={MUTED} strokeWidth={2.5} fill="none" />}
      </Plot>
      <Plot x={810} y={40} w={560} h={220} xd={[0, 10]} yd={[al, ah]} o={c.p(0, 0.35, 0.5)} title="Unwrapped: continuous" xlabel="time (s)" ylabel="rad">
        {(sx, sy) => <path d={pathOf(t, ang, sx, sy, k0b)} stroke={C[0]} strokeWidth={2.5} fill="none" />}
      </Plot>
      <Plot x={170} y={380} w={760} h={260} xd={[0, 10]} yd={[dl, dh]} o={c.p(1, 0, 0.15)} title="Chest displacement (mm)" xlabel="time (s)" ylabel="mm">
        {(sx, sy) => (
          <>
            <path d={pathOf(t, disp, sx, sy, k1)} stroke={C[2]} strokeWidth={3} fill="none" />
            <text x={20} y={34} fill={C[2]} fontSize={22} opacity={c.p(1, 0.6, 0.9)}>
              breathing ≈ {iq.disp_pp.toFixed(1)} mm
            </text>
          </>
        )}
      </Plot>
      <Plot x={1010} y={380} w={360} h={260} xd={[0, 10]} yd={[-hv, hv]} o={c.p(2, 0, 0.2)} title="Heart band only (zoom)" titleColor={C[1]} xlabel="time (s)" ylabel="mm">
        {(sx, sy) => <path d={pathOf(t, heart, sx, sy, k2)} stroke={C[1]} strokeWidth={2.5} fill="none" />}
      </Plot>
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------------------- 8 rhythms
export const P8: React.FC = () => {
  const c = useCue();
  const D = useData();
  const iq = D.iq;
  const n = iq.breath.length;
  const t = range(n, 0, 1 / iq.fs);
  const br: number[] = iq.breath;
  const hr: number[] = iq.heart;
  const f: number[] = iq.spec_f;
  const s: number[] = iq.spec;
  const k = Math.floor(c.p(0, 0, 0.9, false) * n);
  let bi = 0;
  let hi = 0;
  f.forEach((x, i) => {
    if (x >= 0.08 && x <= 0.6 && s[i] > (s[bi] ?? -1e9)) bi = i;
  });
  hi = f.findIndex((x) => x >= 0.75);
  f.forEach((x, i) => {
    if (x >= 0.75 && x <= 2.5 && s[i] > s[hi]) hi = i;
  });
  const fb = f[bi];
  const q1 = c.p(1, 0, 0.5);
  const q2 = c.p(2, 0, 0.4);
  const bv = Math.max(...br.map(Math.abs)) * 1.2;
  const hv = Math.max(...hr.map(Math.abs)) * 1.2;
  return (
    <Scene part="PHYSICS" num={8} title="Breathing and heartbeat" card={{ do: ["Band-pass filters + a spectrum", 0], get: ["Breathing rate and heart rate", 1], means: ["Breathing harmonics can fool the heart band", 2], key: ["heart rate here", `${(f[hi] * 60).toFixed(0)} /min`, 1] }}>
      <Plot x={170} y={40} w={560} h={250} xd={[0, 10]} yd={[-bv, bv]} title="Breathing band (0.1–0.5 Hz)" titleColor={C[2]} xlabel="time (s)" ylabel="mm">
        {(sx, sy) => <path d={pathOf(t, br, sx, sy, k)} stroke={C[2]} strokeWidth={3} fill="none" />}
      </Plot>
      <Plot x={170} y={390} w={560} h={250} xd={[0, 10]} yd={[-hv, hv]} title="Heart band (0.8–2.5 Hz)" titleColor={C[1]} xlabel="time (s)" ylabel="mm">
        {(sx, sy) => <path d={pathOf(t, hr, sx, sy, k)} stroke={C[1]} strokeWidth={3} fill="none" />}
      </Plot>
      <Plot x={850} y={40} w={520} h={400} xd={[0, 4]} yd={[-60, 5]} o={c.p(1, 0, 0.2)} title="Spectrum of the displacement" xlabel="frequency (Hz)" ylabel="dB">
        {(sx, sy) => (
          <>
            {[2, 3, 4, 5, 6].map((h) => (
              <g key={h} opacity={q2}>
                <line x1={sx(fb * h)} x2={sx(fb * h)} y1={0} y2={400} stroke={C[2]} strokeWidth={2} strokeDasharray="7 6" />
              </g>
            ))}
            <path d={pathOf(f, s, sx, sy, Math.floor(c.p(1, 0, 0.6, false) * f.length))} stroke={C[0]} strokeWidth={2.5} fill="none" />
            <g opacity={q1}>
              <circle cx={sx(f[bi])} cy={sy(s[bi])} r={8} fill={C[2]} />
              <text x={sx(f[bi]) + 14} y={sy(s[bi]) + 8} fill={C[2]} fontSize={22}>
                breathing {(f[bi] * 60).toFixed(0)}/min
              </text>
              <circle cx={sx(f[hi])} cy={sy(s[hi])} r={8} fill={C[1]} />
              <text x={sx(f[hi]) + 14} y={sy(s[hi]) - 12} fill={C[1]} fontSize={22}>
                heart {(f[hi] * 60).toFixed(0)}/min
              </text>
            </g>
            <text x={sx(fb * 4)} y={390} fill={C[2]} fontSize={20} textAnchor="middle" opacity={q2}>
              breathing harmonics
            </text>
          </>
        )}
      </Plot>
      <div style={{ position: "absolute", left: 850, top: 520, width: 520, padding: "14px 20px", background: PANEL, borderLeft: `5px solid ${C[3]}`, borderRadius: 10, fontSize: 24, lineHeight: "34px", opacity: c.p(2, 0.4, 0.6) }}>
        <b style={{ color: C[3] }}>From our recordings:</b> the 18–35 Hz vibration of each beat gave the best radar heart rate, ≈ 0.5 /min from a chest strap.
      </div>
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------------------- 9 beats & decay
export const P9: React.FC = () => {
  const c = useCue();
  const d = useData().s11;
  const p: number[] = d.ph;
  const tt = range(p.length, 0, 0.01);
  const tk: number[] = d.tk;
  const beats: number[][] = d.beats;
  const mean = range(64).map((i) => beats.reduce((a, b) => a + b[i], 0) / beats.length);
  const q0 = c.p(0, 0, 0.5, false);
  const q0b = c.p(0, 0.4, 0.9, false);
  const plo = Math.min(...p);
  const phi = Math.max(...p);
  const bmin = Math.min(...beats.flat());
  const bmax = Math.max(...beats.flat());
  // pressure model: ejection 0.3 s up to SBP, then exponential decay over Td to DBP; Td stretched during cue 2
  const T = 0.8;
  const lv = 0.3;
  const td = interpolate(c.p(2, 0.3, 0.9), [0, 0.5, 1], [T - lv, T - lv + 0.25, T - lv]);
  const tau = 1.6;
  const sbp = 120;
  const dbp = sbp * Math.exp(-td / tau);
  const cyc = (t: number) => {
    const u = t % (lv + td);
    if (u < lv) return dbp + (sbp - dbp) * Math.sin((Math.PI / 2) * (u / lv));
    return sbp * Math.exp(-(u - lv) / tau);
  };
  const tp = range(300, 0, (2 * (lv + td)) / 300);
  const q1 = c.p(1, 0, 0.8, false);
  return (
    <Scene part="PHYSICS" num={9} title="One beat, up close" card={{ do: ["Cut and align every heartbeat", 0], get: ["A repeatable beat shape and its timing", 1], means: ["Longer decay → lower diastolic", 2], key: ["Windkessel", "DBP = SBP·e^(−Td/τ)", 2] }}>
      <Plot x={170} y={40} w={560} h={230} xd={[0, 10]} yd={[plo - 0.1, phi + 0.1]} title="Chest displacement with beat marks" xlabel="time (s)">
        {(sx, sy) => (
          <>
            {tk.map((v, i) => (
              <line key={i} x1={sx(v)} x2={sx(v)} y1={0} y2={230} stroke={C[3]} strokeWidth={2.5} opacity={clamp(q0 * tk.length - i)} />
            ))}
            <path d={pathOf(tt, p, sx, sy)} stroke={C[0]} strokeWidth={2} fill="none" />
          </>
        )}
      </Plot>
      <Plot x={170} y={390} w={560} h={250} xd={[0, 63]} yd={[bmin * 1.1, bmax * 1.1]} o={c.p(0, 0.35, 0.5)} title="All beats aligned + their average" xlabel="one heart cycle →">
        {(sx, sy) => (
          <>
            {beats.map((b, i) => (
              <path key={i} d={pathOf(range(64), b, sx, sy)} stroke={MUTED} strokeWidth={1.5} fill="none" opacity={0.6 * clamp(q0b * beats.length - i)} />
            ))}
            <path d={pathOf(range(64), mean, sx, sy)} stroke={C[3]} strokeWidth={4.5} fill="none" opacity={q0b >= 0.99 ? 1 : 0} />
          </>
        )}
      </Plot>
      <Plot x={850} y={40} w={520} h={460} xd={[0, 2 * (T - lv + 0.25 + lv)]} yd={[50, 135]} o={c.p(1, 0, 0.2)} title="Arterial pressure, two beats (model)" xlabel="time (s)" ylabel="mmHg">
        {(sx, sy) => (
          <>
            <path d={pathOf(tp, tp.map(cyc), sx, sy, Math.floor(q1 * 300) + (c.idx >= 2 ? 300 : 0))} stroke={C[4]} strokeWidth={3.5} fill="none" />
            <g opacity={c.p(1, 0.5, 0.8)}>
              <line x1={sx(0)} x2={sx(lv)} y1={sy(sbp) - 18} y2={sy(sbp) - 18} stroke={C[1]} strokeWidth={3} />
              <text x={sx(lv / 2)} y={sy(sbp) - 26} fill={C[1]} fontSize={20} textAnchor="middle">
                ejection
              </text>
              <line x1={sx(lv)} x2={sx(lv + td)} y1={sy(dbp) + 26} y2={sy(dbp) + 26} stroke={C[2]} strokeWidth={3} />
              <text x={sx(lv + td / 2)} y={sy(dbp) + 52} fill={C[2]} fontSize={20} textAnchor="middle">
                decay time Td
              </text>
              <text x={sx(2 * (lv + td)) - 6} y={sy(sbp) + 6} fill={INK} fontSize={22} textAnchor="end">
                SBP {sbp}
              </text>
              <text x={sx(lv + td) + 8} y={sy(dbp) + 4} fill={INK} fontSize={22}>
                DBP {dbp.toFixed(0)}
              </text>
            </g>
          </>
        )}
      </Plot>
      <div style={{ position: "absolute", left: 850, top: 580, width: 520, fontSize: 24, lineHeight: "34px", color: INK2, opacity: c.p(2, 0.6, 0.8) }}>
        In our 15-person study this radar-timed decay was the <b style={{ color: C[3] }}>first feature to beat the population average</b> for diastolic pressure.
      </div>
    </Scene>
  );
};

