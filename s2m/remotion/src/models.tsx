// Part 2 (models): spectral pictures -> model inputs (3-D tensors) -> inside a network + ensemble -> result -> lessons.
import React from "react";
import { Img, interpolate, staticFile } from "remotion";
import { C, FONT, GRID, INK, INK2, Label, MONO, MUTED, PANEL, Plot, Scene, pathOf, range, shapeTxt, useCue, useData } from "./kit";

const clamp = (v: number) => Math.max(0, Math.min(1, v));

// ---------------------------------------------------------------------------------------------------------- M1 pictures
export const M1: React.FC = () => {
  const c = useCue();
  const D = useData();
  const d = D.s8;
  const extra: { name: string; img: string }[] = D.s10;
  const pageB = c.p(2, 0.08, 0.18);
  const A = 1 - c.p(2, 0, 0.08);
  const tapD: number[][] = d.tap_dbp;
  const tapS: number[][] = d.tap_sbp;
  const tv = Math.max(...tapD.flat().map(Math.abs), ...tapS.flat().map(Math.abs)) * 1.1;
  const f: number[] = d.f;
  const P: number[] = d.P;
  const starts: number[] = D.s7.starts;
  const kern = c.p(3, 0.1, 0.9, false);
  return (
    <Scene part="MODELS" num={1} title="Turning motion into pictures" card={{ do: ["10-s windows → low-noise spectra", 0], get: ["A distance × frequency picture per antenna", 2], means: ["A CNN can read radar like an image", 3], key: ["one picture", "18 × 40", 2] }}>
      {A > 0.01 ? (
        <div style={{ position: "absolute", inset: 0, opacity: A }}>
          <div style={{ position: "absolute", left: 170, top: 10, width: 1200, height: 56, background: PANEL }}>
            {starts.map((a, i) => (
              <div key={i} style={{ position: "absolute", left: ((a + 0.1) / D.L) * 1200, width: (9.8 / D.L) * 1200 * clamp(c.p(0, 0, 0.5, false) * 3 - i), top: 5, height: 46, background: C[i] + "66", borderRadius: 6, fontSize: 22, textAlign: "center", lineHeight: "46px", overflow: "hidden", whiteSpace: "nowrap" }}>
                window {i + 1} · 10 s
              </div>
            ))}
          </div>
          <Plot x={190} y={170} w={330} h={170} xd={[0, 4]} yd={[-tv, tv]} yticks={[]} o={c.p(0, 0.4, 0.6)} title="3 tapers × 4 s (DBP)" xlabel="s">
            {(sx, sy) => tapD.map((tp, i) => <path key={i} d={pathOf(range(tp.length, 0, 4 / tp.length), tp, sx, sy)} stroke={C[i]} strokeWidth={2.5} fill="none" />)}
          </Plot>
          <Plot x={190} y={450} w={330} h={170} xd={[0, 10]} yd={[-tv, tv]} yticks={[]} o={c.p(0, 0.6, 0.8)} title="5 tapers × 10 s (SBP)" xlabel="s">
            {(sx, sy) => tapS.map((tp, i) => <path key={i} d={pathOf(range(tp.length, 0, 10 / tp.length), tp, sx, sy)} stroke={C[i]} strokeWidth={2.5} fill="none" />)}
          </Plot>
          <Plot x={640} y={170} w={730} h={450} xd={[0.1, 100]} xlog yd={[Math.min(...P) - 0.5, Math.max(...P) + 0.8]} o={c.p(1, 0, 0.2)} title="Spectrum at the chest → 40 log-spaced cells" xlabel="frequency (Hz)" ylabel="log power">
            {(sx, sy) => (
              <>
                {(d.cells as number[]).slice(0, Math.floor(c.p(1, 0.3, 0.9, false) * 41)).map((cc, i) => (
                  <line key={i} x1={sx(cc)} x2={sx(cc)} y1={0} y2={450} stroke={INK2} strokeWidth={1} opacity={0.4} />
                ))}
                <path d={pathOf(f, P, sx, sy, Math.floor(c.p(1, 0, 0.6, false) * f.length))} stroke={C[0]} strokeWidth={3} fill="none" />
              </>
            )}
          </Plot>
        </div>
      ) : null}
      {pageB > 0.01 ? (
        <div style={{ position: "absolute", inset: 0, opacity: pageB }}>
          <div style={{ position: "absolute", left: 170, top: 0, fontSize: 25, fontWeight: 600 }}>12 antennas → 12 pictures (distance ↑, frequency →)</div>
          {range(12).map((ch) => {
            const col = ch % 6;
            const row = Math.floor(ch / 6);
            const o = clamp(c.p(2, 0, 0.6, false) * 12 - ch);
            return (
              <div key={ch} style={{ position: "absolute", left: 170 + col * 132, top: 60 + row * 300, width: 118, opacity: o }}>
                <div style={{ fontSize: 19, color: INK2, marginBottom: 4 }}>ch {ch + 1}</div>
                <Img src={staticFile(d.dbp[ch])} style={{ width: 118, height: 240, imageRendering: "pixelated", display: "block" }} />
                {ch === 0 && kern > 0 ? (
                  <div style={{ position: "absolute", left: 6 + (kern * 4 % 1) * 80, top: 26 + Math.floor(kern * 4) * 50, width: 30, height: 40, border: `3px solid ${C[3]}`, boxShadow: `0 0 12px ${C[3]}` }} />
                ) : null}
              </div>
            );
          })}
          <div style={{ position: "absolute", left: 990, top: 0, fontSize: 25, fontWeight: 600, opacity: c.p(2, 0.5, 0.8) }}>+ extra maps (DBP)</div>
          {extra.map((e, i) => (
            <div key={i} style={{ position: "absolute", left: 990 + (i % 2) * 196, top: 60 + Math.floor(i / 2) * 300, width: 180, opacity: c.p(2, 0.5 + i * 0.1, 0.7 + i * 0.1) }}>
              <div style={{ fontSize: 18, color: C[i], marginBottom: 4, whiteSpace: "nowrap" }}>{e.name}</div>
              <Img src={staticFile(e.img)} style={{ width: 180, height: 240, imageRendering: "pixelated", display: "block" }} />
            </div>
          ))}
          <Label x={170} y={660} size={24} color={C[3]} o={c.p(3, 0.1, 0.3)}>
            ▢ a CNN slides small filters over each picture, looking for local patterns
          </Label>
        </div>
      ) : null}
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------------------- M2 tensors
type Net = { key: string; title: string; desc: string; params: number; kind: "map" | "beat"; shape: number[]; slices: string[]; used?: number };

const TensorStack: React.FC<{ net: Net; u: number }> = ({ net, u }) => {
  const isMap = net.kind === "map";
  const [n, rows, cols] = isMap ? [net.shape[0], net.shape[1], net.shape[2]] : [net.shape[0], net.shape[1], net.shape[3]];
  const w = isMap ? 480 : 430;
  const h = isMap ? Math.min(380, Math.max(120, rows * 24)) : 280;
  const gap = Math.max(6, Math.min(26, 400 / n));
  const depth = gap * (n - 1);
  const ang = interpolate(u, [0, 1], [-60, 26]);
  const used = isMap ? n : (net.used ?? 0);
  return (
    <div style={{ position: "absolute", left: 60, top: 0, width: 820, height: 720, perspective: 2000 }}>
      <div style={{ position: "absolute", left: 430 - w / 2, top: 340 - h / 2, width: w, height: h, transformStyle: "preserve-3d", transform: `rotateX(-20deg) rotateY(${ang}deg)` }}>
        {range(n).map((i) => {
          const q = clamp(clamp(u / 0.35) * n - i * 0.6 + 1);
          const has = i < net.slices.length && i < used;
          return (
            <div key={i} style={{ position: "absolute", inset: 0, transform: `translateZ(${depth / 2 - i * gap + (1 - q) * 300}px)`, opacity: q * (has ? 0.92 : 0.3), border: `1.5px solid ${has ? INK + "aa" : MUTED}`, background: has ? "transparent" : PANEL, boxSizing: "border-box" }}>
              {has ? <Img src={staticFile(net.slices[i])} style={{ width: "100%", height: "100%", imageRendering: "pixelated", display: "block" }} /> : null}
            </div>
          );
        })}
        <div style={{ position: "absolute", left: 0, width: w, top: h + 12, transform: `translateZ(${depth / 2}px)`, textAlign: "center", fontSize: 24, color: INK2, whiteSpace: "nowrap" }}>
          ← {cols} {isMap ? "frequency cells" : "points per beat"} →
        </div>
        <div style={{ position: "absolute", left: -230, width: 210, top: h / 2 - 16, transform: `translateZ(${depth / 2}px)`, textAlign: "right", fontSize: 24, color: INK2, whiteSpace: "nowrap" }}>
          {rows} {isMap ? "distance bins" : "channels"}
        </div>
      </div>
    </div>
  );
};

export const M2: React.FC = () => {
  const c = useCue();
  const nets: Net[] = useData().s13;
  const pick = ["XSxikdO_sbp", "BSXaDHn_dbp", "RBS20t_sbp"];
  const k = Math.min(c.idx, 3);
  const net = nets.find((n) => n.key === pick[Math.min(k, 2)]) ?? nets[0];
  const ce = c.cue(Math.min(k, 2));
  const end = k < 2 ? c.cue(k + 1).start : c.cue(3).start;
  const u = clamp((c.s - ce.start) / Math.max(0.5, end - ce.start));
  const o = interpolate(u, [0, 0.06, 0.94, 1], [0, 1, 1, k < 3 ? 0 : 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const isMap = net.kind === "map";
  const dims = isMap ? [`${net.shape[0]} channels`, `${net.shape[1]} distance bins`, `${net.shape[2]} frequency cells`] : [`${net.shape[0]} beat slots (${net.used} filled)`, `${net.shape[1]} channels`, `${net.shape[2]} bands`, `${net.shape[3]} points per beat`];
  const table = k >= 3;
  const tq = c.p(3, 0, 0.3);
  return (
    <Scene part="MODELS" num={2} title="What the networks receive" card={{ do: ["Stack the pictures into input blocks", 0], get: ["9 networks, 3 kinds of input", 2], means: ["12 members each, answers averaged", 3], key: ["deepest input", "53 × 5 × 40", 1] }}>
      {!table ? (
        <div style={{ position: "absolute", inset: 0, opacity: o }}>
          <TensorStack net={net} u={u} />
          <div style={{ position: "absolute", left: 900, top: 40, width: 480 }}>
            <div style={{ fontSize: 22, color: MUTED }}>{net.key}</div>
            <div style={{ fontSize: 36, fontWeight: 700, marginTop: 4 }}>{net.title}</div>
            <div style={{ fontSize: 24, color: INK2, marginTop: 8 }}>{net.desc}</div>
            <div style={{ fontSize: 20, color: MUTED, marginTop: 34 }}>input shape</div>
            <div style={{ fontSize: 56, fontFamily: MONO, fontWeight: 700, color: C[3] }}>{shapeTxt(net.shape)}</div>
            {dims.map((s, j) => (
              <div key={j} style={{ fontSize: 25, marginTop: 8, display: "flex", gap: 12, alignItems: "center" }}>
                <div style={{ width: 12, height: 12, borderRadius: 6, background: j === 0 ? (isMap ? C[0] : C[2]) : INK2 }} />
                {s}
              </div>
            ))}
          </div>
        </div>
      ) : (
        <div style={{ position: "absolute", left: 170, top: 10, width: 1210, opacity: tq }}>
          <div style={{ display: "grid", gridTemplateColumns: "230px 1fr 290px 120px", fontSize: 24, rowGap: 6 }}>
            {["network", "role", "input", "params"].map((h) => (
              <div key={h} style={{ color: MUTED, fontSize: 20, letterSpacing: 1, textTransform: "uppercase", paddingBottom: 6, borderBottom: `1.5px solid ${GRID}` }}>
                {h}
              </div>
            ))}
            {nets.map((nn, i) => {
              const ro = clamp(c.p(3, 0, 0.6, false) * 9 - i);
              const col = nn.kind === "beat" ? C[2] : nn.key.endsWith("dbp") ? C[1] : C[0];
              return (
                <React.Fragment key={nn.key}>
                  <div style={{ opacity: ro, fontFamily: MONO, color: col, fontWeight: 700, lineHeight: "54px" }}>{nn.key}</div>
                  <div style={{ opacity: ro, color: INK2, lineHeight: "54px" }}>{nn.title}</div>
                  <div style={{ opacity: ro, fontFamily: MONO, color: C[3], fontWeight: 700, lineHeight: "54px" }}>{shapeTxt(nn.shape)}</div>
                  <div style={{ opacity: ro, fontFamily: MONO, color: INK2, lineHeight: "54px", textAlign: "right" }}>{(nn.params / 1e6).toFixed(2)} M</div>
                </React.Fragment>
              );
            })}
          </div>
        </div>
      )}
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------------------- M3 inside + ensemble + result
const Box: React.FC<{ x: number; y: number; w: number; label: string; value: string; col: string; o: number; big?: boolean }> = ({ x, y, w, label, value, col, o, big }) => (
  <div style={{ position: "absolute", left: x, top: y, width: w, padding: "8px 14px", background: PANEL, borderRadius: 10, border: `2px solid ${col}`, opacity: o, boxSizing: "border-box" }}>
    <div style={{ fontSize: 19, color: INK2, whiteSpace: "nowrap" }}>{label}</div>
    <div style={{ fontSize: big ? 36 : 28, fontFamily: MONO, fontWeight: 700, color: col }}>{value}</div>
  </div>
);

export const M3: React.FC = () => {
  const c = useCue();
  const D = useData();
  const s15 = D.s15;
  const m = s15.members;
  const seq: { name: string; shape: number[] }[] = D.s14.seq;
  const pageB = c.p(2, 0.08, 0.18);
  const A = 1 - c.p(2, 0, 0.08);
  const hl = c.p(0, 0.05, 0.95, false) * seq.length;
  const e = c.p(1, 0, 0.9, false);
  const f1 = (v: number) => v.toFixed(1);
  const beatS = m.R20T18A ?? 0;
  const vals = [s15.sbp, s15.omron.sbp, s15.dbp, s15.omron.dbp];
  const hi = Math.max(s15.sbp, s15.omron.sbp) * 1.18;
  const q2 = c.p(2, 0.1, 0.6);
  const pts: { point: string; x_cm: number; y_cm: number; sbp: number; dbp: number; sbp_ref: number; dbp_ref: number }[] = s15.points;
  // block geometry of each layer (per member)
  const geo = seq.map((s) => {
    const sh = s.shape;
    if (sh.length === 3 && sh[0] === 14) return { ch: 14, r: sh[1], cl: sh[2] };
    if (sh.length === 4) return { ch: sh[1] / 12, r: sh[2], cl: sh[3] };
    return { ch: 1, r: sh[2], cl: 1 };
  });
  let gx = 170;
  const xs = geo.map((g) => {
    const x = gx;
    gx += Math.max(26, g.cl * 3.2) + 52;
    return x;
  });
  return (
    <Scene part="MODELS" num={3} title="Inside the networks, and the verdict" card={{ do: ["Layers → one number per member → ensemble", 0], get: [`Radar ${s15.sbp.toFixed(0)}/${s15.dbp.toFixed(0)} · cuff ${s15.omron.sbp.toFixed(0)}/${s15.omron.dbp.toFixed(0)}`, 2], means: ["Reads high: chest farther than in training", 3], key: ["mean error, 9 positions", s15.mae ? `${s15.mae.sbp.toFixed(0)} / ${s15.mae.dbp.toFixed(0)} mmHg` : "", 3] }}>
      {A > 0.01 ? (
        <div style={{ position: "absolute", inset: 0, opacity: A }}>
          <div style={{ position: "absolute", left: 170, top: 0, fontSize: 24, fontWeight: 600 }}>SBP map network, one member</div>
          <svg width={1400} height={250} style={{ position: "absolute", left: 0, top: 40 }}>
            {geo.map((g, i) => {
              const w = Math.max(10, g.cl * 3.2);
              const h = g.cl === 1 && g.r > 20 ? Math.min(180, g.r * 1.2) : g.r * 16;
              const on = clamp(hl - i + 1);
              const cur = Math.floor(hl) === i;
              const layers = Math.min(5, Math.max(1, Math.round(Math.log2(g.ch + 1))));
              return (
                <g key={i} opacity={0.3 + 0.7 * on}>
                  {range(layers).map((l) => (
                    <rect key={l} x={xs[i] + l * 6} y={110 - h / 2 - l * 6} width={w} height={h} fill={cur ? C[0] + "66" : PANEL} stroke={cur ? C[0] : INK2} strokeWidth={1.5} />
                  ))}
                  <text x={xs[i] + w / 2} y={215} fill={cur ? INK : MUTED} fontSize={17} textAnchor="middle" fontFamily={FONT}>
                    {seq[i].name.replace("pool to a vector", "pool").replace("dense layer", "dense").replace("convolution", "conv").replace("down-sample", "down")}
                  </text>
                  <text x={xs[i] + w / 2} y={240} fill={cur ? C[3] : MUTED} fontSize={16} textAnchor="middle" fontFamily={MONO}>
                    {g.cl > 1 ? `${g.ch}×${g.r}×${g.cl}` : `${g.r}`}
                  </text>
                </g>
              );
            })}
          </svg>
          {/* ensemble diagram */}
          <div style={{ position: "absolute", left: 170, top: 330, fontSize: 24, fontWeight: 600, opacity: c.p(1, 0, 0.1) }}>The ensemble</div>
          <svg width={1400} height={420} style={{ position: "absolute", left: 0, top: 330, opacity: c.p(1, 0, 0.1) }}>
            {[
              [440, 70, 620, 100, 0.1],
              [440, 150, 620, 110, 0.15],
              [860, 105, 1000, 150, 0.35],
              [440, 230, 1000, 170, 0.35],
              [440, 310, 1000, 330, 0.6],
              [440, 390, 1000, 350, 0.6],
            ].map(([x1, y1, x2, y2, a], i) => (
              <path key={i} d={`M${x1},${y1} C${(x1 + x2) / 2},${y1} ${(x1 + x2) / 2},${y2} ${x2},${y2}`} stroke={i < 4 ? C[0] : C[1]} strokeWidth={3} fill="none" opacity={clamp((e - (a as number)) * 4)} />
            ))}
          </svg>
          <Box x={170} y={370} w={270} label="XSxikdO (SBP map)" value={f1(m.XSxikdO_sbp)} col={C[0]} o={c.p(1, 0, 0.1)} />
          <Box x={170} y={450} w={270} label="PSxi (SBP map)" value={f1(m.PSxi_sbp)} col={C[0]} o={c.p(1, 0.05, 0.15)} />
          <Box x={620} y={400} w={240} label="A3 = 17.5% / 82.5%" value={f1(m.A3)} col={C[0]} o={c.p(1, 0.1, 0.2)} />
          <Box x={170} y={530} w={270} label="beat model (SBP)" value={f1(beatS)} col={C[2]} o={c.p(1, 0.25, 0.35)} />
          <Box x={1000} y={440} w={370} label="SBP: 85/15 mix, ×1.1 around mean" value={`${f1(s15.sbp)}`} col={C[0]} o={c.p(1, 0.35, 0.45)} big />
          <Box x={170} y={610} w={270} label="ridge G1 (3 DBP map nets)" value={f1(m.G1)} col={C[1]} o={c.p(1, 0.5, 0.6)} />
          <Box x={170} y={690} w={270} label="beat model (DBP)" value={f1(m.RBN16gB)} col={C[2]} o={c.p(1, 0.55, 0.65)} />
          <Box x={1000} y={620} w={370} label="DBP: 44/56 mix, ×1.3 around mean" value={`${f1(s15.dbp)}`} col={C[1]} o={c.p(1, 0.65, 0.75)} big />
        </div>
      ) : null}
      {pageB > 0.01 ? (
        <div style={{ position: "absolute", inset: 0, opacity: pageB }}>
          <Plot x={210} y={60} w={420} h={520} xd={[-0.6, 1.6]} xticks={[]} yd={[0, hi]} yticks={[0, 50, 100, 150]} title="This measurement (mmHg)">
            {(sx, sy) => (
              <>
                {vals.map((v, j) => {
                  const xc = (j < 2 ? 0 : 1) + (j % 2 === 0 ? -0.22 : 0.22);
                  const y1 = sy(v * q2);
                  return (
                    <g key={j}>
                      <rect x={sx(xc) - 40} width={80} y={y1} height={sy(0) - y1} rx={6} fill={j % 2 === 0 ? C[0] : MUTED} />
                      <text x={sx(xc)} y={y1 - 12} fill={INK} fontSize={26} textAnchor="middle" opacity={q2 > 0.98 ? 1 : 0}>
                        {v.toFixed(0)}
                      </text>
                    </g>
                  );
                })}
              </>
            )}
          </Plot>
          <Label x={210} y={592} w={210} size={26} align="center">
            SBP
          </Label>
          <Label x={420} y={592} w={210} size={26} align="center">
            DBP
          </Label>
          <div style={{ position: "absolute", left: 230, top: 650, display: "flex", gap: 24, fontSize: 22, color: INK2 }}>
            <span>
              <b style={{ color: C[0] }}>■</b> radar
            </span>
            <span>
              <b style={{ color: MUTED }}>■</b> cuff
            </span>
          </div>
          <div style={{ position: "absolute", left: 720, top: 20, fontSize: 24, fontWeight: 600, opacity: c.p(3, 0, 0.2) }}>All 9 positions: radar / cuff</div>
          {pts.map((p, j) => {
            const on = c.p(3, 0.05 + 0.05 * j, 0.12 + 0.05 * j);
            const col = Math.round((p.y_cm + 5) / 5);
            const row = Math.round((p.x_cm - 47.5) / 2.5);
            return (
              <div key={p.point} style={{ position: "absolute", left: 720 + col * 222, top: 70 + row * 130, width: 206, height: 112, borderRadius: 10, background: PANEL, border: `2px solid ${p.point === D.point ? C[0] : GRID}`, opacity: on, textAlign: "center" }}>
                <div style={{ fontSize: 31, fontWeight: 700, marginTop: 14 }}>
                  {p.sbp.toFixed(0)}/{p.dbp.toFixed(0)}
                </div>
                <div style={{ fontSize: 25, color: MUTED }}>
                  {p.sbp_ref.toFixed(0)}/{p.dbp_ref.toFixed(0)}
                </div>
              </div>
            );
          })}
          <div style={{ position: "absolute", left: 720, top: 480, width: 650, fontSize: 24, lineHeight: "34px", color: INK2, opacity: c.p(3, 0.6, 0.8) }}>
            Every position reads high. The chest sat at <b style={{ color: C[3] }}>{D.s9.chest_cm.toFixed(0)} cm</b>, far from the training example (~42 cm): a distance the models rarely saw.
          </div>
        </div>
      ) : null}
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------------------- End: lessons
export const End: React.FC = () => {
  const c = useCue();
  const tiles: [string, string, string, string, number][] = [
    ["✓", "Timing is reliable", "Breathing, heart rate and the timing of each beat. Best radar heart rate ≈ 0.5 /min from a chest strap.", C[2], 0],
    ["✗", "Absolute BP across people is hard", "In our 15-person study most deep networks did no better than predicting the population average.", C[1], 1],
    ["→", "Physiology and calibration help", "Decay-time (Windkessel) model; one cuff reading for calibration brought errors to ≈ 3 mmHg.", C[3], 2],
  ];
  return (
    <Scene part="SUMMARY" title="What we have learned">
      {tiles.map(([icon, h, t, col, k], i) => {
        const o = c.p(k, 0, 0.3);
        return (
          <div key={h} style={{ position: "absolute", left: 120 + i * 570, top: 40, width: 530, height: 440, padding: "28px 30px", background: PANEL, borderRadius: 16, borderTop: `6px solid ${col}`, opacity: o, translate: `0px ${(1 - o) * 30}px`, boxSizing: "border-box" }}>
            <div style={{ fontSize: 76, color: col, fontWeight: 700, lineHeight: "80px" }}>{icon}</div>
            <div style={{ fontSize: 38, fontWeight: 700, marginTop: 14, lineHeight: "46px" }}>{h}</div>
            <div style={{ fontSize: 27, color: INK2, marginTop: 18, lineHeight: "38px" }}>{t}</div>
          </div>
        );
      })}
      <div style={{ position: "absolute", left: 120, top: 540, width: 1680, textAlign: "center", fontSize: 40, fontWeight: 600, lineHeight: "54px", opacity: c.p(3, 0, 0.3) }}>
        Next: <span style={{ color: C[3] }}>calibration in the protocol · more subjects · range-robust model inputs</span>
      </div>
    </Scene>
  );
};

