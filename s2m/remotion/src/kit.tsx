// Shared look, voice-cue timing and small SVG chart pieces for every scene.
import React, { createContext, useContext } from "react";
import { AbsoluteFill, Easing, Img, interpolate, staticFile, useCurrentFrame, useVideoConfig } from "remotion";

// ------------------------------------------------------------------ theme (dark)
export const BG = "#1a1a19";
export const PANEL = "#222220";
export const INK = "#f0efec";
export const INK2 = "#c3c2b7";
export const MUTED = "#8f8e86";
export const GRID = "#3a3a37";
export const C = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"];
export const FONT = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif";
export const MONO = "Consolas, 'Cascadia Mono', 'DejaVu Sans Mono', monospace";
export const BIN_CM = 4.682;

// ------------------------------------------------------------------ data + voice
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Data = any;
export type Cue = { text: string; file: string; start: number; dur: number };
export type SceneVoice = { id: string; duration: number; cues: Cue[] };
export type Voice = { voice: string; rate: string; scenes: SceneVoice[] };

const DataCtx = createContext<Data>(null);
export const DataProvider = DataCtx.Provider;
export const useData = (): Data => useContext(DataCtx);

const SceneCtx = createContext<SceneVoice>({ id: "", duration: 10, cues: [] });
export const SceneProvider = SceneCtx.Provider;

const clamp01 = { extrapolateLeft: "clamp" as const, extrapolateRight: "clamp" as const };
const EASE = Easing.bezier(0.45, 0, 0.25, 1);

/** Timing helpers bound to the narration of the current scene. */
export const useCue = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const sc = useContext(SceneCtx);
  const s = frame / fps;
  const n = sc.cues.length;
  const cue = (k: number) => sc.cues[Math.max(0, Math.min(n - 1, k))] ?? { start: 0, dur: sc.duration, text: "", file: "" };
  /** progress 0..1 over [a, b] of cue k (fractions of its spoken duration; b may exceed 1) */
  const p = (k: number, a = 0, b = 1, ease = true) => {
    const c = cue(k);
    const x0 = c.start + a * c.dur;
    const x1 = Math.max(x0 + 1e-3, c.start + b * c.dur);
    return interpolate(s, [x0, x1], [0, 1], { ...clamp01, easing: ease ? EASE : Easing.linear });
  };
  let idx = 0;
  for (let k = 0; k < n; k++) if (s >= sc.cues[k].start - 0.05) idx = k;
  return { s, p, idx, n, cue, at: (k: number) => s >= cue(k).start - 0.05 };
};

/** whole-scene progress, 0..1 */
export const useT = () => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();
  return frame / Math.max(1, durationInFrames - 1);
};

export const ph = (t: number, a: number, b: number, ease = true) =>
  interpolate(t, [a, Math.max(a + 1e-6, b)], [0, 1], { ...clamp01, easing: ease ? EASE : Easing.linear });

export const shapeTxt = (s: number[]) => "(" + s.join(", ") + ")";
export const range = (n: number, a = 0, step = 1) => Array.from({ length: n }, (_, i) => a + i * step);

// ------------------------------------------------------------------ scene frame: header, step card, caption
/** what this step does, what comes out, what it means (+ one number), each shown from its narration cue */
export type Card = { do: [string, number]; get: [string, number]; means: [string, number]; key?: [string, string, number] };

const StepCard: React.FC<{ card: Card }> = ({ card }) => {
  const c = useCue();
  const rows: [string, string, number, string][] = [
    ["WHAT WE DO", card.do[0], card.do[1], C[0]],
    ["WHAT COMES OUT", card.get[0], card.get[1], C[2]],
    ["WHAT IT MEANS", card.means[0], card.means[1], C[3]],
  ];
  return (
    <div style={{ position: "absolute", left: 1450, top: 170, width: 390 }}>
      {rows.map(([h, t, k, col]) => {
        const o = c.p(k, 0, 0.25);
        const now = c.idx === k || (k === card.means[1] && c.idx > k);
        return (
          <div
            key={h}
            style={{
              opacity: 0.25 + 0.75 * o,
              marginBottom: 18,
              padding: "14px 20px",
              borderRadius: 12,
              background: PANEL,
              borderLeft: `6px solid ${o > 0.01 ? col : GRID}`,
              boxShadow: now && o > 0.5 ? `0 0 0 1.5px ${col}66` : "none",
            }}
          >
            <div style={{ fontSize: 19, letterSpacing: 1.5, color: col, fontWeight: 700 }}>{h}</div>
            <div style={{ fontSize: 27, lineHeight: "36px", color: o > 0.01 ? INK : MUTED, marginTop: 4 }}>{o > 0.01 ? t : "…"}</div>
          </div>
        );
      })}
      {card.key ? (
        <div style={{ opacity: c.p(card.key[2], 0.2, 0.5), marginTop: 6, padding: "10px 20px" }}>
          <div style={{ fontSize: 19, letterSpacing: 1.5, color: MUTED, fontWeight: 700 }}>{card.key[0]}</div>
          <div style={{ fontSize: 44, fontFamily: MONO, fontWeight: 700, color: C[3] }}>{card.key[1]}</div>
        </div>
      ) : null}
    </div>
  );
};

export const Scene: React.FC<{ part: string; num?: number; title: string; card?: Card; children: React.ReactNode }> = ({ part, num, title, card, children }) => {
  const t = useT();
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const fade = interpolate(frame, [0, 0.25 * fps, durationInFrames - 0.25 * fps, durationInFrames], [0, 1, 1, 0], clamp01);
  return (
    <AbsoluteFill style={{ backgroundColor: BG, fontFamily: FONT, color: INK }}>
      <AbsoluteFill style={{ opacity: fade }}>
        <div style={{ position: "absolute", left: 80, top: 40, right: 80, display: "flex", alignItems: "baseline", gap: 26 }}>
          <div style={{ fontSize: 28, fontWeight: 700, color: C[0], letterSpacing: 1.5 }}>
            {part}
            {num ? ` · ${num}` : ""}
          </div>
          <div style={{ fontSize: 52, fontWeight: 700 }}>{title}</div>
        </div>
        <div style={{ position: "absolute", left: 80, right: 80, top: 118, height: 3, background: GRID }}>
          <div style={{ width: `${t * 100}%`, height: 3, background: C[0] }} />
        </div>
        <div style={{ position: "absolute", left: 0, top: 140, width: 1920, height: 750 }}>{children}</div>
        {card ? <StepCard card={card} /> : null}
        <Caption />
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

/** Spoken sentence as a subtitle, two lines max. */
export const Caption: React.FC<{ top?: number }> = ({ top = 920 }) => {
  const c = useCue();
  return (
    <div style={{ position: "absolute", left: 140, right: 140, top, height: 104 }}>
      {range(c.n).map((k) => {
        const cu = c.cue(k);
        const nx = k + 1 < c.n ? c.cue(k + 1).start : cu.start + cu.dur + 5;
        const o = interpolate(c.s, [cu.start - 0.05, cu.start + 0.15, nx - 0.12, nx], [0, 1, 1, 0], clamp01);
        return o <= 0 ? null : (
          <div
            key={k}
            style={{
              position: "absolute",
              inset: 0,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              textAlign: "center",
              fontSize: 33,
              lineHeight: "46px",
              color: INK,
              opacity: o,
            }}
          >
            {cu.text}
          </div>
        );
      })}
    </div>
  );
};

// ------------------------------------------------------------------ scales and ticks
export type Scale = ((v: number) => number) & { domain: [number, number]; log: boolean };

export const scale = (d: [number, number], r: [number, number], log = false): Scale => {
  const f = (v: number) => {
    const a = log ? Math.log10(d[0]) : d[0];
    const b = log ? Math.log10(d[1]) : d[1];
    const x = log ? Math.log10(Math.max(v, 1e-30)) : v;
    return r[0] + ((x - a) / (b - a)) * (r[1] - r[0]);
  };
  return Object.assign(f, { domain: d, log });
};

const niceTicks = (a: number, b: number, n = 5) => {
  const span = Math.abs(b - a);
  const raw = span / n;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  const step = (m >= 5 ? 10 : m >= 2 ? 5 : m >= 1.5 ? 2 : 1) * p;
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Number(v.toFixed(10)));
  return out;
};

const logTicks = (a: number, b: number) => {
  const out: number[] = [];
  const few = Math.log10(b / a) < 2.5;
  for (let e = Math.floor(Math.log10(a)); e <= Math.ceil(Math.log10(b)); e++) {
    for (const m of few ? [1, 2, 5] : [1]) {
      const v = m * Math.pow(10, e);
      if (v >= a * 0.999 && v <= b * 1.001) out.push(v);
    }
  }
  return out;
};

const tickLabel = (v: number) => {
  if (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-2 && v !== 0)) return v.toExponential(0).replace("e+", "e");
  return String(Number(v.toPrecision(4)));
};

// ------------------------------------------------------------------ Plot: axes in SVG, optional heatmap image underneath
export type PlotProps = {
  x: number;
  y: number;
  w: number;
  h: number;
  xd: [number, number];
  yd: [number, number];
  xlog?: boolean;
  ylog?: boolean;
  title?: string;
  titleColor?: string;
  xlabel?: string;
  ylabel?: string;
  noYTicks?: boolean;
  xticks?: number[];
  yticks?: number[];
  grid?: boolean;
  o?: number;
  img?: { src: string; reveal?: number; dir?: "down" | "right" | "up" };
  children?: (sx: Scale, sy: Scale) => React.ReactNode;
};

export const Plot: React.FC<PlotProps> = (p) => {
  const sx = scale(p.xd, [0, p.w], p.xlog);
  const sy = scale(p.yd, [p.h, 0], p.ylog);
  const xt = p.xticks ?? (p.xlog ? logTicks(p.xd[0], p.xd[1]) : niceTicks(p.xd[0], p.xd[1], Math.max(3, Math.round(p.w / 170))));
  const yt =
    p.yticks ?? (p.noYTicks ? [] : p.ylog ? logTicks(Math.min(...p.yd), Math.max(...p.yd)) : niceTicks(p.yd[0], p.yd[1], Math.max(3, Math.round(p.h / 100))));
  const rv = p.img?.reveal ?? 1;
  const clip =
    p.img?.dir === "right" ? `inset(0 ${(1 - rv) * 100}% 0 0)` : p.img?.dir === "up" ? `inset(${(1 - rv) * 100}% 0 0 0)` : `inset(0 0 ${(1 - rv) * 100}% 0)`;
  const grid = p.grid ?? !p.img;
  const fs = p.w < 400 ? 18 : 20;
  return (
    <div style={{ position: "absolute", left: p.x, top: p.y, width: p.w, height: p.h, opacity: p.o ?? 1 }}>
      {p.title ? (
        <div style={{ position: "absolute", left: 0, top: -44, fontSize: p.w < 400 ? 23 : 26, fontWeight: 600, color: p.titleColor ?? INK, whiteSpace: "nowrap" }}>
          {p.title}
        </div>
      ) : null}
      <div style={{ position: "absolute", inset: 0, background: PANEL }} />
      {p.img ? (
        <Img src={staticFile(p.img.src)} style={{ position: "absolute", inset: 0, width: p.w, height: p.h, imageRendering: "pixelated", clipPath: clip }} />
      ) : null}
      <svg width={p.w} height={p.h} style={{ position: "absolute", inset: 0, overflow: "visible" }}>
        {grid ? xt.map((v) => <line key={"gx" + v} x1={sx(v)} x2={sx(v)} y1={0} y2={p.h} stroke={GRID} strokeWidth={1} />) : null}
        {grid ? yt.map((v) => <line key={"gy" + v} y1={sy(v)} y2={sy(v)} x1={0} x2={p.w} stroke={GRID} strokeWidth={1} />) : null}
        <line x1={0} x2={p.w} y1={p.h} y2={p.h} stroke={MUTED} strokeWidth={1.5} />
        <line x1={0} x2={0} y1={0} y2={p.h} stroke={MUTED} strokeWidth={1.5} />
        {xt.map((v) => (
          <text key={"tx" + v} x={sx(v)} y={p.h + 27} fill={MUTED} fontSize={fs} textAnchor="middle" fontFamily={FONT}>
            {tickLabel(v)}
          </text>
        ))}
        {yt.map((v) => (
          <text key={"ty" + v} x={-10} y={sy(v) + 7} fill={MUTED} fontSize={fs} textAnchor="end" fontFamily={FONT}>
            {tickLabel(v)}
          </text>
        ))}
        {p.xlabel ? (
          <text x={p.w / 2} y={p.h + 58} fill={INK2} fontSize={22} textAnchor="middle" fontFamily={FONT}>
            {p.xlabel}
          </text>
        ) : null}
        {p.ylabel ? (
          <text x={0} y={0} transform={`translate(${p.noYTicks && !p.yticks ? -22 : -70}, ${p.h / 2}) rotate(-90)`} fill={INK2} fontSize={22} textAnchor="middle" fontFamily={FONT}>
            {p.ylabel}
          </text>
        ) : null}
        <svg width={p.w} height={p.h} overflow="hidden">
          {p.children ? p.children(sx, sy) : null}
        </svg>
      </svg>
    </div>
  );
};

/** SVG path through (xs[i], ys[i]) for the first `n` points; null / NaN / non-positive-on-log breaks the line. */
export const pathOf = (xs: number[], ys: (number | null)[], sx: Scale, sy: Scale, n = xs.length) => {
  let s = "";
  let pen = false;
  for (let i = 0; i < Math.min(n, xs.length); i++) {
    const y = ys[i];
    if (y === null || y === undefined || Number.isNaN(y) || (sy.log && y <= 0) || (sx.log && xs[i] <= 0)) {
      pen = false;
      continue;
    }
    s += (pen ? "L" : "M") + sx(xs[i]).toFixed(1) + "," + sy(y).toFixed(1);
    pen = true;
  }
  return s;
};

export const Legend: React.FC<{ x: number; y: number; items: [string, string][]; o?: number }> = ({ x, y, items, o = 1 }) => (
  <div style={{ position: "absolute", left: x, top: y, display: "flex", gap: 24, fontSize: 22, color: INK2, opacity: o }}>
    {items.map(([c, s]) => (
      <div key={s} style={{ display: "flex", alignItems: "center", gap: 9 }}>
        <div style={{ width: 26, height: 6, borderRadius: 3, background: c }} />
        {s}
      </div>
    ))}
  </div>
);

export const Label: React.FC<{
  x: number;
  y: number;
  children: React.ReactNode;
  size?: number;
  color?: string;
  o?: number;
  w?: number;
  align?: "left" | "center" | "right";
  weight?: number;
  mono?: boolean;
}> = ({ x, y, children, size = 24, color = INK, o = 1, w, align = "left", weight = 400, mono = false }) => (
  <div style={{ position: "absolute", left: x, top: y, width: w, fontSize: size, color, opacity: o, textAlign: align, fontWeight: weight, fontFamily: mono ? MONO : undefined }}>
    {children}
  </div>
);

/** A card with a title and key/value rows that appear one by one (q = 0..1 reveal). */
export const InfoCard: React.FC<{ x: number; y: number; w: number; title: string; rows: [string, string][]; q: number; accent?: string }> = ({
  x,
  y,
  w,
  title,
  rows,
  q,
  accent = C[3],
}) => (
  <div
    style={{
      position: "absolute",
      left: x,
      top: y,
      width: w,
      background: PANEL,
      border: `1.5px solid ${GRID}`,
      borderRadius: 12,
      padding: "18px 24px",
      opacity: Math.min(1, q * 3),
      boxSizing: "border-box",
    }}
  >
    <div style={{ fontSize: 22, color: MUTED, letterSpacing: 1, textTransform: "uppercase", marginBottom: 10 }}>{title}</div>
    {rows.map(([k, v], i) => {
      const o = Math.max(0, Math.min(1, q * rows.length * 1.2 - i));
      return (
        <div key={k} style={{ display: "flex", justifyContent: "space-between", gap: 16, fontSize: 25, lineHeight: "40px", opacity: o }}>
          <span style={{ color: INK2 }}>{k}</span>
          <span style={{ fontFamily: MONO, fontWeight: 700, color: accent }}>{v}</span>
        </div>
      );
    })}
  </div>
);
