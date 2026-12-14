// The whole walkthrough: intro + 15 steps, each as long as its narration (public/voice/voice.json).
import React from "react";
import { Audio } from "@remotion/media";
import { CalculateMetadataFunction, Sequence, Series, staticFile, useVideoConfig } from "remotion";
import { Data, DataProvider, SceneProvider, SceneVoice, Voice } from "./kit";
import { Intro, Overview, P1, P2, P3, P4, P5, P6, P7, P8, P9 } from "./physics";
import { End, M1, M2, M3 } from "./models";

export const FPS = 30;
export const SCENES: [string, React.FC][] = [
  ["intro", Intro],
  ["overview", Overview],
  ["p1", P1],
  ["p2", P2],
  ["p3", P3],
  ["p4", P4],
  ["p5", P5],
  ["p6", P6],
  ["p7", P7],
  ["p8", P8],
  ["p9", P9],
  ["m1", M1],
  ["m2", M2],
  ["m3", M3],
  ["end", End],
];

export type Props = { data: Data; voice: Voice | null; only?: string };

const frames = (sec: number) => Math.ceil(sec * FPS);

/** Loads public/run/data.json (python -m s2m.remotion_data) and public/voice/voice.json (python -m s2m.narration). */
export const loadAll: CalculateMetadataFunction<Props> = async ({ props }) => {
  const [data, voice] = await Promise.all([
    fetch(staticFile("run/data.json")).then((r) => r.json()),
    fetch(staticFile("voice/voice.json")).then((r) => r.json() as Promise<Voice>),
  ]);
  const scenes = props.only ? voice.scenes.filter((s) => s.id === props.only) : voice.scenes;
  const durationInFrames = scenes.reduce((a, s) => a + frames(s.duration), 0);
  return { props: { ...props, data, voice }, durationInFrames };
};

/** One scene with its voice clips. */
const VoicedScene: React.FC<{ sv: SceneVoice; Comp: React.FC }> = ({ sv, Comp }) => {
  const { fps } = useVideoConfig();
  return (
    <SceneProvider value={sv}>
      <Comp />
      {sv.cues.map((c, k) => (
        <Sequence key={k} from={Math.round(c.start * fps)} durationInFrames={Math.ceil((c.dur + 0.3) * fps)} layout="none">
          <Audio src={staticFile(c.file)} />
        </Sequence>
      ))}
    </SceneProvider>
  );
};

export const Walkthrough: React.FC<Props> = ({ data, voice, only }) => {
  if (!data || !voice) return null;
  const list = SCENES.filter(([id]) => !only || id === only);
  return (
    <DataProvider value={data}>
      <Series>
        {list.map(([id, Comp]) => {
          const sv = voice.scenes.find((s) => s.id === id);
          if (!sv) return null;
          return (
            <Series.Sequence key={id} name={id} durationInFrames={frames(sv.duration)}>
              <VoicedScene sv={sv} Comp={Comp} />
            </Series.Sequence>
          );
        })}
      </Series>
    </DataProvider>
  );
};
