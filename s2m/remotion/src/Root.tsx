import React from "react";
import { Composition, Folder } from "remotion";
import { FPS, SCENES, Walkthrough, loadAll } from "./Video";

const W = 1920;
const H = 1080;

export const RemotionRoot: React.FC = () => (
  <>
    <Composition id="Walkthrough" component={Walkthrough} width={W} height={H} fps={FPS} durationInFrames={300} defaultProps={{ data: null, voice: null }} calculateMetadata={loadAll} />
    <Folder name="Steps">
      {SCENES.map(([id]) => (
        <Composition key={id} id={`scene-${id}`} component={Walkthrough} width={W} height={H} fps={FPS} durationInFrames={300} defaultProps={{ data: null, voice: null, only: id }} calculateMetadata={loadAll} />
      ))}
    </Folder>
  </>
);
