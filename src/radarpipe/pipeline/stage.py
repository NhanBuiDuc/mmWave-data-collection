"""Minimal stage/pipeline framework.

A Stage is data: a pure `run(ctx) -> dict` producing new context entries, an optional
`plot(ctx) -> Figure` visualising what the stage produced, and an optional
`summary(ctx) -> dict` of scalars for summary.json. Pipelines are plain lists of stages, so a
new processing step is added by writing one stage, without touching existing ones.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping

Context = Mapping[str, Any]


@dataclass(frozen=True)
class Stage:
    name: str
    title: str
    run: Callable[[Context], dict]
    plot: Callable[[Context], Any] | None = None
    summary: Callable[[Context], dict] | None = None


def run_pipeline(stages: list[Stage], context: dict, out_dir: Path | None = None,
                 log: Callable[[str], None] = print) -> dict:
    """Run stages in order; each stage sees everything produced before it.

    With out_dir, every stage that has a plot writes NN_<name>.png, and summary.json collects the
    stage summaries plus timings.
    """
    ctx = dict(context)
    summary: dict[str, Any] = {"stages": []}
    if out_dir:                                   # figures only then: the live thread never loads pyplot
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Path(out_dir).mkdir(parents=True, exist_ok=True)
    for index, stage in enumerate(stages, 1):
        started = time.perf_counter()
        ctx = {**ctx, **stage.run(ctx)}
        entry = {"stage": stage.name, "seconds": round(time.perf_counter() - started, 3)}
        if stage.summary:
            entry.update(stage.summary(ctx))
        if out_dir and stage.plot:
            figure_path = Path(out_dir) / f"{index:02d}_{stage.name}.png"
            fig = stage.plot(ctx)
            fig.savefig(figure_path, dpi=150, facecolor=fig.get_facecolor())
            plt.close(fig)
            entry["figure"] = figure_path.name
        summary["stages"].append(entry)
        log(f"[{index:02d}] {stage.title} ({entry['seconds']:.2f} s)")
    if out_dir:
        (Path(out_dir) / "summary.json").write_text(json.dumps(summary, indent=2, default=float),
                                                    encoding="utf-8")
    ctx["summary"] = summary
    return ctx
