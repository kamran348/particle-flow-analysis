"""Run particle analysis from the project root."""
#flake8: noqa
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from glob import glob
from pathlib import Path

from particleflow.config import load_config
from particleflow.pipeline import export_tracking_flow, preview_detection, run_pipeline
from particleflow.synthetic import create_demo_video


def _video_paths(arguments: list[str] | None, default: Path) -> list[Path]:
    if not arguments:
        return [default]
    paths = []
    for value in arguments:
        matches = sorted(glob(value)) if any(c in value for c in "*?[") else [value]
        if not matches:
            raise ValueError(f"No videos matched: {value}")
        for match in matches:
            path = Path(match)
            if path.resolve() not in {p.resolve() for p in paths}:
                paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure particles by size, brightness and speed (PTV).")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("analyze", "track"):
        command = commands.add_parser(name, help=(
            "Analyze particles and export flow plots" if name == "analyze"
            else "Analyze particles and also render the selected-particle replay"))
        command.add_argument("--config", default="configs/default.toml")
        command.add_argument("--video", nargs="+", help="AVI/MP4/WMV paths or quoted wildcard patterns")
        command.add_argument("--output", help="Output folder; multiple videos get separate subfolders")
        command.add_argument("--step", type=int, help="Override video.step")
        command.add_argument("--stop-frame", type=int, help="Exclusive stop frame; 0 means the end")
        command.add_argument("--replay", action="store_true", help="Also save tracking.avi")
        command.add_argument("--trail-length", type=int, default=20)
        if name == "track":
            command.add_argument("--flow", action="store_true", help=argparse.SUPPRESS)
    preview = commands.add_parser("preview", help="Inspect detections and brightness/size distributions on one frame")
    preview.add_argument("--config", default="configs/default.toml")
    preview.add_argument("--video", help="Override video.path")
    preview.add_argument("--frame", type=int, help="Source frame index (default: video.start_frame)")
    preview.add_argument("--output", help="Output folder (default: results/<video name>/preview)")
    flow = commands.add_parser("flow", help="Recreate flow plots from a new saved analysis, without decoding the video")
    flow.add_argument("--tracking-dir", required=True)
    flow.add_argument("--output", default="results/reused-flow")
    flow.add_argument("--config", help="Override only selection/grid settings; retain saved calibration and tracking")
    demo = commands.add_parser("demo", help="Generate a noisy, shimmering synthetic particle video")
    demo.add_argument("--output", default="data/raw/particles.avi")
    args = parser.parse_args()
    try:
        if args.command == "demo":
            path = create_demo_video(args.output)
            print(f"Created: {path}")
            return
        if args.command == "flow":
            overrides = load_config(args.config) if args.config else None
            summary = export_tracking_flow(args.tracking_dir,
                                           args.output,
                                           selection_config=overrides)

            print(json.dumps(summary, indent=2, allow_nan=False))
            print(f"Saved outputs in: {args.output}")
            return
        config = load_config(args.config)
        if args.command == "preview":
            if args.video:
                config = replace(config, video=replace(config.video, path=Path(args.video)))
            output = args.output or Path("results") / config.video.path.stem / "preview"
            summary = preview_detection(config, output, args.frame)
            print(json.dumps(summary, indent=2, allow_nan=False))
            print(f"Detection preview: {Path(output) / 'detection_preview.png'}")
            return
        video = config.video
        if args.step is not None:
            video = replace(video, step=args.step)
        if args.stop_frame is not None:
            video = replace(video, stop_frame=args.stop_frame)
        config = replace(config, video=video)
        paths = _video_paths(args.video, config.video.path)
        # Disambiguate videos with the same filename in different directories.
        names, used = [], set()
        for path in paths:
            name, number = path.stem, 1
            while name.casefold() in used:
                number += 1
                name = f"{path.stem}_{number}"
            used.add(name.casefold())
            names.append(name)
        failures = []
        for path, name in zip(paths, names, strict=False):
            current = replace(config, video=replace(config.video, path=path))
            output = (Path(args.output) / name if args.output and len(paths) > 1
                      else Path(args.output) if args.output else Path("results") / name)
            try:
                summary = run_pipeline(current,
                                       output,
                                       replay=args.replay or args.command == "track",
                                       trail_length=args.trail_length)
                print(json.dumps(summary, indent=2, allow_nan=False))
                print(f"Saved outputs in: {output}")
            except (ValueError, OSError) as exc:
                if len(paths) == 1:
                    raise
                failures.append(f"{path}: {exc}")
                print(f"Failed: {path}: {exc}")
        if failures:
            parser.exit(1, "Some videos failed:\n" + "\n".join(failures) + "\n")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
