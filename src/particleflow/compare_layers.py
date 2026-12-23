"""Compare saved particle-speed maps for layers 1 through 5."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize


def load_layers(results_dir: Path) -> list[dict]:
    if not results_dir.is_dir():
        raise ValueError(f"Results directory does not exist: {results_dir}")

    folders = {}
    for folder in results_dir.iterdir():
        match = re.search(r"(?:^|_)layer_(\d+)$", folder.name, re.IGNORECASE)
        if folder.is_dir() and match and 1 <= int(match[1]) <= 5:
            layer = int(match[1])
            if layer in folders:
                raise ValueError(f"More than one result folder for layer {layer}")
            folders[layer] = folder

    missing = sorted(set(range(1, 6)) - folders.keys())
    if missing:
        raise ValueError(f"Missing layer result folders: {missing}")

    layers = []
    for layer, folder in sorted(folders.items()):
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if summary.get("schema_version") != 2:
            raise ValueError(f"{folder}: requires results from the current PTV pipeline")

        with np.load(folder / "velocity_field.npz", allow_pickle=False) as data:
            speed = data["mean_particle_speed"].astype(float)
            valid = data["valid"].astype(bool)
            sample_count = data["sample_count"]

        if speed.ndim != 2 or speed.size == 0 or speed.shape != valid.shape:
            raise ValueError(f"{folder}: invalid speed grid")
        if np.any(valid & (~np.isfinite(speed) | (speed < 0))):
            raise ValueError(f"{folder}: invalid speeds in supported cells")

        if sample_count.shape != speed.shape:
            raise ValueError(f"{folder}: invalid sample-count grid")

        speed[~valid] = np.nan
        speed[sample_count == 0] = 0.0
        scale = summary["configuration"]["calibration"]["mm_per_pixel"] or 1.0
        layers.append({
            "layer": layer,
            "speed": speed,
            "width": summary["source"]["width"] * scale,
            "height": summary["source"]["height"] * scale,
            "position_unit": summary["position_unit"],
            "velocity_unit": summary["velocity_unit"],
            "mean_speed": summary["mean_speed"],
            "selected_segments": summary["selected_segments"],
        })

    reference = layers[0]
    for item in layers[1:]:
        if any(item[key] != reference[key]
               for key in ("position_unit", "velocity_unit", "width", "height")):
            raise ValueError("Layers must use matching units and field dimensions")
    return layers


def make_comparison(layers: list[dict], title: str):
    values = [item["speed"][np.isfinite(item["speed"])] for item in layers]
    maximum = max((float(v.max()) for v in values if v.size), default=0.0)
    norm = Normalize(vmin=0.0, vmax=maximum if maximum > 0 else 1.0)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")

    fig, axes = plt.subplots(
        5, 1, figsize=(7, 23), sharex=True, sharey=True,
        layout="constrained",
    )
    fig.suptitle(f"{title}\nTime-averaged particle speeds", fontsize=15)

    # Matplotlib places the first subplot at the top.
    for ax, item in zip(axes, reversed(layers), strict=False):
        speed = item["speed"]
        ny, nx = speed.shape
        x_edges = np.linspace(0, item["width"], nx + 1)
        y_edges = np.linspace(0, item["height"], ny + 1)
        ax.pcolormesh(
            x_edges, y_edges, np.ma.masked_invalid(speed[::-1]),
            cmap=cmap, norm=norm, shading="flat",
        )
        mean = item["mean_speed"]
        mean_text = (
            "unavailable" if mean is None
            else f'{mean:.3f} {item["velocity_unit"]}'
        )
        ax.set_title(
            f'Layer {item["layer"]} | mean: {mean_text} | '
            f'{item["selected_segments"]:,} selected segments',
            fontsize=10,
        )
        ax.set_ylabel(f'y [{item["position_unit"]}]')
        ax.set_aspect("equal")
        ax.set_xlim(0, item["width"])
        ax.set_ylim(0, item["height"])
        if not np.isfinite(speed).any():
            ax.text(
                0.5, 0.5, "No supported grid cells",
                transform=ax.transAxes, ha="center", va="center",
            )

    axes[-1].set_xlabel(f'x [{layers[0]["position_unit"]}]')
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), ax=axes.tolist(),
        label=f'Mean particle speed [{layers[0]["velocity_unit"]}]',
        fraction=0.04, pad=0.03,
    )
    fig.supxlabel(
        "Empty cells = 0; gray = nonempty cells below min_samples.\n"
        "Panel means use selected movements, weighted by elapsed time.",
        fontsize=10,
    )
    return fig


def make_comparison_bar_graph(layers: list[dict], title: str):
    ordered = sorted(layers, key=lambda item: item["layer"])
    layer_numbers = np.array([item["layer"] for item in ordered])
    means = np.array([
        np.nan if item["mean_speed"] is None else float(item["mean_speed"])
        for item in ordered
    ])
    available = np.isfinite(means)
    unit = ordered[0]["velocity_unit"]

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.barh(
        layer_numbers[available], means[available],
        height=0.65, color="steelblue", zorder=3,
    )

    for layer, mean in zip(layer_numbers, means, strict=False):
        if np.isfinite(mean):
            ax.annotate(
                f"{mean:.2f}",
                xy=(mean, layer),
                xytext=(6, 0),
                textcoords="offset points",
                ha="left", va="center",
            )
        else:
            ax.text(
                0, layer, "No selected movement",
                ha="left", va="center", color="gray",
            )

    maximum = float(means[available].max()) if available.any() else 0.0
    ax.set_xlim(0, maximum * 1.25 if maximum > 0 else 1.0)
    ax.set_ylim(layer_numbers.min() - 0.6, layer_numbers.max() + 0.6)
    ax.set_yticks(layer_numbers)
    ax.set_ylabel("Layer")
    ax.set_xlabel(f"Mean particle speed [{unit}]")
    ax.set_title(f"{title}\nMean particle speed by layer")
    ax.grid(axis="x", alpha=0.25, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.supxlabel(
        "Means use selected movement segments, weighted by elapsed time.",
        fontsize=9,
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--title")
    args = parser.parse_args()

    try:
        layers = load_layers(args.results_dir)
        fig = make_comparison(layers, args.title or args.results_dir.name)
        fig2 = make_comparison_bar_graph(layers, args.title or args.results_dir.name)
        output = args.output or args.results_dir / "layer_speed_comparison.png"
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output, dpi=200)
            fig2.savefig(args.output or args.results_dir / "layer_speed_comparison_bar.png", dpi=200)   #noqa
        finally:
            plt.close(fig)
            plt.close(fig2)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
