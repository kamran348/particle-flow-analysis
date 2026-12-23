"""Plots of measured particle motion and detection diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import AppConfig
from .preprocessing import grayscale_frame, preprocess_frame
from .ptv import VelocityField


def _axes(name: str, field: VelocityField, title: str):
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ax.set_title(f"{name}\n{title}" if title else name)
    ax.set_xlabel(f"x [{field.position_unit}]")
    ax.set_ylabel(f"y [{field.position_unit}]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(0, float(field.x.max() + field.x.min()))
    ax.set_ylim(0, float(field.y.max() + field.y.min()))
    return fig, ax


def _empty(ax, message):
    ax.text(0.5, 0.5, message, transform=ax.transAxes,
            ha="center", va="center", wrap=True)


def save_plots(field: VelocityField, output_dir: str | Path, title: str = "") -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Cartesian y must ascend for Matplotlib streamplot.
    x, y = field.x[::-1], field.y[::-1]
    u, v, speed = field.u[::-1], field.v[::-1], field.mean_speed[::-1]
    good = field.valid[::-1]
    fig, ax = _axes("Mean particle velocity vectors", field, title)
    moving = good & (np.hypot(u, v) > 0)
    if moving.any():
        q = ax.quiver(x[moving], y[moving], u[moving], v[moving], speed[moving],
                      cmap="viridis", angles="xy", scale_units="xy", scale=None)
        fig.colorbar(q, ax=ax, label=f"Mean particle speed [{field.velocity_unit}]")
    elif good.any():
        _empty(ax, "Mean velocity is zero in supported grid cells.")
    else:
        _empty(ax, "No grid cells have enough selected movement samples.")
    fig.savefig(output_dir / "velocity_vectors.png", dpi=160)
    plt.close(fig)

    fig, ax = _axes("Mean particle speed (empty cells = 0)", field, title)
    finite_speed = speed[np.isfinite(speed)]

    if finite_speed.size:
        maximum = float(finite_speed.max())
        x_edges = np.linspace(
            0, float(field.x.max() + field.x.min()), x.shape[1] + 1,
        )
        y_edges = np.linspace(
            0, float(field.y.max() + field.y.min()), y.shape[0] + 1,
        )
        img = ax.pcolormesh(
            x_edges, y_edges, np.ma.masked_invalid(speed),
            shading="flat", cmap="viridis",
            vmin=0, vmax=maximum if maximum > 0 else 1.0,
        )
        fig.colorbar(img, ax=ax, label=f"Speed [{field.velocity_unit}]")
    else:
        _empty(ax, "All grid cells have too few movement measurements.")

    fig.savefig(output_dir / "speed_map.png", dpi=160)
    plt.close(fig)

    fig, ax = _axes("Streamlines of mean velocity", field, title)
    streamlines_drawn = False
    if min(u.shape) >= 2 and good.any() and np.any(np.hypot(u[good], v[good]) > 0):
        lines = ax.streamplot(
            x[0], y[:, 0], np.ma.masked_invalid(u), np.ma.masked_invalid(v),
            color=np.ma.masked_invalid(speed), cmap="viridis", density=1.2,
            linewidth=1.2,
        )
        streamlines_drawn = len(lines.lines.get_segments()) > 0
        if streamlines_drawn:
            fig.colorbar(lines.lines, ax=ax, label=f"Mean particle speed [{field.velocity_unit}]")
    if not streamlines_drawn:
        _empty(ax, "Insufficient connected velocity data for streamlines.\n"
                   "Try larger grid cells or a longer video interval.")
    fig.savefig(output_dir / "streamlines.png", dpi=160)
    plt.close(fig)
    return {"streamlines_drawn": streamlines_drawn}


def save_detection_preview(frame: np.ndarray, features: pd.DataFrame,
                           config: AppConfig, path: Path, title: str = "") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for ax, image, name in zip(
        axes, (grayscale_frame(frame), preprocess_frame(frame, config.preprocessing)),
        ("Raw image and detections", "Enhanced image and detections"),
        strict=False,
    ):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        if not features.empty:
            ax.scatter(features.x, features.y, s=35, facecolors="none",
                       edgecolors="lime", linewidths=0.6)
        ax.set_title(f"{name}: {len(features)}")
        ax.set_xlabel("x [px]")
        ax.set_ylabel("y [px, downward]")
    fig.suptitle(title)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_particle_properties(particles: pd.DataFrame, output_dir: Path,
                             velocity_unit: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.set_title("Particle properties (one point per linked track)")
    ax.set_xlabel("Median apparent size: radius of gyration [px]")
    ax.set_ylabel("Median raw aperture brightness [0-255]")
    if particles.empty:
        _empty(ax, "No particles detected.")
    else:
        rejected = particles.loc[~particles.selected.astype(bool)]
        ax.scatter(rejected.median_size_px, rejected.median_brightness,
                   color="lightgray", marker="x", label="Rejected")
        selected = particles.loc[particles.selected.astype(bool)].dropna(subset=["median_speed"])
        if not selected.empty:
            points = ax.scatter(selected.median_size_px, selected.median_brightness,
                                c=selected.median_speed, cmap="viridis", s=25, label="Selected")
            fig.colorbar(points, ax=ax, label=f"Median track speed [{velocity_unit}]")
        ax.legend()
    fig.savefig(output_dir / "particle_properties.png", dpi=150)
    plt.close(fig)
