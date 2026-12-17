"""Reproducible visual evidence for one autonomous run."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.microscope.image_acquisition import Frame  # noqa: E402
from src.utils.storage import save_frame  # noqa: E402


def view8(image: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(image, (0.5, 99.5))
    return np.clip((image.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


class Evidence:
    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)
        self.files: list[str] = []

    def _add(self, path: Path) -> str:
        rel = path.relative_to(self.dir).as_posix()
        self.files.append(rel)
        return rel

    def frame(self, name: str, frame: Frame) -> str:
        path = self.dir / "frames" / f"{name}.png"
        save_frame(path, frame)
        self._add(path.with_suffix(".json"))
        return self._add(path)

    def json(self, name: str, data: Any) -> str:
        path = self.dir / name
        path.write_text(json.dumps(data, indent=2, default=_json_default, allow_nan=False) + "\n",
                        encoding="utf-8")
        return self._add(path)

    def candidates(self, name: str, frame: Frame, regions: list[dict], selected: int | None) -> str:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(view8(frame.image), cmap="gray")
        for i, r in enumerate(regions):
            x, y, w, h = r["box"]
            color = "lime" if i == selected else "orange"
            ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, color=color, lw=2 if i == selected else 1))
            ax.text(x + 4, y + 16, f"#{i} p={r['period_px']:.0f}px", color=color, fontsize=8)
        ax.set_title(f"{name}: candidates (selected #{selected})")
        ax.axis("off")
        return self._save(fig, f"{name}.png")

    def focus_history(self, history: list[dict]) -> list[str]:
        if not history:
            return []
        csv_path = self.dir / "focus_history.csv"
        keys = sorted({k for h in history for k in h})
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(history)
        out = [self._add(csv_path)]
        groups: dict[str, list[dict]] = {}
        for h in history:
            groups.setdefault(h.get("stage", "?"), []).append(h)
        fig, axes = plt.subplots(1, len(groups), figsize=(4 * len(groups), 3.2), squeeze=False)
        for ax, (stage, rows) in zip(axes[0], groups.items()):
            control = next(k for k in rows[0] if k not in ("score", "stage"))
            rows = sorted(rows, key=lambda r: r[control])
            xs = [r[control] for r in rows]
            scale, unit = (1e3, "mm") if control == "focus" else (1.0, "")
            ax.plot(np.array(xs) * scale, [r["score"] for r in rows], "o", ms=4)
            ax.set_xlabel(f"{control} {unit}".strip())
            ax.set_ylabel("sharpness")
            ax.set_title(stage)
        fig.tight_layout()
        out.append(self._save(fig, "focus_history.png"))
        return out

    def overlay(self, name: str, frame: Frame, region: dict, analysis: dict, decision: dict) -> str:
        fig, ax = plt.subplots(figsize=(9, 6.75))
        ax.imshow(view8(frame.image), cmap="gray")
        x, y, w, h = region["box"]
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, color="cyan", lw=1))
        samp = analysis["sampling"]
        center, along, normal = (np.array(samp[k]) for k in ("center", "along", "normal"))
        s0 = analysis["s0"]
        method = analysis["primary_method"]
        per = analysis["per_band_px"].get(method, {})
        widths, centers = per.get("widths", []), per.get("centers", [])
        t_lo = min(g["t_center"] - g["t_halfwidth"] for g in samp["geometry"])
        t_hi = max(g["t_center"] + g["t_halfwidth"] for g in samp["geometry"])
        for c, wpx in zip(centers, widths):
            if c is None or wpx is None:
                continue
            for edge in (c - wpx / 2, c + wpx / 2):
                p0 = center + (s0 + edge) * normal + t_lo * along
                p1 = center + (s0 + edge) * normal + t_hi * along
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="red", lw=0.6)
        comb = analysis.get("comb")
        if comb:
            # Finger overlap actually measured, labelled by attachment side.
            for i, (c, lab) in enumerate(zip(centers, comb.get("band_labels", ""))):
                if c is None:
                    continue
                q = center + (s0 + c) * normal + t_hi * along
                ax.text(q[0] + 4, q[1], lab, color="yellow", fontsize=6, va="center")
        q = decision
        val = q["value_m"] if q["value_m"] is not None else q["candidate_value_m"]
        title = (f"{q['quantity']} ({q['selector']}): "
                 f"{'n/a' if val is None else f'{val * 1e6:.4f} µm'} [{q['status']}]  "
                 f"pixel {frame.pixel_size_m * 1e9:.1f} nm, k={analysis['unit_cell']['bands_per_unit']}")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        return self._save(fig, f"{name}.png")

    def profiles(self, name: str, analysis: dict) -> str:
        prof = analysis["profiles"]
        s = np.array(prof["s"])
        fig, ax = plt.subplots(figsize=(10, 3.6))
        for strip in prof["strips"]:
            ax.plot(s, strip, color="0.75", lw=0.5)
        ax.plot(s, prof["pooled"], color="k", lw=1, label="pooled profile")
        colors = {"threshold": "tab:blue", "gradient": "tab:red", "erf": "tab:green", "contour": "tab:purple"}
        s0 = analysis["s0"]
        for m, per in analysis["per_band_px"].items():
            for c, w in zip(per["centers"], per["widths"]):
                if c is None or w is None:
                    continue
                for e in (c - w / 2, c + w / 2):
                    ax.axvline(s0 + e, color=colors.get(m, "k"), lw=0.6, alpha=0.7)
        handles = [plt.Line2D([], [], color=c, label=m) for m, c in colors.items()
                   if m in analysis["per_band_px"]]
        ax.legend(handles=[plt.Line2D([], [], color="k", label="pooled")] + handles, fontsize=7, ncol=5)
        ax.set_xlabel("offset across bands (px)")
        ax.set_ylabel("intensity (16-bit)")
        fig.tight_layout()
        return self._save(fig, f"{name}.png")

    def _save(self, fig, filename: str) -> str:
        path = self.dir / filename
        fig.savefig(path, dpi=110)
        plt.close(fig)
        return self._add(path)
