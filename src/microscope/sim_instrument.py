"""Offline synthetic SEM for testing the autonomous workflow without a server.

This is an independent, deliberately simple model written for this project.
It is NOT derived from the competition simulator and makes no claim to match
its physics. It provides known ground truth so acquisition, focusing,
navigation and measurement can be tested end to end.

Model: a parallel-plate (gap-closing) electrode array with alternating
moving/fixed electrodes, unequal gaps and optionally unequal widths, attached
to alternating spines, plus a bonding pad and dust. Secondary-electron edge
brightening, a Gaussian probe broadened by defocus and astigmatism, shot noise
and contrast/brightness mapping to 16 bits.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin

import cv2
import numpy as np

WIDTH, HEIGHT = 1024, 768
HFW_CONSTANT_M = 0.127  # hfw = constant / mag (the convention seen in sandbox readouts)
APERTURE_RAD = 4e-3
PROBE_SIGMA_M = 4e-9


@dataclass(frozen=True)
class Specimen:
    center: tuple[float, float]
    angle_rad: float
    edges: np.ndarray  # (N, 2) left/right x in specimen frame
    types: np.ndarray  # 0 = moving (bottom spine), 1 = fixed (top spine)
    length: float
    spine: float
    tip_gap: float
    pad: tuple[float, float, float]  # x, y, half-size (world frame)
    dust: np.ndarray  # (M, 3) x, y, r in world frame
    surface_z: float
    stig0: tuple[float, float]
    # Decoy folded spring beside the comb (offset beyond the spine, beam
    # width, beam pitch, number of beams, length), all in the comb frame.
    # Few repeats with strong contrast: a target-selection trap like the one
    # met in the live sandbox survey.
    spring: tuple[float, float, float, int, float] | None = None
    twin: float = 0.0  # offset (comb frame, along the fingers) of an identical second comb

    def truth(self) -> dict:
        widths = self.edges[:, 1] - self.edges[:, 0]
        gaps = self.edges[1:, 0] - self.edges[:-1, 1]
        centers = self.edges.mean(axis=1)
        return {
            "electrode_widths_m": sorted({round(float(w), 12) for w in widths}),
            "gap_values_m": sorted({round(float(g), 12) for g in gaps}),
            "adjacent_center_spacing_m": float(np.mean(np.diff(centers))),
            "unit_period_m": float(np.mean(centers[2:] - centers[:-2])),
            "mean_width_m": float(widths.mean()),
            "n_electrodes": int(len(widths)),
            "best_focus_m": self.surface_z,
            "stig0": self.stig0,
        }


def make_specimen(seed: int) -> Specimen:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(16, 24)) // 2 * 2
    w_a = rng.uniform(3.0e-6, 5.0e-6)
    w_b = w_a * (1.0 if rng.random() < 0.5 else rng.uniform(0.8, 1.2))
    g_1 = rng.uniform(2.0e-6, 3.5e-6)
    g_2 = g_1 * rng.uniform(1.6, 5.0)  # live soimems comb: wide/narrow gap ratio ~4.5
    x, edges, types = 0.0, [], []
    for i in range(n):
        w = w_a if i % 2 == 0 else w_b
        edges.append((x, x + w))
        types.append(i % 2)
        x += w + (g_1 if i % 2 == 0 else g_2)
    edges_arr = np.asarray(edges)
    edges_arr -= edges_arr.mean()
    center = tuple(rng.uniform(-150e-6, 150e-6, 2))
    pad_angle = rng.uniform(0, 2 * pi)
    pad = (center[0] + 220e-6 * cos(pad_angle), center[1] + 220e-6 * sin(pad_angle), 50e-6)
    dust = np.column_stack([
        rng.uniform(-400e-6, 400e-6, 60), rng.uniform(-300e-6, 300e-6, 60),
        rng.uniform(0.5e-6, 3e-6, 60),
    ])
    pitch = float(np.mean(np.diff(edges_arr.mean(axis=1))))
    spring = (float(rng.uniform(25e-6, 45e-6)), float(1.3 * w_a), float(rng.uniform(2.5, 3.5) * pitch),
              int(rng.integers(3, 6)), float(rng.uniform(150e-6, 220e-6)))
    twin = -float(rng.uniform(190e-6, 240e-6))  # opposite side from the spring
    return Specimen(
        spring=spring, twin=twin,
        center=center, angle_rad=float((rng.choice([0.0, 90.0]) + rng.uniform(-6, 6)) * pi / 180),
        edges=edges_arr, types=np.asarray(types), length=float(rng.uniform(70e-6, 100e-6)),
        spine=12e-6, tip_gap=5e-6, pad=pad, dust=dust,
        surface_z=0.010 + float(rng.uniform(-40e-6, 40e-6)),
        stig0=(float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3))),
    )


CONTROLS = {
    "mag": (100.0, 500000.0), "focus": (1.5e-3, 40e-3),
    "stageX": (-6e-4, 6e-4), "stageY": (-6e-4, 6e-4),
    "stigX": (-1.0, 1.0), "stigY": (-1.0, 1.0),
    "contrast": (0.0, 1.0), "brightness": (0.0, 1.0),
    "dwell": (1e-7, 1e-4), "srot": (-pi, pi),
    "hv": (1000.0, 30000.0),  # volts
}
UNITS = {"srot": "rad", "hv": "V"}
# Optional SE edge spread from the interaction volume (15 kV reference, scaled
# with the Kanaya-Okayama electron range ~ E^1.67). Off by default so that
# existing benchmarks are unchanged.


class SimulatedSEM:
    """Same call surface as a semtwin Session, fully offline."""

    clock = {"mode": "simulated", "scale": 1.0}

    def __init__(self, seed: int = 1, noise_scale: float = 1.0, stig_scale_m: float = 60e-6,
                 subsample: int = 2, charging_below_v: float | None = None,
                 interaction_sigma_15kv_m: float = 0.0) -> None:
        # subsample = 1 point-samples the geometry at pixel centres, so every
        # edge is locked to the pixel grid (as observed on live sandbox frames).
        self.subsample = int(subsample)
        self.charging_below_v = charging_below_v  # test hook: charging at low beam energy
        self.interaction_sigma_15kv_m = float(interaction_sigma_15kv_m)
        self.seed = seed
        self.specimen = make_specimen(seed)
        self.noise_scale = noise_scale
        self.stig_scale_m = stig_scale_m
        self.values = {
            "mag": 300.0, "focus": 0.0112, "stageX": 0.0, "stageY": 0.0,
            "stigX": 0.0, "stigY": 0.0, "contrast": 0.5, "brightness": 0.5,
            "dwell": 1e-6, "srot": 0.0, "hv": 15000.0,
        }
        self.t = 0.0
        self.frames = 0
        self.closed = False

    # ----- semtwin-like surface -------------------------------------------
    def schema(self) -> dict:
        return {
            "controls": [
                {"key": k, "kind": "number", "unit": UNITS.get(k, ""), "min": lo, "max": hi, "value": self.values[k]}
                for k, (lo, hi) in CONTROLS.items()
            ],
            "actions": [],
        }

    def get(self) -> dict:
        return dict(self.values)

    def readouts(self) -> dict:
        mag = self.values["mag"]
        hfw = HFW_CONSTANT_M / mag
        pixel = hfw / WIDTH
        dof = 2 * pixel / APERTURE_RAD
        return {
            "t": self.t, "mag": mag, "hfw": hfw, "pixel": pixel,
            "focus": self.values["focus"], "dwell": self.values["dwell"],
            "frameTime": self.values["dwell"] * WIDTH * HEIGHT * 1.65,
            "stage": {"x": self.values["stageX"], "y": self.values["stageY"], "wd": 0.010,
                      "tilt": 0, "rot": 0},
            "scan": {"frame": self.frames},
            "panel": {"lensMeta": f"sample WD 10.00 mm · DoF ≈ {dof * 1e6:.1f} µm"},
            "touchAlarm": False, "charging": self._charging(),
            "hv": self.values["hv"], "landing": self.values["hv"],
        }

    def _charging(self) -> bool:
        return self.charging_below_v is not None and self.values["hv"] < self.charging_below_v

    def state(self) -> dict:
        return {"readouts": self.readouts(), "controls": self.get()}

    def set(self, **values: float) -> dict:
        self._open()
        applied, errors = {}, {}
        for key, value in values.items():
            if key not in CONTROLS:
                errors[key] = "unknown control"
                continue
            lo, hi = CONTROLS[key]
            self.values[key] = applied[key] = float(min(max(value, lo), hi))
        return {"ok": not errors, "applied": applied, "errors": errors}

    def wait(self, seconds: float) -> dict:
        self._open()
        frame_time = self.readouts()["frameTime"]
        self.frames += int((self.t % frame_time + seconds) // frame_time)
        self.t += float(seconds)
        return {"ok": True, "t": self.t, "frames": self.frames,
                "readouts": self.readouts(), "controls": self.get()}

    def image(self) -> np.ndarray:
        self._open()
        return self._render()

    def close(self) -> None:
        self.closed = True

    def truth(self) -> dict:
        """Ground truth for benchmarks only. The workflow never calls this."""
        return self.specimen.truth()

    def _open(self) -> None:
        if self.closed:
            raise RuntimeError("Session closed.")

    # ----- rendering ------------------------------------------------------
    def _mask(self, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
        """Structure mask on a separable grid: x1 per column, y1 per row."""
        s = self.specimen
        xs, ys = x1[None, :], y1[:, None]
        dx, dy = xs - s.center[0], ys - s.center[1]
        c, si = cos(-s.angle_rad), sin(-s.angle_rad)
        px, py = c * dx - si * dy, si * dx + c * dy
        half = s.length / 2
        flat = s.edges.ravel()
        m = np.zeros((len(y1), len(x1)), dtype=bool)
        # Primary comb, plus an identical twin comb beyond the spring (as on
        # the live specimen, two combs of similar rank appear in the survey).
        for shift in ((0.0,) if not s.twin else (0.0, s.twin)):
            self._comb(m, px, py - shift, half, flat)
        self._extras(m, xs, ys, px, py, half)
        return self._dust(m, x1, y1)

    def _mask2d(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Structure mask on arbitrary (rotated) sample coordinates."""
        s = self.specimen
        dx, dy = xs - s.center[0], ys - s.center[1]
        c, si = cos(-s.angle_rad), sin(-s.angle_rad)
        px, py = c * dx - si * dy, si * dx + c * dy
        half = s.length / 2
        flat = s.edges.ravel()
        m = np.zeros(xs.shape, dtype=bool)
        for shift in ((0.0,) if not s.twin else (0.0, s.twin)):
            self._comb(m, px, py - shift, half, flat)
        self._extras(m, xs, ys, px, py, half)
        for x0, y0, r in s.dust:
            m |= (xs - x0) ** 2 + (ys - y0) ** 2 < r * r
        return m

    def _comb(self, m: np.ndarray, px: np.ndarray, py: np.ndarray, half: float, flat: np.ndarray) -> None:
        s = self.specimen
        near = (np.abs(py) < half + s.spine + 1e-6) & (px >= flat[0] - 7e-6) & (px <= flat[-1] + 7e-6)
        if near.any():
            qx, qy = px[near], py[near]
            idx = np.searchsorted(flat, qx, side="right")
            electrode = np.clip((idx - 1) // 2, 0, len(s.edges) - 1)
            moving = s.types[electrode] == 0
            # Moving electrodes hang from the bottom spine, fixed ones from the top.
            lo = np.where(moving, -half, -half + s.tip_gap)
            hi = np.where(moving, half - s.tip_gap, half)
            hit = (idx % 2 == 1) & (qy >= lo) & (qy <= hi)
            extent = (qx >= flat[0] - 6e-6) & (qx <= flat[-1] + 6e-6)
            hit |= extent & (((qy > half) & (qy < half + s.spine)) | ((qy < -half) & (qy > -half - s.spine)))
            m[near] |= hit

    def _extras(self, m, xs, ys, px, py, half) -> None:
        s = self.specimen
        if s.spring is not None:
            offset, width, pitch, n_beams, length = s.spring
            base = half + s.spine + offset
            along = np.abs(px) < length / 2
            if along.any():
                rel = (py - base) / pitch
                j = np.rint(rel)
                beam = (j >= 0) & (j < n_beams) & (np.abs(py - base - j * pitch) < width / 2)
                m |= along & beam
        m |= (np.abs(ys - s.pad[1]) < s.pad[2]) & (np.abs(xs - s.pad[0]) < s.pad[2])

    def _dust(self, m: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
        s = self.specimen
        order_y = np.argsort(y1)
        for x0, y0, r in s.dust:
            c0, c1 = np.searchsorted(x1, [x0 - r, x0 + r])
            r_lo, r_hi = np.searchsorted(y1[order_y], [y0 - r, y0 + r])
            if c1 <= c0 or r_hi <= r_lo:
                continue
            rows = order_y[r_lo:r_hi]
            local = (x1[None, c0:c1] - x0) ** 2 + (y1[rows, None] - y0) ** 2 < r * r
            m[rows[:, None], np.arange(c0, c1)[None, :]] |= local
        return m

    def _render(self) -> np.ndarray:
        v = self.values
        pixel = HFW_CONSTANT_M / v["mag"] / WIDTH
        sub = self.subsample
        u = (np.arange(WIDTH * sub) + 0.5) / sub - 0.5
        w = (np.arange(HEIGHT * sub) + 0.5) / sub - 0.5
        rot = float(v.get("srot", 0.0))
        if abs(rot) < 1e-9:
            xs = v["stageX"] + (u[None, :] - (WIDTH - 1) / 2) * pixel
            ys = v["stageY"] - (w[:, None] - (HEIGHT - 1) / 2) * pixel
            mask = self._mask(xs[0], ys[:, 0])
        else:
            # Scan rotation (radians): the raster turns about the field centre.
            du = (u[None, :] - (WIDTH - 1) / 2) * pixel
            dw = (w[:, None] - (HEIGHT - 1) / 2) * pixel
            c, si = cos(rot), sin(rot)
            xs = v["stageX"] + c * du - si * dw
            ys = v["stageY"] - (si * du + c * dw)
            mask = self._mask2d(xs, ys)
        cover = mask.reshape(HEIGHT, sub, WIDTH, sub).mean(axis=(1, 3)).astype(np.float32)
        # Mirror x so the stage convention matches the official semtwin docs:
        # increasing stageX moves image content right, stageY moves it down.
        cover = np.ascontiguousarray(cover[:, ::-1])
        # Secondary-electron edge brightening inside structure boundaries.
        edge_px = max(0.4e-6 / pixel, 0.3)  # ~0.4 um rims, as on live fingers
        rim = np.clip(cover - cv2.GaussianBlur(cover, (0, 0), edge_px), 0, None)
        # Rim-dominated contrast as observed in sandbox frames: bright edge
        # rims around a dim interior (interior ~25 % of the rim contrast).
        signal = 0.18 + 0.16 * cover + 1.1 * rim
        signal = self._blur(signal, pixel)
        rng = np.random.default_rng((self.seed, self.frames, int(self.t * 1000)))
        sd = 0.09 * self.noise_scale * np.sqrt(1e-6 / v["dwell"]) * np.sqrt(np.clip(signal, 0.02, None))
        signal = signal + rng.standard_normal(signal.shape).astype(np.float32) * sd
        # Impulsive streaks along the fast-scan axis, as seen in sandbox frames.
        for _ in range(int(150 * self.noise_scale)):
            r, c0 = rng.integers(0, HEIGHT), rng.integers(0, WIDTH - 16)
            signal[r, c0:c0 + rng.integers(3, 16)] += rng.choice([-0.4, 0.6])
        out = 0.5 + (signal - 0.45) * (2 * v["contrast"]) + (v["brightness"] - 0.5)
        return np.clip(np.rint(out * 65535), 0, 65535).astype(np.uint16)

    def _blur(self, image: np.ndarray, pixel: float) -> np.ndarray:
        s, v = self.specimen, self.values
        defocus = v["focus"] - s.surface_z
        ax = (v["stigX"] - s.stig0[0]) * self.stig_scale_m
        ay = (v["stigY"] - s.stig0[1]) * self.stig_scale_m
        split, phi = hypot(ax, ay), 0.5 * atan2(ay, ax)
        beam = hypot(PROBE_SIGMA_M, self.interaction_sigma_15kv_m * (v["hv"] / 15000.0) ** 1.67)
        s1 = hypot(beam, APERTURE_RAD * (defocus + split)) / pixel
        s2 = hypot(beam, APERTURE_RAD * (defocus - split)) / pixel
        if max(s1, s2) < 0.3:
            return image
        pad = int(min(3 * max(s1, s2), 256)) + 8
        padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        fy = np.fft.fftfreq(padded.shape[0])[:, None]
        fx = np.fft.rfftfreq(padded.shape[1])[None, :]
        c, si = cos(phi), sin(phi)
        a = (c * fx + si * fy) * s1
        b = (-si * fx + c * fy) * s2
        otf = np.exp(-2 * pi**2 * (a**2 + b**2))
        out = np.fft.irfft2(np.fft.rfft2(padded) * otf, s=padded.shape)
        return out[pad:-pad, pad:-pad].astype(np.float32)
