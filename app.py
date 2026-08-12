"""
================================================================================
 ExoGuard AI — Real-Time Biomechanical Load & Injury-Risk Tracking
 for Exoskeleton-Wearing Industrial Workers
================================================================================
 PIPELINE:  Webcam/BlazePose 3D pose  +  simulated IMU joint angles  +
            simulated sEMG activation
                │
                ▼
        Confidence-weighted sensor fusion (graceful occlusion fallback)
                │
                ▼
        Simplified 2-D sagittal inverse-dynamics engine
        (joint torques + lumbar spinal compression, Newtons)
                │
                ▼
        Closed-loop exoskeleton assist controller (rate-limited,
        hysteresis + oscillation guard)  +  fatigue dosimeter  +  alerts
                │
                ▼
        Live dashboard: video w/ color-coded skeleton, time-series,
        assist gauge, shift-long fatigue trend

 ⚠️  RESEARCH / DEMONSTRATION TOOL — SIMPLIFIED ESTIMATES ONLY.
     NOT A CERTIFIED MEDICAL DEVICE. NOT FOR CLINICAL OR SAFETY-CRITICAL
     DECISION-MAKING. See built-in README (About tab) for full limitations.

 Run:  streamlit run app.py
================================================================================
"""

from __future__ import annotations

import math
import random
import time
from collections import deque

import cv2
import numpy as np
import streamlit as st

import matplotlib
matplotlib.use("Agg")                      # headless-safe rendering
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ==============================================================================
# GLOBAL CONSTANTS & SAFETY THRESHOLDS (real-world-plausible units)
# ==============================================================================
G = 9.81                                   # gravity, m/s^2

# NIOSH-anchored lumbar compression thresholds (Newtons)
COMP_WARN   = 2500.0                       # yellow zone  (N)
COMP_LIMIT  = 3400.0                       # red zone — NIOSH compression limit (N)
COMP_SCALE  = 6400.0                       # chart ceiling (max physiological)

# Joint torque utilization thresholds (fraction of max voluntary contraction)
UTIL_WARN   = 0.60
UTIL_LIMIT  = 0.85

TRUNK_FLEX_WARN   = 45.0                   # deg — risky lifting form
TRUNK_FLEX_SEVERE = 60.0

FATIGUE_WARN = 60.0                        # % of shift fatigue budget
FATIGUE_CRIT = 85.0

TARGET_FPS = 24                            # demo loop rate
WIN_S      = 30.0                          # time-series window (seconds)

# UI colors (RGB)
C_GREEN  = (0, 200, 110)
C_YELLOW = (255, 193, 7)
C_RED    = (255, 64, 64)
C_CYAN   = (0, 200, 255)
C_GRAY   = (170, 170, 180)


def rgb2bgr(c):
    return (c[2], c[1], c[0])


def status_of(value, warn, limit):
    """Traffic-light classification."""
    if value >= limit:
        return "red", C_RED
    if value >= warn:
        return "yellow", C_YELLOW
    return "green", C_GREEN


def smoothstep(x):
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


# ==============================================================================
# SECTION 1 — BIOMECHANICS ENGINE
# ------------------------------------------------------------------------------
# Simplified 2-D sagittal-plane inverse dynamics:
#   * Segment masses from De Leva (1996) body-segment-parameter tables
#     (approximate, male reference, bilaterally summed for legs/arms).
#   * Quasi-static gravitational moments  tau_J = Σ m_i·g·(x_com,i − x_J)
#     plus a small inertial term  I·alpha  estimated from filtered angular
#     acceleration of the trunk.
#   * Lumbar (L5/S1) compression:
#         M_L5   = Σ moments of HAT + external load about L5/S1
#         F_es   = M_L5 / 0.055            (erector-spinae moment arm ≈ 55 mm)
#         C      = 1.15·F_es + (W_above + W_box)·cos(trunk) + 120 N passive
#     Produces ~500 N standing, 3000–5000 N during heavy stoop lifting —
#     consistent with in-vivo / NIOSH literature ranges.
# ==============================================================================
class BiomechanicsEngine:
    # Approximate De Leva mass fractions (total-body fraction per segment)
    FRAC = {
        "head": 0.0694, "trunk": 0.4468,
        "uarm": 0.0542, "farm": 0.0324,       # both arms combined
        "thigh": 0.2832, "shank": 0.0866, "foot": 0.0274,  # both legs combined
    }

    def __init__(self):
        self.prev_ang = None
        self.prev_t = None
        self.vel = {"knee": 0.0, "hip": 0.0, "trunk": 0.0, "shoulder": 0.0}
        self.comp_s = None                    # smoothed compression

    # ------------------------------------------------------------------ config
    def configure(self, body_mass: float, height_m: float):
        """Set anthropometry. Call whenever user changes mass/height sliders."""
        M, H = float(body_mass), float(height_m)
        self.M, self.H = M, H
        self.m = {k: f * M for k, f in self.FRAC.items()}
        # Segment lengths from stature (approximate ratios)
        self.L = {
            "shank": 0.245 * H, "thigh": 0.245 * H, "trunk": 0.280 * H,
            "head": 0.090 * H, "uarm": 0.186 * H, "farm": 0.146 * H,
        }
        # Combined bilateral max-voluntary-torque references (Nm)
        self.MVC = {
            "knee": 2.5 * M, "hip": 2.0 * M, "shoulder": 0.8 * M,
        }
        self.I_trunk = self.m["trunk"] * self.L["trunk"] ** 2 * 0.25

    # ------------------------------------------------------ forward kinematics
    def fk(self, ang: dict, arm_mode: str = "hang"):
        """
        2-D sagittal forward kinematics in metres (ankle at origin, +y up,
        +x = forward). Returns dict of joint positions used both for the
        simulated video render and the moment-arm calculations.
        """
        L = self.L
        kappa = math.radians(np.clip(ang.get("knee", 5.0), 0.0, 125.0))
        theta = math.radians(np.clip(ang.get("trunk", 3.0), -10.0, 90.0))

        ankle = np.array([0.0, 0.04])
        knee = ankle + np.array([0.0, L["shank"]])              # shank ~vertical
        psi = math.radians(90.0 - 0.92 * np.degrees(kappa))     # thigh elevation
        hip = knee + np.array([-L["thigh"] * math.cos(psi),
                                L["thigh"] * math.sin(psi)])
        tvec = np.array([math.sin(theta), math.cos(theta)])
        shoulder = hip + L["trunk"] * tvec
        head = shoulder + 0.9 * L["head"] * tvec

        # Arm posture depends on task phase
        phi = {"hang": 0.12, "hold": 0.62, "place": 1.45}[arm_mode] + theta * 0.55
        elbow = shoulder + L["uarm"] * np.array([math.sin(phi), -math.cos(phi)])
        hand = elbow + L["farm"] * np.array([math.sin(phi + 0.5),
                                             -math.cos(phi + 0.5)])
        p_l5 = hip + 0.12 * L["trunk"] * tvec                   # L5/S1 approx.

        return {"ankle": ankle, "knee": knee, "hip": hip, "shoulder": shoulder,
                "head": head, "elbow": elbow, "hand": hand, "l5": p_l5,
                "trunk_vec": tvec}

    # ------------------------------------------------------------ inverse dyn.
    def step(self, ang: dict, dt: float, held: bool, box_pos, box_mass: float,
             arm_mode: str = "hang"):
        """One frame of inverse dynamics. Returns load snapshot + geometry."""
        dt = max(dt, 1e-3)
        pts = self.fk(ang, arm_mode)
        m, L = self.m, self.L

        # --- joint angular velocities (low-passed finite differences)
        if self.prev_ang is not None:
            for k in self.vel:
                raw = (ang.get(k, 0.0) - self.prev_ang.get(k, 0.0)) / dt
                self.vel[k] = 0.7 * self.vel[k] + 0.3 * raw
        self.prev_ang = dict(ang)

        # --- segment centres of mass
        com = {
            "shank": 0.5 * (pts["ankle"] + pts["knee"]),
            "thigh": 0.5 * (pts["knee"] + pts["hip"]),
            "trunk": pts["hip"] + 0.45 * L["trunk"] * pts["trunk_vec"],
            "head":  pts["hip"] + 0.85 * L["trunk"] * pts["trunk_vec"],
            "uarm":  0.5 * (pts["shoulder"] + pts["elbow"]),
            "farm":  0.5 * (pts["elbow"] + pts["hand"]),
        }

        def moment_about(pivot_x, segments):
            """Gravitational moment (Nm, + = flexion demand) about a pivot."""
            mom = sum(m[s] * G * (com[s][0] - pivot_x) for s in segments)
            return mom

        # --- net joint torques (quasi-static bottom-up, sagittal plane)
        tau_knee = moment_about(pts["knee"][0],
                                ["shank", "thigh", "trunk", "head", "uarm", "farm"])
        tau_hip = moment_about(pts["hip"][0],
                               ["thigh", "trunk", "head", "uarm", "farm"])
        tau_sho = moment_about(pts["shoulder"][0], ["uarm", "farm"])

        # External box load (only while physically held)
        if held and box_pos is not None and box_mass > 0:
            w = box_mass * G
            tau_knee += w * (box_pos[0] - pts["knee"][0])
            tau_hip  += w * (box_pos[0] - pts["hip"][0])
            tau_sho  += w * (box_pos[0] - pts["shoulder"][0])

        # Small inertial correction from trunk angular acceleration
        trunk_acc = math.radians(self.vel["trunk"]) / dt if dt > 0 else 0.0
        dyn_term = float(np.clip(self.I_trunk * 0.02 * trunk_acc, -20, 20))

        # --- L5/S1 moment → erector spinae force → compression (N)
        m_l5 = moment_about(pts["l5"][0],
                            ["trunk", "head", "uarm", "farm"]) + dyn_term
        if held and box_pos is not None and box_mass > 0:
            m_l5 += box_mass * G * (box_pos[0] - pts["l5"][0])

        f_es = max(m_l5, 0.0) / 0.055                      # 55 mm muscle arm
        theta = math.radians(np.clip(ang.get("trunk", 3.0), 0.0, 90.0))
        w_above = (m["trunk"] + m["head"] + m["uarm"] + m["farm"]) * G
        w_box = box_mass * G if held else 0.0
        compression = 1.15 * f_es + (w_above + w_box) * math.cos(theta) + 120.0

        # Temporal smoothing to mimic physiological loading rate
        self.comp_s = compression if self.comp_s is None \
            else 0.72 * self.comp_s + 0.28 * compression

        # --- utilisation vs MVC & torque magnitudes
        tk, th, ts = abs(tau_knee), abs(tau_hip), abs(tau_sho)
        snap = {
            "torques": {"knee": tk, "hip": th, "shoulder": ts},
            "utils": {"knee": tk / self.MVC["knee"],
                      "hip": th / self.MVC["hip"],
                      "shoulder": ts / self.MVC["shoulder"]},
            "compression": self.comp_s,
            "m_l5": m_l5, "f_es": f_es,
            "trunk_deg": float(ang.get("trunk", 0.0)),
            "vel": dict(self.vel),
        }
        return snap, pts


# ==============================================================================
# SECTION 2 — SIMULATED WEARABLE SENSORS (IMU + sEMG)
# ==============================================================================
class IMUEmulator:
    """Simulated body-worn IMU stream: bias drift + noise + rare dropouts."""

    def __init__(self):
        self.bias = {k: 0.0 for k in ("knee", "hip", "trunk", "shoulder")}
        self.next_bias_t = 0.0
        self.dropout_until = -1.0
        self.next_dropout_t = 12.0

    def sample(self, true_ang: dict, t: float):
        if t > self.next_bias_t:                       # slow bias random walk
            for k in self.bias:
                self.bias[k] = float(np.clip(self.bias[k] + np.random.normal(0, 0.8), -2.5, 2.5))
            self.next_bias_t = t + 15.0
        if t > self.next_dropout_t:                    # brief packet loss event
            self.dropout_until = t + 0.8
            self.next_dropout_t = t + np.random.uniform(18, 30)
        dropped = t < self.dropout_until
        out = {k: true_ang[k] + self.bias[k] + np.random.normal(0, 0.6)
               for k in true_ang}
        conf = 0.15 if dropped else 0.92
        return out, conf


class EMGEmulator:
    """Simulated sEMG activation for lumbar erectors, knees, shoulders."""

    def sample(self, true_ang: dict, vel: dict, held: bool, box_mass: float,
               fatigue_pct: float):
        tremor = 0.02 + 0.05 * (fatigue_pct / 100.0)
        trunk = abs(true_ang.get("trunk", 0.0))
        back = np.clip(0.15 + 0.95 * (trunk / 60.0) ** 1.5
                       + 0.12 * abs(vel.get("trunk", 0.0)) / 40.0, 0, 1)
        knee = np.clip(0.10 + 0.80 * abs(true_ang.get("knee", 0.0)) / 100.0
                       + 0.10 * abs(vel.get("knee", 0.0)) / 80.0, 0, 1)
        sho = np.clip((0.25 + 0.55 * box_mass / 25.0) if held else 0.08, 0, 1)
        n = lambda v: float(np.clip(v + np.random.normal(0, tremor), 0, 1))
        return {"back": n(back), "knee": n(knee), "shoulder": n(sho)}


# ==============================================================================
# SECTION 3 — CONFIDENCE-WEIGHTED SENSOR FUSION
# ------------------------------------------------------------------------------
# fused = (c_v·θ_vision + c_i·θ_imu) / (c_v + c_i), then exponential smoothing.
# If the camera is occluded (c_v → 0) the filter degrades gracefully to
# IMU-led operation instead of failing.
# ==============================================================================
class ConfidenceFusion:
    KEYS = ("knee", "hip", "trunk", "shoulder")

    def __init__(self, alpha: float = 0.38):
        self.alpha = alpha
        self.smooth = None

    def update(self, vision: dict | None, v_conf: float,
               imu: dict, i_conf: float):
        fused, weights = {}, {}
        for k in self.KEYS:
            vv = vision.get(k) if vision else None
            iv = imu.get(k, 0.0)
            wv = float(np.clip(v_conf, 0, 1)) if vv is not None else 0.0
            wi = float(np.clip(i_conf, 0, 1))
            tot = wv + wi
            if tot <= 1e-6:
                fused[k] = (self.smooth or {}).get(k, 0.0)
            else:
                raw = (wv * (vv if vv is not None else 0.0) + wi * iv) / tot
                prev = (self.smooth or {}).get(k, raw)
                fused[k] = (1 - self.alpha) * prev + self.alpha * raw
            weights[k] = (wv, wi)
        self.smooth = fused

        if v_conf >= 0.6 and i_conf >= 0.6:
            mode = "HYBRID (Vision+IMU)"
        elif v_conf >= 0.6:
            mode = "VISION-LED"
        elif i_conf >= 0.6:
            mode = "IMU-LED (camera degraded)"
        else:
            mode = "DEGRADED (low confidence)"
        return fused, mode, v_conf


# ==============================================================================
# SECTION 4 — EXOSKELETON ASSIST CONTROLLER (closed loop, anti-oscillation)
# ------------------------------------------------------------------------------
# target = f(risk) → slew-rate limited, dead-banded, with reversal-counting
# oscillation guard that freezes the output briefly if the command chatters.
# ==============================================================================
class AssistController:
    def __init__(self, slew_up=28.0, slew_down=22.0, deadband=3.0,
                 osc_window=3.0, max_reversals=4, freeze_s=1.2):
        self.slew_up, self.slew_down = slew_up, slew_down
        self.deadband, self.osc_window = deadband, osc_window
        self.max_reversals, self.freeze_s = max_reversals, freeze_s
        self.level = 0.0
        self.reversals: deque = deque()
        self.last_dir = 0
        self.freeze_until = -1.0

    def update(self, risk: float, t: float, dt: float):
        target = 100.0 * float(np.clip((risk - 0.30) / (0.95 - 0.30), 0, 1))
        if t < self.freeze_until:                      # oscillation guard active
            return self.level, True

        delta = target - self.level
        if abs(delta) < self.deadband:                 # hysteresis band
            return self.level, False

        direction = 1 if delta > 0 else -1
        if direction != self.last_dir and self.last_dir != 0:
            self.reversals.append(t)
        self.last_dir = direction
        while self.reversals and self.reversals[0] < t - self.osc_window:
            self.reversals.popleft()
        if len(self.reversals) > self.max_reversals:   # chattering detected
            self.freeze_until = t + self.freeze_s
            self.reversals.clear()
            return self.level, True

        slew = self.slew_up if direction > 0 else self.slew_down
        step = float(np.clip(delta, -slew * dt, slew * dt))
        self.level = float(np.clip(self.level + step, 0.0, 100.0))
        return self.level, False


# ==============================================================================
# SECTION 5 — FATIGUE DOSIMETER & ALERT MANAGER
# ==============================================================================
class FatigueModel:
    """Cumulative fatigue = ∫(0.7·risk² + 0.3·meanEMG) dt, vs a shift budget."""

    def __init__(self, budget: float = 900.0):
        self.budget = budget
        self.dose = 0.0

    def update(self, risk: float, emg: dict, dt: float, accel: float):
        e = float(np.mean(list(emg.values()))) if emg else 0.0
        self.dose += (0.7 * risk ** 2 + 0.3 * e) * dt * accel
        return 100.0 * self.dose / self.budget


class AlertManager:
    def __init__(self, cooldown: float = 5.0):
        self.cooldown = cooldown
        self.last = {}
        self.feed: deque = deque(maxlen=30)

    def push(self, key: str, level: str, msg: str, t: float):
        if t - self.last.get(key, -1e9) < self.cooldown:
            return
        self.last[key] = t
        self.feed.appendleft({"t": t, "level": level, "msg": msg})

    def recent(self, n: int = 4):
        return list(self.feed)[:n]


# ==============================================================================
# SECTION 6 — SIMULATED LIFTING TASK (synthetic "camera feed" generator)
# ------------------------------------------------------------------------------
# Generates a full lift/lower/place cycle with randomised lifting form
# (safe squat vs hazardous stoop), occlusion events, and produces the
# 'vision' angle stream + rendered warehouse scene so the demo is live
# even on machines without a webcam (e.g., Streamlit Community Cloud).
# ==============================================================================
class LiftingSimulator:
    W, H = 720, 480
    PX_M = 235.0
    ORIGIN = (250, 436)

    def __init__(self):
        self.cycle_t0 = 0.0
        self.form = 1.0
        self.occl_until = -1.0
        self.next_occl_t = 9.0
        self.imu = IMUEmulator()
        self.emg = EMGEmulator()

    # ------------------------------------------------------------- task state
    def _new_cycle(self, t, cfg):
        self.cycle_t0 = t
        bad = random.random() < cfg["bad_prob"]
        self.form = random.uniform(0.15, 0.45) if bad else random.uniform(0.82, 1.0)

    def step(self, t, dt, cfg):
        T = cfg["tempo"]
        if t - self.cycle_t0 >= T:
            self._new_cycle(t, cfg)
        if t > self.next_occl_t:
            self.occl_until = t + 1.3
            self.next_occl_t = t + np.random.uniform(14, 26)
        occluded = t < self.occl_until

        u = ((t - self.cycle_t0) / T) % 1.0
        f = self.form
        # depth profile: descend → grip → ascend → place → recover
        if u < 0.10:   d, phase = 0.0, "stand"
        elif u < 0.35: d, phase = smoothstep((u - 0.10) / 0.25), "descend"
        elif u < 0.45: d, phase = 1.0, "grip"
        elif u < 0.72: d, phase = 1.0 - smoothstep((u - 0.45) / 0.27), "ascend"
        elif u < 0.86: d, phase = 0.06, "place"
        else:          d, phase = 0.0, "recover"

        held = 0.36 < u < 0.80
        p2 = smoothstep((u - 0.72) / 0.14) if phase == "place" else 0.0

        # Form blend: safe = deep knee bend, upright trunk; stoop = opposite
        kappa_max = 30.0 + (95.0 - 30.0) * f
        eta_max   = 55.0 + (100.0 - 55.0) * f
        theta_max = 58.0 + (25.0 - 58.0) * f

        true_ang = {
            "knee": 5.0 + d * kappa_max + np.random.normal(0, 0.4),
            "hip": d * eta_max + p2 * 18.0 + np.random.normal(0, 0.4),
            "trunk": 3.0 + d * theta_max + p2 * 7.0 + np.random.normal(0, 0.4),
            "shoulder": (35.0 if held else 10.0) + p2 * 40.0,
        }
        arm_mode = "place" if phase == "place" else ("hold" if held else "hang")

        # Vision stream = truth + pixel noise; occlusion zeros confidence
        vision = {k: v + np.random.normal(0, 1.2) for k, v in true_ang.items()}
        v_conf = 0.0 if occluded else float(np.clip(np.random.normal(0.88, 0.05), 0.55, 0.97))

        imu_ang, i_conf = self.imu.sample(true_ang, t)
        return {"true": true_ang, "vision": vision, "v_conf": v_conf,
                "imu": imu_ang, "i_conf": i_conf, "occluded": occluded,
                "held": held, "arm_mode": arm_mode, "phase": phase,
                "place_p": p2, "u": u}

    # -------------------------------------------------------- scene rendering
    def box_position(self, pts, held, p2):
        if held:
            start = pts["hand"].copy()
            target = np.array([0.62, 0.86])                # shelf location (m)
            return (1 - p2) * start + p2 * target
        return np.array([0.30, 0.075])                     # resting on floor

    def render(self, pts, box_pos, snap, core, meas, t):
        W, H = self.W, self.H
        img = np.zeros((H, W, 3), np.uint8)
        img[:] = (48, 44, 40)
        for x in range(0, W, 48):                          # subtle back grid
            cv2.line(img, (x, 0), (x, H), (58, 54, 50), 1)
        cv2.rectangle(img, (0, self.ORIGIN[1]), (W, H), (66, 62, 58), -1)
        cv2.line(img, (0, self.ORIGIN[1]), (W, self.ORIGIN[1]), (110, 104, 98), 2)
        # Shelving unit
        cv2.rectangle(img, (560, 130), (700, self.ORIGIN[1]), (80, 76, 72), -1)
        cv2.rectangle(img, (560, 235), (700, 245), (150, 140, 90), -1)
        cv2.putText(img, "SHELF A", (588, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_GRAY, 1)

        ox, oy = self.ORIGIN
        P = lambda p: (int(ox + p[0] * self.PX_M), int(oy - p[1] * self.PX_M))

        # Load-coloured joints (green/yellow/red live indicators)
        st_color = {
            "knee": core.joint_status("knee"), "hip": core.joint_status("hip"),
            "shoulder": core.joint_status("shoulder"),
        }
        spine_col = core.spine_status_color()

        seg = lambda a, b, c, w=6: cv2.line(img, P(a), P(b), rgb2bgr(c), w, cv2.LINE_AA)
        seg(pts["ankle"], pts["knee"], C_GRAY)
        seg(pts["knee"], pts["hip"], C_GRAY)
        seg(pts["hip"], pts["shoulder"], spine_col, 8)     # colour-coded spine
        seg(pts["shoulder"], pts["head"], C_GRAY, 5)
        seg(pts["shoulder"], pts["elbow"], C_GRAY, 4)
        seg(pts["elbow"], pts["hand"], C_GRAY, 4)

        for name, p in (("ankle", pts["ankle"]), ("head", pts["head"]),
                        ("elbow", pts["elbow"]), ("hand", pts["hand"])):
            cv2.circle(img, P(p), 5, rgb2bgr(C_GRAY), -1, cv2.LINE_AA)
        for name in ("knee", "hip", "shoulder"):
            cv2.circle(img, P(pts[name]), 8, rgb2bgr(st_color[name]), -1, cv2.LINE_AA)

        # Box
        bx = P(box_pos)
        s = int(14 + core.cfg["box_mass"] * 1.4)
        cv2.rectangle(img, (bx[0] - s, bx[1] - s), (bx[0] + s, bx[1] + s),
                      (80, 130, 200), -1)
        cv2.rectangle(img, (bx[0] - s, bx[1] - s), (bx[0] + s, bx[1] + s),
                      (120, 170, 240), 2)
        cv2.putText(img, f"{core.cfg['box_mass']:.1f} kg", (bx[0] - s + 4, bx[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

        # ---------------- HUD overlay ----------------
        cv2.circle(img, (24, 24), 7, (60, 60, 255), -1)
        cv2.putText(img, f"REC  SIM-FEED   t={t:6.1f}s   {core.fps:4.1f} fps",
                    (40, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 235), 1)
        cv2.putText(img, f"PHASE: {meas['phase'].upper()}   FORM: "
                         f"{'SAFE SQUAT' if self.form > 0.6 else 'STOOP (risky)'}",
                    (16, H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_CYAN, 1)

        # Spinal compression readout, colour-coded
        comp = snap["compression"]
        _, ccol = status_of(comp, COMP_WARN, COMP_LIMIT)
        cv2.putText(img, f"L5/S1 COMPRESSION: {comp:5.0f} N", (16, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.68, rgb2bgr(ccol), 2)
        cv2.putText(img, f"EXO ASSIST: {core.assist:4.0f}%   "
                         f"FUSION: {core.fusion_mode}", (16, 84),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1)

        # Vision-confidence bar (shows fusion degrading during occlusion)
        cv2.putText(img, "VISION CONF", (W - 170, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, C_GRAY, 1)
        cv2.rectangle(img, (W - 170, 30), (W - 20, 44), (90, 90, 95), 1)
        wbar = int(148 * core.v_conf)
        vcol = C_GREEN if core.v_conf > 0.6 else (C_YELLOW if core.v_conf > 0.2 else C_RED)
        cv2.rectangle(img, (W - 169, 31), (W - 169 + wbar, 43), rgb2bgr(vcol), -1)

        if meas["occluded"]:                               # occlusion event
            noise = np.random.randint(0, 40, (H, W, 3), np.uint8)
            img = cv2.add(img, noise)
            cv2.rectangle(img, (W // 2 - 240, 190), (W // 2 + 240, 280), (30, 30, 35), -1)
            cv2.putText(img, "!! CAMERA OCCLUDED !!", (W // 2 - 200, 228),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, rgb2bgr(C_YELLOW), 2)
            cv2.putText(img, "tracking continues on IMU (confidence-weighted fusion)",
                        (W // 2 - 235, 258), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_GRAY, 1)
        return img


# ==============================================================================
# SECTION 7 — LIVE WEBCAM + MEDIAPIPE BLAZEPOSE PIPELINE
# ==============================================================================
class LivePosePipeline:
    """Real webcam capture + BlazePose 3D pose → sagittal joint angles."""

    LMK = dict(ls=11, rs=12, lh=23, rh=24, lk=25, rk=26, la=27, ra=28, lw=15, rw=16)
    CONNS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
             (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]

    def __init__(self):
        self.ok = False
        self.err = ""
        try:
            import mediapipe as mp
            self.mp = mp
            self.pose = mp.solutions.pose.Pose(
                model_complexity=1, smooth_landmarks=True,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.ok = bool(self.cap.isOpened())
            if not self.ok:
                self.err = "No webcam found (or permission denied)."
        except Exception as e:                              # mediapipe missing etc.
            self.err = f"MediaPipe unavailable: {e}"

    @staticmethod
    def _ang(v1, v2):
        c = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
        return math.degrees(math.acos(np.clip(c, -1, 1)))

    def read(self, height_m: float):
        """Returns (frame_bgr, angles|None, confidence, landmarks_px|None)."""
        ok, frame = self.cap.read()
        if not ok:
            return None, None, 0.0, None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        h, w = frame.shape[:2]
        aspect = w / max(h, 1)

        if not res.pose_landmarks:
            return frame, None, 0.0, None

        lm = res.pose_landmarks.landmark
        px = np.array([[l.x * w, l.y * h] for l in lm])
        get = lambda k: np.array([lm[i].x * aspect, -lm[i].y])

        sh = 0.5 * (get("ls") + get("rs"))
        hp = 0.5 * (get("lh") + get("rh"))
        kn = 0.5 * (get("lk") + get("rk"))
        an = 0.5 * (get("la") + get("ra"))
        wr = 0.5 * (get("lw") + get("rw"))

        trunk_vec = sh - hp
        trunk = abs(math.degrees(math.atan2(trunk_vec[0], trunk_vec[1] + 1e-9)))
        knee_flex = 180.0 - self._ang(hp - kn, an - kn)
        hip_flex = self._ang(trunk_vec, kn - hp)
        sho_flex = self._ang(-trunk_vec, wr - sh)

        idx = [self.LMK[k] for k in self.LMK]
        vis = float(np.mean([lm[i].visibility for i in idx]))
        conf = float(np.clip((vis - 0.35) / 0.45, 0.0, 1.0))

        # Approximate world scale from stature; box held if wrists below shoulders
        S = height_m
        box_pos = None
        held = bool(lm[self.LMK["lw"]].visibility > 0.5 and lm[self.LMK["rw"]].visibility > 0.5
                    and wr[1] < sh[1])
        if held:
            box_pos = np.array([(wr[0] - an[0]) * S * 0.9, (an[1] - wr[1]) * S * 0.9])

        angles = {"knee": float(np.clip(knee_flex, 0, 140)),
                  "hip": float(np.clip(hip_flex, 0, 150)),
                  "trunk": float(np.clip(trunk, 0, 90)),
                  "shoulder": float(np.clip(sho_flex, 0, 180))}
        meta = {"held": held, "box_pos": box_pos}
        return frame, angles, conf, (px, meta)

    def overlay(self, frame, lm_px, joint_cols, spine_col):
        px = lm_px
        for (a, b) in self.CONNS:
            cv2.line(frame, tuple(px[a].astype(int)), tuple(px[b].astype(int)),
                     rgb2bgr(C_CYAN), 3, cv2.LINE_AA)
        for i in range(33):
            cv2.circle(frame, tuple(px[i].astype(int)), 3, rgb2bgr(C_GRAY), -1)
        for name, i in (("shoulder", 11), ("shoulder", 12), ("hip", 23), ("hip", 24)):
            cv2.circle(frame, tuple(px[i].astype(int)), 8, rgb2bgr(joint_cols[name]), -1)
        for i in (25, 26):
            cv2.circle(frame, tuple(px[i].astype(int)), 8, rgb2bgr(joint_cols["knee"]), -1)
        cv2.line(frame, tuple(px[23].astype(int)), tuple(px[11].astype(int)),
                 rgb2bgr(spine_col), 6, cv2.LINE_AA)
        cv2.line(frame, tuple(px[24].astype(int)), tuple(px[12].astype(int)),
                 rgb2bgr(spine_col), 6, cv2.LINE_AA)
        return frame

    def close(self):
        try:
            self.cap.release()
        except Exception:
            pass


# ==============================================================================
# SECTION 8 — CORE ORCHESTRATOR (owns all engines + rolling buffers)
# ==============================================================================
class ExoGuardCore:
    def __init__(self):
        self.engine = BiomechanicsEngine()
        self.fusion = ConfidenceFusion()
        self.ctrl = AssistController()
        self.fatigue = FatigueModel()
        self.alerts = AlertManager()
        self.cfg = {"box_mass": 12.5, "fatigue_accel": 8.0}
        self.buf = {k: deque(maxlen=900) for k in
                    ("t", "comp", "knee", "hip", "sho", "assist", "fat", "risk")}
        self.t0 = time.time()
        self.fps = 0.0
        self.assist = 0.0
        self.v_conf = 0.0
        self.fusion_mode = "—"
        self.last_snap = None
        self.last_pts = None
        self.emg = {"back": 0, "knee": 0, "shoulder": 0}
        self.fatigue_pct = 0.0
        self.frozen = False
        self._prev_utils = {"knee": 0, "hip": 0, "shoulder": 0}
        self._flex_count = 0

    def update_body(self, mass, height):
        self.engine.configure(mass, height)

    # ------------------------------------------------------------ status APIs
    def joint_status(self, j):
        if self.last_snap is None:
            return C_GREEN
        return status_of(self.last_snap["utils"][j], UTIL_WARN, UTIL_LIMIT)[1]

    def spine_status_color(self):
        if self.last_snap is None:
            return C_GREEN
        return status_of(self.last_snap["compression"], COMP_WARN, COMP_LIMIT)[1]

    # ------------------------------------------------------------ one frame
    def step(self, t, dt, vision, v_conf, imu_ang, i_conf, emg,
             held, box_pos, arm_mode):
        fused, mode, vc = self.fusion.update(vision, v_conf, imu_ang, i_conf)
        self.v_conf, self.fusion_mode = vc, mode

        snap, pts = self.engine.step(fused, dt, held, box_pos,
                                     self.cfg["box_mass"], arm_mode)
        # capacity loss with fatigue → utilisation rises across the shift
        cap_factor = 1.0 - 0.25 * (self.fatigue_pct / 100.0)
        utils = {k: v / max(cap_factor, 0.4) for k, v in snap["utils"].items()}
        snap["utils"] = utils

        risk = float(max(snap["compression"] / COMP_LIMIT,
                         utils["knee"], utils["hip"], utils["shoulder"] * 0.9))
        self.assist, self.frozen = self.ctrl.update(risk, t, dt)
        self.emg = emg
        self.fatigue_pct = self.fatigue.update(risk, emg, dt,
                                               self.cfg["fatigue_accel"])

        # ---------------- safety alerts ----------------
        A = self.alerts
        trunk = fused.get("trunk", 0.0)
        self._flex_count = self._flex_count + 1 if trunk > TRUNK_FLEX_WARN else 0
        if self._flex_count > 10:
            A.push("flex", "red" if trunk > TRUNK_FLEX_SEVERE else "yellow",
                   f"Excessive lumbar flexion ({trunk:.0f}°) — lift with the legs, "
                   f"keep the spine neutral!", t)
        if snap["compression"] > COMP_LIMIT:
            A.push("comp", "red",
                   f"Lumbar compression {snap['compression']:.0f} N exceeds "
                   f"3400 N NIOSH limit — reduce load / assist now.", t)
        elif snap["compression"] > COMP_WARN:
            A.push("compw", "yellow",
                   f"Lumbar compression elevated: {snap['compression']:.0f} N.", t)
        if utils["knee"] > UTIL_LIMIT:
            A.push("knee", "red", f"Knee torque at {utils['knee']*100:.0f}% MVC.", t)
        if self.fatigue_pct > FATIGUE_CRIT:
            A.push("fat2", "red",
                   f"Cumulative fatigue {self.fatigue_pct:.0f}% — ROTATE WORKER NOW.", t)
        elif self.fatigue_pct > FATIGUE_WARN:
            A.push("fat1", "yellow",
                   f"Cumulative fatigue {self.fatigue_pct:.0f}% — schedule micro-break.", t)
        if v_conf < 0.2:
            A.push("occ", "yellow", "Camera view degraded — fused estimate is IMU-led.", t)
        if self.frozen:
            A.push("osc", "yellow",
                   "Assist controller oscillation detected — output briefly held.", t)

        # ---------------- rolling buffers ----------------
        B = self.buf
        B["t"].append(t); B["comp"].append(snap["compression"])
        B["knee"].append(utils["knee"] * 100); B["hip"].append(utils["hip"] * 100)
        B["sho"].append(utils["shoulder"] * 100); B["assist"].append(self.assist)
        B["fat"].append(self.fatigue_pct); B["risk"].append(risk)

        self.last_snap, self.last_pts = snap, pts
        self._prev_utils = utils
        return snap


# ==============================================================================
# SECTION 9 — CHART RENDERERS (matplotlib, rebuilt ~4×/s)
# ==============================================================================
def window(buf, t):
    T = np.array(buf["t"])
    m = T >= t - WIN_S
    return {k: np.array(v)[m] for k, v in buf.items()}


def chart_loads(buf, t):
    d = window(buf, t)
    if len(d["t"]) < 2:
        return None
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 4.4), dpi=90)
    a1.axhspan(0, COMP_WARN, color="#1f7a3d22")
    a1.axhspan(COMP_WARN, COMP_LIMIT, color="#c79a0a22")
    a1.axhspan(COMP_LIMIT, COMP_SCALE, color="#c0392b26")
    a1.plot(d["t"], d["comp"], color="#2ecc71", lw=2)
    a1.axhline(COMP_LIMIT, color="#e74c3c", ls="--", lw=1)
    a1.axhline(COMP_WARN, color="#f1c40f", ls="--", lw=1)
    a1.set_ylim(0, COMP_SCALE); a1.set_ylabel("L5/S1 compression (N)")
    a1.set_title("Lumbar spinal load — live", fontsize=9)
    a1.tick_params(labelsize=7)
    a2.plot(d["t"], d["knee"], label="knee", color="#3498db", lw=1.6)
    a2.plot(d["t"], d["hip"], label="hip", color="#e67e22", lw=1.6)
    a2.plot(d["t"], d["sho"], label="shoulder", color="#9b59b6", lw=1.6)
    a2.axhline(100, color="#e74c3c", ls="--", lw=1)
    a2.set_ylim(0, 160); a2.set_ylabel("% MVC"); a2.legend(fontsize=7, ncol=3)
    a2.set_title("Joint torque utilisation — live", fontsize=9)
    a2.tick_params(labelsize=7)
    for a in (a1, a2):
        a.set_xlim(t - WIN_S, t)
    fig.tight_layout()
    return fig


def chart_fatigue(buf, t):
    d = window(buf, t)
    if len(d["t"]) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=90)
    ax.axhline(FATIGUE_WARN, color="#f1c40f", ls="--", lw=1)
    ax.axhline(FATIGUE_CRIT, color="#e74c3c", ls="--", lw=1)
    ax.fill_between(d["t"], d["fat"], color="#e67e22", alpha=0.35)
    ax.plot(d["t"], d["fat"], color="#e67e22", lw=2)
    ax.set_ylim(0, 100); ax.set_ylabel("Fatigue budget %")
    ax.set_title("Shift-long cumulative fatigue — live", fontsize=9)
    ax.tick_params(labelsize=7)
    ax2 = ax.twinx()
    ax2.plot(d["t"], d["assist"], color="#1abc9c", lw=1.6, ls=":")
    ax2.set_ylim(0, 100); ax2.set_ylabel("Exo assist %")
    ax2.tick_params(labelsize=7)
    ax.set_xlim(t - WIN_S, t)
    fig.tight_layout()
    return fig


# ==============================================================================
# SECTION 10 — README / ARCHITECTURE (rendered in-app + downloadable)
# ==============================================================================
README_MD = """# ExoGuard AI

Real-time biomechanical load & injury-risk tracking for exoskeleton-wearing
industrial workers. **Research / demonstration tool — simplified estimates,
NOT a certified medical device.**

## Quick start
The app auto-starts **Simulation Mode** (animated synthetic lifting worker).
Select **Live Webcam + BlazePose** in the sidebar for real pose tracking.

## Architecture
Webcam ─▶ MediaPipe BlazePose ─▶ vision angles + confidence ─┐
Sim IMU stream ─────────────────▶ IMU angles + confidence ───┼─▶ Confidence-weighted
Sim sEMG stream ─────────────────▶ muscle activation ─────────┤ fusion (degrades
│ gracefully on occlusion)
▼
Simplified 2-D sagittal inverse dynamics
(joint torques + L5/S1 compression, N)
▼
Risk scoring ─▶ Assist controller (slew-limited, hysteresis,
│ oscillation guard) ─▶ exo assist level
└─▶ Fatigue dosimeter + safety alerts + dashboard

## Biomechanics model
* Anthropometry: De Leva (1996) segment-mass fractions; lengths from stature.
* Joint torques: quasi-static sagittal moments `τ_J = Σ m_i·g·(x_com,i − x_J)`
  + small inertial `I·α` term, updated every frame.
* Lumbar compression: `M_L5` → erector-spinae force `F_es = M_L5 / 0.055 m`,
  `C = 1.15·F_es + (W_HAT+W_box)·cos θ + 120 N` (passive/IAP). Yields ~500 N
  standing and 3000–5000 N for heavy stoop lifts — plausible vs NIOSH data.
* Thresholds: 2500 N caution, 3400 N NIOSH compression limit.

## Limitations
1. 2-D sagittal, quasi-static simplification — no 3-D, no full multibody dynamics.
2. Population-average anthropometry; no subject-specific calibration.
3. IMU/sEMG streams are simulated in this demo.
4. Compression is an *estimate* sensitive to assumed muscle moment arms.
5. **Not validated for clinical use; do not use as a safety-certified system.**
"""


def architecture_diagram():
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=95)
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")

    def block(x, y, w, h, txt, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                    fc=fc, ec="#333", lw=1.2))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=8, color="white", weight="bold")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.6))

    block(0.2, 4.6, 2.2, 0.9, "Webcam\n(OpenCV)", "#3b6ea5")
    block(3.0, 4.6, 2.4, 0.9, "BlazePose\n3-D pose", "#3b6ea5")
    block(0.2, 3.2, 2.2, 0.9, "Sim IMU\n(joint angles)", "#6a4c93")
    block(0.2, 1.8, 2.2, 0.9, "Sim sEMG\n(activation)", "#6a4c93")
    block(3.0, 3.0, 2.4, 1.1, "Confidence-\nweighted fusion", "#1f7a54")
    block(6.0, 3.4, 2.6, 1.1, "Inverse dynamics\n→ torques,\nL5/S1 compression", "#b3541e")
    block(6.0, 1.7, 2.6, 1.1, "Assist controller\n(slew+hysteresis,\noscillation guard)", "#8e1f3c")
    block(3.0, 0.4, 2.4, 0.9, "Fatigue dosimeter\n+ safety alerts", "#8e1f3c")
    block(6.0, 0.4, 2.6, 0.9, "Live dashboard\n(video·charts·gauge)", "#14666b")

    arrow(2.4, 5.05, 3.0, 5.05); arrow(4.2, 4.6, 4.2, 4.1)
    arrow(2.4, 3.65, 3.0, 3.6);  arrow(2.4, 2.25, 3.0, 3.2)
    arrow(5.4, 3.6, 6.0, 3.9);   arrow(7.3, 3.4, 7.3, 2.8)
    arrow(7.3, 1.7, 5.4, 1.0);   arrow(7.3, 1.7, 7.3, 1.3)
    arrow(4.2, 3.0, 4.2, 1.3);   arrow(5.4, 0.85, 6.0, 0.85)
    ax.set_title("ExoGuard AI — system architecture", fontsize=10)
    fig.tight_layout()
    return fig


def alert_html(alerts, t):
    if not alerts:
        return ("<div style='border-left:4px solid #2ecc71; padding:6px 10px;"
                "background:rgba(46,204,113,.10); border-radius:6px'>"
                "🟢 <b>Nominal</b> — no active safety alerts.</div>")
    pal = {"red": ("#e74c3c", "rgba(231,76,60,.14)", "🔴"),
           "yellow": ("#f1c40f", "rgba(241,196,15,.12)", "🟡")}
    rows = []
    for a in alerts:
        col, bg, ic = pal[a["level"]]
        rows.append(
            f"<div style='border-left:4px solid {col}; padding:5px 10px;"
            f"background:{bg}; margin:4px 0; border-radius:6px; font-size:13px'>"
            f"{ic} <b>[t−{t-a['t']:3.0f}s]</b> {a['msg']}</div>")
    return "".join(rows)


# ==============================================================================
# SECTION 11 — STREAMLIT UI + MAIN REAL-TIME LOOP
# ==============================================================================
st.set_page_config(page_title="ExoGuard AI", page_icon="🦾", layout="wide")

st.markdown("""
<style>
 .eg-title{font-size:26px;font-weight:800;letter-spacing:.5px}
 .eg-sub{color:#9aa4b2;font-size:13px;margin-bottom:6px}
 div[data-testid="stMetric"]{background:#161a22;border:1px solid #2a3040;
   border-radius:10px;padding:8px 12px}
</style>""", unsafe_allow_html=True)

st.markdown("<span class='eg-title'>🦾 ExoGuard AI</span> &nbsp; "
            "<span class='eg-sub'>real-time biomechanical load & injury-risk "
            "tracking for exoskeleton-assisted industrial lifting</span>",
            unsafe_allow_html=True)

# ----------------------------- sidebar ---------------------------------------
with st.sidebar:
    st.subheader("⚙️ System control")
    mode = st.radio("Tracking source",
                    ["Simulation (auto-demo)", "Live webcam + BlazePose"],
                    index=0,
                    help="Simulation auto-runs everywhere (incl. cloud). "
                         "Live mode needs a local camera + MediaPipe.")
    running = st.toggle("▶ Run ExoGuard AI", value=True,
                        help="Master switch for the real-time loop.")
    st.divider()
    st.subheader("👷 Worker & task")
    body_mass = st.slider("Body mass (kg)", 50.0, 120.0, 78.0, 0.5)
    height_cm = st.slider("Height (cm)", 150.0, 200.0, 175.0, 1.0)
    box_mass = st.slider("Box mass (kg)", 0.0, 25.0, 12.5, 0.5)
    tempo = st.slider("Lift cycle duration (s)", 4.0, 10.0, 6.0, 0.5)
    bad_prob = st.slider("Bad-form probability (%)", 0, 100, 25, 5) / 100.0
    fatigue_accel = st.slider("Fatigue demo speed-up (×)", 1, 20, 8,
                              help="Set to 1 for production-realistic pacing; "
                                   "higher values make the shift trend visible "
                                   "within a short demo.")
    if st.button("↺ Reset shift data", use_container_width=True):
        for k in ("core", "sim"):
            st.session_state.pop(k, None)
        st.rerun()
    st.caption("⚠️ Simplified research estimates — not a medical device.")

# ----------------------------- core objects ----------------------------------
if "core" not in st.session_state:
    st.session_state.core = ExoGuardCore()
if "sim" not in st.session_state:
    st.session_state.sim = LiftingSimulator()
core: ExoGuardCore = st.session_state.core
sim: LiftingSimulator = st.session_state.sim

core.cfg["box_mass"] = box_mass
core.cfg["fatigue_accel"] = fatigue_accel
core.update_body(body_mass, height_cm / 100.0)

tab_live, tab_arch, tab_readme = st.tabs(
    ["📺 Live Risk Dashboard", "🧩 Architecture", "📘 Model & README"])

with tab_arch:
    st.markdown("### System architecture")
    arch_fig = architecture_diagram()
    st.pyplot(arch_fig)
    st.code("""
Webcam ─▶ BlazePose ─▶ vision angles + confidence ─┐
Sim IMU ──────────────▶ IMU angles + confidence ───┼─▶ Confidence-weighted fusion
Sim sEMG ─────────────▶ muscle activation ─────────┘        │ (occlusion-safe)
                                                            ▼
                                  2-D sagittal inverse dynamics (per frame)
                                  joint torques + L5/S1 compression (N)
                                                            ▼
                        Risk score ─▶ Assist controller (slew + hysteresis
                                 │     + oscillation guard) ─▶ exo assist %
                                 └─▶ Fatigue dosimeter ─▶ alerts & dashboard
""")

with tab_readme:
    st.markdown("### 📘 README — model documentation")
    st.download_button("⬇️ Download README.md", README_MD, "README.md", "text/markdown",
                       use_container_width=True)
    st.markdown(README_MD.replace("# ExoGuard AI\n", ""))
    st.error("**Disclaimer:** ExoGuard AI provides simplified engineering "
             "estimates for research and demonstration only. It is **not** a "
             "certified medical device and must not be used for clinical, "
             "diagnostic, or safety-certified decision-making.")

with tab_live:
    # Metric strip
    mcols = st.columns(5)
    ph_comp = mcols[0].empty(); ph_joint = mcols[1].empty()
    ph_assist = mcols[2].empty(); ph_fusion = mcols[3].empty(); ph_fps = mcols[4].empty()

    vcols = st.columns([5, 4])
    with vcols[0]:
        st.markdown("**🎥 Live feed — pose skeleton + joint-load overlay**")
        ph_video = st.empty()
        st.markdown("**🚨 Safety alerts**")
        ph_alerts = st.empty()
    with vcols[1]:
        st.markdown("**🦾 Exoskeleton assistance level**")
        ph_gauge = st.empty()
        st.markdown("**💪 Simulated sEMG activation**")
        ph_emg = st.empty()
        st.markdown("**📈 Live biomechanics**")
        ph_c1 = st.empty()
        ph_c2 = st.empty()

# ----------------------------- main loop -------------------------------------
if running:
    live = None
    if mode.startswith("Live"):
        with tab_live:
            pass
        live = LivePosePipeline()
        if not live.ok:
            st.warning(f"Live webcam unavailable ({live.err}) — "
                       f"falling back to Simulation Mode automatically.")
            live = None

    last_frame_t = time.time()
    last_chart_t = 0.0
    fig1 = fig2 = None
    try:
        while running:
            t0 = time.time()
            dt = float(np.clip(t0 - last_frame_t, 0.001, 0.2))
            last_frame_t = t0
            t = t0 - core.t0

            # ---- 1) SENSORS --------------------------------------------------
            if live is not None:
                frame, vision, v_conf, extra = live.read(height_cm / 100.0)
                if frame is None:
                    st.warning("Camera read failed — switching to simulation."); live = None
                else:
                    held = bool(extra[1]["held"]) if extra else False
                    box_pos = extra[1]["box_pos"] if extra else None
                    imu_ang, i_conf = sim.imu.sample(
                        vision if vision else {k: 5.0 for k in ("knee", "hip", "trunk", "shoulder")}, t)
                    emg = sim.emg.sample(vision or {}, core.engine.vel, held,
                                         box_mass, core.fatigue_pct)
                    arm_mode = "hold" if held else "hang"
                    snap = core.step(t, dt, vision, v_conf, imu_ang, i_conf,
                                     emg, held, box_pos, arm_mode)
                    jc = {"knee": core.joint_status("knee"),
                          "hip": core.joint_status("hip"),
                          "shoulder": core.joint_status("shoulder")}
                    frame = live.overlay(frame, extra[0], jc, core.spine_status_color())
                    comp = snap["compression"]
                    _, ccol = status_of(comp, COMP_WARN, COMP_LIMIT)
                    cv2.putText(frame, f"L5/S1: {comp:.0f} N", (12, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, rgb2bgr(ccol), 2)
                    cv2.putText(frame, f"ASSIST {core.assist:.0f}%  {core.fusion_mode}",
                                (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                rgb2bgr(C_CYAN), 1)
                    if vision is None:
                        cv2.putText(frame, "POSE LOST — IMU-LED FUSION", (12, 80),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, rgb2bgr(C_YELLOW), 2)
                    out_frame = frame
            else:
                meas = sim.step(t, dt, {"tempo": tempo, "bad_prob": bad_prob,
                                        "box_mass": box_mass})
                emg = sim.emg.sample(meas["true"], core.engine.vel, meas["held"],
                                     box_mass, core.fatigue_pct)
                snap = core.step(t, dt, meas["vision"], meas["v_conf"],
                                 meas["imu"], meas["i_conf"], emg,
                                 meas["held"], None, meas["arm_mode"])
                box_pos = sim.box_position(core.last_pts, meas["held"], meas["place_p"])
                # re-run moment contribution with actual box position
                snap, _ = core.engine.step(core.fusion.smooth, dt, meas["held"],
                                           box_pos, box_mass, meas["arm_mode"])
                core.last_snap = snap
                out_frame = sim.render(core.last_pts, box_pos, snap, core, meas, t)

            # ---- 2) DISPLAY --------------------------------------------------
            core.fps = 0.9 * core.fps + 0.1 * (1.0 / dt) if core.fps else 1 / dt
            ph_video.image(cv2.cvtColor(out_frame, cv2.COLOR_BGR2RGB),
                           use_container_width=True)

            if t - last_chart_t > 0.25:
                last_chart_t = t
                s = core.last_snap
                _, ccol = status_of(s["compression"], COMP_WARN, COMP_LIMIT)
                ic = {"green": "🟢", "yellow": "🟡", "red": "🔴"}[
                    status_of(s["compression"], COMP_WARN, COMP_LIMIT)[0]]
                ph_comp.metric("Lumbar compression", f"{s['compression']:.0f} N",
                               delta=f"{ic} limit 3400 N", delta_color="off")
                worst = max(s["utils"], key=s["utils"].get)
                wstat = status_of(s["utils"][worst], UTIL_WARN, UTIL_LIMIT)[0]
                ph_joint.metric("Peak joint load",
                                f"{worst} {s['utils'][worst]*100:.0f}% MVC",
                                delta={"green": "🟢", "yellow": "🟡", "red": "🔴"}[wstat],
                                delta_color="off")
                ph_assist.metric("Exo assist", f"{core.assist:.0f}%",
                                 delta="holding (anti-osc)" if core.frozen else "auto",
                                 delta_color="off")
                ph_fusion.metric("Sensor fusion", core.fusion_mode,
                                 delta=f"vision conf {core.v_conf:.2f}",
                                 delta_color="off")
                ph_fps.metric("Pipeline rate", f"{core.fps:.0f} fps",
                              delta="real-time", delta_color="off")

                ph_gauge.progress(int(core.assist), text=f"{core.assist:.0f}% assistance")
                with ph_emg.container():
                    e = core.emg
                    st.progress(float(e["back"]), text=f"Lumbar erectors {e['back']*100:.0f}%")
                    st.progress(float(e["knee"]), text=f"Knee extensors {e['knee']*100:.0f}%")
                    st.progress(float(e["shoulder"]), text=f"Shoulders {e['shoulder']*100:.0f}%")

                new1 = chart_loads(core.buf, t)
                new2 = chart_fatigue(core.buf, t)
                if new1 is not None:
                    if fig1 is not None: plt.close(fig1)
                    fig1 = new1; ph_c1.pyplot(fig1)
                if new2 is not None:
                    if fig2 is not None: plt.close(fig2)
                    fig2 = new2; ph_c2.pyplot(fig2)
                ph_alerts.markdown(alert_html(core.alerts.recent(4), t),
                                   unsafe_allow_html=True)

            # ---- 3) PACE -----------------------------------------------------
            elapsed = time.time() - t0
            if elapsed < 1.0 / TARGET_FPS:
                time.sleep(1.0 / TARGET_FPS - elapsed)
    finally:
        if live is not None:
            live.close()
else:
    with tab_live:
        st.info("⏸ System stopped. Re-enable **“▶ Run ExoGuard AI”** in the sidebar "
                "to resume the live demo.")
        if core.last_snap is not None:
            s = core.last_snap
            st.markdown(f"**Last snapshot:** lumbar compression "
                        f"**{s['compression']:.0f} N** · knee "
                        f"**{s['utils']['knee']*100:.0f}% MVC** · assist "
                        f"**{core.assist:.0f}%** · fatigue "
                        f"**{core.fatigue_pct:.0f}%** of shift budget")

st.caption("ExoGuard AI · simplified research estimates · **not a certified "
           "medical device** · MediaPipe BlazePose + simulated IMU/sEMG fusion")