"""
lakeside.py
Animasi dot-matrix prosedural: danau, pohon, ayunan, dan siklus musim.
Preview  : python lakeside.py
Rekam    : python lakeside.py --record out.mp4
Panel kode: tambahkan --code-panel

Semua visual dibuat dari kode. Tidak ada gambar eksternal.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

# Jangan tampilkan banner pygame di terminal.
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

try:
    import pygame.gfxdraw as _gfxdraw
except Exception:  # fallback untuk build pygame tanpa gfxdraw
    _gfxdraw = None

# ---------------------------------------------------------------------------
# Konstanta komposisi
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 1080, 1920
FPS = 30

# Grid dot: titik bulat dengan celah gelap tipis di antaranya.
COLS, ROWS = 110, 150          # resolusi grid dot
DOT_RADIUS = 4.0               # radius dot (piksel)
GAP = 1.6                      # celah gelap antar dot (piksel)
PITCH = DOT_RADIUS * 2.0 + GAP # jarak antar pusat dot (piksel)
SCENE_W = int(round(COLS * PITCH))
SCENE_H = int(round(ROWS * PITCH))
X0 = (WIDTH - SCENE_W) // 2
Y0 = 22

PREVIEW_SCALE = 0.5
GAP_COLOR = (6, 8, 11)
HANDLE = "@namaakun.ascii"     # ganti di sini

SEED = 20261202

# Durasi musim: 3 blok x (tahan + transisi) = 36 detik.
T_SEASON = 9.0
T_CHANGE = 3.0
T_STEP = T_SEASON + T_CHANGE
CYCLE = 3.0 * T_STEP

# --- Ayunan (pendulum 3D: dari belakang pohon ke depan danau) ---------------
SWING_PERIOD = 4.5             # 8 ayunan penuh per siklus agar loop mulus
SWING_AMPLITUDE = 7.5          # amplitudo sudut (derajat, 3-8 derajat)
SWING_ANCHOR_X = 69.0          # titik tengah gantung di lengkungan kanopi
ROPE_LEN = 75.0                # panjang tali (~50% tinggi frame)
SWING_HEIGHT = 55.0            # jarak papan dari tepi bawah frame
SWING_ANCHOR_Y = ROWS - SWING_HEIGHT - ROPE_LEN
SWING_ROPE_SPREAD = 10.5       # setengah jarak kedua tali di atas
SWING_HALF_WIDTH = 12.0        # setengah lebar papan dudukan
SWING_FOCAL = 115.0            # jarak fokus perspektif 3D
SWING_DEPTH_YAW = 0.28         # arah ayunan dari pohon (kanan-belakang) ke danau (kiri-depan)
SWING_SHADOW_RX = 13.5         # ukuran bayangan oval di rumput
SWING_SHADOW_RY = 3.2
SWING_SHADOW_DROP = 18.0       # jarak bayangan pada bidang rumput depan
SWING_SHADOW_STRENGTH = 0.42

# --- Pohon dan kanopi -----------------------------------------------------
TRUNK_X = 106.0
TRUNK_TOP_Y = 6.0
TRUNK_BASE_Y = 148.0
TRUNK_BASE_RADIUS = 7.2
TRUNK_TOP_RADIUS = 4.2
CANOPY_SCALE = 1.28            # 1.0 = ukuran dasar, 1.28 = kanopi besar
CANOPY_BOTTOM = 68             # batas bawah massa kanopi (~45% tinggi frame)
CANOPY_STRAND_COUNT = 135
CANOPY_STRAND_MIN = 5
CANOPY_STRAND_MAX = 30
CANOPY_LONG_RATIO = 0.60       # porsi untaian panjang
CANOPY_WIDE_CHANCE = 0.28      # peluang untaian selebar 2 titik
CANOPY_SWAY_PERIOD = 9.0       # 4 putaran per siklus 36 detik
CANOPY_SWAY_AMP = 1.65
CANOPY_GAP_CHANCE = 0.048      # celah gelap kecil di kanopi
CANOPY_EDGE_ERODE = 0.42       # bagian tepi yang dibuang agar tidak rapi
CANOPY_EDGE_BUMP = 42          # tonjolan kecil di tepi kanopi
CANOPY_FRINGE = 30             # daun lepas di luar siluet kanopi
SWING_CLEAR_X = 19.0           # zona lengkungan terbuka agar tali ayunan tetap jelas

# --- Cahaya, warna, dan detail -------------------------------------------
LIGHT_STRENGTH = 1.0
VIGNETTE = 0.22
CONTRAST = 1.08
SATURATION = 1.12
CLOUD_STRENGTH = 0.36
LAKE_REFLECTION_STRENGTH = 0.86
SPARKLE_COUNT = 150
WARM_LIGHT = np.array([255, 168, 92], dtype=np.float32)
GOLD_LIGHT = np.array([255, 205, 120], dtype=np.float32)
LEAF_RIM_COLOR = np.array([255, 198, 98], dtype=np.float32)
LAKE_TURQUOISE = np.array([32, 168, 180], dtype=np.float32)
LAKE_DEEP = np.array([14, 68, 88], dtype=np.float32)
LAKE_REFLECTION = np.array([224, 248, 246], dtype=np.float32)

HORIZON = 70
SUN_X, SUN_Y = 22.0, 22.0

MAX_LEAVES = 200
MAX_SNOW = 320

SEASON_NAMES = ("summer", "autumn", "winter")

# ---------------------------------------------------------------------------
# Palet musim (urutan: summer, autumn, winter)
# ---------------------------------------------------------------------------

SKY_STOPS = np.array([
    [[24, 47, 68], [91, 89, 96], [225, 126, 77], [251, 199, 122]],
    [[28, 42, 60], [104, 77, 80], [207, 105, 64], [247, 172, 93]],
    [[35, 47, 62], [83, 90, 105], [164, 133, 138], [226, 185, 158]],
], dtype=np.float32)

CLOUD_TABLE = np.array([
    [104, 83, 82],
    [118, 77, 72],
    [112, 105, 116],
], dtype=np.float32)

SUN_TABLE = np.array([
    [255, 230, 154],
    [255, 208, 139],
    [236, 222, 211],
], dtype=np.float32)

RIDGE_TABLE = np.array([
    [43, 61, 60],
    [60, 49, 48],
    [54, 60, 70],
], dtype=np.float32)

LAKE_TABLE = np.array([
    [[61, 124, 130], [35, 122, 134], [23, 96, 112]],
    [[76, 105, 108], [56, 103, 109], [37, 82, 92]],
    [[76, 102, 116], [58, 92, 108], [43, 75, 94]],
], dtype=np.float32)

GRASS_TABLE = np.array([
    [[43, 65, 43], [94, 111, 55], [139, 133, 58]],
    [[69, 51, 35], [124, 89, 44], [166, 118, 51]],
    [[46, 61, 60], [72, 83, 75], [112, 110, 94]],
], dtype=np.float32)

LEAF_TABLE = np.array([
    [[27, 52, 39], [48, 76, 44], [86, 105, 49], [145, 134, 59]],
    [[104, 42, 28], [175, 75, 34], [225, 123, 43], [242, 171, 68]],
    [[40, 57, 50], [63, 77, 57], [96, 100, 68], [146, 140, 86]],
], dtype=np.float32)

WOOD_TABLE = np.array([
    [[34, 28, 23], [66, 47, 34], [116, 80, 49]],
    [[32, 26, 23], [64, 43, 30], [111, 70, 40]],
    [[28, 30, 32], [53, 50, 48], [89, 83, 75]],
], dtype=np.float32)

SNOW_COLOR = np.array([219, 231, 237], dtype=np.float32)
SNOW_SHADOW = np.array([158, 184, 201], dtype=np.float32)
SPARKLE_COLOR = np.array([255, 250, 224], dtype=np.float32)
FALL_COLORS = np.array([
    [235, 137, 47], [247, 173, 63], [211, 91, 37],
    [169, 65, 32], [242, 198, 96],
], dtype=np.float32)

# ---------------------------------------------------------------------------
# Fungsi musim dan utilitas
# ---------------------------------------------------------------------------


def smooth(x):
    """Smoothstep untuk transisi yang halus (menerima skalar/array)."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def blend(weights, table):
    """Campur palet antar musim memakai numpy.

    weights : array (3,) [summer, autumn, winter]
    table   : array (3, ...) dengan dimensi musim di axis pertama.
    """
    w = np.asarray(weights, dtype=np.float32).reshape(-1)
    w = w / max(float(w.sum()), 1e-6)
    t = np.asarray(table, dtype=np.float32)
    return np.tensordot(w, t, axes=(0, 0))


def season_weights(t):
    """Bobot summer/autumn/winter dengan transisi smoothstep."""
    tt = float(t) % CYCLE
    seg = int(tt // T_STEP)
    local = tt - seg * T_STEP
    out = np.zeros(3, dtype=np.float32)
    if local < T_SEASON:
        out[seg % 3] = 1.0
    else:
        u = float(smooth((local - T_SEASON) / T_CHANGE))
        out[seg % 3] = 1.0 - u
        out[(seg + 1) % 3] = u
    return out


def leafage(t):
    """Kepadatan kanopi 0..1.

    Summer penuh, autumn berguguran, winter hampir botak lalu tumbuh lagi
    menjelang akhir winter.
    """
    tt = float(t) % CYCLE
    if tt < T_STEP:
        return 1.0
    if tt < 2.0 * T_STEP:
        return 1.0 - 0.94 * float(smooth((tt - T_STEP) / T_STEP))
    if tt < 30.0:
        return 0.06
    return 0.06 + 0.94 * float(smooth((tt - 30.0) / 6.0))


def snowfall(t):
    """Tutupan salju 0..1: menumpuk di awal winter, mencair di akhir."""
    tt = float(t) % CYCLE
    if tt < 24.0:
        return 0.0
    if tt < 28.5:
        return 0.92 * float(smooth((tt - 24.0) / 4.5))
    if tt < 32.0:
        return 0.92
    return 0.92 * (1.0 - float(smooth((tt - 32.0) / 3.5)))


def swing_angle(t):
    """Sudut ayunan dalam derajat."""
    return SWING_AMPLITUDE * math.sin(2.0 * math.pi * t / SWING_PERIOD)


def _ellipse(xx, yy, cx, cy, rx, ry):
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0


def _segment_mask(xx, yy, p0, p1, radius):
    """Mask grid untuk segmen garis tebal."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    denom = max(dx * dx + dy * dy, 1e-6)
    u = np.clip(((xx - x0) * dx + (yy - y0) * dy) / denom, 0.0, 1.0)
    px = x0 + u * dx
    py = y0 + u * dy
    return (xx - px) ** 2 + (yy - py) ** 2 <= radius * radius


def _mix(a, b, w):
    """Lerp yang nyaman untuk warna skalar maupun array."""
    return a * (1.0 - w) + b * w


def _gradient_stops(stops, d):
    """Interpolasi tiga warna palet memakai posisi 0, 0.5, 1."""
    d = np.clip(d, 0.0, 1.0)
    a = np.clip(d * 2.0, 0.0, 1.0)[..., None]
    b = np.clip((d - 0.5) * 2.0, 0.0, 1.0)[..., None]
    lo = stops[0] * (1.0 - a) + stops[1] * a
    hi = stops[1] * (1.0 - b) + stops[2] * b
    return np.where((d < 0.5)[..., None], lo, hi)


# ---------------------------------------------------------------------------
# Membangun geometri dan tekstur adegan (sekali saja)
# ---------------------------------------------------------------------------


def build_scene(seed=SEED):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:ROWS, 0:COLS]
    xf = xx.astype(np.float32)
    yf = yy.astype(np.float32)

    # Garis pantai hampir mendatar melintasi frame hingga dekat batang kanan.
    shore_x = np.arange(COLS, dtype=np.float32)
    bank_rise = 4.0 * smooth((shore_x - 94.0) / 14.0)
    shore_float = (
        102.5
        + 1.5 * np.sin(shore_x * 0.08 + 0.5)
        + 0.7 * np.sin(shore_x * 0.22 - 0.6)
        - bank_rise
    )
    shore = np.clip(np.rint(shore_float), HORIZON + 18, ROWS - 2).astype(int)
    shore_grid = shore[None, :]
    lake_mask = (yy >= HORIZON) & (yy < shore_grid)
    grass_mask = yy >= shore_grid
    wet_edge = (yy >= shore_grid - 1) & (yy <= shore_grid)
    land_mask = grass_mask | wet_edge
    lake_depth = np.clip((yf - HORIZON) / np.maximum(shore_grid - HORIZON, 1), 0, 1)
    grass_depth = np.clip((yf - shore_grid) / np.maximum(ROWS - shore_grid, 1), 0, 1)

    # Langit kiri atas, matahari, dan kabut terang di lengkungan tengah.
    sky_y_rows = np.linspace(0.0, 1.0, HORIZON, dtype=np.float32)
    sky_y_norm = np.clip(yf / max(HORIZON - 1, 1), 0.0, 1.0)
    sun_dx = xf - SUN_X
    sun_dy = yf - SUN_Y
    sun_glow = np.exp(-(sun_dx * sun_dx / (28.0 ** 2) + sun_dy * sun_dy / (18.0 ** 2)))
    sun_core = np.exp(-(sun_dx * sun_dx / (7.0 ** 2) + sun_dy * sun_dy / (5.5 ** 2)))
    sun_disc = np.exp(-(sun_dx * sun_dx / (3.8 ** 2) + sun_dy * sun_dy / (3.2 ** 2)))
    horizon_haze = np.exp(-((yf - (HORIZON - 4.0)) / 9.0) ** 2)
    mist_arch = np.exp(
        -(((xf - 70.0) / 25.0) ** 2 + ((yf - 34.0) / 22.0) ** 2)
    ).astype(np.float32)

    # Awan tipis di langit kiri atas dan sela-sela daun.
    cloud = np.zeros((ROWS, COLS), dtype=np.float32)
    for cy, amp, thick, phase in (
        (8.0, 1.6, 1.5, 1.4),
        (16.0, 2.0, 1.4, 0.5),
        (26.0, 1.7, 1.1, 2.3),
        (36.0, 1.8, 0.9, 4.4),
    ):
        yc = cy + amp * np.sin(xf * 0.095 + phase) + 0.55 * np.sin(xf * 0.25 - phase)
        band = np.exp(-((yf - yc) / thick) ** 2)
        gate = np.clip(
            0.56
            + 0.36 * np.sin(xf * 0.22 + phase * 1.7)
            + 0.22 * np.sin(xf * 0.08 + 1.3),
            0.0,
            1.0,
        )
        cloud = np.maximum(cloud, band * gate)
    cloud *= (xx > 1) & (xx < COLS - 2) & (yy < HORIZON - 3)
    cloud = cloud.astype(np.float32)

    # Pepohonan jauh di tepi seberang danau (terlihat di belakang ayunan).
    ridge_y = (
        53.0
        + 4.5 * np.sin(xf * 0.08 + 1.3)
        + 2.8 * np.sin(xf * 0.19 - 0.6)
        + 1.1 * np.sin(xf * 0.41 + 2.2)
    )
    tree_line = (
        yf
        >= ridge_y
        - (1.2 + 1.8 * np.abs(np.sin(xf * 1.15 + 0.7)))
    ) & (yf < ridge_y)
    ridge_mask = (((yf >= ridge_y) & (yf < HORIZON)) | tree_line) & (xf >= 34.0)
    ridge_fog = np.clip((HORIZON - yf) / 18.0, 0.0, 1.0)
    above_ridge = np.zeros_like(ridge_mask)
    above_ridge[1:] = ridge_mask[:-1]
    ridge_top = ridge_mask & ~above_ridge

    # Batang gelap, tebal, dan tinggi di tepi kanan frame.
    trunk = np.zeros((ROWS, COLS), dtype=bool)
    for p0, p1, radius in (
        ((TRUNK_X, TRUNK_BASE_Y), (TRUNK_X - 1.0, 108.0), TRUNK_BASE_RADIUS),
        ((TRUNK_X - 1.0, 108.0), (TRUNK_X - 1.5, 68.0), 6.2),
        ((TRUNK_X - 1.5, 68.0), (TRUNK_X - 1.0, 32.0), 5.4),
        ((TRUNK_X - 1.0, 32.0), (TRUNK_X, TRUNK_TOP_Y), TRUNK_TOP_RADIUS),
        ((TRUNK_X - 1.0, 138.0), (TRUNK_X - 11.0, 146.0), 3.6),
        ((TRUNK_X - 1.0, 140.0), (TRUNK_X - 15.0, 149.0), 2.5),
        ((TRUNK_X + 1.0, 138.0), (TRUNK_X + 8.0, 149.0), 3.2),
    ):
        trunk |= _segment_mask(xf, yf, p0, p1, radius)

    # Cabang-cabang besar di kanopi atas (terlihat saat musim dingin).
    branches = np.zeros((ROWS, COLS), dtype=bool)
    for p0, p1, radius in (
        ((TRUNK_X - 3.0, 32.0), (90.0, 22.0), 2.8),
        ((90.0, 22.0), (70.0, 17.0), 2.1),
        ((70.0, 17.0), (46.0, 14.0), 1.5),
        ((46.0, 14.0), (26.0, 18.0), 1.0),
        ((TRUNK_X - 4.0, 24.0), (84.0, 10.0), 2.0),
        ((84.0, 10.0), (62.0, 5.0), 1.3),
        ((66.0, 16.0), (44.0, 28.0), 1.3),
        ((44.0, 28.0), (20.0, 34.0), 0.9),
        ((88.0, 24.0), (96.0, 42.0), 1.2),
        ((TRUNK_X - 4.0, 48.0), (94.0, 38.0), 1.6),
    ):
        branches |= _segment_mask(xf, yf, p0, p1, radius)
    wood_mask = trunk | branches

    # Dahan atas penopang ayunan di lengkungan kanopi.
    swing_branch = np.zeros((ROWS, COLS), dtype=bool)
    branch_base = (TRUNK_X - 2.0, SWING_ANCHOR_Y + 6.0)
    branch_mid = (92.0, SWING_ANCHOR_Y + 1.5)
    branch_elbow = (82.0, SWING_ANCHOR_Y)
    branch_tip = (SWING_ANCHOR_X - SWING_ROPE_SPREAD - 3.0, SWING_ANCHOR_Y)
    for p0, p1, radius in (
        (branch_base, branch_mid, 2.7),
        (branch_mid, branch_elbow, 2.0),
        (branch_elbow, branch_tip, 1.5),
        (branch_tip, (branch_tip[0] - 6.0, branch_tip[1] - 2.5), 0.9),
    ):
        swing_branch |= _segment_mask(xf, yf, p0, p1, radius)

    # Kanopi besar: mengisi bagian atas frame, bercahaya oranye-emas di kiri,
    # dengan lengkungan terbuka di tengah-kanan untuk ruang ayunan.
    s = CANOPY_SCALE
    canopy = (
        _ellipse(xx, yy, 68.0, 7.0, 46.0 * s, 13.0 * s)
        | _ellipse(xx, yy, 32.0, 20.0, 22.0 * s, 16.0 * s)
        | _ellipse(xx, yy, 16.0, 34.0, 18.0 * s, 18.0 * s)
        | _ellipse(xx, yy, 36.0, 40.0, 14.0 * s, 13.0 * s)
        | _ellipse(xx, yy, 96.0, 22.0, 18.0 * s, 19.0 * s)
        | _ellipse(xx, yy, 98.0, 44.0, 13.0 * s, 14.0 * s)
        | _ellipse(xx, yy, 54.0, 10.0, 22.0 * s, 9.0 * s)
        | _ellipse(xx, yy, 8.0, 48.0, 10.0, 9.0)
        | _ellipse(xx, yy, 28.0, 52.0, 11.0, 8.0)
        | _ellipse(xx, yy, 44.0, 50.0, 7.0, 6.0)
    )
    # Celah langit di kiri atas & lengkungan terbuka di belakang tali ayunan.
    sky_notch = (
        _ellipse(xx, yy, 16.0, 7.0, 11.0, 8.0)
        | _ellipse(xx, yy, 5.0, 17.0, 8.0, 7.0)
    )
    arch_open = _ellipse(xx, yy, 69.0, 47.0, 19.5, 25.0)
    canopy &= (~sky_notch) & (~arch_open) & (yy >= 0) & (yy <= CANOPY_BOTTOM)
    canopy_core = canopy.copy()

    # Tepi kanopi dibuat tidak rata agar tidak terlihat seperti elips rapi.
    edge_rng = np.random.default_rng(seed + 888)
    eroded = canopy.copy()
    eroded[1:, :] &= canopy[:-1, :]
    eroded[:-1, :] &= canopy[1:, :]
    eroded[:, 1:] &= canopy[:, :-1]
    eroded[:, :-1] &= canopy[:, 1:]
    boundary = canopy & ~eroded
    canopy &= ~(
        boundary & (edge_rng.random((ROWS, COLS)) < CANOPY_EDGE_ERODE)
    )
    by, bx = np.nonzero(boundary & canopy)
    if len(bx):
        picks = edge_rng.choice(
            len(bx), size=min(CANOPY_EDGE_BUMP, len(bx)), replace=False
        )
        for idx in picks:
            canopy |= _ellipse(
                xx,
                yy,
                float(bx[idx]),
                float(by[idx]),
                float(edge_rng.uniform(1.4, 2.6)),
                float(edge_rng.uniform(1.0, 2.0)),
            )

    # Beberapa daun lepas di luar siluet agar tepi terlihat organik.
    eroded = canopy.copy()
    eroded[1:, :] &= canopy[:-1, :]
    eroded[:-1, :] &= canopy[1:, :]
    eroded[:, 1:] &= canopy[:, :-1]
    eroded[:, :-1] &= canopy[:, 1:]
    fby, fbx = np.nonzero(canopy & ~eroded)
    if len(fbx):
        picks = edge_rng.choice(
            len(fbx), size=min(CANOPY_FRINGE, len(fbx)), replace=False
        )
        for idx in picks:
            dx = 1.0 if fbx[idx] >= 65 else -1.0
            dy = 1.0 if fby[idx] >= 25 else -1.0
            ox = fbx[idx] + dx * float(edge_rng.uniform(0.7, 1.8))
            oy = fby[idx] + dy * float(edge_rng.uniform(0.7, 1.8))
            canopy |= _ellipse(xx, yy, ox, oy, 0.55, 0.55)
    canopy &= (~arch_open) & (yy >= 0) & (yy <= CANOPY_BOTTOM)

    # Celah gelap kecil agar kanopi berlapis dan tidak flat.
    gap_rng = np.random.default_rng(seed + 777)
    leaf_gap = gap_rng.random((ROWS, COLS)) < CANOPY_GAP_CHANCE
    for _ in range(22):
        gx = float(gap_rng.uniform(2.0, 108.0))
        gy = float(gap_rng.uniform(3.0, 56.0))
        gr = float(gap_rng.uniform(0.8, 2.5))
        leaf_gap |= _ellipse(xx, yy, gx, gy, gr, gr * 0.8)
    for _ in range(6):
        gx = float(gap_rng.uniform(12.0, 102.0))
        gy = float(gap_rng.uniform(8.0, 44.0))
        gr = float(gap_rng.uniform(2.5, 3.8))
        leaf_gap |= _ellipse(xx, yy, gx, gy, gr, gr * 0.7)
    leaf_gap &= canopy

    # Untaian tirai daun di sisi kiri dan tepi kanan (mengapit lengkungan ayunan).
    canopy_bottom = np.full(COLS, -1, dtype=np.int32)
    for x in range(COLS):
        ys = np.flatnonzero(canopy_core[:, x])
        if len(ys):
            canopy_bottom[x] = int(ys[-1])

    strand_rng = np.random.default_rng(seed + 4242)
    s_y, s_xbase, s_amp_u, s_phase_j = [], [], [], []
    s_thr, s_width, s_shade, s_tip, s_left = [], [], [], [], []

    def _add_strand(cx, length, width, threshold):
        xi = int(np.clip(round(cx), 0, COLS - 1))
        bottom = int(canopy_bottom[xi])
        if bottom < 0:
            return
        if abs(cx - SWING_ANCHOR_X) < SWING_CLEAR_X:
            return
        y0 = max(1, bottom - int(strand_rng.integers(0, 4)))
        phase = float(strand_rng.uniform(0.0, math.tau))
        amp = float(strand_rng.uniform(0.55, 1.35))
        shade = float(strand_rng.uniform(0.18, 1.0))
        is_left = cx < 50.0
        for j in range(length):
            y = y0 + j
            if y < 0 or y >= ROWS:
                break
            u = j / max(length - 1, 1)
            s_y.append(y)
            s_xbase.append(float(cx) + 0.35 * math.sin(j * 0.52 + phase * 1.3) * u)
            s_amp_u.append(CANOPY_SWAY_AMP * amp * (u ** 1.4))
            s_phase_j.append(phase + j * 0.10)
            s_thr.append(float(threshold))
            s_width.append(int(width))
            s_shade.append(shade)
            s_tip.append(float(smooth((j - (length - 4)) / 3.0)))
            s_left.append(1.0 if is_left else 0.0)

    long_count = int(CANOPY_STRAND_COUNT * CANOPY_LONG_RATIO)
    short_count = CANOPY_STRAND_COUNT - long_count
    for _ in range(long_count):
        if strand_rng.random() < 0.78:
            cx = float(strand_rng.uniform(2.0, 48.0))
        else:
            cx = float(strand_rng.uniform(87.0, 105.0))
        _add_strand(
            cx,
            int(strand_rng.integers(CANOPY_STRAND_MIN + 4, CANOPY_STRAND_MAX + 1)),
            int(strand_rng.integers(1, 3)),
            float(strand_rng.uniform(0.02, 0.92)),
        )
    for _ in range(short_count):
        if strand_rng.random() < 0.72:
            cx = float(strand_rng.uniform(3.0, 48.5))
        else:
            cx = float(strand_rng.uniform(86.5, 105.0))
        _add_strand(
            cx,
            int(strand_rng.integers(CANOPY_STRAND_MIN, 19)),
            int(strand_rng.integers(1, 3)),
            float(strand_rng.uniform(0.02, 0.72)),
        )

    strand_y = np.array(s_y, dtype=np.int32)
    strand_xbase = np.array(s_xbase, dtype=np.float32)
    strand_amp_u = np.array(s_amp_u, dtype=np.float32)
    strand_phase_j = np.array(s_phase_j, dtype=np.float32)
    strand_thr = np.array(s_thr, dtype=np.float32)
    strand_width = np.array(s_width, dtype=np.int32)
    strand_shade = np.array(s_shade, dtype=np.float32)
    strand_tip = np.array(s_tip, dtype=np.float32)
    strand_left = np.array(s_left, dtype=np.float32)

    hot_col = np.array([255.0, 86.0, 32.0], dtype=np.float32)
    ember_col = np.array([255.0, 148.0, 48.0], dtype=np.float32)
    gold_strand = np.array([255.0, 212.0, 104.0], dtype=np.float32)
    strand_col_seasons = np.zeros((3, len(strand_y), 3), dtype=np.float32)
    strand_under_seasons = np.zeros((3, 3), dtype=np.float32)
    if len(strand_y):
        sh = strand_shade[:, None]
        tp = strand_tip[:, None]
        sl = strand_left[:, None]
        for s_idx in range(3):
            lp = LEAF_TABLE[s_idx]
            strand_under_seasons[s_idx] = _mix(
                lp[0], np.array([24.0, 12.0, 9.0], dtype=np.float32), 0.62
            )
            base_c = _mix(lp[0][None, :], lp[2][None, :], 0.20 + 0.52 * sh)
            base_c = _mix(lp[1][None, :], base_c, 0.32)
            if s_idx == 1:
                base_c = _mix(base_c, ember_col[None, :], 0.30 + 0.25 * sl)
                base_c = _mix(base_c, hot_col[None, :], 0.16 * sh)
            tip_c = _mix(base_c, gold_strand[None, :], 0.68 + (0.24 if s_idx == 1 else 0.0))
            if s_idx == 1:
                tip_c = _mix(tip_c, ember_col[None, :], 0.16 * (1.0 - sl))
            strand_col_seasons[s_idx] = _mix(base_c, tip_c, tp)

    leaf_strands = {
        "y": strand_y,
        "xbase": strand_xbase,
        "amp_u": strand_amp_u,
        "phase_j": strand_phase_j,
        "threshold": strand_thr,
        "width": strand_width,
        "col_seasons": strand_col_seasons,
        "under_seasons": strand_under_seasons,
    }

    leaf_mask = canopy & (yy >= 0) & (yy <= CANOPY_BOTTOM)
    leaf_thr_full = rng.uniform(0.0, 1.10, size=(ROWS, COLS)).astype(np.float32)
    leaf_patch = (
        0.50
        + 0.30 * np.sin(xf * 0.14 + yf * 0.07)
        + 0.24 * np.sin(xf * 0.06 - yf * 0.19 + 1.7)
        + 0.12 * np.sin(xf * 0.31 + yf * 0.23)
    )
    leaf_shade_full = (
        0.04
        + 0.28 * rng.random((ROWS, COLS))
        + 0.62 * np.clip(leaf_patch, 0.0, 1.0)
        + 0.24 * np.clip(1.0 - xf / 75.0, 0.0, 1.0)
    )
    leaf_shade_full = smooth(
        np.clip((leaf_shade_full - 0.22) / 0.68, 0.0, 1.0)
    ).astype(np.float32)
    leaf_accent_full = rng.random((ROWS, COLS)) < 0.095

    leaf_rows, leaf_cols = np.nonzero(leaf_mask)
    leaf_threshold = leaf_thr_full[leaf_rows, leaf_cols]
    leaf_shade = leaf_shade_full[leaf_rows, leaf_cols]
    leaf_accent = leaf_accent_full[leaf_rows, leaf_cols].astype(np.float32)
    leaf_gap_flat = leaf_gap[leaf_rows, leaf_cols]
    leaf_threshold = np.where(
        leaf_gap_flat, 2.0, leaf_threshold
    ).astype(np.float32)

    # Rim light pada tepi daun yang menghadap cahaya.
    leaf_left = np.zeros_like(canopy)
    leaf_left[:, 1:] = canopy[:, :-1]
    leaf_top = np.zeros_like(canopy)
    leaf_top[1:, :] = canopy[:-1, :]
    gap_left = np.zeros_like(canopy)
    gap_left[:, 1:] = leaf_gap[:, :-1]
    gap_top = np.zeros_like(canopy)
    gap_top[1:, :] = leaf_gap[:-1, :]
    leaf_rim = canopy & (~leaf_left | ~leaf_top | gap_left | gap_top)
    leaf_rim_flat = leaf_rim[leaf_rows, leaf_cols]

    # Rumput tepi air dan foreground.
    blade_mask = np.zeros((ROWS, COLS), dtype=bool)
    blade_shade = np.zeros((ROWS, COLS), dtype=np.float32)
    blade_count = 230
    for i in range(blade_count):
        x = int(rng.integers(2, COLS - 2))
        base_y = int(shore[x] + rng.integers(0, 6))
        height = int(rng.integers(2, 8))
        lean = int(rng.integers(-1, 2))
        for j in range(height):
            bx = int(np.clip(x + (lean * j) // max(height, 1), 0, COLS - 1))
            by = int(np.clip(base_y - j, 0, ROWS - 1))
            blade_mask[by, bx] = True
            blade_shade[by, bx] = float(rng.uniform(0.25, 1.0))

    # Rumpun alang-alang di tepi bawah frame sebagai foreground.
    fg_rng = np.random.default_rng(seed + 6060)
    for _ in range(38):
        x = int(fg_rng.integers(2, COLS - 2))
        base_y = ROWS - 1
        height = int(fg_rng.integers(3, 11))
        lean = int(fg_rng.integers(-2, 3))
        for j in range(height):
            bx = int(np.clip(x + (lean * j) // max(height, 1), 0, COLS - 1))
            by = int(np.clip(base_y - j, 0, ROWS - 1))
            blade_mask[by, bx] = True
            blade_shade[by, bx] = float(fg_rng.uniform(0.14, 0.55))

    # Bunga kecil di padang rumput.
    flower_mask = np.zeros((ROWS, COLS), dtype=bool)
    for _ in range(20):
        fx = int(rng.integers(6, COLS - 8))
        fy = int(rng.integers(int(shore[fx]) + 3, ROWS - 3))
        flower_mask[fy, fx] = True

    # Daun gugur yang menumpuk di rumput pada akhir musim gugur.
    ground_rng = np.random.default_rng(seed + 5150)
    g_rows, g_cols, g_colors, g_thr = [], [], [], []
    for _ in range(175):
        if ground_rng.random() < 0.65:
            gx = int(ground_rng.integers(38, COLS - 2))
        else:
            gx = int(ground_rng.integers(8, COLS - 2))
        gy = int(ground_rng.integers(int(shore[gx]) + 2, ROWS - 2))
        if not grass_mask[gy, gx]:
            continue
        c = FALL_COLORS[int(ground_rng.integers(0, len(FALL_COLORS)))] * float(
            ground_rng.uniform(0.68, 0.96)
        )
        thr = float(ground_rng.uniform(0.0, 1.0))
        g_rows.append(gy)
        g_cols.append(gx)
        g_colors.append(c)
        g_thr.append(thr)
        if ground_rng.random() < 0.26 and gx + 1 < COLS and grass_mask[gy, gx + 1]:
            g_rows.append(gy)
            g_cols.append(gx + 1)
            g_colors.append(c * 0.88)
            g_thr.append(thr)
    ground_leaf = {
        "rows": np.array(g_rows, dtype=np.int32),
        "cols": np.array(g_cols, dtype=np.int32),
        "colors": np.array(g_colors, dtype=np.float32),
        "threshold": np.array(g_thr, dtype=np.float32),
    }

    # Bayangan diagonal kanopi dan batang di rumput (gelap kehijauan, tepi samar)
    # menyapu dari kanan ke kiri bawah dan menyisakan sudut cerah kanan-bawah.
    diag_edge = 135.0 - 0.56 * (xf - 46.0)
    diag_shadow = smooth((yf - (diag_edge - 9.0)) / 14.0)
    trunk_shadow = np.exp(
        -(((xf - 101.0) / 14.0) ** 2 + ((yf - 122.0) / 22.0) ** 2)
    )
    sun_corner = np.exp(
        -(((xf - 88.0) / 13.0) ** 2 + ((yf - 144.0) / 11.0) ** 2)
    )
    shadow = np.clip(
        np.maximum(diag_shadow * 0.88, trunk_shadow * 0.82) * (1.0 - 0.72 * sun_corner),
        0.0,
        1.0,
    ).astype(np.float32)
    water_shadow = np.exp(
        -(((xf - 103.0) / 14.0) ** 2 + ((yf - 86.0) / 18.0) ** 2)
    ).astype(np.float32)

    # Cahaya hangat di sekitar kanopi kiri, lengkungan tengah, dan danau.
    canopy_halo = np.exp(
        -(((xf - 30.0) / 36.0) ** 2 + ((yf - 34.0) / 28.0) ** 2)
    ).astype(np.float32)
    swing_glow = mist_arch
    lake_glow = np.exp(
        -(((xf - 38.0) / 30.0) ** 2 + ((yf - 86.0) / 16.0) ** 2)
    ).astype(np.float32)

    # Tekstur rumput dan kayu.
    grass_noise = np.clip(
        0.5
        + 0.28 * np.sin(xf * 0.37 + yf * 0.19)
        + 0.18 * np.sin(xf * 0.13 - yf * 0.27)
        + 0.05 * rng.normal(0.0, 1.0, (ROWS, COLS)),
        0.0,
        1.0,
    ).astype(np.float32)
    grass_speck = np.clip(
        rng.normal(0.0, 1.0, (ROWS, COLS)), -2.5, 2.5
    ).astype(np.float32)
    grass_speck2 = rng.random((ROWS, COLS)).astype(np.float32)
    wood_shade = np.clip(
        0.16
        + 0.48 * rng.random((ROWS, COLS))
        + 0.20 * np.clip((xf - 92.0) / 18.0, 0.0, 1.0),
        0.0,
        1.0,
    ).astype(np.float32)

    # Rim light pada tepi kiri/atas batang dan dahan.
    wood_left = np.zeros_like(wood_mask)
    wood_left[:, 1:] = wood_mask[:, :-1]
    wood_above = np.zeros_like(wood_mask)
    wood_above[1:, :] = wood_mask[:-1, :]
    wood_rim = wood_mask & (~wood_left | ~wood_above)

    sb_left = np.zeros_like(swing_branch)
    sb_left[:, 1:] = swing_branch[:, :-1]
    sb_above = np.zeros_like(swing_branch)
    sb_above[1:, :] = swing_branch[:-1, :]
    swing_branch_rim = swing_branch & (~sb_left | ~sb_above)
    swing_branch_top = swing_branch & ~sb_above

    # Ambang tutupan salju dibuat tidak rata agar terlihat organik.
    snow_threshold = np.clip(
        0.17
        + 0.34 * (0.5 + 0.5 * np.sin(xf * 0.31 + yf * 0.17))
        + 0.20 * (0.5 + 0.5 * np.sin(xf * 0.11 - yf * 0.23))
        + 0.06 * rng.random((ROWS, COLS)),
        0.05,
        0.92,
    ).astype(np.float32)

    # Kilau air yang muncul-memudar secara acak, lebih padat di area pantulan.
    water_rows, water_cols = np.nonzero(lake_mask)
    pick_w = (
        0.16
        + 1.95
        * np.exp(
            -(((water_cols - 35.0) / 20.0) ** 2 + ((water_rows - 85.0) / 14.0) ** 2)
        )
        + 0.65 * np.exp(-(((water_cols - 68.0) / 22.0) ** 2 + ((water_rows - 86.0) / 14.0) ** 2))
    )
    pick_w = pick_w / pick_w.sum()
    n_sparkle = min(SPARKLE_COUNT, len(water_rows))
    pick = rng.choice(len(water_rows), size=n_sparkle, replace=False, p=pick_w)
    base_speed = rng.uniform(0.6, 2.4, n_sparkle)
    speed_cycles = np.maximum(1.0, np.rint(base_speed * CYCLE / math.tau))
    sparkles = {
        "rows": water_rows[pick].astype(np.int32),
        "cols": water_cols[pick].astype(np.int32),
        "phase": rng.uniform(0.0, math.tau, n_sparkle).astype(np.float32),
        "speed": (speed_cycles * math.tau / CYCLE).astype(np.float32),
        "gain": rng.uniform(0.35, 1.0, n_sparkle).astype(np.float32),
        "active": np.zeros(n_sparkle, dtype=bool),
        "strength": np.zeros(n_sparkle, dtype=np.float32),
    }

    # Tekstur kecil per dot dan vignette sinematik.
    dot_jitter = (1.0 + rng.normal(0.0, 0.018, (ROWS, COLS, 1))).astype(np.float32)
    nx = (xf / max(COLS - 1, 1) - 0.5) * 2.0
    ny = (yf / max(ROWS - 1, 1) - 0.5) * 2.0
    vignette = (
        1.0
        - VIGNETTE * np.clip(nx * nx * 0.55 + ny * ny * 0.75, 0, 1) ** 1.35
    )
    vignette = vignette[..., None].astype(np.float32)

    # Titik atas cabang untuk tempat salju menumpuk.
    above_wood = np.zeros_like(wood_mask)
    above_wood[1:] = wood_mask[:-1]
    wood_top = wood_mask & ~above_wood

    # -----------------------------------------------------------------------
    # Prekomputasi elemen statis per musim (sekali saja untuk FPS > 24)
    # -----------------------------------------------------------------------
    stops_x = np.array([0.0, 0.42, 0.76, 1.0], dtype=np.float32)
    sky_seasons = np.zeros((3, HORIZON, COLS, 3), dtype=np.float32)
    ridge_rows, ridge_cols = np.nonzero(ridge_mask)
    ridge_seasons = np.zeros((3, len(ridge_rows), 3), dtype=np.float32)

    lake_rows, lake_cols = water_rows.astype(np.int32), water_cols.astype(np.int32)
    lake_base_seasons = np.zeros((3, len(lake_rows), 3), dtype=np.float32)

    grass_rows, grass_cols = np.nonzero(land_mask)
    grass_base_seasons = np.zeros((3, len(grass_rows), 3), dtype=np.float32)

    blade_rows, blade_cols = np.nonzero(blade_mask)
    blade_seasons = np.zeros((3, len(blade_rows), 3), dtype=np.float32)

    wood_rows, wood_cols = np.nonzero(wood_mask)
    wood_base_seasons = np.zeros((3, len(wood_rows), 3), dtype=np.float32)

    branch_rows, branch_cols = np.nonzero(swing_branch)
    branch_base_seasons = np.zeros((3, len(branch_rows), 3), dtype=np.float32)

    leaf_seasons = np.zeros((3, len(leaf_rows), 3), dtype=np.float32)

    lake_depth_flat = lake_depth[lake_rows, lake_cols]
    lake_xf = xf[lake_rows, lake_cols]
    lake_yf = yf[lake_rows, lake_cols]
    lake_edge_flat = np.clip(np.abs(lake_xf - 46.0) / 62.0, 0.0, 1.0).astype(np.float32)
    lake_shore_flat = shore[lake_cols].astype(np.float32)
    lake_vert_flat = np.clip(
        (lake_shore_flat - lake_yf) / np.maximum(lake_shore_flat - HORIZON, 1.0),
        0.0,
        1.0,
    ).astype(np.float32)
    lake_glow_flat = lake_glow[lake_rows, lake_cols]

    mist_tints = np.array(
        [[186.0, 206.0, 174.0], [206.0, 192.0, 146.0], [192.0, 198.0, 210.0]],
        dtype=np.float32,
    )
    distant_tree_tints = np.array(
        [[36.0, 62.0, 32.0], [42.0, 62.0, 30.0], [50.0, 58.0, 68.0]],
        dtype=np.float32,
    )
    shadow_tints = np.array(
        [[22.0, 42.0, 24.0], [34.0, 50.0, 22.0], [32.0, 44.0, 50.0]],
        dtype=np.float32,
    )
    flower_weights = (1.0, 0.28, 0.0)

    autumn_glow_full = np.clip(
        (
            np.exp(-(((xf - 24.0) / 22.0) ** 2 + ((yf - 34.0) / 18.0) ** 2))
            + 0.55 * np.exp(-(((xf - 42.0) / 14.0) ** 2 + ((yf - 44.0) / 14.0) ** 2))
            + 0.28 * np.exp(-(((xf - 92.0) / 16.0) ** 2 + ((yf - 36.0) / 18.0) ** 2))
        ),
        0.0,
        1.0,
    ).astype(np.float32)
    deep_w_full = np.clip(1.0 - yf / 22.0, 0.0, 1.0) * 0.55 + np.clip((xf - 72.0) / 36.0, 0.0, 1.0) * 0.45
    deep_w_full = np.clip(deep_w_full, 0.0, 1.0).astype(np.float32)
    bottom_w_full = np.clip((yf - 46.0) / 22.0, 0.0, 1.0).astype(np.float32)
    lshade_col = leaf_shade[:, None]
    laccent_col = leaf_accent[:, None]
    lrim_col = leaf_rim_flat[:, None]
    lglow_w = autumn_glow_full[leaf_rows, leaf_cols][:, None]
    ldeep_c = deep_w_full[leaf_rows, leaf_cols][:, None]
    lbot_c = bottom_w_full[leaf_rows, leaf_cols][:, None]

    for s_idx in range(3):
        s_stops = SKY_STOPS[s_idx]
        sky_top = np.array([152.0, 190.0, 186.0], dtype=np.float32) if s_idx != 2 else s_stops[1]
        sky_bot = np.array([232.0, 226.0, 198.0], dtype=np.float32) if s_idx != 2 else s_stops[3]
        sky_grad = (
            sky_top[None, :] * (1.0 - sky_y_rows[:, None])
            + sky_bot[None, :] * sky_y_rows[:, None]
        ).astype(np.float32)
        sky = np.broadcast_to(sky_grad[:, None, :], (HORIZON, COLS, 3)).copy()
        sky_pad = np.pad(sky, ((1, 1), (0, 0), (0, 0)), mode="edge")
        sky = 0.25 * sky_pad[:-2] + 0.50 * sky_pad[1:-1] + 0.25 * sky_pad[2:]

        c_col = _mix(CLOUD_TABLE[s_idx], np.array([225.0, 232.0, 224.0], dtype=np.float32), 0.55)
        s_col = SUN_TABLE[s_idx]
        c_warm = _mix(c_col, s_col, 0.35 * sun_glow[:HORIZON, :, None])
        sky = _mix(sky, c_warm, cloud[:HORIZON, :, None] * CLOUD_STRENGTH)

        glow = sun_glow[:HORIZON, :, None]
        haze = horizon_haze[:HORIZON, :, None]
        sky = _mix(sky, s_col[None, None, :], glow * 0.42)
        sky = _mix(sky, mist_tints[s_idx][None, None, :], mist_arch[:HORIZON, :, None] * 0.85)
        sky = _mix(
            sky,
            WARM_LIGHT[None, None, :],
            canopy_halo[:HORIZON, :, None] * 0.16 * LIGHT_STRENGTH,
        )
        sky = _mix(
            sky,
            GOLD_LIGHT[None, None, :],
            haze * 0.16 * LIGHT_STRENGTH,
        )
        core = np.clip((sun_core[:HORIZON, :, None] - 0.18) / 0.82, 0.0, 1.0)
        sky = _mix(sky, np.array([255.0, 248.0, 224.0], dtype=np.float32)[None, None, :], core * 0.72)
        sky_seasons[s_idx] = sky

        # Pepohonan hijau lembut di seberang danau (dibalut kabut).
        r_col = distant_tree_tints[s_idx]
        rfog = ridge_fog[ridge_rows, ridge_cols][:, None]
        ridge_rgb = _mix(r_col[None, :], mist_tints[s_idx][None, :], rfog * 0.62)
        rtop = ridge_top[ridge_rows, ridge_cols][:, None]
        ridge_rgb = _mix(ridge_rgb, mist_tints[s_idx][None, :], rtop * 0.28)
        ridge_seasons[s_idx] = ridge_rgb

        # Dasar danau (sebelum riak dan pantulan dinamis).
        l_stops = LAKE_TABLE[s_idx]
        lake_base = _gradient_stops(l_stops, lake_depth_flat)
        lake_base = _mix(
            lake_base,
            LAKE_TURQUOISE[None, :],
            ((0.30 + 0.42 * lake_glow_flat) * LIGHT_STRENGTH)[:, None],
        )
        lake_base = _mix(
            lake_base,
            LAKE_DEEP[None, :],
            (0.32 * (lake_edge_flat ** 1.4))[:, None],
        )
        lake_base *= (1.0 - water_shadow[lake_rows, lake_cols] * 0.34)[:, None]
        lake_haze_f = np.exp(-((lake_yf - (HORIZON + 1.5)) / 3.8) ** 2)
        lake_base = _mix(
            lake_base,
            GOLD_LIGHT[None, :],
            (lake_haze_f * 0.14 * LIGHT_STRENGTH)[:, None],
        )
        lake_base_seasons[s_idx] = lake_base

        # Dasar rumput depan: terang keemasan di kiri, bayangan diagonal lembut.
        gs = GRASS_TABLE[s_idx]
        if s_idx == 1:
            sunlit_g = np.array([228.0, 206.0, 82.0], dtype=np.float32)
            mid_g = np.array([178.0, 166.0, 62.0], dtype=np.float32)
            deep_g = np.array([106.0, 108.0, 44.0], dtype=np.float32)
        else:
            sunlit_g, mid_g, deep_g = gs[2], gs[1], gs[0]

        g_depth_f = grass_depth[grass_rows, grass_cols]
        grass_rgb = _mix(
            sunlit_g[None, :],
            deep_g[None, :],
            (smooth(g_depth_f) * 0.46)[:, None],
        )
        grass_rgb = _mix(grass_rgb, mid_g[None, :], 0.28)
        grass_rgb *= (0.91 + 0.18 * grass_noise[grass_rows, grass_cols])[:, None]

        speck_f = grass_speck[grass_rows, grass_cols]
        bright_f = np.clip(speck_f, 0.0, 1.0)[:, None]
        dark_f = np.clip(-speck_f, 0.0, 1.0)[:, None]
        grass_rgb = _mix(grass_rgb, sunlit_g[None, :], bright_f * 0.32)
        grass_rgb = _mix(grass_rgb, (deep_g * 0.65)[None, :], dark_f * 0.16)
        yellow_f = np.clip((grass_speck2[grass_rows, grass_cols] - 0.76) / 0.24, 0.0, 1.0)[:, None]
        grass_rgb = _mix(
            grass_rgb,
            np.array([238.0, 218.0, 96.0], dtype=np.float32)[None, :],
            yellow_f * (0.42 if s_idx != 2 else 0.16),
        )
        sun_p = np.exp(
            -(((xf[grass_rows, grass_cols] - 24.0) / 28.0) ** 2 + ((yf[grass_rows, grass_cols] - 120.0) / 18.0) ** 2)
        )[:, None]
        grass_rgb = _mix(grass_rgb, sunlit_g[None, :], sun_p * 0.36)

        # Bayangan diagonal lembut bernuansa hijau gelap di rumput.
        sh_w = shadow[grass_rows, grass_cols][:, None]
        grass_rgb = _mix(grass_rgb, shadow_tints[s_idx][None, :], sh_w * 0.76)
        grass_rgb *= (1.0 - sh_w * 0.12)

        wet_f = wet_edge[grass_rows, grass_cols][:, None]
        wet_col = _mix(deep_g, np.array([34.0, 42.0, 26.0], dtype=np.float32), 0.45)
        grass_rgb = _mix(grass_rgb, wet_col[None, :], wet_f * 0.55)

        fw = flower_weights[s_idx]
        if fw > 0.01:
            f_col = _mix(
                np.array([191.0, 82.0, 47.0], dtype=np.float32),
                np.array([247.0, 193.0, 88.0], dtype=np.float32),
                1.0 if s_idx == 0 else 0.0,
            )
            f_mask = flower_mask[grass_rows, grass_cols][:, None]
            grass_rgb = _mix(grass_rgb, f_col[None, :], f_mask * (0.72 * fw))
        grass_base_seasons[s_idx] = grass_rgb

        # Bilah rumput tepi air dan foreground.
        b_col = _mix(
            deep_g[None, :],
            sunlit_g[None, :],
            (blade_shade[blade_rows, blade_cols] * 0.75)[:, None],
        )
        b_col = _mix(b_col, mid_g[None, :], 0.18)
        b_sh = shadow[blade_rows, blade_cols][:, None]
        b_col = _mix(b_col, shadow_tints[s_idx][None, :], b_sh * 0.65)
        blade_seasons[s_idx] = b_col

        # Batang dan dahan utama (gelap siluet dengan rim hangat di kiri).
        ws = WOOD_TABLE[s_idx]
        w_sh = wood_shade[wood_rows, wood_cols][:, None]
        w_rgb = _mix(ws[0][None, :], ws[1][None, :], w_sh * 0.65)
        bark_f = (0.5 + 0.5 * np.sin(xf[wood_rows, wood_cols] * 2.65 + yf[wood_rows, wood_cols] * 0.11 + 0.7))[:, None]
        w_rgb = _mix(w_rgb, ws[2][None, :], bark_f * 0.14)
        crev_f = (0.5 + 0.5 * np.sin(xf[wood_rows, wood_cols] * 3.7 - yf[wood_rows, wood_cols] * 0.06 + 2.1))[:, None]
        w_rgb *= (0.78 + 0.22 * crev_f)
        w_rgb = _mix(
            w_rgb,
            GOLD_LIGHT[None, :],
            wood_rim[wood_rows, wood_cols][:, None] * 0.34 * LIGHT_STRENGTH,
        )
        wood_base_seasons[s_idx] = w_rgb

        # Dahan penopang ayunan.
        b_sh = wood_shade[branch_rows, branch_cols][:, None]
        br_rgb = _mix(ws[0][None, :], ws[1][None, :], b_sh * 0.65)
        br_rim = swing_branch_rim[branch_rows, branch_cols]
        br_rgb = _mix(
            br_rgb,
            GOLD_LIGHT[None, :],
            br_rim[:, None] * 0.36 * LIGHT_STRENGTH,
        )
        br_rgb[~br_rim] *= 0.75
        branch_base_seasons[s_idx] = br_rgb

        # Kanopi daun: atas merah tua pekat, kiri oranye-emas menyala.
        lp = LEAF_TABLE[s_idx]
        l_rgb = _mix(lp[0][None, :], lp[2][None, :], np.clip(lshade_col, 0.0, 1.0) ** 1.15)
        l_rgb = _mix(lp[1][None, :], l_rgb, 0.22)
        l_rgb = _mix(l_rgb, lp[3][None, :], laccent_col * 0.90)
        if s_idx == 1:
            dark_clump = np.clip((0.48 - lshade_col) / 0.48, 0.0, 1.0)
            l_rgb = _mix(l_rgb, lp[0][None, :], dark_clump * (0.34 + 0.36 * (1.0 - lglow_w)))
            l_rgb = _mix(l_rgb, np.array([76.0, 26.0, 18.0], dtype=np.float32)[None, :], 0.42 * ldeep_c)
            bright_clump = np.clip((lshade_col - 0.64) / 0.36, 0.0, 1.0)
            gold_c = np.array([255.0, 206.0, 92.0], dtype=np.float32)
            l_rgb = _mix(l_rgb, gold_c[None, :], bright_clump * (0.28 + 0.32 * lglow_w))
            hot_c = np.array([255.0, 96.0, 32.0], dtype=np.float32)
            ember_c = np.array([255.0, 168.0, 58.0], dtype=np.float32)
            g_col = _mix(hot_c[None, :], ember_c[None, :], 0.25 + 0.65 * lshade_col)
            g_col = _mix(g_col, gold_c[None, :], 0.24)
            l_rgb = _mix(l_rgb, g_col, lglow_w * 0.72)
            u_col = _mix(lp[0], np.array([26.0, 13.0, 10.0], dtype=np.float32), 0.50)
            l_rgb = _mix(l_rgb, u_col[None, :], 0.20 * lbot_c)
        l_rgb = _mix(l_rgb, LEAF_RIM_COLOR[None, :], lrim_col * 0.40 * LIGHT_STRENGTH)
        leaf_seasons[s_idx] = l_rgb

    dot_positions = [
        (X0 + int(round(c * PITCH)), Y0 + int(round(r * PITCH)))
        for r in range(ROWS)
        for c in range(COLS)
    ]

    return {
        "seed": int(seed),
        "xx": xx,
        "yy": yy,
        "xf": xf,
        "yf": yf,
        "shore": shore,
        "lake_mask": lake_mask,
        "grass_mask": grass_mask,
        "blade_mask": blade_mask,
        "lake_rows": lake_rows,
        "lake_cols": lake_cols,
        "lake_depth_flat": lake_depth_flat.astype(np.float32),
        "lake_xf": lake_xf.astype(np.float32),
        "lake_yf": lake_yf.astype(np.float32),
        "lake_edge_flat": lake_edge_flat,
        "lake_vert_flat": lake_vert_flat,
        "lake_glow_flat": lake_glow_flat.astype(np.float32),
        "lake_base_seasons": lake_base_seasons,
        "sky_seasons": sky_seasons,
        "ridge_rows": ridge_rows.astype(np.int32),
        "ridge_cols": ridge_cols.astype(np.int32),
        "ridge_seasons": ridge_seasons,
        "grass_rows": grass_rows.astype(np.int32),
        "grass_cols": grass_cols.astype(np.int32),
        "grass_base_seasons": grass_base_seasons,
        "blade_rows": blade_rows.astype(np.int32),
        "blade_cols": blade_cols.astype(np.int32),
        "blade_seasons": blade_seasons,
        "wood_mask": wood_mask,
        "wood_top": wood_top,
        "wood_rows": wood_rows.astype(np.int32),
        "wood_cols": wood_cols.astype(np.int32),
        "wood_base_seasons": wood_base_seasons,
        "swing_branch": swing_branch,
        "swing_branch_top": swing_branch_top,
        "branch_rows": branch_rows.astype(np.int32),
        "branch_cols": branch_cols.astype(np.int32),
        "branch_base_seasons": branch_base_seasons,
        "leaf_rows": leaf_rows.astype(np.int32),
        "leaf_cols": leaf_cols.astype(np.int32),
        "leaf_threshold": leaf_threshold.astype(np.float32),
        "leaf_gap_flat": leaf_gap_flat,
        "leaf_seasons": leaf_seasons,
        "leaf_underside": np.clip((yf[leaf_rows, leaf_cols] - (CANOPY_BOTTOM - 13.0)) / 13.0, 0.0, 1.0).astype(np.float32),
        "leaf_strands": leaf_strands,
        "ground_leaf": ground_leaf,
        "shadow": shadow,
        "grass_noise": grass_noise,
        "snow_threshold": snow_threshold,
        "sparkles": sparkles,
        "dot_jitter": dot_jitter,
        "vignette": vignette,
        "dot_positions": dot_positions,
        "swing_anchor": (SWING_ANCHOR_X, SWING_ANCHOR_Y),
        "swing_length": ROPE_LEN,
        "swing_half_width": SWING_HALF_WIDTH,
    }


# ---------------------------------------------------------------------------
# Sistem partikel
# ---------------------------------------------------------------------------


def new_particles(seed=SEED):
    """Partikel daun, salju, dan status kilau air."""
    rng = np.random.default_rng(seed + 911)
    leaf = {
        "alive": np.zeros(MAX_LEAVES, dtype=bool),
        "x": np.zeros(MAX_LEAVES, dtype=np.float32),
        "y": np.zeros(MAX_LEAVES, dtype=np.float32),
        "vx": np.zeros(MAX_LEAVES, dtype=np.float32),
        "vy": np.zeros(MAX_LEAVES, dtype=np.float32),
        "sway": np.zeros(MAX_LEAVES, dtype=np.float32),
        "phase": np.zeros(MAX_LEAVES, dtype=np.float32),
        "age": np.zeros(MAX_LEAVES, dtype=np.float32),
        "life": np.zeros(MAX_LEAVES, dtype=np.float32),
        "color": np.zeros((MAX_LEAVES, 3), dtype=np.float32),
    }
    snow = {
        "alive": np.zeros(MAX_SNOW, dtype=bool),
        "x": np.zeros(MAX_SNOW, dtype=np.float32),
        "y": np.zeros(MAX_SNOW, dtype=np.float32),
        "vx": np.zeros(MAX_SNOW, dtype=np.float32),
        "vy": np.zeros(MAX_SNOW, dtype=np.float32),
        "sway": np.zeros(MAX_SNOW, dtype=np.float32),
        "phase": np.zeros(MAX_SNOW, dtype=np.float32),
        "age": np.zeros(MAX_SNOW, dtype=np.float32),
        "life": np.zeros(MAX_SNOW, dtype=np.float32),
        "bright": np.zeros(MAX_SNOW, dtype=np.float32),
        "large": np.zeros(MAX_SNOW, dtype=bool),
        "melt": np.zeros(MAX_SNOW, dtype=np.float32),
    }
    return {
        "leaf": leaf,
        "snow": snow,
        "leaf_acc": 0.0,
        "snow_acc": 0.0,
        "rng": rng,
    }


def update_particles(scene, state, t, dt, weights):
    """Perbarui partikel dan kembalikan statistik untuk HUD."""
    rng = state["rng"]

    # Kilau air: fase sinus membuat kedipan acak yang tetap deterministik.
    sp = scene["sparkles"]
    raw = np.sin(t * sp["speed"] + sp["phase"])
    sp["strength"] = np.clip((raw - 0.05) / 0.95, 0.0, 1.0) * sp["gain"]
    sp["active"] = sp["strength"] > 0.23

    # --- daun jatuh -------------------------------------------------------
    leaf = state["leaf"]
    alive = leaf["alive"]
    if alive.any():
        age = leaf["age"] + dt
        leaf["age"] = age
        leaf["x"] += (
            leaf["vx"]
            + leaf["sway"] * np.sin(age * 3.2 + leaf["phase"])
            + 0.55 * leaf["sway"] * np.sin(age * 7.3 + leaf["phase"] * 1.7)
        ) * dt
        leaf["y"] += leaf["vy"] * (
            0.74 + 0.26 * np.cos(age * 2.4 + leaf["phase"])
        ) * dt
        alive &= (
            (age < leaf["life"])
            & (leaf["y"] < ROWS + 3)
            & (leaf["x"] > -5)
            & (leaf["x"] < COLS + 5)
        )
        leaf["alive"] = alive

    density = leafage(t)
    autumn_w = float(weights[1])
    winter_w = float(weights[2])
    leaf_rate = autumn_w * (1.0 - 0.94 * winter_w) * (
        3.0 + 28.0 * (1.0 - density)
    )
    state["leaf_acc"] += leaf_rate * dt
    n_leaf = int(state["leaf_acc"])
    if n_leaf > 0:
        state["leaf_acc"] -= n_leaf
        free = np.flatnonzero(~leaf["alive"])
        n_leaf = min(n_leaf, len(free))
        if n_leaf > 0:
            idx = free[:n_leaf]
            candidates = np.flatnonzero(
                scene["leaf_threshold"] <= max(density, 0.18)
            )
            if len(candidates) == 0:
                candidates = np.arange(len(scene["leaf_rows"]))
            pick = rng.choice(candidates, size=n_leaf, replace=True)
            leaf["x"][idx] = scene["leaf_cols"][pick] + rng.uniform(
                -0.4, 0.4, n_leaf
            )
            leaf["y"][idx] = scene["leaf_rows"][pick] + rng.uniform(
                -0.2, 0.6, n_leaf
            )
            leaf["vx"][idx] = rng.uniform(-2.0, 2.0, n_leaf)
            leaf["vy"][idx] = rng.uniform(7.0, 13.0, n_leaf)
            leaf["sway"][idx] = rng.uniform(1.0, 2.8, n_leaf)
            leaf["phase"][idx] = rng.uniform(0.0, math.tau, n_leaf)
            leaf["age"][idx] = 0.0
            leaf["life"][idx] = rng.uniform(4.5, 7.5, n_leaf)
            color_idx = rng.integers(0, len(FALL_COLORS), n_leaf)
            leaf["color"][idx] = FALL_COLORS[color_idx]
            leaf["alive"][idx] = True

    # --- salju ------------------------------------------------------------
    snow = state["snow"]
    alive = snow["alive"]
    if alive.any():
        age = snow["age"] + dt
        snow["age"] = age
        snow["x"] += (
            snow["vx"] + snow["sway"] * np.sin(age * 1.8 + snow["phase"])
        ) * dt
        snow["y"] += snow["vy"] * dt
        alive &= (
            (age < snow["life"])
            & (snow["y"] < ROWS + 2)
            & (snow["x"] > -4)
            & (snow["x"] < COLS + 4)
        )
        snow["alive"] = alive

    snow_amount = snowfall(t)
    snow_rate = snow_amount * 24.0
    state["snow_acc"] += snow_rate * dt
    n_snow = int(state["snow_acc"])
    if n_snow > 0:
        state["snow_acc"] -= n_snow
        free = np.flatnonzero(~snow["alive"])
        n_snow = min(n_snow, len(free))
        if n_snow > 0:
            idx = free[:n_snow]
            snow["x"][idx] = rng.uniform(0.0, COLS - 1.0, n_snow)
            snow["y"][idx] = rng.uniform(-5.0, 0.0, n_snow)
            snow["vx"][idx] = rng.uniform(-0.8, 0.8, n_snow)
            snow["vy"][idx] = rng.uniform(8.0, 15.0, n_snow)
            snow["sway"][idx] = rng.uniform(0.3, 1.3, n_snow)
            snow["phase"][idx] = rng.uniform(0.0, math.tau, n_snow)
            snow["age"][idx] = 0.0
            snow["life"][idx] = rng.uniform(9.0, 15.0, n_snow)
            snow["bright"][idx] = rng.uniform(0.62, 1.0, n_snow)
            snow["large"][idx] = rng.random(n_snow) < 0.17
            snow["melt"][idx] = rng.uniform(0.0, 1.0, n_snow)
            snow["alive"][idx] = True

    # Saat salju mencair, kepingan menghilang bertahap agar loop bersih.
    if t > 32.0:
        melt = float(smooth((t - 32.0) / 3.5))
        snow["alive"] &= snow["melt"] > melt

    return {
        "sparkles": int(sp["active"].sum()),
        "leaves": int(leaf["alive"].sum()),
        "snowflakes": int(snow["alive"].sum()),
        "swing": swing_angle(t),
    }


# ---------------------------------------------------------------------------
# Komposisi warna
# ---------------------------------------------------------------------------


def _plot_line(colors, p0, p1, color):
    """Gambar garis tipis pada grid dot."""
    x0, y0 = p0
    x1, y1 = p1
    n = int(max(abs(x1 - x0), abs(y1 - y0)) * 2.2) + 1
    for i in range(n + 1):
        u = i / max(n, 1)
        x = int(round(x0 + (x1 - x0) * u))
        y = int(round(y0 + (y1 - y0) * u))
        if 0 <= x < COLS and 0 <= y < ROWS:
            colors[y, x] = color


def _plot_cell(colors, x, y, color):
    xi, yi = int(round(x)), int(round(y))
    if 0 <= xi < COLS and 0 <= yi < ROWS:
        colors[yi, xi] = color


def _draw_swing(colors, scene, t, snow_amount):
    """Ayunan dengan dua tali tipis lurus dan papan dudukan kecil."""
    theta = math.radians(swing_angle(t))
    anchor = np.array(scene["swing_anchor"], dtype=np.float32)
    length = float(scene["swing_length"])
    half = float(scene["swing_half_width"])
    direction = np.array([math.sin(theta), math.cos(theta)], dtype=np.float32)
    center = anchor + direction * length
    perp = np.array([math.cos(theta), -math.sin(theta)], dtype=np.float32)
    left = center - perp * half
    right = center + perp * half

    # Bayangan oval tipis di rumput, bergeser mengikuti goyangan ayunan.
    shadow_cx = float(center[0]) + 1.0
    shadow_cy = float(anchor[1] + length + SWING_SHADOW_DROP)
    outer_rx = SWING_SHADOW_RX * 1.45
    outer_ry = SWING_SHADOW_RY * 1.80
    x_lo = max(0, int(math.floor(shadow_cx - outer_rx)))
    x_hi = min(COLS - 1, int(math.ceil(shadow_cx + outer_rx)))
    y_lo = max(0, int(math.floor(shadow_cy - outer_ry)))
    y_hi = min(ROWS - 1, int(math.ceil(shadow_cy + outer_ry)))
    if x_lo <= x_hi and y_lo <= y_hi:
        sub_x = scene["xf"][y_lo : y_hi + 1, x_lo : x_hi + 1]
        sub_y = scene["yf"][y_lo : y_hi + 1, x_lo : x_hi + 1]
        sub_g = scene["grass_mask"][y_lo : y_hi + 1, x_lo : x_hi + 1]
        d = ((sub_x - shadow_cx) / SWING_SHADOW_RX) ** 2 + (
            (sub_y - shadow_cy) / SWING_SHADOW_RY
        ) ** 2
        outer = ((sub_x - shadow_cx) / outer_rx) ** 2 + (
            (sub_y - shadow_cy) / outer_ry
        ) ** 2
        fade = np.where(
            d < 1.0,
            SWING_SHADOW_STRENGTH * np.maximum(1.0 - d, 0.0) ** 0.65,
            np.where(
                outer < 1.0,
                0.15 * np.maximum(1.0 - outer, 0.0) ** 0.80,
                0.0,
            ),
        )
        fade = np.where(sub_g, fade, 0.0)[..., None]
        colors[y_lo : y_hi + 1, x_lo : x_hi + 1] *= 1.0 - fade

    # Warna krem terang agar tali tipis dan papan kontras dengan latar.
    rope = np.array([238, 224, 196], dtype=np.float32)
    seat_light = np.array([236, 218, 182], dtype=np.float32)
    seat_dark = np.array([156, 128, 92], dtype=np.float32)

    # Dua tali tipis lurus dari dahan menuju kedua ujung papan.
    a1 = anchor + np.array([-SWING_ROPE_SPREAD, 0.0], dtype=np.float32)
    a2 = anchor + np.array([SWING_ROPE_SPREAD, 0.0], dtype=np.float32)
    _plot_line(colors, a1, left, rope)
    _plot_line(colors, a2, right, rope)

    # Papan dudukan kecil: krem terang di atas, sisi bawah lebih gelap.
    for i in range(12):
        u = i / 11.0
        p = left + (right - left) * u
        _plot_cell(colors, p[0], p[1] + 1.0, seat_dark)
        _plot_cell(colors, p[0], p[1], seat_light)

    # Sedikit salju di atas papan saat winter.
    if snow_amount > 0.08:
        cap = float(smooth((snow_amount - 0.08) / 0.55))
        cap_col = _mix(seat_light, SNOW_COLOR, 0.88 * cap)
        for i in range(10):
            u = (i + 1) / 11.0
            p = left + (right - left) * u
            _plot_cell(colors, p[0], p[1], cap_col)


def _draw_particles(colors, state):
    """Gambar partikel daun dan salju di atas adegan."""
    leaf = state["leaf"]
    idx = np.flatnonzero(leaf["alive"])
    if len(idx):
        x = np.rint(leaf["x"][idx]).astype(np.int32)
        y = np.rint(leaf["y"][idx]).astype(np.int32)
        ok = (x >= 0) & (x < COLS) & (y >= 0) & (y < ROWS)
        if ok.any():
            x, y = x[ok], y[ok]
            colors[y, x] = leaf["color"][idx[ok]]

    snow = state["snow"]
    idx = np.flatnonzero(snow["alive"])
    if len(idx):
        x = np.rint(snow["x"][idx]).astype(np.int32)
        y = np.rint(snow["y"][idx]).astype(np.int32)
        ok = (x >= 0) & (x < COLS) & (y >= 0) & (y < ROWS)
        if ok.any():
            idx_ok = idx[ok]
            x, y = x[ok], y[ok]
            bright = snow["bright"][idx_ok][:, None]
            snow_rgb = SNOW_COLOR[None, :] * (0.70 + 0.30 * bright)
            colors[y, x] = snow_rgb
            # Beberapa keping dibuat dua dot agar terasa lebih dekat.
            large = snow["large"][idx_ok]
            if large.any():
                lx = np.clip(x[large] + 1, 0, COLS - 1)
                ly = np.clip(y[large] + 1, 0, ROWS - 1)
                colors[ly, lx] = _mix(
                    colors[ly, lx], SNOW_COLOR[None, :], 0.45
                )


def _draw_support_branch(colors, scene, weights, snow_amount):
    """Dahan penopang ayunan di depan dedaunan, dengan rim light hangat."""
    br = scene["branch_rows"]
    if len(br) == 0:
        return
    bc = scene["branch_cols"]
    colors[br, bc] = blend(weights, scene["branch_base_seasons"])

    if snow_amount > 0.04:
        cap_w = float(smooth((snow_amount - 0.04) / 0.52)) * 0.90
        top = scene["swing_branch_top"] & scene["swing_branch"]
        if top.any():
            colors[top] = _mix(colors[top], SNOW_COLOR[None, :], cap_w)


def _draw_leaf_strands(colors, scene, t, density, weights):
    """Gambar untaian daun menggantung yang bergoyang pelan (vektorisasi)."""
    st = scene["leaf_strands"]
    if len(st["y"]) == 0 or density <= 0.02:
        return

    active = density > st["threshold"]
    if not active.any():
        return

    fade = smooth((density - st["threshold"][active]) / 0.16)
    keep = fade > 0.01
    if not keep.any():
        return

    idx = np.flatnonzero(active)[keep]
    fade = fade[keep][:, None]
    y = st["y"][idx]
    sway_phase = math.tau * float(t) / CANOPY_SWAY_PERIOD
    x = st["xbase"][idx] + st["amp_u"][idx] * np.sin(sway_phase + st["phase_j"][idx])
    col = np.tensordot(
        weights, st["col_seasons"][:, idx, :], axes=(0, 0)
    )
    under_col = blend(weights, st["under_seasons"])

    # Bayangan tipis di sisi kanan agar tiap untaian terpisah jelas.
    sx = np.rint(x + 1.0).astype(np.int32)
    ok_s = (sx >= 0) & (sx < COLS)
    if ok_s.any():
        ys, xs = y[ok_s], sx[ok_s]
        colors[ys, xs] = _mix(colors[ys, xs], under_col[None, :], 0.32 * fade[ok_s])

    xi = np.rint(x).astype(np.int32)
    wide = st["width"][idx] == 2
    if wide.any():
        xi2 = xi[wide] - 1
        y2 = y[wide]
        ok2 = (xi2 >= 0) & (xi2 < COLS)
        if ok2.any():
            colors[y2[ok2], xi2[ok2]] = _mix(
                colors[y2[ok2], xi2[ok2]],
                col[wide][ok2],
                fade[wide][ok2],
            )
    ok1 = (xi >= 0) & (xi < COLS)
    if ok1.any():
        colors[y[ok1], xi[ok1]] = _mix(
            colors[y[ok1], xi[ok1]], col[ok1], fade[ok1]
        )


def compose_colors(scene, state, t, weights, stats):
    """Susun warna semua lapisan menjadi array (ROWS, COLS, 3)."""
    colors = np.zeros((ROWS, COLS, 3), dtype=np.float32)

    # --- langit & perbukitan jauh (dari cache per musim) ------------------
    colors[:HORIZON] = blend(weights, scene["sky_seasons"])
    colors[scene["ridge_rows"], scene["ridge_cols"]] = blend(
        weights, scene["ridge_seasons"]
    )

    # --- danau ------------------------------------------------------------
    lr_idx = scene["lake_rows"]
    lc_idx = scene["lake_cols"]
    lake = blend(weights, scene["lake_base_seasons"])
    lx = scene["lake_xf"]
    ly = scene["lake_yf"]
    ld = scene["lake_depth_flat"]
    lv = scene["lake_vert_flat"]
    ledge = scene["lake_edge_flat"]

    # Riak horizontal halus yang bergerak pelan.
    ripple = (
        0.55 * np.sin(ly * 2.25 + t * 1.05)
        + 0.30 * np.sin(ly * 4.2 - t * 0.72 + lx * 0.06)
        + 0.15 * np.sin(ly * 7.1 + t * 1.5)
    )
    lake = lake + ripple[:, None] * 2.4

    # Pantulan matahari sempit di kiri + pantulan hangat kanopi di bawah pohon.
    path_center = SUN_X + 1.2 * math.sin(t * 0.8)
    path_width = 2.4 + ld * 5.5
    path_sun = np.exp(-((lx - path_center) / path_width) ** 2)
    canopy_cx = 48.0 + 2.0 * math.sin(t * 0.55)
    canopy_ref = np.exp(-((lx - canopy_cx) / 25.0) ** 2)
    canopy_ref *= 0.16 + 0.84 * (lv ** 0.75)
    canopy_ref *= 0.55 + 0.45 * np.exp(-((ly - 78.0) / 22.0) ** 2)

    shimmer = 0.28 + 0.72 * (
        0.5 + 0.5 * np.sin(ly * 2.75 - t * 1.85 + lx * 0.10)
    )
    shimmer *= 0.72 + 0.28 * (
        0.5 + 0.5 * np.sin(ly * 6.2 + t * 1.15 - lx * 0.07)
    )
    reflection = (
        0.65 * path_sun * (0.28 + 0.72 * (1.0 - ld))
        + 1.38 * canopy_ref
    ) * shimmer
    reflection *= 1.0 - 0.22 * ledge

    sun_col = blend(weights, SUN_TABLE)
    refl_table = np.array(
        [
            [220.0, 186.0, 96.0],
            LAKE_REFLECTION,
            [224.0, 178.0, 148.0],
        ],
        dtype=np.float32,
    )
    refl_col = _mix(blend(weights, refl_table), sun_col, 0.18)
    lake = _mix(
        lake,
        refl_col[None, :],
        np.clip(reflection * LAKE_REFLECTION_STRENGTH, 0.0, 0.88)[:, None],
    )

    # Kilau emas tipis di puncak riak pantulan.
    crest = np.clip((shimmer - 0.58) / 0.42, 0.0, 1.0)
    lake = _mix(
        lake,
        GOLD_LIGHT[None, :],
        (crest * canopy_ref * 0.34 * LIGHT_STRENGTH)[:, None],
    )

    # Rim toska lebih cerah di sekitar pantulan cahaya.
    rim_teal = np.clip(scene["lake_glow_flat"] - canopy_ref * 0.45, 0.0, 1.0)
    lake = _mix(lake, LAKE_TURQUOISE[None, :], (rim_teal * 0.24)[:, None])

    # Pantulan gelap tepi pohon di sisi kanan danau.
    trunk_ref = (
        np.exp(-((lx - 70.0) / 5.5) ** 2)
        * (0.25 + 0.75 * lv)
        * (0.60 + 0.40 * np.sin(ly * 2.2 - t * 1.4))
    )
    lake = _mix(
        lake,
        np.array([18.0, 24.0, 22.0], dtype=np.float32)[None, :],
        (np.clip(trunk_ref, 0.0, 1.0) * 0.30)[:, None],
    )
    colors[lr_idx, lc_idx] = lake

    # Kilau air yang muncul dan memudar secara acak.
    sp = scene["sparkles"]
    active = sp["active"]
    if active.any():
        rows = sp["rows"][active]
        cols = sp["cols"][active]
        strength = sp["strength"][active][:, None]
        colors[rows, cols] = _mix(
            colors[rows, cols], SPARKLE_COLOR[None, :], 0.58 + 0.36 * strength
        )
        for dr, dc, amount in (
            (1, 0, 0.22),
            (0, 1, 0.17),
            (0, -1, 0.17),
            (-1, 0, 0.13),
        ):
            rr = rows + dr
            cc = cols + dc
            rr_safe = np.clip(rr, 0, ROWS - 1)
            cc_safe = np.clip(cc, 0, COLS - 1)
            valid = (
                (rr >= HORIZON)
                & (rr < ROWS)
                & (cc >= 0)
                & (cc < COLS)
                & scene["lake_mask"][rr_safe, cc_safe]
            )
            if valid.any():
                rr2, cc2 = rr[valid], cc[valid]
                colors[rr2, cc2] = _mix(
                    colors[rr2, cc2],
                    SPARKLE_COLOR[None, :],
                    amount * strength[valid],
                )

    # --- rumput, tepi air, dan alang-alang -------------------------------
    colors[scene["grass_rows"], scene["grass_cols"]] = blend(
        weights, scene["grass_base_seasons"]
    )
    colors[scene["blade_rows"], scene["blade_cols"]] = blend(
        weights, scene["blade_seasons"]
    )

    density = leafage(t)
    snow_amount = snowfall(t)
    autumn_w = float(weights[1])
    winter_w = float(weights[2])

    # Daun yang menumpuk di rumput bawah pohon pada akhir musim gugur.
    ground_w = autumn_w * float(smooth((0.96 - density) / 0.55))
    ground_w += winter_w * 0.18 * (1.0 - snow_amount)
    if ground_w > 0.02:
        gl = scene["ground_leaf"]
        show = gl["threshold"] <= ground_w
        if show.any():
            gr = gl["rows"][show]
            gc = gl["cols"][show]
            colors[gr, gc] = _mix(
                colors[gr, gc], gl["colors"][show], 0.86
            )

    # Salju di tanah dan bilah rumput.
    if snow_amount > 0.005:
        cover = smooth((snow_amount - scene["snow_threshold"]) / 0.20)
        cover *= np.where(
            scene["grass_mask"], 0.86, np.where(scene["blade_mask"], 0.64, 0.0)
        )
        snow_rgb = _mix(
            SNOW_COLOR[None, None, :],
            SNOW_SHADOW[None, None, :],
            (scene["shadow"] * 0.44)[..., None],
        )
        snow_rgb *= (0.93 + 0.10 * scene["grass_noise"])[..., None]
        colors = _mix(colors, snow_rgb, cover[..., None])

    # --- batang, cabang, dan kanopi --------------------------------------
    colors[scene["wood_rows"], scene["wood_cols"]] = blend(
        weights, scene["wood_base_seasons"]
    )
    if snow_amount > 0.04:
        cap_w = float(smooth((snow_amount - 0.04) / 0.52)) * 0.90
        top = scene["wood_top"]
        colors[top] = _mix(colors[top], SNOW_COLOR[None, :], cap_w)

    leaf_pal = blend(weights, LEAF_TABLE)
    under_col = _mix(
        leaf_pal[0], np.array([26.0, 13.0, 10.0], dtype=np.float32), 0.55
    )
    all_lr = scene["leaf_rows"]
    all_lc = scene["leaf_cols"]
    if density > 0.10:
        # Lapisan bawah kanopi: celah terlihat gelap, bukan menembus langit.
        under_w = float(smooth((density - 0.10) / 0.45)) * 0.58
        gap_flat = scene["leaf_gap_flat"]
        under_arr = np.where(gap_flat, 0.88, under_w)
        colors[all_lr, all_lc] = _mix(
            colors[all_lr, all_lc], under_col[None, :], under_arr[:, None]
        )

    active_leaf = (scene["leaf_threshold"] <= density) & (
        ~scene["leaf_gap_flat"]
    )
    if active_leaf.any():
        lr = all_lr[active_leaf]
        lc = all_lc[active_leaf]
        colors[lr, lc] = np.tensordot(
            weights, scene["leaf_seasons"][:, active_leaf, :], axes=(0, 0)
        )

    # Bayangan lembut di bagian bawah kanopi agar untaian lebih menonjol.
    if density > 0.10:
        under_mask = scene["leaf_underside"][:, None]
        colors[all_lr, all_lc] = _mix(
            colors[all_lr, all_lc],
            under_col[None, :],
            under_mask * 0.32 * float(smooth((density - 0.10) / 0.35)),
        )

    _draw_leaf_strands(colors, scene, t, density, weights)
    _draw_support_branch(colors, scene, weights, snow_amount)

    # --- ayunan -----------------------------------------------------------
    _draw_swing(colors, scene, t, snow_amount)

    # --- partikel di depan -------------------------------------------------
    _draw_particles(colors, state)

    # Sedikit kontras/saturasi sinematik, tekstur dot, dan vignette.
    lum = (
        colors[..., 0] * 0.299
        + colors[..., 1] * 0.587
        + colors[..., 2] * 0.114
    )[..., None]
    colors = lum + (colors - lum) * SATURATION
    colors = (colors - 128.0) * CONTRAST + 128.0
    colors *= scene["dot_jitter"]
    colors *= scene["vignette"]
    return np.clip(colors, 0.0, 255.0)


# ---------------------------------------------------------------------------
# Menggambar dot dan HUD
# ---------------------------------------------------------------------------


_FONT_CACHE = {}
_HUD_BG_CACHE = {}


def _font(size, bold=False):
    key = (int(size), bool(bold))
    if key not in _FONT_CACHE:
        path = None
        for name in (
            "consolas",
            "cascadiamono",
            "dejavusansmono",
            "liberationmono",
            "couriernew",
            "courier",
        ):
            path = pygame.font.match_font(name, bold=bold)
            if path:
                break
        if path:
            _FONT_CACHE[key] = pygame.font.Font(path, int(size))
        else:
            _FONT_CACHE[key] = pygame.font.Font(None, int(size))
    return _FONT_CACHE[key]


def draw_dots(surface, colors, scene):
    """Gambar setiap sel sebagai lingkaran dengan celah gelap."""
    surface.fill(GAP_COLOR)
    radius = int(round(DOT_RADIUS))
    flat = (
        np.clip(colors, 0.0, 255.0)
        .astype(np.uint8)
        .reshape(-1, 3)
        .tolist()
    )
    if _gfxdraw is not None:
        for (x, y), col in zip(scene["dot_positions"], flat):
            _gfxdraw.filled_circle(surface, x, y, radius, col)
    else:
        for (x, y), col in zip(scene["dot_positions"], flat):
            pygame.draw.circle(surface, col, (x, y), radius)


def _hud_background(w, h):
    key = (int(w), int(h))
    if key not in _HUD_BG_CACHE:
        bg = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(bg, (5, 8, 11, 172), (0, 0, w, h), border_radius=12)
        pygame.draw.rect(
            bg, (213, 157, 88, 58), (0, 0, w, h), width=1, border_radius=12
        )
        _HUD_BG_CACHE[key] = bg
    return _HUD_BG_CACHE[key]


def draw_hud(surface, t, weights, stats):
    """Teks kecil di kiri bawah adegan."""
    season = SEASON_NAMES[int(np.argmax(weights))]
    handle_font = _font(22)
    status_font = _font(19)
    status = (
        f"musim {season}   sparkles {stats['sparkles']:02d}   "
        f"leaves {stats['leaves']:02d}   swing {stats['swing']:.1f}\N{DEGREE SIGN}"
    )
    handle = HANDLE
    tw = max(handle_font.size(handle)[0], status_font.size(status)[0])
    w = min(940, tw + 36)
    h = 62
    x = X0 + 20
    y = Y0 + SCENE_H - 84
    surface.blit(_hud_background(w, h), (x, y))

    shadow = (0, 0, 0)
    handle_img = handle_font.render(handle, True, (244, 216, 166))
    handle_shadow = handle_font.render(handle, True, shadow)
    status_img = status_font.render(status, True, (224, 226, 214))
    status_shadow = status_font.render(status, True, shadow)
    surface.blit(handle_shadow, (x + 19, y + 11))
    surface.blit(handle_img, (x + 18, y + 10))
    surface.blit(status_shadow, (x + 19, y + 37))
    surface.blit(status_img, (x + 18, y + 36))


def _fit_text(font, text, max_width):
    if font.size(text)[0] <= max_width:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if font.size(text[:mid] + "...")[0] <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + "..."


def load_own_source():
    """Ambil source lakeside.py untuk panel kode opsional."""
    try:
        return Path(__file__).resolve().read_text(encoding="utf-8").splitlines()
    except OSError:
        return ["# source code tidak tersedia"]


def draw_code_panel(surface, source_lines, t):
    """Panel editor di ruang kosong bawah video."""
    panel = pygame.Rect(38, 1492, 1004, 394)
    pygame.draw.rect(
        surface, (3, 5, 7), panel.move(0, 8), border_radius=17
    )
    pygame.draw.rect(surface, (10, 13, 18), panel, border_radius=17)
    pygame.draw.rect(
        surface, (47, 53, 62), panel, width=1, border_radius=17
    )

    header_h = 38
    header = pygame.Rect(panel.x, panel.y, panel.w, header_h)
    pygame.draw.rect(
        surface, (15, 19, 25), header, border_top_left_radius=17,
        border_top_right_radius=17
    )
    pygame.draw.line(
        surface, (35, 40, 48),
        (panel.x, panel.y + header_h),
        (panel.right, panel.y + header_h),
    )
    for i, col in enumerate(((226, 101, 79), (226, 179, 88), (111, 177, 119))):
        pygame.draw.circle(surface, col, (panel.x + 20 + i * 17, panel.y + 19), 5)

    title_font = _font(18)
    title = title_font.render("lakeside.py", True, (210, 216, 220))
    surface.blit(title, (panel.x + 82, panel.y + 9))
    sub_font = _font(15)
    sub = sub_font.render("procedural source", True, (89, 99, 110))
    surface.blit(sub, (panel.right - sub.get_width() - 18, panel.y + 11))

    code_font = _font(18)
    line_h = 21
    visible = 16
    total = max(1, len(source_lines))
    max_top = max(0, total - visible)
    scroll = (t * 1.65) % max(1.0, float(max_top))
    top = int(scroll)
    frac = scroll - top
    content = pygame.Rect(
        panel.x + 8, panel.y + header_h + 4,
        panel.w - 16, panel.h - header_h - 8
    )
    active = min(total - 1, top + visible // 2)
    if source_lines and not source_lines[active].strip():
        for off in range(1, total):
            if active + off < total and source_lines[active + off].strip():
                active += off
                break
            if active - off >= 0 and source_lines[active - off].strip():
                active -= off
                break
    active_y = content.y + (active - top) * line_h - int(frac * line_h) - 2
    pygame.draw.rect(
        surface, (34, 28, 23),
        pygame.Rect(content.x, active_y, content.w, line_h), border_radius=4
    )
    pygame.draw.rect(
        surface, (218, 146, 73),
        pygame.Rect(content.x, active_y, 3, line_h), border_radius=2
    )

    surface.set_clip(content)
    text_x = content.x + 78
    max_text_w = content.right - text_x - 12
    for row in range(-1, visible + 1):
        idx = top + row
        if idx < 0 or idx >= total:
            continue
        y = content.y + row * line_h - int(frac * line_h)
        is_active = idx == active
        raw = source_lines[idx].replace("\t", "    ")
        shown = _fit_text(code_font, raw, max_text_w)
        num_col = (231, 176, 103) if is_active else (78, 87, 97)
        txt_col = (243, 232, 214) if is_active else (125, 135, 146)
        if not is_active and raw.lstrip().startswith("#"):
            txt_col = (91, 117, 101)
        num_img = code_font.render(f"{idx + 1:>4}", True, num_col)
        txt_img = code_font.render(shown, True, txt_col)
        surface.blit(num_img, (content.x + 16, y))
        surface.blit(txt_img, (text_x, y))
    surface.set_clip(None)


# ---------------------------------------------------------------------------
# Preview dan perekaman
# ---------------------------------------------------------------------------


def render_frame(surface, scene, state, t, dt, show_panel, source_lines):
    weights = season_weights(t)
    stats = update_particles(scene, state, t, dt, weights)
    colors = compose_colors(scene, state, t, weights, stats)
    draw_dots(surface, colors, scene)
    draw_hud(surface, t, weights, stats)
    if show_panel and source_lines:
        draw_code_panel(surface, source_lines, t)
    return stats


def _surface_rgb(surface):
    raw = pygame.image.tostring(surface, "RGB")
    return np.frombuffer(raw, dtype=np.uint8).reshape((HEIGHT, WIDTH, 3))


def preview(scene, source_lines, show_panel, seed):
    pygame.display.init()
    info = pygame.display.Info()
    max_scale = 0.5
    if info.current_h > 200:
        max_scale = min(
            max_scale,
            (info.current_h * 0.86) / HEIGHT,
            (info.current_w * 0.86) / WIDTH,
        )
    win_w = max(270, int(WIDTH * max_scale) // 2 * 2)
    win_h = int(win_w * HEIGHT / WIDTH) // 2 * 2
    screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
    pygame.display.set_caption("lakeside - dot matrix seasons")
    frame_surface = pygame.Surface((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    state = new_particles(seed)
    elapsed = 0.0
    running = True
    frames = 0

    print("Preview berjalan. Tekan q atau Esc untuk keluar.")
    while running:
        dt = min(clock.tick(FPS) / 1000.0, 0.1)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key in (
                pygame.K_q, pygame.K_ESCAPE
            ):
                running = False
        if not running:
            break

        elapsed += dt
        if elapsed >= CYCLE:
            elapsed %= CYCLE
            state = new_particles(seed)
        t = elapsed
        weights = season_weights(t)
        stats = update_particles(scene, state, t, dt, weights)
        colors = compose_colors(scene, state, t, weights, stats)
        draw_dots(frame_surface, colors, scene)
        draw_hud(frame_surface, t, weights, stats)
        if show_panel and source_lines:
            draw_code_panel(frame_surface, source_lines, t)

        w, h = screen.get_size()
        scaled = pygame.transform.scale(frame_surface, (w, h))
        screen.blit(scaled, (0, 0))
        pygame.display.flip()
        frames += 1
        if frames % 30 == 0:
            pygame.display.set_caption(
                f"lakeside - {SEASON_NAMES[int(np.argmax(weights))]} - "
                f"{clock.get_fps():.0f} fps"
            )


def record_video(path, scene, source_lines, show_panel, seed):
    import imageio.v2 as imageio

    out = Path(path)
    if out.parent and str(out.parent) not in ("", "."):
        out.parent.mkdir(parents=True, exist_ok=True)
    frame_surface = pygame.Surface((WIDTH, HEIGHT))
    state = new_particles(seed)
    n_frames = int(round(CYCLE * FPS))
    print(
        f"Merender {n_frames} frame ({CYCLE:.0f} detik) "
        f"ke {out} ..."
    )
    writer = imageio.get_writer(
        str(out),
        fps=FPS,
        codec="libx264",
        quality=8,
        macro_block_size=None,
        ffmpeg_params=[
            "-movflags", "+faststart",
        ],
    )
    try:
        for i in range(n_frames):
            t = i / float(FPS)
            weights = season_weights(t)
            stats = update_particles(scene, state, t, 1.0 / FPS, weights)
            colors = compose_colors(scene, state, t, weights, stats)
            draw_dots(frame_surface, colors, scene)
            draw_hud(frame_surface, t, weights, stats)
            if show_panel and source_lines:
                draw_code_panel(frame_surface, source_lines, t)
            writer.append_data(_surface_rgb(frame_surface))
            if i % 30 == 0 or i == n_frames - 1:
                pct = 100.0 * (i + 1) / n_frames
                print(f"  {i + 1:4d}/{n_frames}  {pct:5.1f}%", end="\r")
    finally:
        writer.close()
    print(f"\nSelesai: {out}")


def main():
    parser = argparse.ArgumentParser(
        description="Animasi dot-matrix danau dengan siklus musim."
    )
    parser.add_argument(
        "--record", metavar="OUT.mp4",
        help="render satu siklus penuh tanpa jendela, lalu simpan video."
    )
    parser.add_argument(
        "--code-panel", action="store_true",
        help="tampilkan panel source code di bagian bawah video."
    )
    parser.add_argument(
        "--seed", type=int, default=SEED,
        help=f"seed prosedural (default: {SEED})."
    )
    args = parser.parse_args()

    if args.record:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    try:
        if args.record:
            pygame.display.set_mode((1, 1))
        scene = build_scene(args.seed)
        source_lines = load_own_source() if args.code_panel else None
        if args.record:
            record_video(
                args.record, scene, source_lines, args.code_panel, args.seed
            )
        else:
            preview(scene, source_lines, args.code_panel, args.seed)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()




