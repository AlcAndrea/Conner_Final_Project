"""Synthetic minimap generator.

Hand-labeling thousands of minimap frames is slow, so we bootstrap the detector
on procedurally generated minimaps that mimic the look of the in-game HUD:
dark background, lighter walkable "rooms", team-colored agent icons with a ring,
faint vision cones, and translucent smoke circles. Fine-tune on a few hundred
real labeled crops afterwards for best accuracy (see README).

Everything is BGR uint8 to match OpenCV decoding.
Labels are (cx, cy, cls, radius) in pixels of the rendered image.
"""
from __future__ import annotations

import cv2
import numpy as np

ALLY, ENEMY, SMOKE = 0, 1, 2
ALLY_BGR = (205, 215, 80)     # teal/cyan
ENEMY_BGR = (75, 70, 235)     # red
SMOKE_BGR = (215, 205, 200)   # pale


def make_layout(rng: np.random.Generator, size: int) -> np.ndarray:
    """Random 'map' background: dark base with lighter rooms and corridors."""
    base = rng.integers(18, 35)
    img = np.full((size, size, 3), base, np.uint8)
    floor = int(rng.integers(55, 85))
    tint = rng.integers(-8, 8, 3)
    color = tuple(int(np.clip(floor + t, 0, 255)) for t in tint)
    centers = []
    for _ in range(rng.integers(6, 12)):
        w, h = rng.integers(size // 10, size // 4, 2)
        x, y = rng.integers(0, size - w), rng.integers(0, size - h)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color, -1)
        centers.append((int(x + w // 2), int(y + h // 2)))
    for (x1, y1), (x2, y2) in zip(centers, centers[1:]):  # corridors
        t = int(rng.integers(size // 40 + 2, size // 20 + 3))
        cv2.line(img, (x1, y1), (x2, y1), color, t)
        cv2.line(img, (x2, y1), (x2, y2), color, t)
    edges = cv2.Canny(img, 10, 30)
    img[edges > 0] = np.clip(np.array(color) + 35, 0, 255).astype(np.uint8)  # wall outlines
    return img


def draw_agent(img: np.ndarray, cx: float, cy: float, r: float, team: int,
               heading: float, rng: np.random.Generator) -> None:
    color = ALLY_BGR if team == ALLY else ENEMY_BGR
    c, ri = (int(round(cx)), int(round(cy))), max(2, int(round(r)))
    # faint vision cone
    overlay = img.copy()
    L = r * rng.uniform(3, 6)
    pts = np.array([c,
                    (cx + L * np.cos(heading - 0.5), cy + L * np.sin(heading - 0.5)),
                    (cx + L * np.cos(heading + 0.5), cy + L * np.sin(heading + 0.5))], np.int32)
    cv2.fillConvexPoly(overlay, pts, tuple(int(v * 0.6) for v in color))
    cv2.addWeighted(overlay, 0.25, img, 0.75, 0, dst=img)
    # icon: dark disk, colored ring, small random "portrait" glyph
    cv2.circle(img, c, ri, (40, 40, 45), -1, cv2.LINE_AA)
    glyph = tuple(int(v) for v in rng.integers(90, 230, 3))
    for _ in range(2):
        a = rng.uniform(0, 2 * np.pi)
        p2 = (int(cx + 0.6 * r * np.cos(a)), int(cy + 0.6 * r * np.sin(a)))
        cv2.line(img, c, p2, glyph, max(1, ri // 4), cv2.LINE_AA)
    cv2.circle(img, c, ri, color, max(1, ri // 3), cv2.LINE_AA)


def draw_smoke(img: np.ndarray, cx: float, cy: float, r: float, rng) -> None:
    overlay = img.copy()
    cv2.circle(overlay, (int(cx), int(cy)), int(r), SMOKE_BGR, -1, cv2.LINE_AA)
    alpha = float(rng.uniform(0.35, 0.55))
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)
    cv2.circle(img, (int(cx), int(cy)), int(r), SMOKE_BGR, 1, cv2.LINE_AA)


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = img.astype(np.float32)
    img = img * rng.uniform(0.8, 1.2) + rng.uniform(-15, 15)
    img += rng.normal(0, rng.uniform(1, 6), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.7:  # streaming/recording compression artifacts
        q = int(rng.integers(35, 90))
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def render_scene(rng: np.random.Generator, size: int, layout: np.ndarray | None = None,
                 objects: list[tuple] | None = None, do_augment: bool = True):
    """Render one minimap. `objects` = list of (cx, cy, cls, r, heading); random if None."""
    img = (make_layout(rng, size) if layout is None else layout).copy()
    if objects is None:
        objects = []
        ra = size * rng.uniform(0.022, 0.032)
        for _ in range(rng.integers(0, 4)):
            objects.append((*rng.uniform(0.1, 0.9, 2) * size, SMOKE, size * rng.uniform(0.04, 0.07), 0.0))
        for team in (ALLY, ENEMY):
            for _ in range(rng.integers(0, 6)):
                objects.append((*rng.uniform(0.04, 0.96, 2) * size, team, ra, rng.uniform(0, 2 * np.pi)))
    # smokes under agents, like the HUD
    for cx, cy, cls, r, h in sorted(objects, key=lambda o: o[2] != SMOKE):
        if cls == SMOKE:
            draw_smoke(img, cx, cy, r, rng)
        else:
            draw_agent(img, cx, cy, r, cls, h, rng)
    if do_augment:
        img = augment(img, rng)
    labels = np.array([(o[0], o[1], o[2], o[3]) for o in objects], np.float32).reshape(-1, 4)
    return img, labels


def make_synthetic_video(path: str, num_frames: int = 600, width: int = 1920, height: int = 1080,
                         roi=(24, 24, 400, 400), fps: int = 60, seed: int = 0) -> np.ndarray:
    """Write a 'gameplay-like' video with a moving minimap in `roi`.
    Returns per-frame ground-truth labels [frame, cx, cy, cls, r] in ROI pixel coords."""
    rng = np.random.default_rng(seed)
    x0, y0, w, h = roi
    size = w
    layout = make_layout(rng, size)
    # agents follow smooth random walks
    n_agents = 10
    pos = rng.uniform(0.1, 0.9, (n_agents, 2)) * size
    vel = rng.normal(0, 0.6, (n_agents, 2))
    teams = np.array([ALLY] * 5 + [ENEMY] * 5)
    visible = np.ones(n_agents, bool)
    smokes: list[list[float]] = []  # [cx, cy, r, ttl]
    r_agent = size * 0.027
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    gt = []
    bg_rng = np.random.default_rng(seed + 1)
    background = cv2.resize(bg_rng.integers(20, 120, (height // 36, width // 36, 3), dtype=np.uint8),
                            (width, height), interpolation=cv2.INTER_CUBIC)
    for f in range(num_frames):
        vel = 0.9 * vel + rng.normal(0, 0.25, vel.shape)
        pos = np.clip(pos + vel, 0.04 * size, 0.96 * size)
        if f % 30 == 0:  # enemies appear/disappear as they are spotted
            visible[5:] = rng.random(5) < 0.6
        if rng.random() < 0.01:
            smokes.append([*rng.uniform(0.15, 0.85, 2) * size, size * rng.uniform(0.045, 0.065), fps * 15])
        smokes = [[a, b, c, t - 1] for a, b, c, t in smokes if t > 1]
        objs = [(s[0], s[1], SMOKE, s[2], 0.0) for s in smokes]
        objs += [(pos[i, 0], pos[i, 1], int(teams[i]), r_agent, float(np.arctan2(vel[i, 1], vel[i, 0])))
                 for i in range(n_agents) if visible[i]]
        frame_rng = np.random.default_rng(seed * 100003 + f)
        mini, labels = render_scene(frame_rng, size, layout=layout, objects=objs, do_augment=False)
        frame = np.roll(background, f * 3, axis=1)
        frame[y0:y0 + h, x0:x0 + w] = cv2.resize(mini, (w, h))
        cv2.putText(frame, f"SYNTHETIC GAMEPLAY  frame {f}", (width // 2 - 300, height - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (240, 240, 240), 2, cv2.LINE_AA)
        writer.write(frame)
        for lab in labels:
            gt.append((f, *lab))
    writer.release()
    return np.array(gt, np.float32)
