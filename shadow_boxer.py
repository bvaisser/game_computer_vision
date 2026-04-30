"""
Shadow Boxer - Computer Vision Boxing Game
Controls: raise hand fast = punch | both hands up near face = block
Press SPACE to start, Q to quit.
"""

import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import HandLandmarksConnections
import numpy as np
import random
import time
from collections import deque
from enum import Enum

_MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
_HAND_CONNECTIONS = HandLandmarksConnections.HAND_CONNECTIONS

# ── Constants ─────────────────────────────────────────────────────────────────
W, H = 1280, 720
FPS_TARGET = 30

PLAYER_MAX_HP = 100
CPU_MAX_HP = 100

PUNCH_DAMAGE = 12
CPU_PUNCH_DAMAGE = 15
CPU_BLOCKED_DAMAGE = 4

PUNCH_VEL_THRESHOLD = 0.022   # normalized y-units/frame (negative = upward)
BLOCK_Y_THRESHOLD   = 0.42    # wrist y < this fraction → hand is raised high
PUNCH_COOLDOWN      = 0.55    # seconds between registered punches per hand

CPU_ATTACK_MIN  = 1.8
CPU_ATTACK_MAX  = 3.2
CPU_TELEGRAPH   = 0.9         # warning seconds before CPU hit lands

COLORS = {
    "bg":       (20,  20,  40),
    "red":      (50,  50,  230),
    "green":    (40,  200, 60),
    "yellow":   (0,   215, 255),
    "white":    (255, 255, 255),
    "gray":     (130, 130, 130),
    "blue":     (210, 120, 30),
    "orange":   (0,   150, 255),
    "dark_red": (30,  30,  120),
    "purple":   (200, 60,  200),
    "black":    (0,   0,   0),
}


class GameState(Enum):
    MENU     = "menu"
    FIGHTING = "fighting"
    VICTORY  = "victory"
    DEFEAT   = "defeat"


# ── Hand Tracker ──────────────────────────────────────────────────────────────
class HandTracker:
    def __init__(self):
        base_opts = mp_python.BaseOptions(model_asset_path=_MODEL_PATH)
        opts = mp_vision.HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(opts)
        self._start_ms   = int(time.time() * 1000)

        self._history         = {"Left": deque(maxlen=8), "Right": deque(maxlen=8)}
        self._last_punch_time = {"Left": 0.0, "Right": 0.0}

    def process(self, frame_rgb):
        ts_ms = int(time.time() * 1000) - self._start_ms
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        return self._landmarker.detect_for_video(mp_img, ts_ms)

    def draw_landmarks(self, frame, result):
        """Draw hand skeleton using OpenCV directly."""
        if not result.hand_landmarks:
            return
        fh, fw = frame.shape[:2]
        for hand_lms in result.hand_landmarks:
            pts = [(int(lm.x * fw), int(lm.y * fh)) for lm in hand_lms]
            for conn in _HAND_CONNECTIONS:
                cv2.line(frame, pts[conn.start], pts[conn.end], (0, 220, 80), 2)
            for pt in pts:
                cv2.circle(frame, pt, 4, (0, 80, 255), -1)

    def update_history(self, result):
        """Return dict {label: (norm_x, norm_y, timestamp)} for each detected hand."""
        positions = {}
        if result.hand_landmarks and result.handedness:
            for hand_lms, handedness in zip(result.hand_landmarks, result.handedness):
                label = handedness[0].category_name  # "Left" or "Right"
                wrist = hand_lms[0]
                entry = (wrist.x, wrist.y, time.time())
                positions[label] = entry
                self._history[label].append(entry)
        return positions

    def detect_punch(self, label: str) -> bool:
        """True when the given hand makes a fast upward motion."""
        hist = self._history[label]
        now  = time.time()
        if len(hist) < 4:
            return False
        if now - self._last_punch_time[label] < PUNCH_COOLDOWN:
            return False
        ys  = [p[1] for p in hist]
        mid = len(ys) // 2
        vel = (sum(ys[mid:]) / len(ys[mid:])) - (sum(ys[:mid]) / len(ys[:mid]))
        if vel < -PUNCH_VEL_THRESHOLD:
            self._last_punch_time[label] = now
            self._history[label].clear()
            return True
        return False

    def detect_block(self, positions: dict) -> bool:
        """Both wrists high and close together → block pose."""
        if len(positions) < 2:
            return False
        return all(y < BLOCK_Y_THRESHOLD for _, y, _ in positions.values())


# ── Character drawing ─────────────────────────────────────────────────────────
def _glove_pos(x, y, action, f):
    """Return (left_glove, right_glove) positions. f=+1 faces right, f=-1 faces left."""
    if action in ("punch_left", "attack"):
        return (x + f * 114, y - 88), (x + f * 28, y - 108)
    if action == "punch_right":
        return (x - f * 28, y - 108), (x + f * 126, y - 83)
    if action == "block":
        return (x - 36, y - 148), (x + 36, y - 148)
    if action == "hit":
        return (x + f * 10, y - 58), (x - f * 10, y - 54)
    # idle / guard
    return (x - f * 14, y - 95), (x + f * 40, y - 112)


def _draw_boxer(frame, x, y, body_col, glove_col, action, f=1):
    """
    Draw a detailed boxer at hip-baseline (x, y).
    f: facing direction (+1 = right, -1 = left).
    """
    skin    = (158, 108, 68)
    skin_dk = (95,   60, 32)
    b_dk    = tuple(max(0, int(c * 0.52)) for c in body_col)
    b_md    = tuple(max(0, int(c * 0.78)) for c in body_col)
    g_dk    = tuple(max(0, int(c * 0.52)) for c in glove_col)
    g_hi    = tuple(min(255, int(c * 1.6))  for c in glove_col)

    lp, rp = _glove_pos(x, y, action, f)

    # 1 ── Shoes
    for sx, sy in [(x - 20, y + 72), (x + 20, y + 72)]:
        cv2.ellipse(frame, (sx, sy),       (23, 9), 0, 0, 360, (8,  8,  8),  -1)
        cv2.ellipse(frame, (sx - 3, sy - 2), (11, 4), 0, 0, 360, (42, 42, 42), -1)

    # 2 ── Legs with knee joints
    for ox in (-18, 18):
        top  = (x + ox,           y)
        knee = (x + int(ox*1.35), y + 38)
        bot  = (x + int(ox*1.15), y + 68)
        cv2.line(frame, top,  knee, body_col, 18)
        cv2.line(frame, knee, bot,  body_col, 15)
        cv2.circle(frame, knee, 10, b_md, -1)

    # 3 ── Shorts + waistband
    sh = np.array([[x-44,y-10],[x+44,y-10],[x+40,y+48],[x-40,y+48]], np.int32)
    cv2.fillPoly(frame, [sh], b_dk)
    stripe = np.array([[x-44,y+4],[x+44,y+4],[x+42,y+17],[x-42,y+17]], np.int32)
    cv2.fillPoly(frame, [stripe], b_md)
    band = np.array([[x-45,y-13],[x+45,y-13],[x+45,y-4],[x-45,y-4]], np.int32)
    cv2.fillPoly(frame, [band], b_md)

    # 4 ── Torso (trapezoid)
    tr = np.array([[x-54,y-74],[x+54,y-74],[x+34,y-6],[x-34,y-6]], np.int32)
    cv2.fillPoly(frame, [tr], skin)
    cv2.ellipse(frame, (x-20, y-53), (18, 13), 0, 0, 360, skin_dk, 1)   # pecs
    cv2.ellipse(frame, (x+20, y-53), (18, 13), 0, 0, 360, skin_dk, 1)
    cv2.line(frame, (x, y-74), (x, y-6), skin_dk, 2)                     # center line
    for ay in (y-34, y-20):                                               # abs
        cv2.ellipse(frame, (x-9, ay), (7, 5), 0, 0, 360, skin_dk, 1)
        cv2.ellipse(frame, (x+9, ay), (7, 5), 0, 0, 360, skin_dk, 1)
    cv2.polylines(frame, [tr], True, skin_dk, 2)

    # 5 ── Arms (upper-arm → elbow → forearm)
    sl = (x - 49, y - 69)
    sr = (x + 49, y - 69)
    for sh_pt, gp in ((sl, lp), (sr, rp)):
        el = ((sh_pt[0] + gp[0]) // 2, (sh_pt[1] + gp[1]) // 2 - 18)
        cv2.line(frame, sh_pt, el, skin, 17)
        cv2.line(frame, el,    gp, skin, 14)
        cv2.circle(frame, el, 10, skin_dk, -1)   # elbow

    # 6 ── Head
    hx, hy, hr = x, y - 115, 31
    cv2.circle(frame, (hx, hy), hr, skin, -1)
    hair = np.array([
        [hx-hr+3, hy-3], [hx-hr+8, hy-hr+4],
        [hx, hy-hr-5],   [hx+hr-8, hy-hr+4], [hx+hr-3, hy-3],
    ], np.int32)
    cv2.fillPoly(frame, [hair], (28, 18, 10))
    cv2.circle(frame, (hx, hy), hr, skin_dk, 2)
    # Headband
    cv2.rectangle(frame, (hx-hr-2, hy-12), (hx+hr+2, hy-1), body_col, -1)
    # Eyes
    ey = hy - 8
    ex1, ex2 = hx - 9 + f*2, hx + 9 + f*2
    for ex in (ex1, ex2):
        cv2.circle(frame, (ex, ey), 5, (240, 240, 240), -1)
        cv2.circle(frame, (ex + f, ey), 3, (22, 18, 40), -1)
    cv2.line(frame, (ex1-6, ey-7), (ex1+5, ey-5), (28, 18, 10), 2)   # brows
    cv2.line(frame, (ex2-5, ey-5), (ex2+6, ey-7), (28, 18, 10), 2)
    cv2.line(frame, (hx, ey+3), (hx + f*5, ey+13), skin_dk, 2)        # nose
    cv2.ellipse(frame, (hx, hy+14), (15, 8), 0, 0, 180, (228, 212, 195), -1)  # mouthguard
    cv2.ellipse(frame, (hx, hy+14), (15, 8), 0, 0, 180, skin_dk, 1)

    # 7 ── Gloves (drawn last — on top of arms)
    for gp in (lp, rp):
        cv2.circle(frame, gp, 21, glove_col, -1)
        cv2.circle(frame, gp, 21, g_dk, 2)
        cv2.circle(frame, (gp[0]-5, gp[1]-5), 10, g_hi, -1)           # highlight
        cv2.line(frame, (gp[0]-16, gp[1]+8),  (gp[0]+16, gp[1]+8),  g_dk, 1)  # laces
        cv2.line(frame, (gp[0]-13, gp[1]+12), (gp[0]+13, gp[1]+12), g_dk, 1)


def draw_player(frame, x, y, action="idle"):
    _draw_boxer(frame, x, y,
                body_col=(40, 200, 60),   # green shorts/band
                glove_col=(20, 20, 210),  # red gloves
                action=action, f=1)


def draw_cpu(frame, x, y, action="idle"):
    _draw_boxer(frame, x, y,
                body_col=(50, 50, 220),   # red shorts/band
                glove_col=(210, 55, 25),  # blue gloves
                action=action, f=-1)


# ── HUD helpers ───────────────────────────────────────────────────────────────
def draw_hp_bar(frame, x, y, w, hp, max_hp, color, label):
    ratio    = max(0.0, hp / max_hp)
    bar_col  = color if ratio > 0.4 else COLORS["red"] if ratio > 0.2 else COLORS["dark_red"]
    bar_w    = int(w * ratio)
    cv2.rectangle(frame, (x, y), (x + w, y + 24), (40, 40, 40), -1)
    if bar_w > 0:
        cv2.rectangle(frame, (x, y), (x + bar_w, y + 24), bar_col, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + 24), COLORS["white"], 1)
    text = f"{label}: {max(0, hp)}/{max_hp}"
    cv2.putText(frame, text, (x + 6, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.58, COLORS["white"], 1)


def centered_text(frame, text, cy, font, scale, color, thickness=2):
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = W // 2 - tw // 2
    cv2.putText(frame, text, (x + 2, cy + 2), font, scale, COLORS["black"], thickness + 2)
    cv2.putText(frame, text, (x, cy), font, scale, color, thickness)


# ── CPU AI ────────────────────────────────────────────────────────────────────
class CpuFighter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.next_attack = time.time() + random.uniform(CPU_ATTACK_MIN, CPU_ATTACK_MAX)
        self.telegraphing   = False
        self.telegraph_end  = 0.0
        self.attack_pending = False
        self.action         = "idle"
        self._action_timer  = 0.0

    def update(self, now: float):
        """Returns 'attack' string when hit lands, otherwise None."""
        if self._action_timer > 0:
            self._action_timer -= 1 / FPS_TARGET
            if self._action_timer <= 0:
                self.action = "idle"

        if not self.telegraphing and now >= self.next_attack:
            self.telegraphing  = True
            self.telegraph_end = now + CPU_TELEGRAPH

        if self.telegraphing:
            self.action = "attack"
            if now >= self.telegraph_end:
                self.telegraphing   = False
                self.attack_pending = True
                self.next_attack    = now + random.uniform(CPU_ATTACK_MIN, CPU_ATTACK_MAX)

        if self.attack_pending:
            self.attack_pending = False
            return "attack"
        return None

    def take_hit(self):
        self.action        = "hit"
        self._action_timer = 0.45
        # Interrupt any pending telegraph
        self.telegraphing  = False


# ── Main game ─────────────────────────────────────────────────────────────────
class ShadowBoxer:
    def __init__(self):
        self.tracker = HandTracker()
        self.cpu     = CpuFighter()
        self.state   = GameState.MENU
        self._reset()

        self._feedback       = ""
        self._feedback_color = COLORS["yellow"]
        self._feedback_timer = 0.0

        self._player_action       = "idle"
        self._player_action_timer = 0.0

    def _reset(self):
        self.player_hp = PLAYER_MAX_HP
        self.cpu_hp    = CPU_MAX_HP
        self.cpu.reset()
        self._player_action       = "idle"
        self._player_action_timer = 0.0

    def _feedback_set(self, text, color=None, duration=0.75):
        self._feedback       = text
        self._feedback_color = color or COLORS["yellow"]
        self._feedback_timer = duration

    def _player_action_set(self, action, duration=0.35):
        self._player_action       = action
        self._player_action_timer = duration

    # ── Main loop ─────────────────────────────────────────────────────────────
    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        cap.set(cv2.CAP_PROP_FPS, FPS_TARGET)

        print("Shadow Boxer ready — press SPACE to start, Q to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (W, H))
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            result    = self.tracker.process(rgb)
            self.tracker.draw_landmarks(frame, result)

            now       = time.time()
            positions = self.tracker.update_history(result)

            # Tick timers
            dt = 1 / FPS_TARGET
            if self._feedback_timer > 0:
                self._feedback_timer -= dt
                if self._feedback_timer <= 0:
                    self._feedback = ""

            if self._player_action_timer > 0:
                self._player_action_timer -= dt
                if self._player_action_timer <= 0:
                    self._player_action = "idle"

            # Route by state
            if self.state == GameState.MENU:
                self._render_menu(frame)
            elif self.state == GameState.FIGHTING:
                self._update(positions, now)
                self._render_fight(frame, now)
            else:
                self._render_end(frame)

            cv2.imshow("Shadow Boxer", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                if self.state == GameState.MENU:
                    self._reset()
                    self.state = GameState.FIGHTING
                elif self.state in (GameState.VICTORY, GameState.DEFEAT):
                    self.state = GameState.MENU

        cap.release()
        cv2.destroyAllWindows()

    # ── Fight logic ───────────────────────────────────────────────────────────
    def _update(self, positions, now):
        blocking = self.tracker.detect_block(positions)

        # Player punch
        left_punch  = self.tracker.detect_punch("Left")
        right_punch = self.tracker.detect_punch("Right")

        if left_punch:
            dmg = PUNCH_DAMAGE
            self.cpu_hp -= dmg
            self._feedback_set(f"LEFT JAB!  -{dmg}", COLORS["yellow"])
            self._player_action_set("punch_left")
            self.cpu.take_hit()

        elif right_punch:
            dmg = PUNCH_DAMAGE + 3
            self.cpu_hp -= dmg
            self._feedback_set(f"RIGHT HOOK!  -{dmg}", COLORS["orange"])
            self._player_action_set("punch_right")
            self.cpu.take_hit()

        if blocking and not (left_punch or right_punch):
            self._player_action_set("block", duration=0.15)

        # CPU logic
        event = self.cpu.update(now)
        if event == "attack":
            if blocking:
                dmg = CPU_BLOCKED_DAMAGE
                self._feedback_set(f"BLOCKED!  -{dmg}", COLORS["blue"], 0.6)
            else:
                dmg = CPU_PUNCH_DAMAGE
                self._feedback_set(f"CPU HIT YOU!  -{dmg}", COLORS["red"])
                self._player_action_set("hit", 0.45)
            self.player_hp -= dmg

        # Win / lose
        if self.cpu_hp <= 0:
            self.state = GameState.VICTORY
        elif self.player_hp <= 0:
            self.state = GameState.DEFEAT

    # ── Render: menu ──────────────────────────────────────────────────────────
    def _render_menu(self, frame):
        overlay = np.zeros_like(frame)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        font = cv2.FONT_HERSHEY_DUPLEX
        centered_text(frame, "SHADOW BOXER", H // 2 - 110, font, 2.4, COLORS["yellow"], 3)

        lines = [
            "HOW TO PLAY",
            "",
            "Raise one hand FAST  →  Punch",
            "Raise BOTH hands near face  →  Block",
            "",
            "Press  SPACE  to start     Q  to quit",
        ]
        y = H // 2 - 30
        for line in lines:
            centered_text(frame, line, y, font, 0.65,
                          COLORS["white"] if line != "HOW TO PLAY" else COLORS["yellow"], 1)
            y += 36

    # ── Render: fight ─────────────────────────────────────────────────────────
    def _render_fight(self, frame, now):
        # Top and bottom HUD strips
        cv2.rectangle(frame, (0, 0),      (W, 44),     (0, 0, 0), -1)
        cv2.rectangle(frame, (0, H - 40), (W, H),      (0, 0, 0), -1)

        # HP bars
        draw_hp_bar(frame, 15,      10, 360, self.player_hp, PLAYER_MAX_HP, COLORS["green"], "YOU")
        draw_hp_bar(frame, W - 375, 10, 360, self.cpu_hp,    CPU_MAX_HP,    COLORS["red"],   "CPU")

        # VS
        cv2.putText(frame, "VS", (W // 2 - 16, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.85, COLORS["white"], 2)

        # Characters
        base_y = H - 100
        draw_player(frame, 200,      base_y, self._player_action)
        draw_cpu   (frame, W - 200,  base_y, self.cpu.action)

        # Telegraph warning
        if self.cpu.telegraphing:
            remain = max(0, self.cpu.telegraph_end - now)
            centered_text(frame, f"INCOMING!  {remain:.1f}s",
                          H // 2 - 80, cv2.FONT_HERSHEY_DUPLEX, 1.0, COLORS["red"])

        # Action feedback
        if self._feedback:
            centered_text(frame, self._feedback,
                          H // 2 + 50, cv2.FONT_HERSHEY_DUPLEX, 1.1, self._feedback_color)

        # Footer hint
        cv2.putText(frame,
                    "Raise hand fast = Punch   |   Both hands up = Block",
                    (W // 2 - 265, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["gray"], 1)

    # ── Render: end screen ────────────────────────────────────────────────────
    def _render_end(self, frame):
        overlay = np.zeros_like(frame)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        font = cv2.FONT_HERSHEY_DUPLEX
        if self.state == GameState.VICTORY:
            msg, color = "K.O.!  YOU WIN!", COLORS["green"]
        else:
            msg, color = "YOU LOSE...", COLORS["red"]

        centered_text(frame, msg,  H // 2 - 40, font, 2.2, color, 3)
        centered_text(frame, "SPACE = play again     Q = quit",
                      H // 2 + 50, font, 0.75, COLORS["white"], 1)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ShadowBoxer().run()
