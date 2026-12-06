"""Runs natively on the UNO Q's Debian: USB webcam -> which zone has an object -> CLOSE that zone's shutter.
All shutters stay OPEN while their zone is empty.

Detection (MODE env):
  presence (default)  any object: compares each frame with the learned empty background.
                      Fits a fixed top-down camera; works for any object (a can seen from above too).
  ai                  only the COCO class OBJECT (e.g. bottle), SSD MobileNet via LiteRT.
                      (MediaPipe can't run here: its aarch64 build needs ARMv8.1, the A53 is ARMv8.0.)

Servo commands go over HTTP to the App Lab app (python/main.py, port 8001) -> Bridge -> sketch.
Live feed: http://<board>:8000   Re-learn the empty background: http://<board>:8000/background
"""
import json
import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

MODE = os.environ.get("MODE", "presence")
TARGET = os.environ.get("OBJECT", "bottle")   # MODE=ai only: COCO label from labelmap.txt
SHUTTERS = 3
# This build's shutters are closed at 90 deg and open at 0 deg (keep in sync with sketch.ino)
OPEN = int(os.environ.get("OPEN_ANGLE", "0"))
CLOSED = int(os.environ.get("CLOSED_ANGLE", "90"))
STABLE_FRAMES = 4      # same zone this many frames in a row before a shutter moves (~0.3 s at 14 fps)
# presence-mode calibration knobs
# SHADE=1: close the shutters whose shadow falls on the object, read straight from shadow maps (no trying).
# The maps come from the backgrounds, which re-learn themselves while the scene is empty so they follow
# the moving sun. SHADE=0: close the shutter(s) in front of the object as the camera sees it.
SHADE = os.environ.get("SHADE", "1") == "1"
SHADE_RATIO = float(os.environ.get("SHADE_RATIO", "0.8"))
SHADE_MIN = float(os.environ.get("SHADE_MIN", "0.3"))  # best shadow covers less than this -> close the shutter(s) in front instead
# Closed loop: close the shutter(s) it believes in, MEASURE how much of the object really got darker; not
# enough -> add the next most likely shutter. The best result is remembered per object position
# (shade_memory.json) and tried first next time, so it gets better as it goes.
MAX_CLOSED = 2  # never more shutters closed at once than this
SHADE_ENOUGH = float(os.environ.get("SHADE_ENOUGH", "0.7"))
MEASURE_FRAMES = 5   # frames averaged per measurement
LOST_FRAMES = 30     # object gone from where it was measured this long (~1 s) -> moved/removed: search again
                     # (in shade it looks different for a few frames: that alone must not restart anything)
TRUST_SECONDS = float(os.environ.get("TRUST_SECONDS", "3600"))  # remembered this recently -> close at once, no measuring
CELL = 5             # memory grid: positions within CELL blocks share what they learned
REFRESH_SECONDS = float(os.environ.get("REFRESH_SECONDS", "180"))  # backgrounds older than this get refreshed...
EMPTY_SECONDS = float(os.environ.get("EMPTY_SECONDS", "30"))  # ...once the object has been away this long
# An object = at least MIN_BLOCKS changed blocks anywhere (block = 16x16 px; size of the object itself,
# not a share of a whole zone, so a small figurine counts too). Its shutter zones = every zone holding
# at least ZONE_SHARE of it (object across a border -> both).
MIN_BLOCKS = int(os.environ.get("MIN_BLOCKS", "6"))
ZONE_SHARE = float(os.environ.get("ZONE_SHARE", "0.2"))
NCC_MIN = float(os.environ.get("NCC_MIN", "0.5"))    # texture similarity below this = covered by an object
TEXTURE = float(os.environ.get("TEXTURE", "5"))      # block contrast above this = "textured" background
BLOCK = 8                                            # px, on the half-size image
LEARN_FRAMES = 20
SETTLE_FRAMES = int(os.environ.get("SETTLE_FRAMES", "45"))  # after a shutter moves: servo + exposure + focus settle (~1.5 s)
PORT = int(os.environ.get("PORT", "8000"))
RELAY = os.environ.get("RELAY", "http://127.0.0.1:8001")
MIRROR = os.environ.get("MIRROR", "1") == "1"  # camera image is mirrored vs. the shutters; MIRROR=0 to disable


def find_usb_camera():
    """First /dev/videoN that isn't one of the UNO Q's internal Qualcomm nodes (ope_*, qcom-*)."""
    for dev in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda d: int(d.name[5:])):
        if not (dev / "name").read_text().strip().startswith(("ope_", "qcom")):
            return int(dev.name[5:])
    return 0  # not on the board (e.g. laptop): default camera


CAMERA = os.environ.get("CAMERA") or str(find_usb_camera())  # index, or a video file path for testing
CAMERA = int(CAMERA) if CAMERA.isdigit() else CAMERA


relay_ok = {"ok": True}


def send(shutter, angle, quiet=False):
    if not quiet:
        print("->", shutter, angle, flush=True)
    try:
        urllib.request.urlopen(f"{RELAY}/set?shutter={shutter}&angle={angle}", timeout=2).read()
        relay_ok["ok"] = True
    except OSError as e:
        if relay_ok["ok"] or not quiet:
            print(f"   (releu servo indisponibil la {RELAY}: {e}; porneste app-ul Obloane din App Lab)", flush=True)
        relay_ok["ok"] = False


def zone_for(cx, width, n):
    """Shutter number 1..n for a horizontal pixel position."""
    return min(int(cx / width * n), n - 1) + 1


assert zone_for(0, 300, 3) == 1 and zone_for(150, 300, 3) == 2 and zone_for(300, 300, 3) == 3

# Closed shutters are a bitmask: bit 0 = shutter 1, bit 1 = shutter 2, ... (0 = all open).
# An object between two zones closes both.


def names(mask):
    return "+".join(str(s) for s in range(1, SHUTTERS + 1) if mask >> (s - 1) & 1) or "niciunul"


def move(new, old=None, quiet=False):
    """Send only the shutters whose state changes (all of them when old is None)."""
    for s in range(1, SHUTTERS + 1):
        bit = 1 << (s - 1)
        if old is None or (new ^ old) & bit:
            send(s, CLOSED if new & bit else OPEN, quiet)


assert names(0b101) == "1+3" and names(0) == "niciunul"


# --- detectors: frame -> (zone or None, box (x, y, w, h) or None, per-zone info text) -----------
BG_FILE = Path(__file__).with_name("background.npy")
SHADOW_FILE = Path(__file__).with_name("shadows.npz")
MEMORY_FILE = Path(__file__).with_name("shade_memory.json")  # position cell -> [shutters, measured cover]
OBJECT_FILE = Path(__file__).with_name("object.npy")  # colour histograms (one per taught view) of the object
OBJ_MAX_AREA = float(os.environ.get("OBJ_MAX_AREA", "0.25"))  # a blob bigger than this share of the image is a stale background, not the object
OBJ_MAX_DIST = float(os.environ.get("OBJ_MAX_DIST", "0.5"))  # Bhattacharyya distance: 0 = same colours, 1 = nothing alike
SHADOW_SECONDS = float(os.environ.get("SHADOW_SECONDS", "10"))
OBJ_AUTO_SECONDS = float(os.environ.get("OBJ_AUTO_SECONDS", "15"))  # automatic object-teaching session
OBJ_STILL_FRAMES = 20  # object must lie still this long (~0.7 s, hand gone) before a view is saved


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)
NCC_FLOOR, DARK_FLOOR = 0.15, 0.15  # learned thresholds never go below these (an object slipped into training)



def shade_maps(bg):
    """bg: one background per shutter combination -> per combination, which blocks lie in the flaps' shadow."""
    m = np.stack([blocks(b).mean(-1) for b in bg])
    ratio = (m + 1) / (m[0] + 1)
    ratio /= np.percentile(ratio, 90, axis=(1, 2), keepdims=True)  # auto-exposure: unshaded part ~ 1
    return union_maps(ratio < SHADE_RATIO)


def union_maps(shaded):
    """Two flaps' shadow is the union of each one's shadow: rebuild every combination from the singles."""
    out = shaded.copy()
    for m in range(1, len(shaded)):
        out[m] = np.any([shaded[1 << i] for i in range(len(shaded).bit_length() - 1) if m >> i & 1], axis=0)
    return out


def pick_shade(obj, shaded, enough=SHADE_ENOUGH, least=SHADE_MIN):
    """Fewest closed shutters whose shadow covers >= `enough` of the object's blocks;
    if none does, the combination covering the most (0 = no shutter can shade it)."""
    cover = [(s & obj).sum() / max(obj.sum(), 1) for s in shaded]
    combos = [m for m in range(1, len(shaded)) if bin(m).count("1") <= MAX_CLOSED]
    good = [m for m in combos if cover[m] >= enough]
    if good:
        return min(good, key=lambda m: (bin(m).count("1"), -cover[m]))
    best = max(combos, key=lambda m: (cover[m], -bin(m).count("1")))
    return best if cover[best] >= least else 0


_obj = np.zeros((2, 4), bool); _obj[:, 2:] = True               # object on the right half
_sh = np.zeros((8, 2, 4), bool); _sh[4][:, 2:] = True
assert pick_shade(_obj, union_maps(_sh)) == 4                    # shutter 3 alone covers it
_sh = np.zeros((8, 2, 4), bool); _sh[2][:, 2:3] = True; _sh[4][:, 3:] = True
assert pick_shade(_obj, union_maps(_sh)) == 6                    # needs 2+3 together
assert pick_shade(_obj, np.zeros((8, 2, 4), bool)) == 0          # light from where no flap helps
_sh = np.zeros((8, 2, 4), bool); _sh[4][:, 2:3] = True; _sh[6][:] = True
assert pick_shade(_obj, union_maps(_sh)) == 4                    # 2 shades nothing alone -> only 3 closes
_sh = np.zeros((8, 2, 4), bool); _sh[1][:, 2:3] = True; _sh[2][:, 3:] = True; _sh[4][0, 2:] = True
assert pick_shade(_obj, union_maps(_sh)) in (3, 6, 5)              # all three would cover more: never picked


class Presence:
    """The empty-scene background is learned once (button), saved to disk and then never changes by itself,
    so a figurine that sits still is never absorbed into it.
    Shadows can be taught too (button): per block we record how much a shadow changed it, and later only a
    bigger change than any shadow counts as an object."""

    def __init__(self):
        # One background per combination of closed shutters, indexed by bitmask (0 = all open).
        # A closed flap darkens its zone, throws a shadow next door and shifts auto-exposure, so the
        # scene must be compared with how it looks in the CURRENT state, not with all shutters open.
        self.relearn, self.refresh, self.learning, self.bg = True, False, None, None
        self.auto_bg = False
        self.s, self.since, self.prev_closed = None, 0, 0  # shade search state; frames since shutters moved
        self.memory = json.loads(MEMORY_FILE.read_text()) if MEMORY_FILE.exists() else {}
        self.learned_at = self.empty_since = time.monotonic()
        self.shadow_request, self.shadow_until, self.shadow = False, 0.0, None
        # obj_hist: (views, bins) - the object taught in several places / turned several ways;
        # a blob is the object if it matches ANY view
        self.obj_request, self.obj_clear, self.obj_hist, self.last_obj = False, False, None, None
        self.focus, self.focus_size = None, 0
        self.auto_request, self.auto_until = False, 0.0
        if OBJECT_FILE.exists():
            self.obj_hist = np.load(OBJECT_FILE).reshape(-1, 12 * 4 * 4)  # older files: one 1-D histogram
            print(f"obiect incarcat: {len(self.obj_hist)} instante", flush=True)
        if BG_FILE.exists():
            bg = np.load(BG_FILE)
            if bg.ndim == 3 and len(bg) == 1 << SHUTTERS:
                self.bg, self.relearn, self.shaded = bg, False, shade_maps(bg)
                print(f"fundal incarcat din {BG_FILE.name}", flush=True)
                if SHADOW_FILE.exists():
                    self.shadow = dict(np.load(SHADOW_FILE))
                    print(f"umbre invatate incarcate din {SHADOW_FILE.name}", flush=True)
            else:
                print("fundal vechi (alte stari ale obloanelor) - il reinvat", flush=True)

    def reset(self):
        # may be called from the web thread: only raise a flag, the main loop does the actual reset
        self.relearn = True

    def learn_shadows(self):
        self.shadow_request = True  # web thread: flag only

    def learn_object(self):
        self.obj_request = True  # web thread: flag only

    def forget_object(self):
        self.obj_clear = True  # web thread: flag only

    def auto_object(self):
        self.auto_request = True  # web thread: flag only

    def auto_capture(self, mask, small, gray, bg, closed):
        """Automatic teaching session: whenever the biggest blob lies still (hand gone) in a NEW place,
        save it as another view of the object. Shutters don't move meanwhile."""
        left = self.auto_until - time.monotonic()
        if left <= 0:
            self.auto_until = 0.0
            print(f"obiect: sesiune gata, {0 if self.obj_hist is None else len(self.obj_hist)} instante", flush=True)
            return None
        n, labels = cv2.connectedComponents(mask, connectivity=8)
        big = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:]) if n > 1 else None
        if big is None or big.mean() > OBJ_MAX_AREA:
            self.auto_still = 0
        else:
            same = self.auto_prev is not None and iou(big, self.auto_prev) > 0.8
            self.auto_still = self.auto_still + 1 if same else 0
            moved = self.auto_saved is None or iou(big, self.auto_saved) < 0.5  # don't save the same pose twice
            if self.auto_still >= OBJ_STILL_FRAMES and moved:
                self.obj_request, self.auto_saved = True, big
                self.object_filter(mask, small, gray, bg, closed)
        self.auto_prev = big
        count = 0 if self.obj_hist is None else len(self.obj_hist)
        return 0, None, [f"invat obiectul {left:.0f}s, {count} inst."] * SHUTTERS

    def object_filter(self, mask, small, gray, bg, closed):
        """Keep only the changed blobs whose colours match the taught object (hand, phone... are dropped).
        A blob's colours = its pixels that differ from the background (so the board around it doesn't count).
        Once shutters are closed, the object sits in their shadow and its colours change: then any blob
        overlapping where the object last was keeps it (colours only decide when to START closing)."""
        h, w = mask.shape
        hsv = cv2.cvtColor(small[:h * BLOCK, :w * BLOCK], cv2.COLOR_BGR2HSV)
        changed = np.abs(gray - bg)[:h * BLOCK, :w * BLOCK] > 25
        n, labels = cv2.connectedComponents(mask, connectivity=8)

        def hist(blob):
            px = cv2.resize(blob.astype(np.uint8), (w * BLOCK, h * BLOCK), interpolation=cv2.INTER_NEAREST)
            px = (px.astype(bool) & changed).astype(np.uint8)
            if px.sum() < 30:
                return None
            hh = cv2.calcHist([hsv], [0, 1, 2], px, [12, 4, 4], [0, 180, 0, 256, 0, 256])
            return cv2.normalize(hh, hh).flatten()

        if self.obj_request:  # teach: the biggest blob in view is the object
            self.obj_request = False
            biggest = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:]) if n > 1 else None
            hh = hist(biggest) if biggest is not None and biggest.mean() <= OBJ_MAX_AREA else None
            if biggest is not None and biggest.mean() > OBJ_MAX_AREA:
                print("obiect: pata e prea mare (peste un sfert din imagine) - fundalul e vechi, reinvata-l (1) intai", flush=True)
            elif hh is None:
                print("obiect: nu vad niciun obiect pe placa - pune-l si apasa din nou", flush=True)
            else:
                self.obj_hist = hh[None] if self.obj_hist is None else np.vstack([self.obj_hist, hh])
                np.save(OBJECT_FILE, self.obj_hist)
                print(f"obiect: instanta {len(self.obj_hist)} salvata", flush=True)
        if self.obj_hist is None:
            return mask
        track = self.last_obj if closed and self.last_obj is not None else None
        keep = np.zeros_like(mask)
        best, best_score = None, None  # focus: the one blob that IS the object (box + shade measurement)
        for i in range(1, n):
            blob = labels == i
            if blob.mean() > OBJ_MAX_AREA:  # the scene moved / background is stale: never the object
                continue
            score = None
            # tracked while shaded; not a blob grown much bigger than the object (stale background)
            if track is not None and (blob & track).any() and blob.sum() <= 3 * max(self.focus_size, 1):
                score = -float((blob & track).sum())  # more overlap = better, always beats a colour match
            else:
                hh = hist(blob)
                d = 9.0 if hh is None else min(cv2.compareHist(v, hh, cv2.HISTCMP_BHATTACHARYYA) for v in self.obj_hist)
                if d < OBJ_MAX_DIST:
                    score = d  # closest colours = best
            if score is not None:
                keep[blob] = 1
                if best_score is None or score < best_score:
                    best, best_score = blob, score
        self.focus = best
        if best is not None:
            self.focus_size = int(best.sum())
        # dilated so a slightly moving object still overlaps next frame
        # (kept through a frame or two of flap swinging while closed)
        if keep.any():
            self.last_obj = cv2.dilate(keep, np.ones((3, 3), np.uint8)).astype(bool)
        elif not closed:
            self.last_obj = None
        return keep

    STATES = [0] + [1 << i for i in range(SHUTTERS)]  # all open, then each shutter closed alone

    def learn(self, gray):
        """Background sequence, driven from here because it moves the shutters: all open, then each shutter
        closed alone (wait SETTLE_FRAMES, average LEARN_FRAMES). Combinations aren't filmed: two flaps'
        shadow is the union of both, i.e. the darker of their backgrounds at every pixel."""
        step, n, acc = self.learning
        states = self.STATES
        info = [f"fundal {step + 1}/{len(states)}: inchise {names(states[step])}"] * SHUTTERS
        if n < 0:  # servo moving / exposure + focus settling
            self.learning = (step, n + 1, None)
            return 0, None, info
        acc = gray if acc is None else acc + (gray - acc) / (n + 1)
        if n + 1 < LEARN_FRAMES:
            self.learning = (step, n + 1, acc)
            return 0, None, info
        self.parts.append(acc)
        if step + 1 < len(states):
            move(states[step + 1], states[step], quiet=True)
            self.learning = (step + 1, -SETTLE_FRAMES, None)
            return 0, None, info
        move(0, states[step])
        bg = np.empty((1 << SHUTTERS,) + acc.shape, np.float32)
        for state, part in zip(states, self.parts):
            bg[state] = part
        for m in range(3, 1 << SHUTTERS):
            if m & (m - 1):  # two or more shutters closed
                bg[m] = np.min([bg[1 << i] for i in range(SHUTTERS) if m >> i & 1], axis=0)
        shaded = shade_maps(bg)
        if self.auto_bg and max(shaded[1 << i].mean() for i in range(SHUTTERS)) > 0.6:
            # one flap can't shade most of the image: someone moved/leaned in while filming -> keep the old one
            print("fundal: actualizarea automata arata gresit (cineva in cadru?) - pastrez fundalul vechi", flush=True)
            self.learning, self.learned_at = None, time.monotonic()
            return 0, None, info
        self.bg, self.learning, self.shaded = bg, None, shaded
        self.learned_at = time.monotonic()
        np.save(BG_FILE, self.bg)
        print("fundal invatat si salvat; umbra fiecarui oblon: " + ", ".join(
            f"{s}: {self.shaded[1 << (s - 1)].mean():.0%}" for s in range(1, SHUTTERS + 1)), flush=True)
        return 0, None, info

    def __call__(self, frame, closed=0):
        result = self.detect(frame, closed)
        now = time.monotonic()
        busy = self.learning or self.shadow_until or self.auto_until
        if result[1] is not None or closed or busy:  # object (or work) in view: not empty
            self.empty_since = now
        elif SHADE and now - self.empty_since > EMPTY_SECONDS and now - self.learned_at > REFRESH_SECONDS:
            self.refresh = True  # sun moved: re-film backgrounds + shadow maps while nobody needs the shutters
            print("fundal: actualizare automata (lumina s-a schimbat)", flush=True)
        return result

    def recall(self, cell):
        """What worked at this position or the nearest remembered one around it (neighbouring cells)."""
        r, c = map(int, cell.split(","))
        near = []
        for key, (combo, cov, *when) in self.memory.items():
            kr, kc = map(int, key.split(","))
            d = max(abs(kr - r), abs(kc - c))
            if d <= 1 and cov >= SHADE_MIN and bin(combo).count("1") <= MAX_CLOSED:
                near.append((d, -cov, combo, cov, when[0] if when else 0.0))
        return min(near)[2:] if near else None

    def shade_loop(self, obj, fm, closed, front):
        """frame -> (shutters to close, labels). Phases: 'ref' (all open: how bright is each part of the object),
        'try' (closed what it believes in, measuring), 'done' (keep the best, remembered for this position)."""
        ys, xs = np.nonzero(obj)
        cen = np.array([ys.mean(), xs.mean()])
        s = self.s
        if s is not None:  # still where it was measured? (overlap, not centre: shade changes its outline)
            still = (obj & s["obj"]).sum() >= 0.3 * s["obj"].sum()
            s["miss"] = 0 if still else s["miss"] + 1
            if s["miss"] > (0 if s["phase"] == "ref" else LOST_FRAMES):  # while measuring it lit: must be still
                if s["phase"] != "ref":
                    print(f"umbra: obiectul s-a mutat (inchise {names(closed)}) - caut din nou", flush=True)
                s = None
        if s is None:
            cell = f"{int(cen[0]) // CELL},{int(cen[1]) // CELL}"
            s = self.s = {"cen": cen, "obj": obj, "cell": cell, "phase": "ref", "acc": [], "tried": {}, "miss": 0}
            known = self.recall(cell)
            if known and time.time() - known[2] < TRUST_SECONDS:  # worked here a moment ago: close at once
                s["phase"], s["best"], s["tried"] = "done", known[0], {known[0]: known[1]}
                print(f"umbra: pozitia {cell} cunoscuta - inchid direct {names(known[0])}", flush=True)
        o = s["obj"]
        around = ~cv2.dilate(o.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        lum = (fm + 1) / (np.median(fm[around]) + 1)  # brightness vs. the rest of the board (cancels auto-exposure)
        settled = self.since >= SETTLE_FRAMES

        def measured():  # average MEASURE_FRAMES settled frames; None while still collecting
            if not settled:
                return None
            s["acc"].append(lum)
            if len(s["acc"]) < MEASURE_FRAMES:
                return None
            m, s["acc"] = np.mean(s["acc"], axis=0), []
            return m

        def cover(m):
            return (o & (m / s["ref"] < SHADE_RATIO)).sum() / o.sum()

        if s["phase"] == "ref":
            if closed:
                return 0, ["deschid: masor obiectul"] * SHUTTERS
            m = measured()
            if m is None:
                return 0, ["masor obiectul in lumina"] * SHUTTERS
            s["ref"] = m
            known = self.recall(s["cell"])
            s["goal"] = known[0] if known and known[1] >= SHADE_MIN else (pick_shade(o, self.shaded) or front or 1)
            s["phase"] = "try"
            print(f"umbra: pozitia {s['cell']}, incerc {names(s['goal'])}" + (" (din memorie)" if known else ""), flush=True)
        if s["phase"] == "try":
            goal = s["goal"]
            if closed != goal:
                return goal, [f"inchid {names(goal)}"] * SHUTTERS
            m = measured()
            if m is None:
                return goal, [f"verific {names(goal)}"] * SHUTTERS
            c = s["tried"][goal] = cover(m)
            print(f"umbra: {names(goal)} acopera {c:.0%} din obiect", flush=True)
            if bin(goal).count("1") == 1:  # a single shutter: fix its shadow map here
                self.shaded[goal][o] = (m / s["ref"] < SHADE_RATIO)[o]
                self.shaded = union_maps(self.shaded)
            rest = [1 << i for i in range(SHUTTERS) if not goal >> i & 1] if bin(goal).count("1") < MAX_CLOSED else []
            if c < SHADE_ENOUGH and rest:  # not enough: also close the next most likely shutter
                dist = lambda b: abs((b.bit_length() - 0.5) * obj.shape[1] / SHUTTERS - cen[1])
                s["goal"] = goal | min(rest, key=lambda b: (-(self.shaded[goal | b] & o).sum(), dist(b)))
                return s["goal"], [f"{names(goal)}: {c:.0%}, adaug inca unul"] * SHUTTERS
            best = max(s["tried"], key=lambda g: (s["tried"][g] - 0.05 * bin(g).count("1")))  # fewer flaps if ~equal
            cb = s["tried"][best]
            s["best"], s["phase"] = (best if cb >= SHADE_MIN else front or best), "done"
            if cb >= SHADE_MIN:
                self.memory[s["cell"]] = [best, round(float(cb), 2), time.time()]
                MEMORY_FILE.write_text(json.dumps(self.memory))
            print(f"umbra: aleg {names(s['best'])} ({cb:.0%})" + (f"; tin minte pentru pozitia {s['cell']}"
                  if cb >= SHADE_MIN else " - nimic nu umbreste destul, inchid ce e in fata"), flush=True)
        best = s["best"]
        c = s["tried"].get(best)
        txt = f"umbrit {c:.0%}" if c is not None else "nimic nu umbreste -> in fata"
        return best, [txt if best >> i & 1 else "" for i in range(SHUTTERS)]

    def detect(self, frame, closed=0):
        self.since = self.since + 1 if closed == self.prev_closed else 0
        self.prev_closed = closed
        small = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2))  # half size: 4x less work
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
        if self.bg is not None and gray.shape != self.bg.shape[1:]:  # other resolution
            self.relearn = True
        if self.relearn or self.refresh:
            if self.relearn:
                self.shadow = None
                SHADOW_FILE.unlink(missing_ok=True)  # shadow stats belong to the old background
            self.auto_bg = self.refresh and not self.relearn  # automatic: may be thrown away if it looks wrong
            self.relearn = self.refresh = False
            self.parts = []
            move(0)
            self.learning = (0, -SETTLE_FRAMES, None)
        if self.learning:
            self.s = None
            return self.learn(gray)

        # Compare every 8x8 block's TEXTURE with the background (normalised cross-correlation).
        # A shadow only scales brightness, so the texture still correlates (ncc ~ 1) -> ignored.
        # An object hides the board's texture (ncc low) -> detected.
        fb, bb = blocks(gray), blocks(self.bg[closed])
        fm, bm = fb.mean(-1), bb.mean(-1)
        fd, bd = fb - fm[..., None], bb - bm[..., None]
        fs, bs = np.sqrt((fd ** 2).mean(-1)), np.sqrt((bd ** 2).mean(-1))
        ncc = (fd * bd).mean(-1) / (fs * bs + 1e-6)
        ratio = (fm + 1) / (bm + 1)
        ratio /= np.median(ratio)  # cancel global light changes
        textured = bs > TEXTURE

        if self.shadow_request:  # start a shadow-teaching session
            self.shadow_request, self.shadow_until = False, time.monotonic() + SHADOW_SECONDS
            self.acc = {"min_ncc": np.ones_like(ncc), "min_ratio": np.ones_like(ratio), "max_fs": np.zeros_like(fs)}
            print(f"umbre: invat {SHADOW_SECONDS} s - fa umbre, fara obiecte in cadru", flush=True)
        if self.shadow_until:
            a = self.acc
            np.minimum(a["min_ncc"], np.where(textured, ncc, 1.0), out=a["min_ncc"])
            np.minimum(a["min_ratio"], ratio, out=a["min_ratio"])
            np.maximum(a["max_fs"], np.where(textured, 0.0, fs), out=a["max_fs"])
            left = self.shadow_until - time.monotonic()
            if left > 0:
                return 0, None, [f"umbre: {left:.0f}s"] * SHUTTERS
            # spread each block's worst case to its neighbours: a shadow seen here can also fall next door
            k3 = np.ones((3, 3), np.uint8)
            self.shadow = {"min_ncc": cv2.erode(a["min_ncc"], k3), "min_ratio": cv2.erode(a["min_ratio"], k3),
                           "max_fs": cv2.dilate(a["max_fs"], k3)}
            np.savez(SHADOW_FILE, **self.shadow)
            self.shadow_until = 0.0
            touched = (self.shadow["min_ratio"] < 0.97).mean()
            print(f"umbre invatate si salvate ({touched:.0%} din imagine a fost umbrita)", flush=True)

        # thresholds: defaults, made more tolerant only where a taught shadow needed it
        ncc_thr, dark_thr, fs_thr = np.full_like(ncc, NCC_MIN), np.full_like(ratio, 0.25), np.full_like(fs, 3 * TEXTURE)
        if self.shadow is not None:
            sh = self.shadow
            ncc_thr = np.maximum(np.minimum(ncc_thr, sh["min_ncc"] - 0.1), NCC_FLOOR)
            seen = sh["min_ratio"] < 0.97  # blocks a shadow actually darkened: dark objects can be told apart
            dark_thr = np.where(seen, np.maximum(sh["min_ratio"] * 0.85, DARK_FLOOR), dark_thr)
            fs_thr = np.maximum(fs_thr, sh["max_fs"] * 1.3)
        # flat background (no texture to compare): object if it got brighter (shadows never do),
        # darker than any shadow, or texture appeared on it
        flat_obj = ~textured & ((ratio > 1.25) | (ratio < dark_thr) | (fs > fs_thr))
        mask = ((textured & (ncc < ncc_thr)) | flat_obj).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # drop lone noisy blocks
        if self.obj_clear:
            self.obj_clear, self.obj_hist, self.last_obj = False, None, None
            OBJECT_FILE.unlink(missing_ok=True)
            print("obiect: instante sterse - reactionez la orice obiect", flush=True)
        if self.auto_request:
            self.auto_request, self.auto_until = False, time.monotonic() + OBJ_AUTO_SECONDS
            self.auto_prev = self.auto_saved = None
            self.auto_still = 0
            print(f"obiect: invat automat {OBJ_AUTO_SECONDS:.0f} s - muta obiectul si lasa-l nemiscat cate o clipa", flush=True)
        if self.auto_until:
            result = self.auto_capture(mask, small, gray, self.bg[closed], closed)
            if result:
                return result
        self.focus = None
        if self.obj_request or self.obj_hist is not None:
            mask = self.object_filter(mask, small, gray, self.bg[closed], closed)

        w, total = mask.shape[1], int(mask.sum())
        if total < MIN_BLOCKS:
            s = self.s
            if s is not None and s["phase"] != "ref" and s["miss"] < LOST_FRAMES:
                s["miss"] += 1  # not seen for a moment (in shade): keep the shutters as they are
                return closed, None, ["obiect in umbra"] * SHUTTERS
            self.s = None
            return 0, None, ["-"] * SHUTTERS
        shares = [mask[:, w * i // SHUTTERS: w * (i + 1) // SHUTTERS].sum() / total for i in range(SHUTTERS)]
        info = [f"{f:.0%} din obiect" for f in shares]  # where the object is, by zone
        top = sorted(range(SHUTTERS), key=lambda i: -shares[i])[:MAX_CLOSED]  # biggest shares only
        zones = sum(1 << i for i in top if shares[i] >= ZONE_SHARE)
        obj = self.focus if self.focus is not None else mask.astype(bool)  # box = the object itself
        ys, xs = np.nonzero(obj)
        k = 2 * BLOCK  # block index -> full-size pixels
        box = (xs.min() * k, ys.min() * k, (xs.max() - xs.min() + 1) * k, (ys.max() - ys.min() + 1) * k)
        if SHADE:  # straight from the shadow maps: which shutters' shadow falls where the object is
            zones, info = self.shade_loop(obj, fm, closed, zones)
        return zones, box, info


def _check_shade_loop():
    """Stale maps say nothing shades the object; really 2 shades its left half and 3 its right half.
    The loop must try what it believes, add a shutter, keep 2+3 and next time go straight to 2+3."""
    global MEMORY_FILE
    import tempfile
    saved, MEMORY_FILE = MEMORY_FILE, Path(tempfile.mkdtemp()) / "m.json"
    p = Presence.__new__(Presence)
    p.s, p.memory, p.shaded = None, {}, np.zeros((8, 6, 12), bool)
    obj = np.zeros((6, 12), bool); obj[2:5, 8:11] = True
    real = {2: obj & (np.arange(12) < 9), 4: obj & (np.arange(12) >= 9)}
    for run in range(2):
        closed, moves, p.since = 0, [], SETTLE_FRAMES
        for _ in range(400):
            dark = np.zeros((6, 12), bool)
            for b, sh in real.items():
                dark |= sh if closed & b else False
            fm = np.where(dark, 40.0, 200.0)
            goal, _ = p.shade_loop(obj, fm, closed, 4)
            if goal != closed:
                closed, p.since = goal, 0
                moves.append(goal)
            else:
                p.since += 1
        assert closed == 6, (run, moves)
        p.s = None
        if run:
            assert moves == [6], moves  # remembered: one move, no searching
    p.memory = {"5,5": [2, 0.9], "4,6": [4, 0.8], "9,9": [1, 1.0]}
    assert p.recall("5,5")[:2] == (2, 0.9) and p.recall("5,6")[:2] == (2, 0.9) and p.recall("7,7") is None
    MEMORY_FILE = saved


import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):  # quiet: not real shutters
    _check_shade_loop()


def blocks(img):
    """(H, W) -> (H/B, W/B, B*B): pixels of each BLOCK x BLOCK tile."""
    h, w = img.shape[0] // BLOCK * BLOCK, img.shape[1] // BLOCK * BLOCK
    return img[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).swapaxes(1, 2).reshape(h // BLOCK, w // BLOCK, -1)


class AI:
    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter
        labels = Path(__file__).with_name("labelmap.txt").read_text().splitlines()  # line 0 is "???"
        if TARGET not in labels:
            raise SystemExit(f"'{TARGET}' nu e in labelmap.txt")
        self.target_id = labels.index(TARGET) - 1
        self.it = Interpreter(model_path=str(Path(__file__).with_name("ssd_mobilenet_coco.tflite")), num_threads=4)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        # SSD post-process outputs, sorted by name: boxes, classes, scores, count
        self.out = [o["index"] for o in sorted(self.it.get_output_details(), key=lambda o: o["name"])]

    def reset(self):
        pass

    def __call__(self, frame, closed=0):
        h, w = frame.shape[:2]
        ih, iw = self.inp["shape"][1:3]
        self.it.set_tensor(self.inp["index"], cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (iw, ih))[None])
        self.it.invoke()
        boxes, classes, scores = (self.it.get_tensor(i)[0] for i in self.out[:3])
        best = None
        for (y0, x0, y1, x1), c, s in zip(boxes, classes, scores):
            if int(c) == self.target_id and s >= 0.5 and (best is None or s > best[0]):
                best = (s, (int(x0 * w), int(y0 * h), int((x1 - x0) * w), int((y1 - y0) * h)))
        if not best:
            return 0, None, [""] * SHUTTERS
        x, y, bw, _ = best[1]
        return 1 << (zone_for(x + bw / 2, w, SHUTTERS) - 1), best[1], [f"{TARGET} {best[0]:.0%}"] * SHUTTERS


detector = AI() if MODE == "ai" else Presence()

cam = cv2.VideoCapture(CAMERA)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cam.isOpened():
    raise SystemExit(f"Camera {CAMERA} nu poate fi deschisa (webcam USB conectat?)")
# Exposure: auto by default; set from the page (- / +) it is fixed and saved. A fixed, slightly dark
# exposure keeps white paper from burning out and gives a shadow the same depth every time
# (auto-exposure re-adjusts whenever a flap closes). C920: 3..2047, units of 0.1 ms.
EXPOSURE_FILE = Path(__file__).with_name("exposure.txt")
exposure = {"value": None, "pending": None}


def set_exposure(value):
    if value is None:
        cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)  # V4L2: 3 = auto (aperture priority), 1 = manual
        EXPOSURE_FILE.unlink(missing_ok=True)
    else:
        value = max(3, min(2047, int(value)))
        cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        cam.set(cv2.CAP_PROP_EXPOSURE, value)
        EXPOSURE_FILE.write_text(str(value))
    exposure["value"] = value
    print(f"expunere: {value or 'auto'}", flush=True)


if isinstance(CAMERA, int):
    set_exposure(int(EXPOSURE_FILE.read_text()) if EXPOSURE_FILE.exists() else None)
    cam.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    for _ in range(60):  # let auto-exposure and autofocus settle before learning the background
        cam.read()

# --- live feed: latest annotated JPEG, served as MJPEG -------------------------------------
latest = {"jpg": None}
new_frame = threading.Condition()
PAGE = b"""<!doctype html><meta name=viewport content="width=device-width">
<title>Obloane</title><body style="margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center">
<h2>Obloane - live</h2><img src="/stream" style="max-width:100%"><p>
<a href="/background" style="color:#8cf">1. Reinvata fundalul (~10 s)</a> - scoate TOATE obiectele din cadru inainte; obloanele se inchid pe rand (se reface si singur cand cadrul e gol)<br><br>
<a href="/shadows" style="color:#8cf">2. Invata umbrele (10 s)</a> - fa umbre cu mana / lampa peste toata placa, FARA obiecte in cadru<br><br>
<a href="/object_auto" style="color:#8cf">3. Invata obiectul automat (15 s)</a> - pune obiectul, ia mana, asteapta o clipa,
apoi muta-l / roteste-l in alt loc si iar ia mana; fiecare pozitie noua devine o instanta<br>
<a href="/object" style="color:#8cf">sau adauga o singura instanta</a> - pune DOAR obiectul pe placa (fara mana in cadru) si apasa;
muta-l / roteste-l si apasa din nou, in cat mai multe locuri (5-10 instante)<br>
<a href="/forget" style="color:#f88">sterge toate instantele</a><br><br>
Expunere: <a href="/exposure?d=down" style="color:#8cf">[ - mai intunecat ]</a> &nbsp;
<a href="/exposure?d=auto" style="color:#8cf">[ auto ]</a> &nbsp; <a href="/exposure?d=up" style="color:#8cf">[ + mai luminos ]</a><br>
<small>alege-o asa incat hartia sa nu fie complet alba, apoi reinvata fundalul (1) si umbrele (2)</small>"""


class Feed(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/background", "/shadows", "/object", "/forget", "/object_auto") or self.path.startswith("/exposure?d="):
            if self.path.startswith("/exposure?d="):
                exposure["pending"] = self.path.split("=", 1)[1]  # main loop owns the camera
            elif self.path == "/background":
                detector.reset()
                print("fundal: reinvatare", flush=True)
            elif self.path == "/object_auto" and hasattr(detector, "auto_object"):
                detector.auto_object()
            elif self.path == "/forget" and hasattr(detector, "forget_object"):
                detector.forget_object()
            elif self.path == "/object" and hasattr(detector, "learn_object"):
                detector.learn_object()
            elif self.path == "/shadows" and hasattr(detector, "learn_shadows"):
                detector.learn_shadows()
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()
            return
        if self.path != "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(PAGE)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
        self.end_headers()
        try:
            while True:
                with new_frame:
                    new_frame.wait(timeout=2)
                    jpg = latest["jpg"]
                if jpg:
                    self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass  # browser tab closed

    def log_message(self, *args):
        pass


threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", PORT), Feed).serve_forever, daemon=True).start()
print(f"Live feed: http://<ip-placa>:{PORT}  (mod: {MODE})", flush=True)


def draw(frame, box, closed, info):
    h, w = frame.shape[:2]
    for i in range(SHUTTERS):
        x0, x1 = w * i // SHUTTERS, w * (i + 1) // SHUTTERS
        is_closed = closed >> i & 1
        if is_closed and not SHADE:  # tint the closed shutter's zone red (SHADE: zones aren't shutters)
            frame[:, x0:x1] = (frame[:, x0:x1] * 0.7 + [0, 0, 70]).astype("uint8")
        if i:
            cv2.line(frame, (x0, 0), (x0, h), (255, 255, 255), 2)
        color = (0, 0, 255) if is_closed else (0, 255, 0)
        cv2.putText(frame, f"{i + 1} {'INCHIS' if is_closed else 'deschis'}", (x0 + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, info[i], (x0 + 10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if box:
        x, y, bw, bh = (int(v) for v in box)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 0, 255), 3)
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if ok:
        with new_frame:
            latest["jpg"] = jpg.tobytes()
            new_frame.notify_all()


state = {"closed": 0, "candidate": 0, "streak": 0, "t0": time.monotonic(), "frames": 0, "hold": 0}
move(0)  # all shutters open while nothing is in front of them

while True:
    ok, frame = cam.read()
    if not ok:
        time.sleep(0.1)
        continue
    if MIRROR:
        frame = cv2.flip(frame, 1)
    request, exposure["pending"] = exposure["pending"], None
    if request == "auto":
        set_exposure(None)
    elif request in ("up", "down"):
        current = exposure["value"] or cam.get(cv2.CAP_PROP_EXPOSURE) or 250
        set_exposure(current * 1.4 if request == "up" else current / 1.4)
    zone, box, info = detector(frame, state["closed"])
    # overlay after detection so the text is never seen as an object
    views = getattr(detector, "obj_hist", None)
    cv2.putText(frame, f"obiect: {len(views) if views is not None else 'oricare'}", (frame.shape[1] - 170, frame.shape[0] - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.putText(frame, f"expunere {exposure['value'] or 'auto'}", (frame.shape[1] - 170, frame.shape[0] - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    # debounce: act only when the same set of zones (or "nothing") is seen STABLE_FRAMES in a row
    # right after a shutter moved the scene is still changing (flap swinging, exposure/focus adapting): ignore it
    if state["hold"]:
        state["hold"] -= 1
        zone, state["streak"] = state["closed"], 0
    state["streak"] = state["streak"] + 1 if zone == state["candidate"] else 1
    state["candidate"] = zone
    if bin(zone).count("1") > MAX_CLOSED:  # safety net: never all three
        zone = state["closed"]
    if state["streak"] == STABLE_FRAMES and zone != state["closed"]:
        move(zone, state["closed"])
        state["closed"], state["hold"] = zone, SETTLE_FRAMES

    draw(frame, box, state["closed"], info)

    # if the App Lab app was down (commands lost), re-send every shutter's target once it's back
    if not relay_ok["ok"] and state["frames"] % 30 == 0:
        move(state["closed"], quiet=True)
        if relay_ok["ok"]:
            print("releu servo inapoi: obloane resincronizate", flush=True)

    state["frames"] += 1
    if state["frames"] % 100 == 0:
        fps = state["frames"] / (time.monotonic() - state["t0"])
        print(f"{fps:.1f} fps, obloane inchise: {names(state['closed'])}", flush=True)
