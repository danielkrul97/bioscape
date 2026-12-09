#!/usr/bin/env python3
"""Automatic cinematographer for a running renderer (made for the YouTube stream).

Films the population over the MCP port as one slow, mostly uncut take: low
flyovers, arcs around colonies, descents, reveals and portraits, joined by
crane flights and the occasional cut. The camera glides after a damped track
of a cell or of the local crowd, so a death never breaks a shot. Only the
camera and the HUD are touched, never the simulation.

    python3 scripts/camera_director.py              # 127.0.0.1:7433
    python3 scripts/camera_director.py --health     # exit 0 = answering, cells alive
    python3 scripts/camera_director.py --self-test
"""
import argparse
import json
import math
import os
import random
import socket
import sys
import threading
import time
from collections import deque

# Mirror CAMERA_OFFSET_DISTANCE, CAMERA_SCALE_MIN, WORLD_HALF, CELL_RADIUS.
BASE_DISTANCE = 2400.0
MIN_DISTANCE = 0.05 * BASE_DISTANCE
WORLD = (960.0, 540.0)
CELL_RADIUS = 5.0

SCENES = ["vista", "flyover", "arc", "portrait", "reveal", "descent", "vigil", "flyover", "arc", "portrait", "descent", "arc"]
WARM_UP = 1.5  # seconds the next subject is tracked before the camera turns to it
MOURNING = 1.6  # seconds the camera stays where a subject died before drifting on


class ToolError(Exception):
    pass


class Rpc:
    """One connection; the renderer answers once per frame, so a call is also a frame sync."""

    def __init__(self, port):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=15)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.lines = self.sock.makefile("r", encoding="utf-8")
        self.id = 0
        self._send("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                  "clientInfo": {"name": "camera-director", "version": "2"}})
        self._read()
        self.sock.sendall(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')

    def _send(self, method, params):
        self.id += 1
        msg = {"jsonrpc": "2.0", "id": self.id, "method": method, "params": params}
        self.sock.sendall((json.dumps(msg) + "\n").encode())

    def _read(self):
        while True:
            line = self.lines.readline()
            if not line:
                raise ConnectionError("renderer closed the connection")
            msg = json.loads(line)
            if msg.get("id") == self.id:
                return msg

    def post(self, name, **args):
        self._send("tools/call", {"name": name, "arguments": args})

    def reply(self):
        msg = self._read()
        if "error" in msg:
            raise ToolError(msg["error"])
        text = next((c["text"] for c in msg["result"]["content"] if c.get("type") == "text"), "null")
        if msg["result"].get("isError"):
            raise ToolError(text)
        return json.loads(text)

    def call(self, name, **args):
        self.post(name, **args)
        return self.reply()


def clamp(x, lo, hi):
    return min(max(x, lo), hi)


def mix(a, b, w):
    return a + (b - a) * w


def smootherstep(u):
    u = clamp(u, 0.0, 1.0)
    return u * u * u * (u * (6 * u - 15) + 10)


class Scout(threading.Thread):
    """Keeps a fresh population snapshot and the typical body diameter."""

    QUERIES = [("random", True, 500), ("energy", False, 30)]

    def __init__(self, port):
        super().__init__(daemon=True)
        self.rpc = Rpc(port)
        self.cells, self.body, self.error = [], 12.0, None

    def run(self):
        try:
            while True:
                genes = self.rpc.call("get_stats")["genes"]
                size = (genes["body_length"]["mean"] + genes["body_width"]["mean"]) / 2
                self.body = clamp(2 * CELL_RADIUS * size, 10.0, 45.0)
                for _ in range(8):
                    rows = {}
                    for key, descending, limit in self.QUERIES:
                        page = self.rpc.call("list_cells", sort_by=key, descending=descending, limit=limit)
                        rows.update((r["id"], r) for r in page["rows"])
                    self.cells = list(rows.values())
                    time.sleep(1.5)
        except Exception as e:  # surfaced by the camera loop, which restarts
            self.error = e


class Neighbors:
    def __init__(self, cells, size):
        self.size, self.grid = size, {}
        for c in cells:
            self.grid.setdefault((int(c["x"] // size), int(c["y"] // size)), []).append(c)

    def near(self, x, y, radius):
        gx, gy = int(x // self.size), int(y // self.size)
        return [o for i in (-1, 0, 1) for j in (-1, 0, 1) for o in self.grid.get((gx + i, gy + j), ())
                if math.hypot(o["x"] - x, o["y"] - y) <= radius]


class Subject:
    """Damped track of one cell or, with `cell=None`, of the crowd within `radius`.

    A second-order loop with velocity feed-forward: no lag behind a steady
    swimmer, no jerk when the target jumps. When the cell dies the track rests,
    then drifts over to whoever lives nearby.
    """

    SMOOTH = 0.3

    def __init__(self, pos, radius, cell=None):
        self.p, self.v = list(pos), [0.0, 0.0, 0.0]
        self.goal, self.soft = list(pos), list(pos)
        self.radius, self.cell, self.lost = radius, cell, None

    def region(self):
        return {"x": self.p[0], "y": self.p[1], "radius": self.radius * (1.6 if self.cell else 1.0)}

    def aim(self, rows, now):
        near = []
        for r in rows:
            # The world wraps; take the image next to the track.
            dx = r["x"] - self.p[0] - 2 * WORLD[0] * round((r["x"] - self.p[0]) / (2 * WORLD[0]))
            dy = r["y"] - self.p[1] - 2 * WORLD[1] * round((r["y"] - self.p[1]) / (2 * WORLD[1]))
            if r["id"] == self.cell:
                self.lost = None
                return [self.p[0] + dx, self.p[1] + dy, r["z"]]
            near.append((max(1 - (dx * dx + dy * dy) / self.radius ** 2, 0.0) ** 2, dx, dy, r["z"]))
        if self.cell is not None:
            self.lost = self.lost or now
            if now - self.lost < MOURNING:
                return self.goal
            self.cell = None
        total = sum(n[0] for n in near)
        if total < 1e-3:
            return self.goal
        return [self.p[0] + sum(n[0] * n[1] for n in near) / total, self.p[1] + sum(n[0] * n[2] for n in near) / total,
                sum(n[0] * n[3] for n in near) / total]

    def update(self, rows, dt, now):
        goal = self.aim(rows, now)
        self.goal = [clamp(goal[0], 60 - WORLD[0], WORLD[0] - 60), clamp(goal[1], 60 - WORLD[1], WORLD[1] - 60), goal[2]]
        omega = 3.0 if self.cell is not None and self.lost is None else 1.1
        blend = 1 - math.exp(-dt / self.SMOOTH)
        error = []
        for k in range(3):
            self.soft[k] += (self.goal[k] - self.soft[k]) * blend
            error.append(self.soft[k] - self.p[k])
        # A far goal pulls no harder than a near one: drift, never lunge.
        reach = math.hypot(*error)
        limit = min(1.0, 0.5 * self.radius / reach) if reach > 0 else 1.0
        for k in range(3):
            self.v[k] += omega * omega * error[k] * limit * dt
            self.p[k] += (self.v[k] + 1.8 * omega * error[k] * limit) * dt

    def at(self):
        return [self.p[k] + self.v[k] * self.SMOOTH for k in range(3)]


class Glide:
    """A straight dolly track, independent of any cell."""

    cell = None

    def __init__(self, pos, heading=0.0, speed=0.0):
        self.p = list(pos)
        self.v = [math.sin(heading) * speed, math.cos(heading) * speed, 0.0]

    def region(self):
        return None

    def update(self, _rows, dt, _now):
        for k in range(3):
            self.p[k] += self.v[k] * dt

    def at(self):
        return self.p


class Move:
    """A shot: a track plus lens, height, angle and sweep drifting from start to end values."""

    def __init__(self, kind, track, secs, height, pitch, fov, yaw, sweep=0.0, cut=False, hud=False, note=""):
        self.kind, self.track, self.secs, self.cut, self.hud, self.note = kind, track, secs, cut, hud, note
        self.height, self.pitch, self.fov, self.yaw, self.sweep = height, pitch, fov, yaw, sweep
        self.began = 0.0
        self.phase = random.uniform(0, 100)

    def view(self, now):
        """[x, y, z, yaw, pitch, log height, fov]. Keeps drifting past both ends, so flights join it in motion."""
        t = now - self.began
        u = clamp(t / self.secs, -0.6, 1.6)
        h = math.exp(mix(math.log(self.height[0]), math.log(self.height[1]), u))
        s = t + self.phase
        yaw = self.yaw + self.sweep * u + 0.006 * math.sin(0.41 * s) + 0.003 * math.sin(1.07 * s)
        pitch = clamp(mix(*self.pitch, u), 0.14, 1.4) + 0.004 * math.sin(0.53 * s)
        x, y, z = self.track.at()
        if isinstance(self.track, Subject):
            # Leave room in front of the swimmer.
            vx, vy, _ = self.track.v
            lead = 0.2 * h * math.tanh((vx * math.cos(yaw) - vy * math.sin(yaw)) / 60)
            x, y = x + math.cos(yaw) * lead, y - math.sin(yaw) * lead
        return [x, y, z, yaw, pitch, math.log(h), mix(*self.fov, clamp(u, 0, 1))]


class Flight:
    def __init__(self, now, a, b):
        va, vb = a.view(now), b.view(now)
        travel = math.dist(va[:2], vb[:2])
        self.crest = max(0.0, math.log(clamp(0.9 * travel, 1.0, 650.0)) - (va[5] + vb[5]) / 2)
        self.secs = min(5.0 + 1.5 * self.crest + travel / 300, 11.0)
        self.began = now

    def view(self, now, a, b):
        u = (now - self.began) / self.secs
        w, arch = smootherstep(u), math.sin(math.pi * clamp(u, 0, 1)) ** 2
        out = [mix(p, q, w) for p, q in zip(a.view(now), b.view(now))]
        out[4] += 0.14 * self.crest * arch
        out[5] += self.crest * arch
        return out


def lens(log_h, fov):
    """(distance, fov): the wanted lens, or a longer one where the camera cannot get close enough."""
    half = math.exp(log_h) / 2
    fov = min(fov, 2 * math.degrees(math.atan(half / (1.02 * MIN_DISTANCE))))
    return half / math.tan(math.radians(fov / 2)), fov


class Composer:
    """Finds subjects for each kind of shot."""

    def __init__(self):
        self.visited, self.scene = deque(maxlen=4), 0

    def crowds(self, cells, body):
        """Cells in the thick of things, densest first, away from recent locations and the world edge."""
        hood = Neighbors(cells, 2.6 * body)
        inner = [c for c in cells if abs(c["x"]) < 760 and abs(c["y"]) < 390]
        fresh = [c for c in inner if all(math.hypot(c["x"] - x, c["y"] - y) > 230 for x, y in self.visited)]
        return sorted(fresh or inner, key=lambda c: -len(hood.near(c["x"], c["y"], 2.6 * body)))

    def runway(self, cells, yaw, length):
        """(start, heading) of a straight flight over as many cells as possible without a sharp turn."""
        best = (-1.0, (0.0, 0.0), yaw)
        for _ in range(60):
            heading = yaw + random.uniform(-1.6, 1.6)
            x, y = random.uniform(-750, 750), random.uniform(-380, 380)
            dx, dy = math.sin(heading), math.cos(heading)
            if abs(x + dx * length) > 780 or abs(y + dy * length) > 400:
                continue
            seen = 0
            for c in cells:
                along, aside = (c["x"] - x) * dx + (c["y"] - y) * dy, (c["x"] - x) * dy - (c["y"] - y) * dx
                seen += 0 < along < length + 250 and abs(aside) < 110
            best = max(best, (seen * (1 - 0.15 * abs(heading - yaw)), (x, y), heading))
        return best[1], best[2]

    def compose(self, kind, cells, body, yaw):
        at = lambda c: (c["x"], c["y"], c["z"])
        turn = random.choice((-1, 1))
        if kind == "vista" or not cells:
            c = random.choice(cells) if cells else dict(x=0.0, y=0.0, z=-90.0)
            track = Glide((c["x"] * 0.4, c["y"] * 0.3, -80.0), yaw, 14.0)
            return Move("vista", track, 18, (640, 520), (0.44, 0.54), (46, 46), yaw + 0.3 * turn, 0.35 * turn, hud=True, note=f"{len(cells)} cells")
        if kind == "flyover":
            (x, y), heading = self.runway(cells, yaw, 520.0)
            return Move(kind, Glide((x, y, -85.0), heading, 24.0), 20, (7.5 * body, 6.2 * body), (0.4, 0.33), (56, 60), heading, 0.12 * turn)
        if kind == "vigil":
            dying = [c for c in cells if c["energy"] < 8 and abs(c["x"]) < 850 and abs(c["y"]) < 440]
            if not dying:
                return None
            c = random.choice(sorted(dying, key=lambda c: -c["energy"])[:4])
            return Move(kind, Subject(at(c), 3 * body, c["id"]), 11, (3.6 * body, 2.9 * body), (0.34, 0.26), (38, 38),
                        yaw + 1.2 * turn, 0.35 * turn, cut=True, note=f"energy {c['energy']:.1f}")
        if kind == "portrait":
            lively = sorted((c for c in cells if abs(c["x"]) < 760 and abs(c["y"]) < 390), key=lambda c: -c["energy"])[:60]
            if not lively:
                return None
            c = min(random.sample(lively, min(12, len(lively))), key=lambda c: c["age"])
            return Move(kind, Subject(at(c), 3 * body, c["id"]), 14, (4.0 * body, 2.9 * body), (0.36, 0.24), (36, 42),
                        yaw + 0.5 * turn, 0.5 * turn, note=f"age {c['age']}, energy {c['energy']:.0f}")
        ranked = self.crowds(cells, body)[:10]
        if not ranked:
            return None
        c = random.choice(ranked)
        track = Subject(at(c), 3.2 * body)
        if kind == "arc":
            return Move(kind, track, 20, (5.6 * body, 4.6 * body), (0.32, 0.42), (48, 48), yaw + 0.3 * turn, 1.9 * turn)
        if kind == "reveal":
            return Move(kind, track, 18, (3.0 * body, 11 * body), (0.2, 0.5), (44, 54), yaw + 0.3 * turn, 0.9 * turn)
        if kind == "descent":
            return Move(kind, track, 18, (12 * body, 3.8 * body), (1.15, 0.22), (40, 54), yaw + 0.3 * turn, 0.9 * turn)
        raise ValueError(kind)

    def next(self, cells, body, yaw):
        while True:
            kind = SCENES[self.scene % len(SCENES)]
            self.scene += 1
            move = self.compose(kind, cells, body, yaw)
            if move:
                self.visited.append(tuple(move.track.p[:2]))
                return move


class Director:
    def __init__(self, port):
        self.cam, self.hud, self.eyes, self.scout = Rpc(port), Rpc(port), (Rpc(port), Rpc(port)), Scout(port)
        self.scout.start()
        self.composer = Composer()

    def opening(self):
        """Take over from wherever the camera is."""
        s = self.cam.call("get_camera")
        fov = s["fov_deg"]
        height = 2 * s["distance"] * math.tan(math.radians(fov / 2))
        move = Move("opening", Glide(s["target"]), 2.0, (height, height), (s["pitch"],) * 2, (fov, fov), s["yaw"])
        move.began = time.monotonic()
        return move

    def run(self):
        while not self.scout.cells and not self.scout.error:
            time.sleep(0.2)
        shot, ahead, flight = self.opening(), None, None
        last = time.monotonic()
        while True:
            if self.scout.error:
                raise self.scout.error
            now = time.monotonic()
            dt, last = min(now - last, 0.1), now
            show_hud = None
            if ahead is None and now > shot.began + shot.secs - WARM_UP:
                ahead = self.composer.next(self.scout.cells, self.scout.body, shot.view(now)[3])
                ahead.began = now + WARM_UP
                far = math.dist(shot.track.p[:2], ahead.track.p[:2]) > 700
                ahead.cut = ahead.cut or random.random() < (0.5 if far else 0.1)
            if ahead and flight is None and now >= shot.began + shot.secs:
                print(f"{time.strftime('%T')} {'cut' if ahead.cut else 'fly'} -> {ahead.kind} {ahead.track.cell or ''} {ahead.note}", flush=True)
                show_hud = ahead.hud
                if ahead.cut:
                    shot, ahead = ahead, None
                    shot.began = now
                else:
                    flight = Flight(now, shot, ahead)
                    ahead.began = now + flight.secs
            view = flight.view(now, shot, ahead) if flight else shot.view(now)
            x, y, z, yaw, pitch, log_h, fov = view
            distance, fov = lens(log_h, fov)
            # All posted right after a frame sync, so they land in the same frame.
            self.cam.post("set_camera", x=x, y=y, z=z, yaw=yaw, pitch=pitch, scale=distance / BASE_DISTANCE, fov_deg=fov)
            tracked = []
            for move, eye in zip([m for m in (shot, ahead) if m], self.eyes):
                region = move.track.region()
                if region:
                    eye.post("list_cells", filter=region, limit=60)
                tracked.append((move.track, eye if region else None))
            if show_hud is not None:
                self.hud.call("set_view", stats_overlay=show_hud)
            self.cam.reply()
            for track, eye in tracked:
                track.update(eye.reply()["rows"] if eye else (), dt, now)
            if flight and now >= flight.began + flight.secs:
                shot, ahead, flight = ahead, None, None


def self_test():
    random.seed(1)
    row = lambda i, x, y: dict(id=i, x=x, y=y, z=-90.0)
    # No lag behind a steady swimmer, also across the world seam's image.
    s, now = Subject((0, 0, -90), 100, cell=1), 0.0
    for i in range(240):
        now = i / 30
        s.update([row(1, 80 * now, 0)], 1 / 30, now)
    assert abs(s.at()[0] - 80 * now) < 6, s.at()
    # Its death neither jerks the camera nor strands it: it ends up with the neighbors.
    path, steps = [s.at()], []
    home = 80 * now + 60
    for i in range(300):
        now += 1 / 30
        s.update([row(2, home, 10), row(3, home, 30)], 1 / 30, now)
        path.append(s.at())
        steps.append(math.dist(path[-1], path[-2]))
    assert max(abs(a - b) for a, b in zip(steps, steps[1:])) < 1.0, max(abs(a - b) for a, b in zip(steps, steps[1:]))
    assert math.dist(path[-1][:2], (home, 20)) < 8, path[-1]
    # Flights start and end exactly on the shots they join.
    cells = [dict(id=i, x=random.uniform(-900, 900), y=random.uniform(-500, 500), z=-90.0, energy=random.uniform(1, 90), age=i) for i in range(300)]
    composer = Composer()
    moves = [composer.next(cells, 39.0, 0.5) for _ in SCENES]
    assert {m.kind for m in moves} == set(SCENES)
    for a, b in zip(moves, moves[1:]):
        f = Flight(0.0, a, b)
        b.began = f.secs
        assert math.dist(f.view(0.0, a, b), a.view(0.0)) < 1e-9 and math.dist(f.view(f.secs, a, b), b.view(f.secs)) < 1e-6
    for h in (20, 60, 200, 900):
        d, fov = lens(math.log(h), 60)
        assert d >= MIN_DISTANCE and abs(2 * d * math.tan(math.radians(fov / 2)) - h) < 1e-6
    assert composer.next([], 12.0, 0.0).kind == "vista"
    print("ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=int(os.environ.get("BIOSCAPE_MCP_PORT", 7433)))
    ap.add_argument("--health", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.health:
        return 0 if Rpc(args.port).call("get_status")["cells"] > 0 else 1
    try:
        Director(args.port).run()
    except (OSError, ToolError, ValueError) as e:
        print(f"{time.strftime('%T')} renderer unavailable ({e}), retrying in 5 s", flush=True)
        time.sleep(5)
        # A fresh process also drops the old scout thread.
        os.execv(sys.executable, [sys.executable, *sys.argv])


if __name__ == "__main__":
    sys.exit(main())
