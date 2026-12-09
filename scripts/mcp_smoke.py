#!/usr/bin/env python3
"""End-to-end smoke test of the Bioscape MCP control plane.

Talks MCP over stdio to the bridge (`scripts/bioscape-mcp`), which relays to
a running renderer. Exercises the handshake and one call of every tool
family, asserting on the replies, and prints PASS/FAIL per step.

    cargo run --features dev &            # the renderer, MCP on by default
    python3 scripts/mcp_smoke.py          # against 127.0.0.1:7433
    BIOSCAPE_MCP_PORT=7434 python3 scripts/mcp_smoke.py --no-wait
"""
import argparse
import json
import os
import subprocess
import sys
import time


class Client:
    def __init__(self, cmd, env):
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, env=env, text=True
        )
        self.next_id = 1
        self.notifications = []

    def send(self, msg):
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def request(self, method, params=None, timeout=700):
        mid = self.next_id
        self.next_id += 1
        msg = {"jsonrpc": "2.0", "id": mid, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("bridge closed stdout")
            reply = json.loads(line)
            if "method" in reply and "id" not in reply:
                self.notifications.append(reply["method"])
                continue
            if reply.get("id") == mid:
                return reply
        raise TimeoutError(method)

    def send_call(self, name, args=None):
        """Fire a tools/call without waiting; returns its request id."""
        mid = self.next_id
        self.next_id += 1
        self.send({"jsonrpc": "2.0", "id": mid, "method": "tools/call", "params": {"name": name, "arguments": args or {}}})
        return mid

    def next_reply(self, timeout=700):
        """The next response in arrival order (notifications are recorded, not returned)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("bridge closed stdout")
            reply = json.loads(line)
            if "method" in reply and "id" not in reply:
                self.notifications.append(reply["method"])
                continue
            return reply
        raise TimeoutError("next_reply")

    def call(self, name, args=None):
        reply = self.request("tools/call", {"name": name, "arguments": args or {}})
        if "error" in reply:
            raise RuntimeError(f"{name}: jsonrpc error {reply['error']}")
        result = reply["result"]
        texts = [c["text"] for c in result["content"] if c.get("type") == "text"]
        images = [c for c in result["content"] if c.get("type") == "image"]
        payload = None
        if texts:
            try:
                payload = json.loads(texts[0])
            except json.JSONDecodeError:
                payload = texts[0]
        return result.get("isError", False), payload, images

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""), flush=True)
    return bool(cond)


def ok_call(c, name, args=None, expect_error=False):
    is_err, payload, images = c.call(name, args)
    short = payload if not isinstance(payload, (dict, list)) else json.dumps(payload)[:160]
    check(f"{name}{' (error expected)' if expect_error else ''}", is_err == expect_error, str(short))
    return payload, images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", default=os.path.join(os.path.dirname(__file__), "bioscape-mcp"))
    ap.add_argument("--no-wait", action="store_true", help="skip the generation wait and checkpoint round trip")
    opts = ap.parse_args()
    env = dict(os.environ)
    c = Client([opts.bridge], env)
    try:
        init = c.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "smoke"}})
        check("initialize", init["result"]["serverInfo"]["name"] == "bioscape" and init["result"]["protocolVersion"] == "2025-06-18")
        c.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        tools = c.request("tools/list")["result"]["tools"]
        names = sorted(t["name"] for t in tools)
        check("tools/list", len(tools) >= 35, f"{len(tools)} tools")

        status, _ = ok_call(c, "get_status")
        if not isinstance(status, dict) or "clock" not in status:
            print("renderer not reachable — start it first (cargo run --features dev)")
            return 2
        gen0 = status["clock"]["generation"]
        tick0 = status["clock"]["tick"]

        ok_call(c, "pause")
        stepped, _ = ok_call(c, "step", {"ticks": 5})
        check("step advances 5 ticks", stepped["ticks_advanced"] == 5 and stepped["clock"]["tick"] >= tick0 + 5)
        stats, _ = ok_call(c, "get_stats")
        check("get_stats population", stats["population"]["cells"] > 0)
        ok_call(c, "get_history", {"last": 5})
        prm, _ = ok_call(c, "get_params")
        check("get_params sections", all(k in prm for k in ("live", "genes", "config")))
        applied, _ = ok_call(c, "set_params", {"params": {"food_factor_mult": 1.5, "mutation.sigma_speed": 4.0}})
        check("set_params applied", applied["applied"]["food_factor_mult"] == 1.5)
        prm2, _ = ok_call(c, "get_params")
        live = {p["name"]: p["value"] for p in prm2["live"]}
        check("set_params visible", live["food_factor_mult"] == 1.5 and live["mutation.sigma_speed"] == 4.0)
        ok_call(c, "set_params", {"params": {"nope": 1}}, expect_error=True)

        listing, _ = ok_call(c, "list_cells", {"limit": 3, "sort_by": "energy"})
        cid = listing["rows"][0]["id"]
        cell, _ = ok_call(c, "get_cell", {"cell_id": cid})
        check("get_cell id", cell["id"] == cid)
        edited, _ = ok_call(c, "set_genes", {"filter": {"cell_ids": [cid]}, "genes": {"carnivore_score": 0.9, "max_speed": 999}})
        check("set_genes clamps", edited["cells_changed"] == 1 and edited["applied"]["max_speed"] == 200.0)
        cell2, _ = ok_call(c, "get_cell", {"cell_id": cid})
        check("set_genes persisted", abs(cell2["genome"]["carnivore_score"] - 0.9) < 1e-4)
        ok_call(c, "set_genes", {"filter": {}, "genes": {"carnivore_score": 0.1}}, expect_error=True)
        en, _ = ok_call(c, "set_energy", {"filter": {"cell_ids": [cid]}, "value": 42})
        check("set_energy", en["cells_changed"] == 1 and abs(en["energy_mean_after"] - 42) < 1e-3)
        full, _ = ok_call(c, "get_cell", {"cell_id": cid, "full": True})
        check("get_cell full JSON", isinstance(full, dict) and "genome" in full)
        ok_call(c, "get_species", {"limit": 3})
        ok_call(c, "get_lineages", {"limit": 3})
        ok_call(c, "get_events")
        sel, _ = ok_call(c, "select_cell", {"cell_id": cid})
        got, _ = ok_call(c, "get_selected_cell")
        check("get_selected_cell", got["selected"]["id"] == cid)
        cam, _ = ok_call(c, "look_at_cell", {"cell_id": cid, "follow": True, "scale": 0.3})
        check("look_at_cell follow", cam["follow"] == cid and abs(cam["scale"] - 0.3) < 1e-6)
        cam2, _ = ok_call(c, "set_camera", {"yaw": 1.0, "pitch": 9.0})
        check("set_camera clamps pitch, keeps follow", cam2["pitch"] < 1.6 and cam2["follow"] == cid)
        cam3, _ = ok_call(c, "set_camera", {"x": 10, "y": -20})
        check("set_camera target ends follow", cam3["follow"] is None and cam3["target"][0] == 10)
        cam4, _ = ok_call(c, "set_camera", {"z": -500, "fov_deg": 45})
        check("set_camera clamps z, sets lens", cam4["target"][2] == -100 and abs(cam4["fov_deg"] - 45) < 0.01)
        ok_call(c, "set_camera", {"z": 0, "fov_deg": 26})
        ok_call(c, "set_view", {"theme": "light", "stats_overlay": True})
        ok_call(c, "set_view", {"theme": "dark"})
        food_off, _ = ok_call(c, "set_view", {"food": False})
        check("set_view hides food", isinstance(food_off, dict) and food_off.get("food") is False)
        ok_call(c, "set_view", {"food": True})

        food, _ = ok_call(c, "spawn_food", {"x": 0, "y": 0, "count": 10})
        check("spawn_food count", food["added"] == 10)
        cleared, _ = ok_call(c, "clear_food", {"fraction": 0.5, "x": 0, "y": 0, "radius": 100})
        check("clear_food", cleared["removed"] >= 0)
        spawned, _ = ok_call(c, "spawn_cells", {"count": 2, "x": 100, "y": 100})
        check("spawn_cells", spawned["spawned"] == 2)
        cloned, _ = ok_call(c, "spawn_cells", {"count": 1, "from_cell_id": cid, "mutate": True})
        check("spawn_cells clone", cloned["spawned"] == 1 and cloned["brain"] == "from_cppn_mutated")
        killed, _ = ok_call(c, "kill_cells", {"filter": {"cell_ids": spawned["cell_ids"]}})
        check("kill_cells", killed["killed"] == 2)
        ok_call(c, "spawn_coop_food", {"x": -200, "y": 50})
        ok_call(c, "pheromone_burst", {"x": 10, "y": 10, "strength": 4})
        shock, _ = ok_call(c, "trigger_shock", {"kind": "food_crash", "duration_gens": 2, "intensity": 0.5})
        check("trigger_shock", shock["scheduled"]["kind"] == "food_crash")
        exported, _ = ok_call(c, "export_cell", {"cell_id": cid, "path": "data/cells/smoke_cell.json"})
        check("export_cell file", os.path.isfile(exported["path"]))

        shot, images = ok_call(c, "screenshot", {"path": "screenshots/mcp_smoke.png"})
        check("screenshot file + inline image", os.path.isfile(shot["path"]) and len(images) == 1 and images[0]["mimeType"] == "image/png")

        ok_call(c, "step", {"ticks": 0}, expect_error=True)
        ok_call(c, "no_such_tool", {}, expect_error=True)
        ok_call(c, "step", {"tick": 1}, expect_error=True)

        if not opts.no_wait:
            ok_call(c, "set_speed", {"multiplier": 100})
            # Concurrency: a status read issued after a long wait must come back first.
            wait_id = c.send_call("wait_for_generation", {"generations": 1, "timeout_s": 180})
            status_id = c.send_call("get_status")
            first = c.next_reply()
            second = c.next_reply()
            check("concurrent calls do not serialize", first["id"] == status_id and second["id"] == wait_id,
                  f"first reply id {first['id']}, wait id {wait_id}")
            waited = json.loads(second["result"]["content"][0]["text"])
            check("wait_for_generation reached", waited["reached"] is True and waited["clock"]["generation"] >= gen0 + 1)
            hist, _ = ok_call(c, "get_history", {"last": 3})
            check("history has a row", hist["rows_total"] >= 1 and hist["rows"][-1]["gen"] >= gen0)
            ok_call(c, "pause")
            saved, _ = ok_call(c, "save_checkpoint", {"path": "data/checkpoints/mcp_smoke.bin"})
            check("save_checkpoint file", os.path.isfile(saved["path"]))
            restarted, _ = ok_call(c, "restart", {"seed": 123})
            check("restart at gen 0", restarted["ok"] and restarted["clock"]["generation"] == 0)
            st, _ = ok_call(c, "get_status")
            check("restart seed in status", st["seed"] == 123 and st["cells"] > 0)
            loaded, _ = ok_call(c, "load_checkpoint", {"path": saved["path"]})
            check("load_checkpoint restores clock", loaded["ok"] and loaded["clock"]["generation"] >= gen0 + 1)
            maze, _ = ok_call(c, "set_maze", {"difficulty": "easy"})
            check("set_maze on", maze["maze"]["active"] is True and maze["maze"]["difficulty"] == "easy")
            maze_off, _ = ok_call(c, "set_maze", {"difficulty": "off"})
            check("set_maze off", maze_off["maze"]["active"] is False)
            cfg, _ = ok_call(c, "set_config", {"config": {"max_population": 1200}})
            check("set_config", cfg["config"]["max_population"] == 1200 and cfg["written"] is None)
            ok_call(c, "resume")
        check("no stray notifications on a stable link", c.notifications == [], str(c.notifications))
    finally:
        c.close()
    failed = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
