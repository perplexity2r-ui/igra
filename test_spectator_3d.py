"""Guards for the 3-D spectator (`watch_fight.py` + `web/spectate3d.html`).

The scene itself is browser code, so these tests cover the parts Python owns: the
vendored three.js build, the page being servable, and `/api/state` carrying every
field the scene reads (fighters, obstacles, walls, pits, hills, score, speed).
A missing field is a silent `undefined` in the browser, which is exactly how a
blank canvas ships unnoticed, so each one is asserted here.

Run: .venv/bin/python -m pytest test_spectator_3d.py -q
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from stable_baselines3 import PPO  # noqa: E402

ROOT = Path(__file__).resolve().parent


def test_three_js_is_vendored():
    f = ROOT / "web" / "vendor" / "three.module.min.js"
    assert f.is_file(), "the browser must not depend on a CDN at runtime"
    assert f.stat().st_size > 300_000
    head = f.read_text(errors="ignore")[:400]
    assert "Three.js Authors" in head and "MIT" in head.upper()
    assert "CapsuleGeometry" in f.read_text(errors="ignore")  # the build the scene needs


def test_spectator_page_imports_vendored_three():
    html = (ROOT / "web" / "spectate3d.html").read_text()
    assert '"/vendor/three.module.min.js"' in html
    assert "https://" not in html, "no external script/style references"
    for path in ("/api/state", "/api/tick", "/api/toggle", "/api/speed", "/api/reset"):
        assert path in html, f"page must talk to {path}"


def test_api_state_has_everything_the_scene_reads():
    import watch_fight

    model = PPO.load(str(ROOT / "models" / "pvp_fair_50k"), device="cpu")
    obs = watch_fight.Observer(model, seed=3, skill=1.0)
    obs.step()
    payload = {
        "fight": 1, "action": 0, "tech": "", "result": "",
        "live": True, "speed": 1.0, "score": {"wins": 0, "losses": 0, "draws": 0},
        "subtitle": "t", "state": obs.state(),
    }
    text = json.dumps(payload)
    assert len(text) < 200_000, "polled 5x/s, the payload has to stay small"
    st = payload["state"]
    for key in ("ai", "enemy", "distance", "obstacles", "step", "log", "hills",
                "walls", "pits"):
        assert key in st, f"scene reads state.{key}"
    for key in ("x", "z", "hp", "abs", "weapon", "damage", "cooldown", "cd_max",
                "armor", "combo", "stun", "shield", "cage", "web", "lava", "fire",
                "buff", "pillar", "crystals", "obsidian", "splashes", "pearls"):
        assert key in st["ai"], f"scene reads fighter.{key}"
    for arr, width in (("obstacles", 3), ("walls", 2), ("pits", 3), ("hills", 4)):
        for row in st[arr]:
            assert len(row) == width


def test_server_serves_page_three_and_state():
    import watch_fight

    port = 8391
    thread = threading.Thread(
        target=watch_fight.run_serve,
        args=(str(ROOT / "models" / "pvp_fair_50k"), port, 5, 0.5, True, True, True, 0.2, True),
        daemon=True,
    )
    thread.start()
    base = f"http://127.0.0.1:{port}"
    for attempt in range(60):
        try:
            urllib.request.urlopen(f"{base}/api/state", timeout=1).read()
            break
        except OSError:
            time.sleep(0.25)
    else:
        raise AssertionError("spectator server did not come up")

    page = urllib.request.urlopen(f"{base}/3d", timeout=5)
    assert page.status == 200
    assert b"PVP ARENA 3D" in page.read()

    js = urllib.request.urlopen(f"{base}/vendor/three.module.min.js", timeout=10)
    assert js.status == 200 and len(js.read()) > 300_000

    st = json.loads(urllib.request.urlopen(f"{base}/api/state", timeout=5).read())
    assert st["score"]["wins"] >= 0 and "state" in st

    # the served page is the file on disk, byte for byte
    disk = (ROOT / "web" / "spectate3d.html").read_bytes()
    assert urllib.request.urlopen(f"{base}/3d", timeout=5).read() == disk
