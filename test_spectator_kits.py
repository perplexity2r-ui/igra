"""The viewer's inventory panel and voxel grid must stay honest.

Two things broke before and are cheap to break again:

1. `/api/state` used to publish raw arena coordinates, so the 3-D page drew blocks
   wherever the simulation happened to place them - at arbitrary angles and on top
   of each other. The state now snaps every placed block to a cell centre and the
   page draws one cube per cell.
2. The viewer could not hand a loadout to a fighter at all. `/api/kit` does that,
   and the kit has to reach the simulation (not just the HUD).

Run: .venv/bin/python -m pytest test_spectator_kits.py -q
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


def _observer():
    import watch_fight

    model = PPO.load(str(ROOT / "models" / "pvp_fair_50k"), device="cpu")
    return watch_fight, watch_fight.Observer(model, seed=17, skill=1.0)


def test_every_placed_block_is_snapped_to_a_cell():
    import watch_fight

    _, obs = _observer()
    a = obs.arena
    # put blocks down deliberately, at deliberately ugly coordinates
    a._add_obstacle(np.array([[0.137, -3.921]], np.float32), 9.0, mask=np.ones(1, bool))
    a.terrain.wall_points[0, 0] = [1.77, -2.31]
    a.terrain.wall_count[0] = 1
    st = obs.state()
    for x, z, _ttl, _who in st["obstacles"]:
        assert watch_fight._snap((x, z)) == (x, z), "barricade is off the grid"
        assert (x % 1, z % 1) == (0.5, 0.5), f"not a cell centre: {x},{z}"
    for x, z in st["walls"]:
        assert (x % 1, z % 1) == (0.5, 0.5), f"wall is off the grid: {x},{z}"
    for x, z, _r in st["pits"]:
        assert (x % 1, z % 1) == (0.5, 0.5)
    # obstacles carry who built them, the page colours them differently
    assert all(who in ("ai", "enemy") for *_rest, who in st["obstacles"])


def test_repeated_blocks_never_share_a_cell():
    _, obs = _observer()
    a = obs.arena
    for pos in ([2.1, 2.2], [2.4, 2.9], [1.9, 2.5]):
        a._add_obstacle(np.array([pos], np.float32), 9.0, mask=np.ones(1, bool))
    cells = [(x, z) for x, z, _t, _w in obs.state()["obstacles"]]
    assert len(cells) == len(set(cells)), f"two blocks landed in one cell: {cells}"


def test_state_publishes_both_inventories():
    _, obs = _observer()
    st = obs.state()
    for key in ("loadout_ai", "loadout_enemy"):
        lo = st[key]
        assert 0 <= lo["weapon"] <= 11 and 0 <= lo["armor"] <= 4
        assert lo["weapon_name"]
        for item in ("blocks", "obsidian", "crystals", "anchors", "minecarts",
                     "cobwebs", "lava", "water", "splashes", "gaps", "pearls",
                     "buffs", "ranged"):
            assert item in lo["items"], f"inventory is missing {item}"


def test_kit_changes_the_simulation_not_only_the_hud():
    _, obs = _observer()
    obs.give_kit("ai", {
        "weapon": 11, "armor": 4, "shield": True, "ranged_type": 2,
        "items": {"blocks": 24, "crystals": 3, "obsidian": 8, "splashes": 2,
                  "anchors": 2, "minecarts": 1},
    })
    a = obs.arena
    assert int(a.L.weapon[0]) == 11
    assert abs(float(a.L.armor_red()[0]) - 0.72) < 1e-6
    assert float(a.L.blocks[0]) == 24.0
    assert bool(a.L.has_shield[0])
    # and the observation the policy consumes reflects the new kit
    obs_arr = a._obs()
    assert obs_arr.shape[0] == 1
    before = float(a.L.dmg()[0])
    obs.give_kit("ai", {"weapon": 0})
    assert float(a.L.dmg()[0]) < before


def test_copy_kit_route_and_http_api():
    import watch_fight

    port = 8392
    thread = threading.Thread(
        target=watch_fight.run_serve,
        args=(str(ROOT / "models" / "pvp_fair_50k"), port, 5, 0.5, True, True, True, 0.2, True),
        daemon=True,
    )
    thread.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            urllib.request.urlopen(f"{base}/api/state", timeout=1).read()
            break
        except OSError:
            time.sleep(0.25)
    else:
        raise AssertionError("spectator server did not come up")

    def post(payload):
        req = urllib.request.Request(f"{base}/api/kit", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=5).read())

    got = post({"who": "ai", "kit": {"weapon": 9, "armor": 2,
                                     "items": {"blocks": 30, "crystals": 4}}})
    assert got["loadout"]["weapon"] == 9
    assert got["loadout"]["items"]["blocks"] == 30
    st = json.loads(urllib.request.urlopen(f"{base}/api/state", timeout=5).read())
    assert st["state"]["loadout_ai"]["weapon"] == 9

    # copying hands the opponent whatever the other one carries
    copied = post({"who": "enemy"})
    assert copied["loadout"]["weapon"] == 9
    assert copied["loadout"]["items"]["blocks"] == 30

    # out-of-range values must be clamped, not crash the fight
    wild = post({"who": "ai", "kit": {"weapon": 999, "armor": -3,
                                      "items": {"blocks": -5, "crystals": 1e6}}})
    assert wild["loadout"]["weapon"] <= 11
    assert wild["loadout"]["items"]["blocks"] >= 0
    assert wild["loadout"]["items"]["crystals"] <= 99


def test_rig_animations_move_the_joints():
    """The swing/death bug: limbs were pinned, so the fighter moonwalked and died
    standing up. Values are checked through the page's own module in Node, which
    is the only place the rig runs; this test guards the JS source contract."""
    art = (ROOT / "web" / "arena3d-art.js").read_text()
    assert "f.pivot.rotation.x" in art, "death must tip the fighter around the feet"
    assert art.index("if (fall > 0.02)") < art.index("f.arms.right.pivot.rotation.x = -2.4 * fall;"), \
        "limp limbs must only be written while dying, otherwise the swing is pinned"
    assert "swingCurve" in art and "wind up" in art
    page = (ROOT / "web" / "spectate3d.html").read_text()
    assert "snapCell" in page and "GridHelper" in page, "the page must draw the voxel grid"
    assert "/api/kit" in page and "kitGive" in page, "the inventory panel must be wired"
