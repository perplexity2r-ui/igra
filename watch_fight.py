"""Watch an agent fight: cinematic recording and/or a live browser stream.

This is an *observer* for the current PRO arena (`env/pro_vec_env.ProArena`), not a
player. It has two ways to show a fight:

    # record an mp4 of one fight plus a scoreboard
    .venv/bin/python watch_fight.py --model models/pvp_fair_50k --record out.mp4

    # live stream in the browser (open the printed URL / Live Preview)
    .venv/bin/python watch_fight.py --model models/pvp_fair_50k --serve 8110

    # play the agent yourself in the browser arena instead
    .venv/bin/python human_server.py --model models/pvp_fair_50k --port 8090

The renderer draws the 2-D arena top-down because the training environment is a
top-down simulation: two fighters, obstacles, HP/absorption, cooldowns, combo state,
consumables and a rolling combat log. The 8-camera 3-D showcase in
`record_360_video.py` targets the legacy 24-feature `pvp_ppo_latest` model and is not
used here.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from env.pro_vec_env import (ARMOR_TIERS, ARENA_BOUND, MELEE_POOL, RANGED_TYPES, REACH,
                            TECHNIQUES, WEAPON_AXE, ProArena)

ROOT = Path(__file__).resolve().parent
FONT_DIR = "/usr/share/fonts/truetype/dejavu"
W, H = 1280, 860
PANEL_W = 380            # right-hand HUD column
ARENA_PX = (40, 96, 600, 600)   # x, y, w, h of the arena square

TECH_LABEL = {
    "none": "—", "golden_apple": "золотое яблоко", "instant_heal": "splash-хил",
    "ender_pearl": "эндер-перл", "buff_potion": "зелье баффа", "ranged": "выстрел",
    "block_barricade": "баррикада", "cobweb_trap": "паутина", "lava_trap": "лава",
    "water_bucket": "ведро воды", "pillar_jump": "pillar-jump",
    "end_crystal": "КРИСТАЛЛ КРАЯ", "respawn_anchor": "respawn-якорь",
    "tnt_minecart": "TNT-вагонетка", "obsidian_cage": "обсидиановая клетка",
    "wtap_combo": "W-tap", "pearl_crystal": "перл + кристалл",
    "shield_block": "щит", "combo_break": "выход из комбо",
    "combo_counter": "контр-комбо",
}
ACTION_LABEL = {
    0: "стоять", 1: "вперёд", 2: "отход", 3: "влево", 4: "вправо", 5: "удар",
    6: "удар+влево", 7: "удар+вправо", 8: "прыжок", 9: "крит-прыжок",
    10: "спринт вперёд", 11: "удар+отход", 12: "щит", 13: "золотое яблоко",
    14: "splash-хил", 15: "эндер-перл", 16: "зелье баффа", 17: "дальний бой",
    18: "баррикада", 19: "паутина/лава", 20: "ведро воды", 21: "pillar-jump",
    22: "кристалл Края", 23: "respawn-якорь", 24: "TNT-вагонетка",
    25: "клетка", 26: "W-tap удар", 27: "перл+кристалл", 28: "ВЫЙТИ ИЗ КОМБО",
    29: "КОНТР-КОМБО",
}


def font(name: str, size: int):
    try:
        return ImageFont.truetype(f"{FONT_DIR}/{name}", size)
    except OSError:
        return ImageFont.load_default()


F = {
    "title": font("DejaVuSans-Bold.ttf", 22),
    "sub": font("DejaVuSans.ttf", 14),
    "hud": font("DejaVuSansMono-Bold.ttf", 14),
    "small": font("DejaVuSansMono.ttf", 12),
    "tag": font("DejaVuSans-Bold.ttf", 13),
    "big": font("DejaVuSans-Bold.ttf", 30),
    "banner": font("DejaVuSans-Bold.ttf", 40),
}

BG = (14, 18, 28)
PANEL = (22, 28, 40)
GRID = (34, 42, 58)
CYAN = (72, 200, 255)
RED = (255, 92, 92)
GOLD = (250, 214, 92)
WHITE = (238, 244, 252)
MUTED = (150, 165, 190)


# --------------------------------------------------------------------- observer
class Observer:
    """Runs one fight and records what happened, without changing any game state."""

    def __init__(self, model: PPO, seed: int = 1, skill: float = 1.0,
                 aggression: float = 1.0, fair: bool = True, extra_obs: bool = True,
                 stochastic: bool = True):
        self.model = model
        self.extra_obs = extra_obs
        self.stochastic = stochastic
        self.arena = ProArena(1, seed=seed, fair=fair, extra_obs=extra_obs)
        self.arena.set_enemy_skill(skill)
        self.arena.set_aggression(aggression)
        self.arena.set_combo_curriculum(0.0)
        self.arena.reset()
        self.seed = seed
        self.skill = skill
        self.log: deque[str] = deque(maxlen=7)
        self.events: list[dict] = []
        self._install_probes()
        self._note("Бой начался — нейросеть против скриптового профи")

    # ---- probes: record what the environment resolves internally
    def _install_probes(self) -> None:
        a = self.arena
        self.blasts: list[dict] = []
        self.hits: list[dict] = []
        self.obstacles_by: dict[int, str] = {}
        orig_explode = a._explode

        def explode(target, caster, power, falloff, self_power, self_falloff, **kw):
            out = orig_explode(target, caster, power, falloff, self_power, self_falloff, **kw)
            who = "ai" if caster is a.L else "enemy"
            other = float(np.asarray(out[0]).sum())
            mine = float(np.asarray(out[1]).sum())
            self.blasts.append({"pos": caster.pos[0].copy(), "r": float(falloff) + 1.6,
                                "by": who, "dmg": other, "self": mine})
            self._note(f"[БУМ] {'ИИ' if who == 'ai' else 'противник'} подрыв: "
                       f"{other:.1f} урона")
            return out

        a._explode = explode

        orig_obstacle = a._add_obstacle

        def add_obstacle(mid, ttl=12.0, mask=None):
            # one block per cell: the arena places barricades at a midpoint, which
            # can land on the cell of an existing block. Shift to a free neighbour
            # instead of stacking two barricades in the same cube.
            mid = np.array(mid, np.float32).reshape(1, -1).copy()
            mid[0] = self._free_cell(mid[0])
            before = int(a.obstacle_n[0])
            out = orig_obstacle(mid, ttl, mask=mask)
            after = int(a.obstacle_n[0])
            for slot in range(before, after):
                self.obstacles_by[slot] = self._last_actor
            return out

        a._add_obstacle = add_obstacle
        self._last_actor = "ai"

        orig_damage = a._damage

        def damage(B, raw, **kw):
            before = B.hp[0]
            out = orig_damage(B, raw, **kw)
            dealt = float(before - B.hp[0])
            if dealt > 0.05:
                self.hits.append({"who": "enemy" if B is a.L else "ai", "dmg": dealt,
                                  "pos": B.pos[0].copy()})
            return out

        a._damage = damage

    def _free_cell(self, target) -> np.ndarray:
        """Nearest cell centre that holds no wall, pit or barricade yet."""
        a = self.arena
        taken = set()
        for i in range(int(a.terrain.wall_count[0])):
            taken.add(_snap(a.terrain.wall_points[0, i]))
        for i in range(int(a.terrain.hole_count[0])):
            if float(a.terrain.hole_radii[0, i]) > 0.0:
                taken.add(_snap(a.terrain.hole_centers[0, i]))
        for i in range(int(a.obstacle_n[0])):
            if float(a.obstacle_ttl[0, i]) > 0.0:
                taken.add(_snap(a.obstacles[0, i]))
        base = _snap(target)
        if base not in taken:
            return np.array(base, np.float32)
        for ring in range(1, 4):
            best = None
            for dx in range(-ring, ring + 1):
                for dz in range(-ring, ring + 1):
                    if max(abs(dx), abs(dz)) != ring:
                        continue
                    cell = (base[0] + dx, base[1] + dz)
                    if cell in taken:
                        continue
                    dist = (cell[0] - target[0]) ** 2 + (cell[1] - target[1]) ** 2
                    if best is None or dist < best[0]:
                        best = (dist, cell)
            if best is not None:
                return np.array(best[1], np.float32)
        return np.array(base, np.float32)

    def _note(self, text: str) -> None:
        if not self.log or self.log[-1] != text:
            self.log.append(text)
        self.events.append({"t": time.time(), "text": text})

    # ---- one simulation step
    def step(self) -> dict:
        a = self.arena
        obs = a._obs()
        act = int(np.asarray(self.model.predict(obs, deterministic=not self.stochastic)[0]).reshape(-1)[0])
        hp_before = {"ai": float(a.L.hp[0]), "enemy": float(a.E.hp[0])}
        self.blasts, self.hits = [], []
        self._last_actor = "ai"
        _, _, term, trunc, done, info = a.step(np.array([act]))
        tech = int(info["tech"][0])
        if tech > 0:
            self._note(f"ИИ: {TECH_LABEL.get(TECHNIQUES[tech], TECHNIQUES[tech])}")
        if bool(info["combo_hit"][0]):
            self._note(f"[УДАР] ИИ попал ({float(np.asarray(info['damage_dealt'])[0]):.1f} урона)")
        if bool(info["combo_broken"][0]):
            self._note("[ЗАЩИТА] ИИ вышел из комбо")
        if bool(info["combo_countered"][0]):
            self._note("[УДАР] ИИ ставит контр-комбо")
        if bool(info["self_blast"][0]):
            self._note("[!] ИИ задел себя взрывом")
        enemy_tech = int(a.last_tech[0])
        over = bool(done[0])
        result = ""
        if over:
            ai_won = bool(info["enemy_dead"][0]) and not bool(info["learner_dead"][0])
            lost = bool(info["learner_dead"][0]) and not bool(info["enemy_dead"][0])
            result = "ПОБЕДА ИИ" if ai_won else ("ИИ погиб" if lost else "ничья")
            self._note(f"{'' if ai_won else ''} {result}")
        return {
            "action": act, "over": over, "result": result,
            "hp_before": hp_before,
            "damage_dealt": float(np.asarray(info["damage_dealt"])[0]),
            "damage_taken": float(np.asarray(info["damage_taken"])[0]),
            "blasts": list(self.blasts), "hits": list(self.hits),
        }

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.arena.rng = np.random.default_rng(seed)
            self.arena.terrain.rng = self.arena.rng
            self.seed = seed
        self.arena.reset()
        self.arena.set_enemy_skill(self.skill)
        self.log.clear()
        self._note("Новый бой")

    # ---- state for the renderer
    def state(self) -> dict:
        a = self.arena
        L, E = a.L, a.E
        d = float(np.linalg.norm(E.pos[0] - L.pos[0]))

        def side(B):
            return {
                "x": float(B.pos[0, 0]), "z": float(B.pos[0, 1]), "hp": float(B.hp[0]),
                "abs": float(B.abs[0]), "weapon": MELEE_POOL[int(B.weapon[0])].weapon_id,
                "damage": float(B.dmg()[0]), "cooldown": float(B.cd[0]),
                "cd_max": float(B.cd_time()[0]), "armor": float(B.armor_red()[0]),
                "combo": int(B.combo_taken[0]), "stun": float(B.stun[0]),
                "shield": bool(B.has_shield[0] and B.shield_up[0]),
                "cage": float(B.cage_until[0]),
                "web": float(B.web[0]), "lava": float(B.lava[0]), "fire": float(B.fire[0]),
                "buff": float(B.buff[0]), "pillar": float(B.pillar[0]),
                "gaps": int(B.gaps[0]), "splashes": int(B.splashes[0]),
                "crystals": int(B.crystals[0]), "obsidian": int(B.obsidian[0]),
                "anchors": int(B.anchors[0]), "minecarts": int(B.minecarts[0]),
                "pearls": int(B.pearls[0]), "ranged": int(B.ranged[0]),
                "blocks": int(B.blocks[0]), "ranged_charge": float(B.ranged_charge[0]),
                "in_reach": d <= REACH,
                # action timing: what the fighter is busy with and for how long
                "use_lock": float(B.use_lock[0]),
                "food_cd": float(B.food_cd[0]),
                "pearl_cd": float(B.pearl_cd[0]),
                "shield_raise": float(getattr(B, "shield_raise", np.zeros(1))[0]),
                "shield_hold": float(getattr(B, "shield_hold", np.zeros(1))[0]),
                "shield_disabled": float(B.shield_disabled[0]),
            }

        t = a.terrain
        walls = [[float(t.wall_points[0, i, 0]), float(t.wall_points[0, i, 1])]
                 for i in range(int(t.wall_count[0]))]
        pits = [[float(t.hole_centers[0, i, 0]), float(t.hole_centers[0, i, 1]),
                 float(t.hole_radii[0, i])]
                for i in range(int(t.hole_count[0])) if float(t.hole_radii[0, i]) > 0.0]
        # voxel-ish grid: everything the arena places on the floor is snapped to a
        # 1-block lattice, so nothing can stand at an angle or overlap
        obstacles = []
        for i in range(int(a.obstacle_n[0])):
            gx, gz = _snap(a.obstacles[0, i])
            obstacles.append([gx, gz, float(a.obstacle_ttl[0, i]),
                              self.obstacles_by.get(i, "ai")])
        walls_g = []
        for i in range(int(t.wall_count[0])):
            walls_g.append(list(_snap(t.wall_points[0, i])))
        pits_g = [[*_snap(t.hole_centers[0, i]), float(t.hole_radii[0, i])]
                  for i in range(int(t.hole_count[0])) if float(t.hole_radii[0, i]) > 0.0]
        hills_g = [[*_snap(c), float(r), float(h)]
                   for c, r, h in zip(t.hill_centers[0], t.hill_radii[0], t.hill_heights[0])
                   if r > 0 and h > 0]
        return {
            "ai": side(L), "enemy": side(E), "distance": d,
            "grid": {"bound": ARENA_BOUND},
            "loadout_ai": self.loadout("ai"),
            "loadout_enemy": self.loadout("enemy"),
            "obstacles": obstacles,
            "step": int(a.step_count[0]), "log": list(self.log),
            "hills": hills_g, "walls": walls_g, "pits": pits_g,
        }

    # ---- inventory & loadouts (the viewer can hand a kit to either fighter)
    def loadout(self, who: str) -> dict:
        B = self.arena.L if who == "ai" else self.arena.E
        i = 0
        return {
            "weapon": int(B.weapon[i]),
            "weapon_name": MELEE_POOL[int(B.weapon[i])].weapon_id,
            "damage": float(B.dmg()[i]),
            "armor": int(B.armor[i]),
            "ranged_type": int(B.ranged_type[i]),
            "ranged_name": RANGED_TYPES[int(B.ranged_type[i])].ranged_id,
            "shield": bool(B.has_shield[i]),
            "items": {
                "blocks": int(B.blocks[i]),
                "cobwebs": int(B.cobwebs[i]),
                "lava": int(B.lava_bk[i]),
                "water": int(B.water_bk[i]),
                "gaps": int(B.gaps[i]),
                "splashes": int(B.splashes[i]),
                "pearls": int(B.pearls[i]),
                "buffs": int(B.buffs[i]),
                "ranged": int(B.ranged[i]),
                "crystals": int(B.crystals[i]),
                "obsidian": int(B.obsidian[i]),
                "anchors": int(B.anchors[i]),
                "minecarts": int(B.minecarts[i]),
            },
        }

    def give_kit(self, who: str, kit: dict) -> dict:
        """Overwrite one fighter's loadout. `kit` holds only the fields to change.

        The opponent brain reads the same arrays, so a kit handed to the scripted
        pro is used by its normal decision making (it will spend the blocks on a
        barricade, the crystals on a blast, and so on).
        """
        B = self.arena.L if who == "ai" else self.arena.E
        i = 0
        items = kit.get("items") or {}
        if "weapon" in kit:
            B.weapon[i] = int(np.clip(int(kit["weapon"]), 0, len(MELEE_POOL) - 1))
        if "armor" in kit:
            B.armor[i] = int(np.clip(int(kit["armor"]), 0, len(ARMOR_TIERS) - 1))
        if "ranged_type" in kit:
            B.ranged_type[i] = int(np.clip(int(kit["ranged_type"]), 0, len(RANGED_TYPES) - 1))
        if "shield" in kit:
            B.has_shield[i] = bool(kit["shield"])
        field = {
            "blocks": "blocks", "cobwebs": "cobwebs", "lava": "lava_bk", "water": "water_bk",
            "gaps": "gaps", "splashes": "splashes", "pearls": "pearls", "buffs": "buffs",
            "ranged": "ranged", "crystals": "crystals", "obsidian": "obsidian",
            "anchors": "anchors", "minecarts": "minecarts",
        }
        for key, attr in field.items():
            if key in items:
                arr = getattr(B, attr)
                arr[i] = max(0.0, min(99.0, float(items[key])))
        if "shield" in kit and not kit["shield"]:
            B.shield_up[i] = False
        self._note(f"набор выдан: {'ИИ' if who == 'ai' else 'противник'}")
        return self.loadout(who)


def _snap(pos) -> tuple[float, float]:
    """Snap a world position to the centre of its 1-block cell."""
    return (float(np.floor(float(pos[0])) + 0.5), float(np.floor(float(pos[1])) + 0.5))


# ---------------------------------------------------------------------- renderer
def to_screen(x: float, z: float) -> tuple[float, float]:
    ax, ay, aw, ah = ARENA_PX
    sx = ax + (x + ARENA_BOUND) / (2 * ARENA_BOUND) * aw
    sy = ay + (z + ARENA_BOUND) / (2 * ARENA_BOUND) * ah
    return sx, sy


def _bar(draw, x, y, w, h, frac, fill, back=(44, 52, 70), outline=(70, 82, 106)):
    draw.rectangle([x, y, x + w, y + h], fill=back, outline=outline)
    fw = int(w * max(0.0, min(1.0, frac)))
    if fw > 0:
        draw.rectangle([x, y, x + fw, y + h], fill=fill)


def render(state: dict, header: dict, fx: dict | None = None) -> np.ndarray:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # ---- header
    d.rectangle([0, 0, W, 64], fill=(19, 24, 36))
    d.text((24, 10), header.get("title", "PVP ARENA — наблюдение за агентом"), fill=WHITE, font=F["title"])
    d.text((24, 40), header.get("subtitle", ""), fill=MUTED, font=F["sub"])
    d.text((W - 250, 12), f"шаг {state['step']:>3}", fill=GOLD, font=F["hud"])
    d.text((W - 250, 34), f"урон ИИ {header.get('dealt', 0):.0f} / получено {header.get('taken', 0):.0f}",
           fill=MUTED, font=F["small"])

    # ---- arena
    ax, ay, aw, ah = ARENA_PX
    d.rectangle([ax, ay, ax + aw, ay + ah], fill=(24, 30, 42), outline=(88, 106, 140), width=2)
    for i in range(1, 10):
        gx = ax + aw * i / 10
        gy = ay + ah * i / 10
        d.line([(gx, ay), (gx, ay + ah)], fill=GRID)
        d.line([(ax, gy), (ax + aw, gy)], fill=GRID)
    # hills (terrain height field)
    for cx, cz, r, h in state.get("hills", []):
        sx, sy = to_screen(cx, cz)
        rr = r / (2 * ARENA_BOUND) * aw
        shade = (44, 58, 48 + int(30 * min(1.0, h)))
        d.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], fill=shade)
        d.text((sx - 6, sy - 8), f"{h:.1f}", fill=(120, 150, 120), font=F["small"])
    # obstacles
    for ox, oz, ttl in state["obstacles"]:
        sx, sy = to_screen(ox, oz)
        alpha = max(0.25, min(1.0, ttl / 12.0))
        col = (int(150 * alpha + 40), int(130 * alpha + 30), int(70 * alpha + 20))
        d.rectangle([sx - 9, sy - 9, sx + 9, sy + 9], fill=col, outline=(226, 200, 120))

    ai, en = state["ai"], state["enemy"]
    axs, ays = to_screen(ai["x"], ai["z"])
    exs, eys = to_screen(en["x"], en["z"])

    # reach circles
    reach_px = REACH / (2 * ARENA_BOUND) * aw
    d.ellipse([axs - reach_px, ays - reach_px, axs + reach_px, ays + reach_px], outline=(60, 120, 170))
    # attack line when in reach
    if state["distance"] <= REACH + 0.5:
        d.line([(axs, ays), (exs, eys)], fill=(120, 200, 255), width=2)

    # blast effects
    for b in (fx or {}).get("blasts", []):
        sx, sy = to_screen(float(b["pos"][0]), float(b["pos"][1]))
        rr = b["r"] / (2 * ARENA_BOUND) * aw
        d.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], outline=(255, 170, 60), width=3)
        d.ellipse([sx - rr * 0.5, sy - rr * 0.5, sx + rr * 0.5, sy + rr * 0.5],
                  outline=(255, 220, 120), width=2)
    for hh in (fx or {}).get("hits", []):
        sx, sy = to_screen(float(hh["pos"][0]), float(hh["pos"][1]))
        r = 10 + 10 * min(1.0, hh["dmg"] / 8.0)
        col = (255, 120, 120) if hh["who"] == "ai" else (255, 220, 120)
        d.ellipse([sx - r, sy - r, sx + r, sy + r], outline=col, width=3)

    # fighters
    for side, (sx, sy), col, name in ((ai, (axs, ays), CYAN, "ИИ"), (en, (exs, eys), RED, "ПРОТИВНИК")):
        r = 15
        d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=col, outline=(255, 255, 255), width=2)
        d.text((sx - 8, sy - 8), "AI" if col == CYAN else "P", fill=(12, 16, 26), font=F["tag"])
        # hp halo
        hp_frac = max(0.0, min(1.0, (side["hp"] + side["abs"]) / 20.0))
        d.arc([sx - r - 6, sy - r - 6, sx + r + 6, sy + r + 6], -90, -90 + 360 * hp_frac,
              fill=(120, 255, 140) if hp_frac > 0.4 else (255, 160, 90), width=4)
        if side["combo"] > 0:
            d.text((sx - 18, sy - 34), f"COMBO x{side['combo']}", fill=GOLD, font=F["tag"])
        if side["stun"] > 0:
            d.text((sx + 18, sy + 6), "STUN", fill=(255, 180, 90), font=F["small"])
        if side["shield"]:
            d.ellipse([sx - r - 3, sy - r - 3, sx + r + 3, sy + r + 3], outline=(180, 220, 255), width=3)
        if side["cage"] > 0:
            d.rectangle([sx - 24, sy - 24, sx + 24, sy + 24], outline=(150, 120, 220), width=2)
        if side["fire"] > 0:
            d.text((sx - 8, sy + 18), "", fill=(255, 140, 60), font=F["small"])
        if side["web"] > 0:
            d.text((sx - 8, sy + 30), "WEB", fill=(200, 200, 200), font=F["small"])
        # micro HP bar above the head
        bw = 44
        d.rectangle([sx - bw / 2, sy - r - 18, sx + bw / 2, sy - r - 10],
                    fill=(40, 46, 62), outline=(70, 82, 106))
        d.rectangle([sx - bw / 2, sy - r - 18, sx - bw / 2 + bw * hp_frac, sy - r - 10],
                    fill=(120, 230, 150) if hp_frac > 0.4 else (240, 150, 90))
        d.text((sx - 30, sy + 40), name, fill=col, font=F["tag"])

    # ---- bottom: combat log
    ly = ay + ah + 12
    d.rectangle([ax, ly, ax + aw, H - 20], fill=PANEL, outline=(52, 64, 86))
    d.text((ax + 12, ly + 8), "ЛОГ БОЯ", fill=GOLD, font=F["tag"])
    for i, line in enumerate(state["log"][-5:]):
        d.text((ax + 12, ly + 30 + i * 20), line[:78], fill=WHITE if i == len(state["log"][-5:]) - 1 else MUTED,
               font=F["hud"])

    # ---- right panel: HUD per fighter
    px = ax + aw + 24
    pw = W - px - 24
    y = 78

    def fighter_panel(title, s, col, y):
        d.rectangle([px, y, px + pw, y + 236], fill=PANEL, outline=(52, 64, 86))
        d.text((px + 12, y + 8), title, fill=col, font=F["title"])
        _bar(d, px + 12, y + 42, pw - 24, 16, (s["hp"] + s["abs"]) / 20.0,
             (240, 90, 90) if col == RED else (80, 210, 140))
        d.text((px + 12, y + 62), f"HP {s['hp']:4.1f} +{s['abs']:3.1f} | броня {s['armor']*100:.0f}%",
               fill=WHITE, font=F["hud"])
        d.text((px + 12, y + 82), f"оружие {s['weapon']} (урон {s['damage']:.1f})", fill=MUTED, font=F["small"])
        cd_frac = 1.0 - min(1.0, s["cooldown"] / max(s["cd_max"], 1e-3))
        _bar(d, px + 12, y + 104, pw - 24, 8, cd_frac, (120, 200, 255) if cd_frac >= 1.0 else (90, 120, 160))
        d.text((px + 12, y + 116), "готовность к удару", fill=MUTED, font=F["small"])
        inv = (f"крист {s['crystals']} · обсид {s['obsidian']} · якорь {s['anchors']} · "
               f"вагон {s['minecarts']}")
        d.text((px + 12, y + 136), inv, fill=MUTED, font=F["small"])
        inv2 = (f"геппл {s['gaps']} · хил {s['splashes']} · перл {s['pearls']} · "
                f"стрелы {s['ranged']} · блоки {s['blocks']}")
        d.text((px + 12, y + 154), inv2, fill=MUTED, font=F["small"])
        states = []
        if s["shield"]:
            states.append("щит")
        if s["cage"] > 0:
            states.append(f"клетка {s['cage']:.1f}s")
        if s["combo"] > 0:
            states.append(f"комбо x{s['combo']}")
        if s["stun"] > 0:
            states.append("стан")
        if s["buff"] > 0:
            states.append("бафф")
        if s["pillar"] > 0:
            states.append("на блоке")
        if s["ranged_charge"] > 0:
            states.append("натягивает лук")
        if s["in_reach"]:
            states.append("в зоне удара")
        d.text((px + 12, y + 176), " · ".join(states) if states else "—", fill=GOLD, font=F["small"])
        dist_note = "" if col != CYAN else f"дистанция {state['distance']:.2f} блока"
        d.text((px + 12, y + 204), dist_note, fill=WHITE, font=F["hud"])
        return y + 250

    y_end = fighter_panel("НЕЙРОСЕТЬ (PPO)", ai, CYAN, y)
    y_end = fighter_panel("СКРИПТОВЫЙ ПРОФИ", en, RED, y_end)

    # action being executed
    d.rectangle([px, y_end, px + pw, y_end + 74], fill=PANEL, outline=(52, 64, 86))
    act = header.get("action", 0)
    d.text((px + 12, y_end + 8), "действие агента", fill=MUTED, font=F["small"])
    d.text((px + 12, y_end + 26), f"[{act:02d}] {ACTION_LABEL.get(act, '?')}", fill=WHITE, font=F["hud"])
    last_tech = header.get("tech", "")
    d.text((px + 12, y_end + 50), f"приём: {last_tech}", fill=GOLD, font=F["small"])

    # running score / config
    sy0 = y_end + 84
    d.rectangle([px, sy0, px + pw, sy0 + 60], fill=PANEL, outline=(52, 64, 86))
    score = header.get("score")
    if score:
        d.text((px + 12, sy0 + 8), f"счёт серии  {score[0]} : {score[1]}"
                                   f"  (ничьих {score[2]})", fill=WHITE, font=F["hud"])
    d.text((px + 12, sy0 + 32), header.get("config", ""), fill=MUTED, font=F["small"])

    # banner on match end
    if header.get("result"):
        text = header["result"]
        tw = d.textlength(text, font=F["banner"])
        bx = (W - tw) / 2
        col = (120, 255, 160) if "ПОБЕДА" in text else (255, 120, 120)
        d.rectangle([bx - 28, ay + ah / 2 - 40, bx + tw + 28, ay + ah / 2 + 40], fill=(12, 16, 28),
                    outline=col, width=3)
        d.text((bx, ay + ah / 2 - 30), text, fill=col, font=F["banner"])
    return np.asarray(img, dtype=np.uint8)


# ------------------------------------------------------------------------- modes
def run_record(model_path: str, out: str, seed: int, skill: float, fps: int, substeps: int,
               stochastic: bool, fair: bool, extra_obs: bool, fight_index: int,
               fights: int = 3) -> None:
    import imageio

    model = PPO.load(str(Path(model_path).with_suffix("")), device="cpu")
    obs = Observer(model, seed=seed, skill=skill, fair=fair, extra_obs=extra_obs,
                   stochastic=stochastic)
    # advance to the requested fight (a recording should show a real fight, not a warm-up)
    fight = 0
    dealt = taken = 0.0
    while fight < fight_index:
        res = obs.step()
        dealt += res["damage_dealt"]
        taken += res["damage_taken"]
        if res["over"]:
            fight += 1
            obs.reset(seed=seed + fight * 7919)
    frames = []
    wins = losses = draws = 0
    total_dealt = total_taken = 0.0
    for fight_no in range(1, fights + 1):
        header = {"title": "PVP ARENA — запись боя", "action": 0, "tech": "",
                  "dealt": 0, "taken": 0, "score": (wins, losses, draws),
                  "config": f"{Path(model_path).name} · {'сэмплирование' if stochastic else 'argmax'}",
                  "subtitle": f"модель {Path(model_path).name} · skill {skill:.2f} · "
                              f"{'сэмплирование' if stochastic else 'argmax'} · "
                              f"бой №{fight + fight_no} из серии"}
        dealt = taken = 0.0
        step_no = 0
        done = False
        fx: dict | None = None
        while not done:
            res = obs.step()
            dealt += res["damage_dealt"]
            taken += res["damage_taken"]
            fx = {"blasts": res["blasts"], "hits": res["hits"]}
            st = obs.state()
            header.update({"action": res["action"], "dealt": dealt, "taken": taken,
                           "tech": st["log"][-1] if st["log"] else "",
                           "result": res["result"]})
            # one render per simulated step, held for `substeps` frames
            shot = render(st, header, fx)
            frames.extend([shot] * substeps)
            done = res["over"]
            step_no += 1
        # hold the result banner, then move to the next fight
        frames.extend([frames[-1]] * int(fps * 1.5))
        total_dealt += dealt
        total_taken += taken
        result = header.get("result", "")
        if "ПОБЕДА" in result:
            wins += 1
        elif "погиб" in result:
            losses += 1
        else:
            draws += 1
        print(f"  бой {fight_no}/{fights}: {result or 'без результата'} | шагов {step_no} | "
              f"урон {dealt:.1f} нанесено / {taken:.1f} получено")
        if fight_no < fights:
            obs.reset(seed=seed + (fight + fight_no) * 7919)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=8, pixelformat="yuv420p",
                                macro_block_size=16)
    try:
        for fr in frames:
            writer.append_data(fr)
    finally:
        writer.close()
    preview = Path(out).with_suffix(".png")
    Image.fromarray(frames[len(frames) // 2]).save(preview)
    print(f"записал {len(frames)} кадров ({len(frames)/fps:.1f} с) -> {out}")
    print(f"итог серии {wins}W/{losses}L/{draws}D | урон {total_dealt:.1f} нанесено / "
          f"{total_taken:.1f} получено")


def run_serve(model_path: str, port: int, seed: int, skill: float, stochastic: bool,
              fair: bool, extra_obs: bool, pace: float, live: bool) -> None:
    """Serve the observer as a browser stream.

    `live=True` advances the fight on its own at `pace` seconds per step (an agent
    demo); `live=False` waits for the viewer to press "next step" so it can be paused
    and inspected frame by frame.
    """
    import base64
    import threading

    model = PPO.load(str(Path(model_path).with_suffix("")), device="cpu")
    obs = Observer(model, seed=seed, skill=skill, fair=fair, extra_obs=extra_obs,
                   stochastic=stochastic)
    st = {"dealt": 0.0, "taken": 0.0, "action": 0, "tech": "", "result": "", "fight": 1,
          "fx": None, "pause": False, "log": [], "speed": 1.0,
          "wins": 0, "losses": 0, "draws": 0}
    lock = threading.RLock()

    def advance() -> None:
        with lock:
            res = obs.step()
            st["dealt"] += res["damage_dealt"]
            st["taken"] += res["damage_taken"]
            st["action"] = res["action"]
            st["fx"] = {"blasts": res["blasts"], "hits": res["hits"]}
            state = obs.state()
            st["tech"] = state["log"][-1] if state["log"] else ""
            st["result"] = res["result"]
            if res["over"]:
                result = res["result"]
                if "ПОБЕДА" in result:
                    st["wins"] += 1
                elif "погиб" in result:
                    st["losses"] += 1
                else:
                    st["draws"] += 1
                st["result"] = result
                time.sleep(1.2)
                st["fight"] += 1
                st["dealt"] = st["taken"] = 0.0
                obs.reset(seed=seed + st["fight"] * 7919)

    def frame_png() -> bytes:
        with lock:
            state = obs.state()
            header = {"title": "PVP ARENA — нейросеть в бою", "action": st["action"],
                      "tech": st["tech"], "dealt": st["dealt"], "taken": st["taken"],
                      "result": st["result"],
                      "subtitle": f"модель {Path(model_path).name} · skill {skill:.2f} · "
                                  f"{'сэмплирование' if stochastic else 'argmax'} · "
                                  f"бой №{st['fight']} · "
                                  f"{'live' if live else 'по шагам'}"}
            arr = render(state, header, st["fx"])
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=82)
        return buf.getvalue()

    def loop() -> None:
        while True:
            if live and not st["pause"]:
                advance()
            time.sleep(pace / max(st["speed"], 0.25))

    threading.Thread(target=loop, daemon=True).start()

    PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8">
<title>PVP ARENA</title>
<style>
 body{margin:0;background:#0d111a;color:#eef4fc;font:14px/1.4 system-ui,sans-serif;text-align:center}
 img{max-width:100%;height:auto;display:block;margin:0 auto}
 .bar{display:flex;gap:8px;justify-content:center;padding:10px;flex-wrap:wrap}
 button,a.btn{background:#1b2233;color:#eef4fc;border:1px solid #39445c;border-radius:8px;
   padding:8px 14px;font-size:14px;cursor:pointer;text-decoration:none}
 button:hover,a.btn:hover{background:#243049}
 .hint{color:#93a3bd;padding:6px 12px 16px}
</style>
<div class="bar">
  <button onclick="step()">шаг вперёд</button>
  <button onclick="toggle()" id="tgl">__TOGGLE__</button>
  <button onclick="reset()">новый бой</button>
  <a class="btn" href="/">3D-арена (реальное время)</a>
  <a class="btn" href="/api/state">JSON состояния</a>
</div>
<div class="hint">__HINT__</div>
<img id="v" src="/frame.jpg">
<script>
async function tick(){ try{ await fetch('/api/tick',{method:'POST'}); }catch(e){} }
function step(){ tick().then(refresh); }
function toggle(){ fetch('/api/toggle',{method:'POST'}).then(()=>location.reload()); }
function reset(){ fetch('/api/reset',{method:'POST'}).then(()=>location.reload()); }
function refresh(){ const i=document.getElementById('v'); i.src='/frame.jpg?t='+Date.now(); }
setInterval(refresh, __PERIOD__);
</script></html>"""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):  # noqa: N802
            path = self.path.split("?")[0]
            if path == "/three.module.min.js" or path == "/vendor/three.module.min.js":
                data = (ROOT / "web" / "vendor" / "three.module.min.js").read_bytes()
                self._send(200, data, "text/javascript; charset=utf-8")
                return
            if path == "/arena3d-art.js":
                data = (ROOT / "web" / "arena3d-art.js").read_bytes()
                self._send(200, data, "text/javascript; charset=utf-8")
                return
            if path in ("/", "/index.html", "/3d", "/3d/", "/spectate3d", "/3d.html"):
                data = (ROOT / "web" / "spectate3d.html").read_bytes()
                self._send(200, data, "text/html; charset=utf-8")
                return
            if path in ("/2d", "/2d/", "/simple", "/debug"):
                hint = ("трансляция идёт сама — можно поставить на паузу и жать «шаг вперёд»"
                        if live else "жми «шаг вперёд», чтобы прокручивать бой")
                html = (PAGE.replace("__TOGGLE__", "пауза" if live else "авто-проигрывание")
                        .replace("__HINT__", hint)
                        .replace("__PERIOD__", str(int(max(200, pace * 1000)))))
                self._send(200, html.encode(), "text/html; charset=utf-8")
            elif path == "/frame.jpg":
                self._send(200, frame_png(), "image/jpeg")
            elif path == "/api/state":
                with lock:
                    payload = {"fight": st["fight"], "action": st["action"],
                               "dealt": st["dealt"], "taken": st["taken"],
                               "tech": st["tech"], "result": st["result"],
                               "live": live and not st["pause"],
                               "speed": st["speed"],
                               "score": {"wins": st["wins"], "losses": st["losses"],
                                         "draws": st["draws"]},
                               "subtitle": SUBTITLE,
                               "state": obs.state()}
                self._send(200, json.dumps(payload).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):  # noqa: N802
            path = self.path.split("?")[0]
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            if path == "/api/tick":
                advance()
            elif path == "/api/toggle":
                st["pause"] = not st["pause"]
                self._send(200, json.dumps({"ok": True, "live": live and not st["pause"]}).encode(),
                           "application/json")
                return
            elif path == "/api/kit":
                # share a kit between the fighters or hand one out; body is JSON
                try:
                    body = json.loads(raw.decode() or "{}") if raw else {}
                except (ValueError, NameError):
                    body = {}
                who = str(body.get("who", "ai"))
                who = who if who in ("ai", "enemy") else "ai"
                kit = body.get("kit")
                with lock:
                    if kit is None:                       # copy the other side's kit
                        kit = obs.loadout("enemy" if who == "ai" else "ai")
                    loadout = obs.give_kit(who, kit)
                self._send(200, json.dumps({"ok": True, "who": who, "loadout": loadout}).encode(),
                           "application/json")
                return
            elif path == "/api/speed":
                query = self.path.split("?", 1)[1] if "?" in self.path else ""
                try:
                    value = float(dict(p.split("=") for p in query.split("&") if "=" in p).get("value", 1.0))
                except (ValueError, KeyError):
                    value = 1.0
                st["speed"] = max(0.25, min(4.0, value))
                self._send(200, json.dumps({"ok": True, "speed": st["speed"]}).encode(),
                           "application/json")
                return
            elif path == "/api/reset":
                with lock:
                    st["fight"] += 1
                    st["dealt"] = st["taken"] = 0.0
                    obs.reset(seed=seed + st["fight"] * 7919)
            self._send(200, b'{"ok":true}', "application/json")

    SUBTITLE = (f"модель {Path(model_path).name} · противник skill {skill:.2f} · "
                f"{'сэмплирование' if stochastic else 'argmax'} · "
                f"{'честная арена' if fair else 'старая арена'}")

    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    httpd.daemon_threads = True
    print(f"трансляция боя: http://0.0.0.0:{port}", flush=True)
    httpd.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description="Watch an agent fight (record or live stream).")
    ap.add_argument("--model", default="models/pvp_temps_50k",
                    help="models/pvp_temps_50k is trained with item timings; "
                         "models/pvp_fair_50k is the older, timing-blind build")
    ap.add_argument("--skill", type=float, default=1.0, help="scripted opponent skill 0..1")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--argmax", action="store_true", help="use the deterministic action")
    ap.add_argument("--unfair", action="store_true", help="legacy privileged-opponent arena")
    ap.add_argument("--no-extra-obs", action="store_true")
    ap.add_argument("--record", default=None, help="write an mp4 here")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--substeps", type=int, default=3)
    ap.add_argument("--fight-index", type=int, default=0,
                    help="skip N completed fights before recording")
    ap.add_argument("--fights", type=int, default=3, help="how many fights to record")
    ap.add_argument("--serve", type=int, default=None, help="serve a live stream on this port")
    ap.add_argument("--pace", type=float, default=0.16, help="seconds per simulated step")
    ap.add_argument("--step-mode", action="store_true",
                    help="serve without auto-advancing (viewer presses 'next step')")
    args = ap.parse_args()

    extra = not args.no_extra_obs
    fair = not args.unfair
    if args.record:
        run_record(args.model, args.record, args.seed, args.skill, args.fps, args.substeps,
                   not args.argmax, fair, extra, args.fight_index, args.fights)
    if args.serve:
        run_serve(args.model, args.serve, args.seed, args.skill, not args.argmax, fair, extra,
                  args.pace, live=not args.step_mode)
    if not args.record and not args.serve:
        raise SystemExit("выберите --record out.mp4 или --serve PORT")


if __name__ == "__main__":
    main()
