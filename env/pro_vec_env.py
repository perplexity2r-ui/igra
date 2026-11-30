"""PRO Minecraft 1.16.5 PvP arena — full technique set, vectorised for 500k-fight training.

New meta techniques on top of the randomizer arena (`env/sim_env.py`):
  * **End Crystal** detonation (obsidian base + crystal) — enormous AoE, self-damage if too close.
  * **Respawn Anchor** charged blast (glowstone) — fast, short-radius, huge damage.
  * **TNT Minecart** (rail + minecart + TNT) — long-range explosive with heavy knockback.
  * **Obsidian blast cage** — walls up to absorb explosion damage & grant resist.
  * **W-tap sprint-reset combo** — bonus damage, knockback cancel, faster follow-up.
  * **Pearl + crystal combo** — blink into the enemy and detonate instantly.

The opponent is a **professional scripted pro player** (skill-scaled): it kites at crystal
distance, shield-times, axe-breaks shields, cages against blasts, drinks, traps, pearls in
and executes full explosive combos — not a random walker anymore.

The legacy observation is `Box(34,)`; terrain-aware fine-tuning adds ten sensors (`Box(44,)`). Actions remain `Discrete(30)`, and the original 34-feature order is unchanged.
"""
from __future__ import annotations

import copy
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from .sim_env import ARMOR_TIERS, BLOCK_TYPES, MELEE_POOL, RANGED_LOADOUT_WEIGHTS, RANGED_TYPES
from .combat_terrain import CombatTerrain, TERRAIN_SENSOR_COUNT

N_ACTIONS = 30
OBS_DIM = 34
TERRAIN_OBS_DIM = OBS_DIM + TERRAIN_SENSOR_COUNT
# Optional observation block (dims 34..36 / appended after terrain sensors).
# The base 34 dimensions are unchanged; the extras expose swing readiness, which the
# original observation only encoded as a boolean, so the policy could not time its
# swings against the opponent's cooldown.
EXTRA_OBS_DIM = 3
EXTRA_FEATURES = (
    "learner_swing_readiness",   # 0 = just swung, 1 = ready to hit
    "enemy_swing_readiness",     # how soon the opponent can hit back
    "escape_cooldown",           # 0 = combo break ready
)
DT = 0.10

# --- consumable timing, in seconds ------------------------------------------------
# Every "use" action takes time, like the real item does: you cannot swing a sword
# mid-bite, and a golden apple is a slow, committed heal. Previously a single
# `use_lock` of 0.2-0.35 s covered every item, so eating a gapple and throwing a
# splash looked identical and both were nearly free.
GAP_EAT_TIME = 1.6          # golden apple: the long, risky eat
SPLASH_USE_TIME = 0.5       # splash potion: short throw
BUFF_DRINK_TIME = 1.0       # potion bottle: real drinking animation
PEARL_USE_TIME = 0.3        # ender pearl throw
PEARL_COOLDOWN = 1.5        # pearl cooldown, unchanged, now also on the pro
FOOD_COOLDOWN = 1.2         # cannot chain-eat instantly

# --- shield ----------------------------------------------------------------------
# Holding a shield used to last until the shield was broken. Vanilla disables the
# shield for 5 s after an axe hit, and this mirrors the "you can't block forever"
# pressure of the real game.
SHIELD_RAISE_TIME = 0.15     # shield comes up after a short raise
SHIELD_AXE_DISABLE = 5.0     # seconds the shield is unusable after an axe break
WALK = 4.317
SPRINT = 5.612
REACH = 3.25
ARENA_BOUND = 9.2
DEATH = 6.0
MAX_OBSTACLES = 6
MAX_STEPS = 600

WEAPON_DMG = np.array([w.damage for w in MELEE_POOL], dtype=np.float32)
WEAPON_CD = np.array([w.cooldown for w in MELEE_POOL], dtype=np.float32)
WEAPON_KB = np.array([w.kb_mult for w in MELEE_POOL], dtype=np.float32)
WEAPON_AXE = np.array([1.0 if w.shield_break else 0.0 for w in MELEE_POOL], dtype=np.float32)
WEAPON_FIRE = np.array([w.fire_seconds for w in MELEE_POOL], dtype=np.float32)
AXE_INDEX = int(next((i for i, w in enumerate(MELEE_POOL) if w.shield_break), 0))
ARMOR_RED = np.array([a.reduction for a in ARMOR_TIERS], dtype=np.float32)
RANGED_DMG = np.array([r.damage for r in RANGED_TYPES], dtype=np.float32)
RANGED_KB = np.array([r.knockback for r in RANGED_TYPES], dtype=np.float32)
RANGED_SLOW = np.array([r.slow_sec for r in RANGED_TYPES], dtype=np.float32)
RANGED_PIERCE = np.array([1.0 if r.pierces_armor else 0.0 for r in RANGED_TYPES], dtype=np.float32)
RANGED_CHARGE = np.array([r.charge_sec for r in RANGED_TYPES], dtype=np.float32)
RANGED_MAX_RANGE = np.array([r.max_range for r in RANGED_TYPES], dtype=np.float32)
RANGED_ACTION_LOCK = np.full(len(RANGED_TYPES), 0.15, dtype=np.float32)
RANGED_BOW_INDEX = next(i for i, r in enumerate(RANGED_TYPES) if r.ranged_id == "bow")
RANGED_CROSSBOW_INDEX = next(i for i, r in enumerate(RANGED_TYPES) if r.ranged_id == "crossbow")

# technique ids recorded for logging
TECHNIQUES = [
    "none", "golden_apple", "instant_heal", "ender_pearl", "buff_potion", "ranged",
    "block_barricade", "cobweb_trap", "lava_trap", "water_bucket", "pillar_jump",
    "end_crystal", "respawn_anchor", "tnt_minecart", "obsidian_cage", "wtap_combo",
    "pearl_crystal", "shield_block", "combo_break", "combo_counter",
]
T_GAP, T_HEAL, T_PEARL, T_BUFF, T_RANGED = 1, 2, 3, 4, 5
T_BARRICADE, T_COBWEB, T_LAVA, T_WATER, T_PILLAR = 6, 7, 8, 9, 10
T_CRYSTAL, T_ANCHOR, T_MINECART, T_CAGE, T_WTAP, T_PEARL_CRYSTAL = 11, 12, 13, 14, 15, 16
T_SHIELD = 17
T_COMBO_BREAK, T_COMBO_COUNTER = 18, 19
A_COMBO_BREAK, A_COMBO_COUNTER = 28, 29

# combo tuning: consecutive hits on a reeling target ramp up, and the reeling bot
# is stunned so a clean chain can be "combo'd" — escaping resets the streak.
COMBO_WINDOW = 1.6     # seconds a hit keeps the combo alive (spans swing cooldown)
COMBO_STUN = 0.45      # seconds a combo'd bot cannot swing back
COMBO_RAMP = 0.06      # +6% damage per combo hit (capped)
COMBO_BREAK_LOCK = 0.18  # i-frames granted right after a successful escape
COUNTER_WINDOW = 1.8   # seconds an escape leaves the attacker open to a counter

# --- fairness knobs (see `ProArena(fair=...)`) ------------------------------------
# The scripted "professional" only uses its brain. Historically it also got a
# privileged loadout roll (strong weapons, heavy armour) and +0.45 blocks of melee
# reach, while the learner had to fight with the bottom of the weapon pool and paid
# movement/knockback for every combo escape. That asymmetry is invisible in the
# reward but dominates the outcome: even a hand-written greedy player loses ~90% of
# fair fights. `fair=True` removes it so the opponent is proportionally stronger
# (higher accuracy, faster reactions, better decisions) instead of outright richer.
FAIR_PRO_LOADOUT_BIAS = 0.0     # 0 = pro rolls the same distribution as the learner
FAIR_ENEMY_REACH_BONUS = 0.0    # extra melee reach the pro earns from aggression
FAIR_ESCAPE_GRANTS_GAP = True   # escaping pushes the attacker back like vanilla knockback


class BotArrays:
    """All per-bot state as numpy arrays of shape (n,)."""

    def __init__(self, n: int):
        f = np.float32
        self.hp = np.full(n, 20.0, f)
        self.abs = np.zeros(n, f)
        self.cd = np.zeros(n, f)
        self.hurt_cd = np.zeros(n, f)
        self.regen = np.zeros(n, f)
        self.food_cd = np.zeros(n, f)        # golden-apple cooldown
        self.shield_raise = np.zeros(n, f)   # shield raise wind-up before it blocks
        self.shield_hold = np.zeros(n, f)    # how long the current block lasts
        self.buff = np.zeros(n, f)
        self.fire = np.zeros(n, f)
        self.slow = np.zeros(n, f)
        self.web = np.zeros(n, f)
        self.lava = np.zeros(n, f)
        self.pillar = np.zeros(n, f)
        self.pearl_cd = np.zeros(n, f)
        self.use_lock = np.zeros(n, f)
        self.shield_disabled = np.zeros(n, f)
        self.shield_up = np.zeros(n, bool)
        self.shield_held = np.zeros(n, bool)  # current offhand block while guarding
        self.has_shield = np.zeros(n, bool)
        self.has_totem = np.zeros(n, bool)
        self.cage_until = np.zeros(n, f)

        self.weapon = np.zeros(n, np.int32)
        self.armor = np.zeros(n, np.int32)
        self.ranged_type = np.zeros(n, np.int32)

        self.blocks = np.zeros(n, f)
        self.cobwebs = np.zeros(n, f)
        self.lava_bk = np.zeros(n, f)
        self.water_bk = np.zeros(n, f)
        self.gaps = np.zeros(n, f)
        self.splashes = np.zeros(n, f)
        self.pearls = np.zeros(n, f)
        self.buffs = np.zeros(n, f)
        self.ranged = np.zeros(n, f)
        self.ranged_charge = np.zeros(n, f)
        self.ranged_loaded = np.zeros(n, bool)
        self.has_ranged_weapon = np.zeros(n, bool)
        self.crystals = np.zeros(n, f)
        self.anchors = np.zeros(n, f)
        self.minecarts = np.zeros(n, f)
        self.obsidian = np.zeros(n, f)

        self.pos = np.zeros((n, 2), np.float32)
        self.vel = np.zeros((n, 2), np.float32)
        self.y = np.zeros(n, f)
        self.vy = np.zeros(n, f)

        # combo state: consecutive hits landed on *this* bot + time locked in the combo
        self.combo_taken = np.zeros(n, np.int32)
        self.stun = np.zeros(n, f)
        self.combo_window = np.zeros(n, f)   # time left to continue/escape the current combo
        self.escape_cd = np.zeros(n, f)      # cooldown on combo_break
        self.counter_until = np.zeros(n, f)  # window to punish right after escaping
        self.counter_armed = np.zeros(n, f)  # buffered counter request (fires on cooldown)
        self.crit_armed = np.zeros(n, bool)  # action 9 queues a jump-crit for the falling window
        self.crit_window = np.zeros(n, f)

        # manual overrides (set for a human-controlled player)
        self.force_weapon = np.full(n, -1, np.int32)
        self.force_armor = np.full(n, -1, np.int32)

    # convenience derived values -------------------------------------------------
    def _idx(self, arr: np.ndarray) -> np.ndarray:
        return np.where(self.force_weapon >= 0, self.force_weapon, arr)

    def dmg(self) -> np.ndarray:
        return WEAPON_DMG[self._idx(self.weapon)]

    def cd_time(self) -> np.ndarray:
        return WEAPON_CD[self._idx(self.weapon)]

    def kb_mult(self) -> np.ndarray:
        return WEAPON_KB[self._idx(self.weapon)]

    def is_axe(self) -> np.ndarray:
        return WEAPON_AXE[self._idx(self.weapon)] > 0.5

    def fire_sec(self) -> np.ndarray:
        return WEAPON_FIRE[self._idx(self.weapon)]

    def armor_red(self) -> np.ndarray:
        ai = np.where(self.force_armor >= 0, self.force_armor, self.armor)
        return ARMOR_RED[ai]

    def ranged_spec(self):
        return (
            RANGED_DMG[self.ranged_type],
            RANGED_KB[self.ranged_type],
            RANGED_SLOW[self.ranged_type],
            RANGED_PIERCE[self.ranged_type] > 0.5,
        )

    def reset_mask(self, mask: np.ndarray) -> None:
        for arr in (
            self.cd, self.hurt_cd, self.regen, self.buff, self.fire, self.slow, self.web,
            self.lava, self.pillar, self.pearl_cd, self.use_lock, self.shield_disabled,
            self.stun, self.combo_window, self.escape_cd, self.counter_until, self.counter_armed,
            self.crit_window, self.y, self.vy, self.blocks, self.cobwebs, self.lava_bk, self.water_bk,
            self.gaps, self.splashes, self.pearls, self.buffs, self.ranged,
            self.ranged_charge, self.crystals, self.anchors, self.minecarts, self.obsidian,
            self.cage_until, self.food_cd, self.shield_raise, self.shield_hold,
        ):
            arr[mask] = 0.0
        self.hp[mask] = 20.0
        self.abs[mask] = 0.0
        self.shield_up[mask] = False
        self.shield_held[mask] = False
        self.has_shield[mask] = False
        self.has_totem[mask] = False
        self.ranged_loaded[mask] = False
        self.has_ranged_weapon[mask] = False
        self.crit_armed[mask] = False
        self.vel[mask] = 0.0
        self.force_weapon[mask] = -1
        self.force_armor[mask] = -1
        self.combo_taken[mask] = 0
        self.combo_window[mask] = 0.0


class ProArena:
    """Vectorised PRO PvP arena. `n` independent fights simulated in lock-step."""

    def __init__(
        self, n: int = 1, seed: int | None = None, difficulty: float = 1.0,
        terrain_mix: float = 0.0, terrain_obs: bool = False, fair: bool = False,
        extra_obs: bool = False,
    ):
        self.n = int(n)
        self.fair = bool(fair)
        self.extra_obs = bool(extra_obs)
        self.rng = np.random.default_rng(seed)
        self.terrain_mix = float(np.clip(terrain_mix, 0.0, 1.0))
        self.terrain_obs = bool(terrain_obs)
        self.terrain = CombatTerrain(self.n, self.rng, ARENA_BOUND)
        self.difficulty = np.full(self.n, float(difficulty), np.float32)
        # training wheels for the *opponent*: ramp from beatable to full pro
        self.e_skill = np.full(self.n, float(difficulty), np.float32)
        self.L = BotArrays(self.n)
        self.E = BotArrays(self.n)
        self.step_count = np.zeros(self.n, np.int32)
        self.t = np.zeros(self.n, np.float32)
        self.obstacles = np.zeros((self.n, MAX_OBSTACLES, 2), np.float32)
        self.obstacle_ttl = np.zeros((self.n, MAX_OBSTACLES), np.float32)
        self.obstacle_n = np.zeros(self.n, np.int32)
        self.human = np.zeros(self.n, bool)     # env controlled by a human (no enemy brain)
        self.ai_drives_learner = np.zeros(self.n, bool)  # when True, learner is the AI
        self.consumed = np.zeros((self.n, len(TECHNIQUES)), np.int32)
        self.last_tech = np.zeros(self.n, np.int32)
        self.events = [dict() for _ in range(self.n)]
        self._ai_action: np.ndarray | None = None
        self._human_action: np.ndarray | None = None
        self.human_tech = np.zeros(self.n, np.int32)
        self._human_broke = np.zeros(self.n, bool)     # pve: human escaped an AI chain
        self._human_countered = np.zeros(self.n, bool)  # pve: human landed a counter
        self.pve = False
        self.e_aggression = 0.0   # scripted opponent pressure
        self.player_aggression = 0.0  # learner pursuit/tradeoff reward shaping (0..1)
        self.combo_curriculum = 0.0  # share of fights that start mid-chain
        self.reset(np.ones(self.n, bool))

    @property
    def obs_dim(self) -> int:
        return (OBS_DIM + (TERRAIN_SENSOR_COUNT if self.terrain_obs else 0)
                + (EXTRA_OBS_DIM if self.extra_obs else 0))

    # ------------------------------------------------------------------ loadouts
    def _pick_diff(self, n: int, hi: int, avoid: np.ndarray) -> np.ndarray:
        """n random ints in [0, hi) that never equal the matching `avoid` entry."""
        out = self.rng.integers(0, hi, n)
        bad = out == avoid
        tries = 0
        while bad.any() and tries < 8:
            out[bad] = self.rng.integers(0, hi, int(bad.sum()))
            bad = out == avoid
            tries += 1
        return out

    def _roll(self, B: BotArrays, mask: np.ndarray, avoid_w: np.ndarray, avoid_a: np.ndarray,
              avoid_r: np.ndarray, pro: bool) -> None:
        n = int(mask.sum())
        if n == 0:
            return
        r = self.rng
        diff = self.difficulty[mask]
        w = self._pick_diff(n, len(MELEE_POOL), avoid_w[mask])
        a = self._pick_diff(n, len(ARMOR_TIERS), avoid_a[mask])
        ranged_avoid = avoid_r[mask]
        rr = np.empty(n, np.int32)
        for excluded in np.unique(ranged_avoid):
            choose = ranged_avoid == excluded
            weights = RANGED_LOADOUT_WEIGHTS.copy()
            if 0 <= excluded < len(weights):
                weights[excluded] = 0.0
            weights /= weights.sum()
            rr[choose] = r.choice(len(RANGED_TYPES), int(choose.sum()), p=weights)
        if pro and self.fair:
            # Fair mode: the scripted pro is stronger through decisions and accuracy,
            # not through a rigged loot roll. It draws from the same pool as the learner.
            pro = False
        if pro:
            # Professionals favour the strong half of the arsenal & heavy armour.
            strong = np.array([6, 7, 8, 9, 10, 11], np.int32)
            fav = r.random(n) < (0.15 + 0.25 * diff)
            w = np.where(fav, strong[r.integers(0, len(strong), n)], w)
            bad = w == avoid_w[mask]
            if bad.any():
                w[bad] = self._pick_diff(int(bad.sum()), len(MELEE_POOL), avoid_w[mask][bad])
            afav = r.random(n) < (0.35 + 0.25 * diff)
            a = np.where(afav, r.integers(2, 5, n), a)
            bad = a == avoid_a[mask]
            if bad.any():
                a[bad] = self._pick_diff(int(bad.sum()), len(ARMOR_TIERS), avoid_a[mask][bad])

        blocks = np.where(r.random(n) < 0.85, r.integers(4, 25, n), 0).astype(np.float32)
        cobwebs = np.where(r.random(n) < 0.55, r.integers(1, 5, n), 0).astype(np.float32)
        lava_bk = (r.random(n) < 0.45).astype(np.float32)
        water_bk = (r.random(n) < 0.50).astype(np.float32)
        has_shield = r.random(n) < 0.55
        has_totem = (~has_shield) & (r.random(n) < 0.20)

        heal_roll = r.integers(0, 5, n)
        primary = r.random(n) < 0.75
        gaps = np.where(heal_roll == 3,
                        np.where(primary, r.integers(1, 4, n), 0),
                        np.where(r.random(n) < 0.45, r.integers(1, 3, n), 0)).astype(np.float32)
        splashes = np.where(heal_roll != 3,
                            np.where(primary, r.integers(1, 4, n), 0),
                            np.where(r.random(n) < 0.45, r.integers(1, 3, n), 0)).astype(np.float32)
        pearls = np.where(r.random(n) < 0.55, r.integers(1, 4, n), 0).astype(np.float32)
        buffs = np.where(r.random(n) < 0.50, r.integers(1, 3, n), 0).astype(np.float32)
        rcnt = np.zeros(n, np.float32)
        for i in range(len(RANGED_TYPES)):
            sel = rr == i
            if sel.any():
                rcnt[sel] = r.integers(RANGED_TYPES[i].min_count,
                                       RANGED_TYPES[i].max_count + 1, int(sel.sum()))
        ranged = np.where(r.random(n) < 0.75, rcnt, 0).astype(np.float32)

        crystals = np.where(r.random(n) < 0.62, r.integers(1, 7, n), 0).astype(np.float32)
        obsidian = np.where(r.random(n) < 0.78, r.integers(4, 17, n), 0).astype(np.float32)
        anchors = np.where(r.random(n) < 0.42, r.integers(1, 4, n), 0).astype(np.float32)
        minecarts = np.where(r.random(n) < 0.46, r.integers(1, 5, n), 0).astype(np.float32)

        B.weapon[mask] = w
        B.armor[mask] = a
        B.ranged_type[mask] = rr
        B.blocks[mask] = blocks
        B.cobwebs[mask] = cobwebs
        B.lava_bk[mask] = lava_bk
        B.water_bk[mask] = water_bk
        B.has_shield[mask] = has_shield
        B.has_totem[mask] = has_totem
        B.gaps[mask] = gaps
        B.splashes[mask] = splashes
        B.pearls[mask] = pearls
        B.buffs[mask] = buffs
        B.ranged[mask] = ranged
        B.has_ranged_weapon[mask] = (
            (ranged > 0.0) & np.isin(rr, [RANGED_BOW_INDEX, RANGED_CROSSBOW_INDEX])
        )
        B.crystals[mask] = crystals
        B.obsidian[mask] = obsidian
        B.anchors[mask] = anchors
        B.minecarts[mask] = minecarts

    def reset(self, mask: np.ndarray | None = None) -> np.ndarray:
        if mask is None:
            mask = np.ones(self.n, bool)
        n = self.n
        r = self.rng
        self.L.reset_mask(mask)
        self.E.reset_mask(mask)
        self.step_count[mask] = 0
        self._human_action = None
        self.t[mask] = 0.0
        self.obstacle_ttl[mask] = 0.0
        self.obstacle_n[mask] = 0
        self.consumed[mask] = 0
        self.last_tech[mask] = 0
        for i in np.flatnonzero(mask):
            self.events[i] = {}

        idx = np.flatnonzero(mask)
        k = len(idx)
        if k == 0:
            return self._obs()
        ang = r.uniform(0.0, 2.0 * np.pi, k)
        sep = r.uniform(4.0, 10.5, k)
        centre = r.uniform(-2.5, 2.5, (k, 2))
        off = np.stack([np.cos(ang), np.sin(ang)], 1) * (sep * 0.5)[:, None]
        lp = np.clip(centre - off, -ARENA_BOUND, ARENA_BOUND).astype(np.float32)
        ep = np.clip(centre + off, -ARENA_BOUND, ARENA_BOUND).astype(np.float32)
        self.L.pos[mask] = lp
        self.E.pos[mask] = ep

        sub = np.zeros(self.n, bool)
        sub[idx] = True
        self._roll(self.L, sub, np.full(self.n, -1, np.int32), np.full(self.n, -1, np.int32),
                   np.full(self.n, -1, np.int32), pro=False)
        # Enemy is a professional: harder loadouts & mirrored asymmetry
        self._roll(self.E, sub, self.L.weapon.copy(), self.L.armor.copy(),
                   self.L.ranged_type.copy(), pro=True)

        # combo curriculum — a share of fights starts with the learner already reeling,
        # with the attacker parked inside reach so escaping must happen right away
        if getattr(self, "combo_curriculum", 0.0) > 0.0:
            hit = mask & (r.random(n) < self.combo_curriculum)
            if bool(hit.any()):
                self.L.combo_taken[hit] = 2
                self.L.combo_window[hit] = COMBO_WINDOW
                self.L.stun[hit] = COMBO_STUN
                self.L.hurt_cd[hit] = 0.5
                offset = self.E.pos[hit] - self.L.pos[hit]
                norm = np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), 1e-6)
                self.E.pos[hit] = np.clip(self.L.pos[hit] + offset / norm * 2.1,
                                          -ARENA_BOUND, ARENA_BOUND)
        self.terrain.reset(mask, self.L.pos, self.E.pos, self.terrain_mix)
        return self._obs()

    def set_combo_curriculum(self, share: float) -> None:
        """Share (0..1) of new fights that start with the learner already in a chain."""
        self.combo_curriculum = float(np.clip(share, 0.0, 0.9))

    def set_aggression(self, value: float) -> None:
        """0..1 — how relentlessly the scripted pro chases combo chains."""
        self.e_aggression = float(np.clip(value, 0.0, 1.0))

    def set_player_aggression(self, value: float) -> None:
        """0..1 — reward pressure for the learner to close distance and trade damage."""
        self.player_aggression = float(np.clip(value, 0.0, 1.0))

    def set_ai_action(self, action) -> None:
        """Queue the action the AI opponent should execute on the next step."""
        self._ai_action = np.asarray(action, np.int32)

    def set_human_action(self, action) -> None:
        """Queue the action the human player executes on the next step (PvE mode)."""
        self._human_action = None if action is None else np.asarray(action, np.int32)

    def set_difficulty(self, value: float) -> None:
        self.difficulty[:] = float(value)
        self.e_skill[:] = float(value)

    def set_enemy_skill(self, value: float) -> None:
        skill = float(np.clip(value, 0.0, 1.0))
        self._skill = skill
        self.difficulty[:] = skill
        self.e_skill[:] = skill

    # ---------------------------------------------------------------- helpers
    def _speed_mult(self, B: BotArrays) -> np.ndarray:
        m = np.ones(self.n, np.float32)
        m = np.where(B.buff > 0, m * 1.35, m)
        m = np.where(B.slow > 0, m * 0.72, m)
        m = np.where(B.web > 0, m * 0.22, m)
        m = np.where(B.lava > 0, m * 0.50, m)
        return m

    def _damage(self, B: BotArrays, raw: np.ndarray, bypass=False,
                blast=False, iframes: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Apply raw damage with vanilla 10-tick invulnerability frames; returns (dealt, pop)."""
        raw = np.maximum(np.asarray(raw, np.float32), 0.0)
        if iframes:
            raw = raw * (B.hurt_cd <= 0.0)
            B.hurt_cd = np.where(raw > 0.0, 0.5, B.hurt_cd)
        bypass = np.asarray(bypass, np.float32) * np.ones(self.n, np.float32)
        blast = np.asarray(blast, np.float32) * np.ones(self.n, np.float32)
        factor = np.where(bypass > 0.5, 0.0, np.where(blast > 0.5, 0.35, 0.78))
        red = B.armor_red() * factor
        red = np.where(B.cage_until > 0.0, np.minimum(0.92, red + 0.45), red)
        red = np.where((blast > 0.5) & B.shield_up & (B.shield_disabled <= 0.0),
                       np.minimum(0.95, red + 0.25), red)
        mit = np.maximum(raw * (1.0 - red), 0.0)
        used_abs = np.minimum(B.abs, mit)
        rem = mit - used_abs
        old_hp = B.hp
        new_hp = np.maximum(0.0, old_hp - rem)
        pop = (new_hp <= DEATH) & B.has_totem
        B.has_totem = np.where(pop, False, B.has_totem)
        new_hp = np.where(pop, 11.0, new_hp)
        B.abs = np.where(pop, 4.0, np.maximum(0.0, B.abs - used_abs))
        B.regen = np.where(pop, 4.5, B.regen)
        B.fire = np.where(pop, 0.0, B.fire)
        B.lava = np.where(pop, 0.0, B.lava)
        dealt = used_abs + np.where(pop, old_hp, np.maximum(0.0, old_hp - new_hp))
        B.hp = new_hp
        return dealt, pop

    def _ranged_action(
        self,
        shooter: BotArrays,
        target: BotArrays,
        requested: np.ndarray,
        dist: np.ndarray,
        direction: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Run the generic projectile or bow/crossbow draw-and-release state machine."""
        ranged_type = shooter.ranged_type
        is_bow = ranged_type == RANGED_BOW_INDEX
        is_crossbow = ranged_type == RANGED_CROSSBOW_INDEX
        is_charged_weapon = is_bow | is_crossbow
        cover = self._obstacle_between(shooter.pos, target.pos)
        in_range = (dist >= 1.6) & (dist <= RANGED_MAX_RANGE[ranged_type])
        valid_target = in_range & ~cover
        unlocked = shooter.use_lock <= 0.0
        idle = shooter.ranged_charge <= 0.0
        available = (shooter.ranged > 0.0) | shooter.ranged_loaded
        ready_action = requested & unlocked & idle
        due = (shooter.ranged_charge > 0.0) & (shooter.ranged_charge <= DT + 1e-6)

        # Bows release automatically after a full draw. Crossbows consume a bolt
        # when loading completes, remain loaded, then fire on the next action 17.
        start_charge = (ready_action & is_charged_weapon & ~shooter.ranged_loaded
                        & (shooter.ranged > 0.0) & valid_target)
        start_charge &= RANGED_CHARGE[ranged_type] > 0.0
        bow_shot = due & is_bow & (shooter.ranged > 0.0)
        crossbow_loaded = due & is_crossbow & (shooter.ranged > 0.0)
        generic_shot = (ready_action & ~is_charged_weapon & (shooter.ranged > 0.0)
                        & valid_target)
        crossbow_shot = (ready_action & is_crossbow & shooter.ranged_loaded
                         & valid_target & ~due)
        shot = generic_shot | bow_shot | crossbow_shot

        # A completed bow draw expends an arrow; a completed crossbow draw loads
        # one into the weapon, so the loaded state remains usable with zero reserve.
        consume_arrow = bow_shot | crossbow_loaded
        shooter.ranged = np.where(consume_arrow, np.maximum(0.0, shooter.ranged - 1.0),
                                  shooter.ranged)
        shooter.ranged_loaded = np.where(crossbow_loaded, True, shooter.ranged_loaded)
        shooter.ranged_loaded = np.where(crossbow_shot, False, shooter.ranged_loaded)
        shooter.ranged_charge = np.where(start_charge | due, 0.0, shooter.ranged_charge)
        shooter.ranged_charge = np.where(start_charge, RANGED_CHARGE[ranged_type],
                                         shooter.ranged_charge)
        shooter.use_lock = np.where(start_charge, RANGED_CHARGE[ranged_type], shooter.use_lock)
        # The draw lock has elapsed by release/load completion. A fired crossbow
        # receives the short action lock; a bow can begin its next draw immediately.
        shooter.use_lock = np.where(crossbow_loaded, 0.0, shooter.use_lock)
        shooter.use_lock = np.where(bow_shot, 0.0, shooter.use_lock)
        shooter.use_lock = np.where(generic_shot | crossbow_shot,
                                    RANGED_ACTION_LOCK[ranged_type], shooter.use_lock)

        blocked = (target.has_shield & target.shield_up & (target.shield_disabled <= 0.0)
                   & (RANGED_PIERCE[ranged_type] < 0.5))
        landed = shot & valid_target & ~blocked
        rdm, rkb, rsl, rpierce = shooter.ranged_spec()
        raw = np.where(landed, rdm, 0.0)
        dealt, popped = self._damage(target, raw, bypass=rpierce)
        target.slow = np.where(dealt > 0.0, np.maximum(target.slow, rsl), target.slow)
        target.vel += direction * np.where(dealt > 0.0, rkb, 0.0)[:, None]
        missed = (shot & ~valid_target) | (ready_action & available & ~valid_target
                                            & ~shooter.ranged_loaded)
        invalid = ready_action & ~available
        return {
            "acted": start_charge | due | shot,
            "charge_started": start_charge,
            "shot": shot,
            "bow_shot": bow_shot,
            "crossbow_shot": crossbow_shot,
            # Projectile contact is a useful hit even during the target's vanilla
            # hurt cooldown; separate this from the numeric damage reward.
            "bow_hit": bow_shot & landed,
            "crossbow_hit": crossbow_shot & landed,
            "damage": dealt,
            "popped": popped,
            "blocked": shot & valid_target & blocked,
            "waste": missed | invalid,
            "tech": shot,
        }

    def _explode(self, target: BotArrays, caster: BotArrays, power: float, falloff: float,
                 self_power: float, self_falloff: float, armor_kind: str = "blast"):
        """AoE explosion at the target's feet. Returns (dmg_to_target, dmg_to_caster)."""
        d_t = np.linalg.norm(target.pos - caster.pos, axis=1)
        # crystal / anchor sits ~0.6 blocks from the target
        dmg_t = np.maximum(power - falloff * 0.6, 0.0)
        dmg_c = np.maximum(self_power - self_falloff * d_t, 0.0)
        cage_t = target.cage_until > 0.0
        dmg_t = np.where(cage_t, dmg_t * 0.35, dmg_t)
        cage_c = caster.cage_until > 0.0
        dmg_c = np.where(cage_c, dmg_c * 0.35, dmg_c)
        d_tgt, _ = self._damage(target, dmg_t, blast=True)
        d_self, _ = self._damage(caster, dmg_c, blast=True)
        hit_dir = target.pos - caster.pos
        norm = np.maximum(np.linalg.norm(hit_dir, axis=1, keepdims=True), 1e-6)
        target.vel += (hit_dir / norm) * 5.5
        return d_tgt, d_self, dmg_t, dmg_c, dmg_c.sum()

    def set_terrain_mix(self, value: float) -> None:
        """Share (0..1) of new fights that use a randomized non-flat terrain."""
        self.terrain_mix = float(np.clip(value, 0.0, 1.0))

    def _move_with_terrain(
        self, old_pos: np.ndarray, proposed_pos: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        old = np.asarray(old_pos, dtype=np.float32).reshape(self.n, 2)
        candidate = self._push_out(np.clip(proposed_pos, -ARENA_BOUND, ARENA_BOUND))
        delta = candidate - old
        distance = np.linalg.norm(delta, axis=1)
        climb = np.maximum(self.terrain.height(candidate) - self.terrain.height(old), 0.0)
        uphill_scale = np.clip(1.0 - 0.35 * climb / np.maximum(distance, 0.1), 0.55, 1.0)
        candidate = old + delta * uphill_scale[:, None]
        return self.terrain.resolve_move(old, candidate)

    def _obstacle_between(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        seg = p2 - p1
        seg_len = np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-6)
        res = np.zeros(self.n, bool)
        for s in range(MAX_OBSTACLES):
            live = self.obstacle_ttl[:, s] > 0
            ob = self.obstacles[:, s, :]
            t = np.clip(((ob - p1) * seg).sum(1, keepdims=True) / (seg_len ** 2), 0.0, 1.0)
            proj = p1 + seg * t
            res |= live & (np.linalg.norm(ob - proj, axis=1) <= 1.25)
        res |= self.terrain.blocks_line(p1, p2)
        return res

    def _add_obstacle(self, mid: np.ndarray, ttl: float = 12.0,
                      mask: np.ndarray | None = None) -> None:
        """Spawn a barricade for the rows in `mask` only.

        This used to add a wall for *every* arena row that had a free slot, so one
        barricade placed by any fighter anywhere became a wall in every parallel fight
        for `ttl` seconds. With the 256-1024 rows used for training that meant a
        phantom wall maze in virtually every step (58% of ticks were "blocked line of
        sight" at n=256), and because the scripted opponent's melee check ignores walls
        while the learner's `swing` requires a clear line, the leak was one-sided:
        it silently made the arena unwinnable. `mask=None` keeps the old behaviour for
        code paths that really do mean "all rows".
        """
        rows_ok = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)
        free = (self.obstacle_n < MAX_OBSTACLES) & rows_ok
        if not free.any():
            return
        slot = self.obstacle_n.copy()
        rows = np.flatnonzero(free)
        mid2 = np.asarray(mid, np.float32).reshape(self.n, 2)
        self.obstacles[rows, slot[rows]] = mid2[rows]
        self.obstacle_ttl[rows, slot[rows]] = ttl
        self.obstacle_n[rows] += 1

    def _push_out(self, pos: np.ndarray) -> np.ndarray:
        out = pos.copy()
        for s in range(MAX_OBSTACLES):
            live = self.obstacle_ttl[:, s] > 0
            ob = self.obstacles[:, s, :]
            diff = out - ob
            d = np.linalg.norm(diff, axis=1)
            push = live & (d < 0.95)
            if push.any():
                pdir = diff / np.maximum(d, 1e-5)[:, None]
                pdir[push & (d <= 1e-5)] = np.array([1.0, 0.0], np.float32)
                out[push] = ob[push] + pdir[push] * 0.95
        return np.clip(out, -ARENA_BOUND, ARENA_BOUND)

    # ---------------------------------------------------------------- observation
    def _obs(self) -> np.ndarray:
        L, E = self.L, self.E
        d = E.pos - L.pos
        dist = np.linalg.norm(d, axis=1)
        # Feature 18 doubles as a compact ranged state code. Put bow/crossbow
        # availability well above the generic inventory-count range so the policy
        # can condition action 17 on the correct equipment rather than infer it from
        # an ambiguous sum of buffs and projectiles.
        ranged_feature = np.clip((L.buffs + L.ranged) / 12.0, 0.0, 0.60)
        has_bow = (L.has_ranged_weapon & (L.ranged_type == RANGED_BOW_INDEX)
                   & (L.ranged > 0.0))
        has_crossbow = (L.has_ranged_weapon & (L.ranged_type == RANGED_CROSSBOW_INDEX)
                        & ((L.ranged > 0.0) | L.ranged_loaded))
        ranged_feature = np.where(has_bow, 0.75, ranged_feature)
        ranged_feature = np.where(has_crossbow, 0.85, ranged_feature)
        ranged_feature = np.where(L.ranged_loaded, 1.10, ranged_feature)
        ranged_feature = np.where(L.ranged_charge > 0.0, 1.25, ranged_feature).astype(np.float32)
        obs = np.stack([
            np.clip((L.hp + L.abs) / 20.0, 0, 1.5),
            np.clip((E.hp + E.abs) / 20.0, 0, 1.5),
            np.clip(dist / 20.0, 0, 1),
            np.clip(np.linalg.norm(L.vel, axis=1) * 0.05, 0, 2),
            np.clip(np.linalg.norm(E.vel, axis=1) * 0.05, 0, 2),
            np.clip(d[:, 0] / 20.0, -1, 1),
            np.clip(d[:, 1] / 20.0, -1, 1),
            (L.y <= 1e-4).astype(np.float32),
            (L.cd <= 0.0).astype(np.float32),
            np.clip(self.step_count / MAX_STEPS, 0, 1),
            np.clip(L.dmg() / 14.0, 0, 1),
            np.clip(L.cd_time() / 1.2, 0, 1),
            np.clip(E.dmg() / 14.0, 0, 1),
            np.clip(L.armor_red(), 0, 1),
            np.clip(E.armor_red(), 0, 1),
            np.clip(L.gaps / 5.0, 0, 1),
            np.clip(L.splashes / 5.0, 0, 1),
            np.clip(L.pearls / 4.0, 0, 1),
            ranged_feature,
            ((L.has_shield & L.shield_up & (L.shield_disabled <= 0)).astype(np.float32)),
            ((E.has_shield & E.shield_up & (E.shield_disabled <= 0)).astype(np.float32)),
            np.clip(L.blocks / 24.0, 0, 1),
            np.clip((L.cobwebs + L.lava_bk + L.water_bk) / 6.0, 0, 1),
            np.clip(self.obstacle_n / 6.0, 0, 1),
            np.clip(L.crystals / 6.0, 0, 1),
            np.clip(L.anchors / 4.0, 0, 1),
            np.clip(L.minecarts / 4.0, 0, 1),
            np.clip((E.crystals + E.anchors + E.minecarts) / 10.0, 0, 1),
            np.clip(L.obsidian / 16.0, 0, 1),
            (L.cage_until > 0.0).astype(np.float32),
            # --- combo awareness (dims 30..33) ---
            np.clip(L.combo_taken / 5.0, 0, 1),
            np.clip(L.stun / 1.0, 0, 1),
            np.clip(E.combo_taken / 5.0, 0, 1),
            np.clip((L.hurt_cd / 0.5) * (L.combo_taken > 0), 0, 1),
        ], axis=1).astype(np.float32)
        if self.terrain_obs:
            terrain = self.terrain.sensor_features(
                L.pos, E.pos, self.obstacles, self.obstacle_ttl
            )
            obs = np.concatenate([obs, terrain], axis=1).astype(np.float32)
        if self.extra_obs:
            extras = np.stack([
                1.0 - np.clip(L.cd / np.maximum(L.cd_time(), 1e-3), 0.0, 1.0),
                1.0 - np.clip(E.cd / np.maximum(E.cd_time(), 1e-3), 0.0, 1.0),
                np.clip(L.escape_cd / 1.2, 0.0, 1.0),
            ], axis=1).astype(np.float32)
            obs = np.concatenate([obs, extras], axis=1).astype(np.float32)
        return obs

    # ---------------------------------------------------------------- enemy brain
    def _enemy_brain(self, act: np.ndarray, dmg_dealt: np.ndarray, dmg_taken: np.ndarray,
                     healed: np.ndarray, pos_delta_enemy: np.ndarray) -> dict:
        """Professional scripted opponent. Returns per-env event flags."""
        L, E = self.L, self.E
        r = self.rng
        diff = self.e_skill
        vec = L.pos - E.pos
        dist = np.linalg.norm(vec, axis=1)
        fwd = vec / np.maximum(dist, 1e-6)[:, None]
        e_move = np.zeros((self.n, 2), np.float32)
        # A held bow/crossbow use occupies the opponent until release, as in Forge.
        acted = E.ranged_charge > 0.0
        info = {}
        # pro action cooldown: explosives/utilities can't fire every single tick
        utility_ready = E.pearl_cd <= 0.0

        def chance(p):
            return r.random(self.n) < (p * (0.45 + 0.55 * diff))

        # 1. emergency heal
        m = (~acted) & (E.hp <= 13.0) & (E.splashes > 0) & chance(0.5)
        if m.any():
            E.splashes = np.where(m, E.splashes - 1, E.splashes)
            before = E.hp
            E.hp = np.where(m, np.minimum(20.0, E.hp + 7.5), E.hp)
            healed += np.where(m, E.hp - before, 0.0)
            acted |= m
            e_move = np.where(m[:, None], -fwd * 0.6, e_move)
        m = (~acted) & (E.hp <= 15.0) & (E.gaps > 0) & (E.regen <= 0) & (E.food_cd <= 0) & chance(0.45)
        if m.any():
            E.gaps = np.where(m, E.gaps - 1, E.gaps)
            E.regen = np.where(m, 5.0, E.regen)
            E.abs = np.where(m, np.maximum(E.abs, 4.0), E.abs)
            acted |= m
        # 2. pro: pull out axe and crack the learner's shield
        m = ((~acted) & (L.has_shield & L.shield_up & (L.shield_disabled <= 0))
             & (dist <= 3.45) & (E.cd <= 0.0) & E.is_axe() & chance(0.85))
        if m.any():
            L.shield_hold = np.where(m, 0.0, L.shield_hold)
            L.shield_up = np.where(m, False, L.shield_up)
            L.shield_disabled = np.where(m, 5.0, L.shield_disabled)
            L.vel -= fwd * 2.0
            E.cd = np.where(m, E.cd_time(), E.cd)
            acted |= m
            info["e_shield_break"] = m
        # 3. crystal trap (signature pro move): detonate at learner, stay outside blast
        m = ((~acted) & utility_ready & (E.crystals > 0) & (E.obsidian > 0) & (dist >= 2.55) & (dist <= 5.2)
             & (E.hp > 9.5) & (L.hp + L.abs <= 17.0) & chance(0.18 + 0.3 * diff))
        if m.any():
            E.crystals = np.where(m, E.crystals - 1, E.crystals)
            E.obsidian = np.where(m, E.obsidian - 1, E.obsidian)
            dtg, dsf, raw_t, raw_c, _ = self._explode(L, E, 7.0, 2.2, 24.0, 7.0)
            dmg_taken += np.where(m, dtg, 0.0)
            E.pearl_cd = np.where(m, 2.2, E.pearl_cd)
            acted |= m
            e_move = np.where(m[:, None], -fwd * 0.5, e_move)
            info["e_crystal"] = m
        # 4. respawn anchor
        m = ((~acted) & utility_ready & (E.anchors > 0) & (dist >= 1.6) & (dist <= 4.6)
             & (L.hp + L.abs <= 18.0) & chance(0.20 + 0.3 * diff))
        if m.any():
            E.anchors = np.where(m, E.anchors - 1, E.anchors)
            dtg, dsf, *_ = self._explode(L, E, 6.2, 1.8, 20.0, 6.0)
            dmg_taken += np.where(m, dtg, 0.0)
            E.pearl_cd = np.where(m, 2.0, E.pearl_cd)
            acted |= m
            info["e_anchor"] = m
        # 5. TNT minecart artillery
        m = ((~acted) & utility_ready & (E.minecarts > 0) & (dist >= 3.0) & (dist <= 8.5)
             & (L.hp + L.abs <= 19.0) & chance(0.16 + 0.3 * diff))
        if m.any():
            E.minecarts = np.where(m, E.minecarts - 1, E.minecarts)
            dtg, dsf, *_ = self._explode(L, E, 5.4, 1.6, 17.0, 5.0)
            dmg_taken += np.where(m, dtg, 0.0)
            E.pearl_cd = np.where(m, 2.0, E.pearl_cd)
            acted |= m
            L.slow = np.where(m, np.maximum(L.slow, 1.2), L.slow)
            info["e_minecart"] = m
        # 6. ranged poke. Bow/crossbow charges advance even while their use is held.
        ranged_max = RANGED_MAX_RANGE[E.ranged_type]
        ranged_in_range = (dist >= 4.5) & (dist <= ranged_max)
        ranged_ready = (~acted) & ((E.ranged > 0.0) | E.ranged_loaded)
        ranged_ready &= ranged_in_range & (E.cd <= 0.0) & (E.use_lock <= 0.0)
        ranged_request = ranged_ready & chance(0.16 + 0.25 * diff)
        ranged = self._ranged_action(E, L, ranged_request, dist, fwd)
        dmg_taken += ranged["damage"]
        acted |= ranged["acted"]
        E.cd = np.where(ranged["shot"], np.maximum(E.cd, 0.15), E.cd)
        if ranged["shot"].any():
            info["e_ranged"] = ranged["shot"]
        # 7. pearl gap-close
        m = ((~acted) & (E.pearls > 0) & (E.pearl_cd <= 0) & (dist > 7.0) & (E.hp > 12.0)
             & chance(0.35))
        if m.any():
            E.pearls = np.where(m, E.pearls - 1, E.pearls)
            E.pearl_cd = np.where(m, 2.0, E.pearl_cd)
            E.pos = np.where(m[:, None], np.clip(L.pos + fwd * 2.2, -ARENA_BOUND, ARENA_BOUND),
                             E.pos)
            _, _ = self._damage(E, np.where(m, 1.5, 0.0), bypass=True)
            E.web = np.where(m, 0.0, E.web)
            acted |= m
        # 8. buff
        m = (~acted) & (E.buffs > 0) & (E.buff <= 0.0) & (dist > 4.0) & chance(0.3)
        if m.any():
            E.buffs = np.where(m, E.buffs - 1, E.buffs)
            E.buff = np.where(m, 15.0, E.buff)
            acted |= m
        # 8b. pro defence: if learner is loaded with explosives, keep a shield up or cage
        m = ((~acted) & (E.has_shield) & (E.shield_disabled <= 0.0)
             & (L.crystals + L.anchors + L.minecarts > 0) & (dist <= 5.0)
             & (r.random(self.n) < 0.45 * diff))
        if m.any():
            E.shield_hold = np.where(m, np.maximum(E.shield_hold, 0.5), E.shield_hold)
            acted |= m
            e_move = np.where(m[:, None], -fwd * 0.5, e_move)
        # 9. panic cage when learner is holding explosives
        m = ((~acted) & (E.hp <= 14.0) & (E.obsidian >= 4)
             & (L.crystals + L.anchors + L.minecarts > 0)
             & (L.cd <= 0.2) & chance(0.25 + 0.35 * diff))
        if m.any():
            E.obsidian = np.where(m, E.obsidian - 4, E.obsidian)
            E.cage_until = np.where(m, 4.0, E.cage_until)
            acted |= m
            info["e_cage"] = m
        # 10. cobweb / lava trap
        m = (~acted) & (E.cobwebs > 0) & (dist <= 3.8) & (L.web <= 0) & chance(0.25)
        if m.any():
            E.cobwebs = np.where(m, E.cobwebs - 1, E.cobwebs)
            L.web = np.where(m, 2.6, L.web)
            acted |= m
        m = (~acted) & (E.lava_bk > 0) & (dist >= 2.1) & (dist <= 4.2) & chance(0.25)
        if m.any():
            E.lava_bk = np.where(m, E.lava_bk - 1, E.lava_bk)
            L.lava = np.where(m, 1.6, L.lava)
            L.fire = np.where(m, np.maximum(L.fire, 3.5), L.fire)
            acted |= m
        # 11. defensive barricade
        m = ((~acted) & (E.hp <= 14.0) & (E.blocks >= 2) & (dist < 5.0)
             & (self.obstacle_n < MAX_OBSTACLES) & chance(0.35))
        if m.any():
            E.blocks = np.where(m, E.blocks - 2, E.blocks)
            mid = np.clip((L.pos + E.pos) * 0.5, -8.0, 8.0)
            self._add_obstacle(mid, 14.0, mask=m)
            e_move = np.where(m[:, None], -fwd * 0.7, e_move)
            acted |= m

        # Action-economy equaliser. The learner pays a `use_lock` (and therefore a lost
        # swing) for every consumable; the scripted pro used to drink a healing splash,
        # place a cage and still swing in the same tick. In fair mode the pro pays the
        # same price, so it stays stronger through decisions rather than through extra
        # turns.
        if self.fair and acted.any():
            E.use_lock = np.where(acted, np.maximum(E.use_lock, 0.25), E.use_lock)

        # ---- movement: pro keeps crystal distance, strafes, kites, jumps for crits
        chase = 1.9 + 1.0 * self.e_aggression
        want_close = (dist > chase) & (~E.shield_up)
        e_move += fwd * want_close[:, None]
        # while a chain is live the pro presses in — that is what makes combos long
        pressing = (L.combo_taken > 0) & (L.combo_window > 0.0) & (E.stun <= 0.0)
        e_move += fwd * pressing[:, None] * 1.15
        back = ((dist < 1.75) | ((E.hp <= 8.0) & (dist < 3.0) & (self.e_aggression < 0.35))) \
            & (~pressing)
        e_move -= fwd * back[:, None] * 0.85
        strafe = np.where(r.random(self.n) < 0.5, 1.0, -1.0).astype(np.float32)
        right = np.stack([-fwd[:, 1], fwd[:, 0]], 1)
        active = np.linalg.norm(e_move, axis=1) > 0.05
        e_move += right * (strafe * active * 0.55)[:, None]
        speed = WALK * self._speed_mult(E)
        speed = np.where(dist > 4.5, SPRINT * self._speed_mult(E), speed)
        norm = np.maximum(np.linalg.norm(e_move, axis=1, keepdims=True), 1.0)
        e_move = e_move / norm

        # shield timing: pro raises shield when the learner's swing is ready and close
        can_shield = E.has_shield & (E.shield_disabled <= 0.0) & (~acted) & (dist < 3.5)
        raise_shield = can_shield & (L.cd <= 0.25) & (r.random(self.n) < 0.55 * diff)
        # The shield is only up while the hold timer runs. Writers below set the
        # timer (raises) instead of the flag directly, so a hold can actually end,
        # and an axe break disables it for SHIELD_AXE_DISABLE seconds.
        E.shield_hold = np.where(raise_shield, np.maximum(E.shield_hold, 0.5), E.shield_hold)
        E.shield_up = (E.shield_hold > 0.0) & (E.shield_disabled <= 0.0) & E.has_shield
        e_move = np.where(raise_shield[:, None], -fwd * 0.4, e_move)

        # The scripted sparring partner also routes around hard terrain; otherwise
        # the student would learn to exploit an opponent that blindly walks at walls.
        if np.any(self.terrain.kind > 0):
            route_sensors = self.terrain.sensor_features(
                E.pos, L.pos, self.obstacles, self.obstacle_ttl
            )
            route_needed = ((route_sensors[:, 0] < 0.45) | (route_sensors[:, 4] < 0.5)) & (dist > 1.7)
            left_score = route_sensors[:, 1] + route_sensors[:, 5]
            right_score = route_sensors[:, 2] + route_sensors[:, 6]
            turn = np.where(left_score >= right_score, -1.0, 1.0)
            routed_move = fwd * 0.35 + right * turn[:, None] * 0.9
            e_move = np.where(route_needed[:, None], routed_move, e_move)

        # jump-crit attempts
        jump = ((E.y <= 1e-4) & (E.web <= 0) & (dist < 4.2) & (r.random(self.n) < 0.10)
                & (~E.cage_until.astype(bool)))
        E.vy = np.where(jump, 8.4, E.vy)
        E.web = np.where(raise_shield, E.web, E.web)

        # ---- enemy melee swing
        re_dist = np.linalg.norm(E.pos - L.pos, axis=1)
        hit_p = 0.55 + 0.30 * diff + 0.45 * self.e_aggression
        reach = REACH + (FAIR_ENEMY_REACH_BONUS if self.fair else 0.45) * self.e_aggression
        vertical_delta = self.terrain.height(L.pos) - self.terrain.height(E.pos) + L.y - E.y
        want_hit = ((~E.shield_up) & (re_dist <= reach) & (np.abs(vertical_delta) <= 2.2)
                    & (E.cd <= 0.0) & (E.use_lock <= 0.0) & (E.ranged_charge <= 0.0)
                    & (r.random(self.n) < np.minimum(hit_p, 1.0)) & (E.stun <= 0.0))
        if want_hit.any():
            blocked = L.has_shield & L.shield_up & (L.shield_disabled <= 0)
            axe_break = blocked & E.is_axe()
            L.shield_disabled = np.where(axe_break, SHIELD_AXE_DISABLE, L.shield_disabled)
            L.shield_hold = np.where(axe_break, 0.0, L.shield_hold)
            L.shield_disabled = np.where(axe_break, 5.0, L.shield_disabled)
            real_hit = want_hit & (~blocked | axe_break)
            crit = (E.y > 0.05) & (E.vy < 0.0)
            bonus = np.where(E.buff > 0, 3.0, 0.0)
            combo_ramp = np.minimum(1.4, 1.0 + COMBO_RAMP * L.combo_taken)
            punish = np.where(L.counter_until > 0.0, 1.6, 1.0)
            raw = np.where(real_hit,
                           (E.dmg() + bonus) * np.where(crit, 1.5, 1.0) * combo_ramp * punish,
                           0.0)
            dtg, pop = self._damage(L, raw, blast=False)
            dmg_taken += np.where(want_hit & (~blocked | axe_break), dtg, 0.0)
            L.fire = np.where((dtg > 0) & (E.fire_sec() > 0),
                              np.maximum(L.fire, E.fire_sec()), L.fire)
            kb = np.where(real_hit & (dtg > 0), 4.4 * E.kb_mult(), 0.0)
            hit_dir = (L.pos - E.pos) / np.maximum(re_dist, 1e-6)[:, None]
            L.vel += hit_dir * kb[:, None]
            E.cd = np.where(want_hit, np.maximum(E.cd, E.cd_time()), E.cd)
            # the scripted pro also chains: each landing hit reels the learner
            e_hit = real_hit & (dtg > 0.0)
            L.combo_taken = np.where(e_hit, L.combo_taken + 1, L.combo_taken)
            L.combo_window = np.where(e_hit, COMBO_WINDOW, L.combo_window)
            L.stun = np.where(e_hit, np.maximum(L.stun, COMBO_STUN), L.stun)
            if pop.any():
                info["totem_popped_learner"] = (info.get("totem_popped_learner", False) | pop)
            blocked_by_shield = want_hit & blocked & ~axe_break
            if blocked_by_shield.any():
                info["blocked_hit"] = info.get("blocked_hit", np.zeros(self.n, bool)) | blocked_by_shield
            if axe_break.any():
                info["shield_broken"] = info.get("shield_broken", np.zeros(self.n, bool)) | axe_break

        # NOTE: the pro does NOT escape learner chains while the combo curriculum is on
        # (e_aggression > 0.5) — otherwise the student never gets to practise a long chain.
        in_chain = (E.combo_taken >= 2) & (E.combo_window > 0.0) & (self.e_aggression < 0.5)
        if in_chain.any():
            can_escape = in_chain & E.has_shield & (E.shield_disabled <= 0.0) \
                & (r.random(self.n) < 0.35 + 0.5 * diff)
            E.shield_hold = np.where(can_escape, np.maximum(E.shield_hold, 0.8), E.shield_hold)
            e_move = np.where(can_escape[:, None], -fwd * 0.9, e_move)
            E.stun = np.where(can_escape, 0.0, E.stun)
            if FAIR_ESCAPE_GRANTS_GAP:
                L.vel -= fwd * np.where(can_escape, 4.0, 0.0)[:, None]
            E.combo_taken = np.where(can_escape, 0, E.combo_taken)
            E.combo_window = np.where(can_escape, 0.0, E.combo_window)
            L.combo_taken = np.where(can_escape, 0, L.combo_taken)
            E.counter_until = np.where(can_escape, COUNTER_WINDOW * 0.7, E.counter_until)
            prev_broke = info.get("enemy_combo_broken")
            info["enemy_combo_broken"] = (can_escape.copy() if prev_broke is None
                                         else (prev_broke | can_escape))

        E.vel = E.vel * 0.45 + e_move * speed[:, None] * 0.55
        old_pos = E.pos.copy()
        E.pos, terrain_blocked, pit_blocked = self._move_with_terrain(old_pos, old_pos + E.vel * DT)
        E.vel = np.where(terrain_blocked[:, None], E.vel * 0.15, E.vel)
        return {
            "move": e_move, "dist": dist, "fwd": fwd, "acted": acted,
            "dmg_dealt": dmg_dealt, "dmg_taken": dmg_taken, "healed": healed,
            "got_comboed": info.get("got_comboed"),
            "blocked_hit": info.get("blocked_hit", np.zeros(self.n, bool)),
            "shield_broken": info.get("shield_broken", np.zeros(self.n, bool)),
            "terrain_blocked": terrain_blocked, "pit_blocked": pit_blocked,
        }

    # ---------------------------------------------------------------- main step
    # ------------------------------------------------------------- human brain
    def _human_brain(self, dmg_dealt, dmg_taken, healed) -> dict:
        """Human-controlled player acts on the enemy seat (E); AI plays the learner seat.

        Returns the same dict shape as `_enemy_brain` and leaves E's move to apply.
        """
        L, E = self.L, self.E
        r = self.rng
        n = self.n
        ranged_busy_at_start = E.ranged_charge > 0.0
        act = np.asarray(self._human_action, np.int32).reshape(-1)
        if act.size != n:
            act = np.resize(act, n)

        vec = L.pos - E.pos
        dist = np.linalg.norm(vec, axis=1)
        fwd = vec / np.maximum(dist, 1e-6)[:, None]
        right = np.stack([-fwd[:, 1], fwd[:, 0]], 1)
        move = np.zeros((n, 2), np.float32)
        speed_mult = self._speed_mult(E)
        speed = np.full(n, WALK, np.float32) * speed_mult
        want_jump = np.zeros(n, bool)
        want_attack = np.zeros(n, bool)
        sprinting = np.zeros(n, bool)
        tech = np.zeros(n, np.int32)
        waste = np.zeros(n, bool)
        counter_mult = np.ones(n, np.float32)
        self._human_broke[:] = False
        self._human_countered[:] = False

        def a(*ids):
            m = np.zeros(n, bool)
            for i in ids:
                m |= act == i
            return m

        # ---- movement
        m = a(1); move = np.where(m[:, None], fwd, move)
        m = a(2); move = np.where(m[:, None], -fwd, move)
        m = a(3); move = np.where(m[:, None], -right, move)
        m = a(4); move = np.where(m[:, None], right, move)
        m = a(5); move = np.where(m[:, None], fwd, move); want_attack |= m
        m = a(6); move = np.where(m[:, None], -right, move); want_attack |= m
        m = a(7); move = np.where(m[:, None], right, move); want_attack |= m
        want_jump |= a(8)
        m = a(9)
        move = np.where(m[:, None], fwd, move)
        want_jump |= m
        E.crit_armed = np.where(m, True, E.crit_armed)
        E.crit_window = np.where(m, 0.8, E.crit_window)
        m = a(10)
        move = np.where(m[:, None], fwd, move); sprinting |= m
        speed = np.where(m, SPRINT * speed_mult, speed)
        m = a(11); move = np.where(m[:, None], -fwd, move); want_attack |= m

        # ---- shield
        m = a(12)
        ok = m & E.has_shield & (E.shield_disabled <= 0.0) & (E.ranged_charge <= 0.0)
        E.shield_up = np.where(ok, True, E.shield_up)
        move = np.where(ok[:, None], -fwd * 0.45, move)
        waste |= m & ~ok

        # ---- golden apple
        m = a(13) & (E.gaps > 0) & (E.use_lock <= 0.0) & (E.food_cd <= 0.0)
        if m.any():
            E.gaps = np.where(m, E.gaps - 1, E.gaps)
            E.regen = np.where(m, 5.0, E.regen)
            before = E.hp + E.abs
            E.abs = np.where(m, np.maximum(E.abs, 4.0), E.abs)
            healed += np.maximum(0.0, (E.hp + E.abs) - before)
            E.use_lock = np.where(m, GAP_EAT_TIME, E.use_lock)
            E.food_cd = np.where(m, FOOD_COOLDOWN + GAP_EAT_TIME, E.food_cd)
            tech = np.where(m, T_GAP, tech)
        waste |= a(13) & ~m

        # ---- instant heal
        m = a(14) & (E.splashes > 0) & (E.use_lock <= 0.0)
        if m.any():
            E.splashes = np.where(m, E.splashes - 1, E.splashes)
            before = E.hp
            E.hp = np.where(m, np.minimum(20.0, E.hp + 7.5), E.hp)
            healed += np.maximum(0.0, E.hp - before)
            E.use_lock = np.where(m, 0.2, E.use_lock)
            tech = np.where(m, T_HEAL, tech)
        waste |= a(14) & ~m

        # ---- ender pearl
        m = a(15) & (E.pearls > 0) & (E.pearl_cd <= 0.0) & (E.ranged_charge <= 0.0)
        if m.any():
            E.pearls = np.where(m, E.pearls - 1, E.pearls)
            E.pearl_cd = np.where(m, 1.5, E.pearl_cd)
            E.web = np.where(m, 0.0, E.web)
            E.lava = np.where(m, 0.0, E.lava)
            tgt = np.where((dist > 3.8)[:, None], L.pos - fwd * 2.1, E.pos - fwd * 4.0)
            E.pos = np.where(m[:, None], np.clip(tgt, -ARENA_BOUND, ARENA_BOUND), E.pos)
            pearl_dmg, _ = self._damage(E, np.where(m, 1.5, 0.0), bypass=True)
            dmg_taken += pearl_dmg
            tech = np.where(m, T_PEARL, tech)
        waste |= a(15) & ~m

        # ---- buff potion
        m = a(16) & (E.buffs > 0) & (E.buff <= 1.0) & (E.use_lock <= 0.0)
        if m.any():
            E.buffs = np.where(m, E.buffs - 1, E.buffs)
            E.buff = np.where(m, 15.0, E.buff)
            E.use_lock = np.where(m, 0.25, E.use_lock)
            tech = np.where(m, T_BUFF, tech)
        waste |= a(16) & ~m

        # ---- ranged
        ranged = self._ranged_action(E, L, a(17), dist, fwd)
        dmg_taken += ranged["damage"]
        tech = np.where(ranged["tech"], T_RANGED, tech)
        waste |= ranged["waste"]

        # ---- barricade
        m = (a(18) & (E.blocks >= 2) & (E.use_lock <= 0.0) & (dist >= 1.6) & (dist <= 7.5)
             & (self.obstacle_n < MAX_OBSTACLES))
        if m.any():
            E.blocks = np.where(m, E.blocks - 2, E.blocks)
            self._add_obstacle(np.clip((E.pos + L.pos) * 0.5, -8.0, 8.0), 12.0, mask=m)
            E.use_lock = np.where(m, 0.25, E.use_lock)
            tech = np.where(m, T_BARRICADE, tech)
        waste |= a(18) & ~m

        # ---- cobweb / lava trap
        m_web = (a(19) & (E.cobwebs > 0) & (E.use_lock <= 0.0) & (dist <= 4.5)
                 & (E.lava_bk <= 0))
        m_lava = (a(19) & ~m_web & (E.lava_bk > 0) & (E.use_lock <= 0.0)
                  & (dist >= 1.9) & (dist <= 4.2))
        if m_web.any():
            E.cobwebs = np.where(m_web, E.cobwebs - 1, E.cobwebs)
            L.web = np.where(m_web, 2.6, L.web)
            E.use_lock = np.where(m_web, 0.25, E.use_lock)
            tech = np.where(m_web, T_COBWEB, tech)
        if m_lava.any():
            E.lava_bk = np.where(m_lava, E.lava_bk - 1, E.lava_bk)
            L.lava = np.where(m_lava, 1.6, L.lava)
            L.fire = np.where(m_lava, np.maximum(L.fire, 3.5), L.fire)
            E.use_lock = np.where(m_lava, 0.3, E.use_lock)
            tech = np.where(m_lava, T_LAVA, tech)
        waste |= a(19) & ~(m_web | m_lava)

        # ---- water bucket
        m = a(20) & (E.water_bk > 0) & (E.use_lock <= 0.0)
        hazard = (E.fire > 0) | (E.lava > 0) | (E.web > 0)
        use = m & (hazard | (dist <= 3.4))
        if use.any():
            E.water_bk = np.where(use, E.water_bk - 1, E.water_bk)
            E.fire = np.where(use, 0.0, E.fire)
            E.lava = np.where(use, 0.0, E.lava)
            E.web = np.where(use, 0.0, E.web)
            push = use & (dist <= 3.4)
            L.vel += fwd * np.where(push, 4.5, 0.0)[:, None]
            E.use_lock = np.where(use, 0.25, E.use_lock)
            tech = np.where(use, T_WATER, tech)
        waste |= a(20) & ~use

        # ---- pillar jump
        m = a(21) & (E.blocks > 0) & (E.use_lock <= 0.0) & (E.y <= 1e-4) & (E.pillar <= 0.0)
        if m.any():
            E.blocks = np.where(m, E.blocks - 1, E.blocks)
            E.pillar = np.where(m, 1.8, E.pillar)
            E.use_lock = np.where(m, 0.2, E.use_lock)
            want_jump |= m
            tech = np.where(m, T_PILLAR, tech)
        waste |= a(21) & ~m

        # ---- end crystal
        m = (a(22) & (E.crystals > 0) & (E.obsidian > 0) & (E.use_lock <= 0.0)
             & (dist >= 2.4) & (dist <= 5.5))
        if m.any():
            E.crystals = np.where(m, E.crystals - 1, E.crystals)
            E.obsidian = np.where(m, E.obsidian - 1, E.obsidian)
            E.use_lock = np.where(m, 0.3, E.use_lock)
            dtg, dsf, *_ = self._explode(L, E, 12.0, 3.0, 24.0, 7.0)
            dmg_dealt += dtg
            dmg_taken += dsf
            tech = np.where(m, T_CRYSTAL, tech)
        waste |= a(22) & ~m

        # ---- respawn anchor
        m = (a(23) & (E.anchors > 0) & (E.use_lock <= 0.0) & (dist >= 1.5) & (dist <= 4.8))
        if m.any():
            E.anchors = np.where(m, E.anchors - 1, E.anchors)
            E.use_lock = np.where(m, 0.3, E.use_lock)
            dtg, dsf, *_ = self._explode(L, E, 10.0, 2.5, 20.0, 6.0)
            dmg_dealt += dtg
            dmg_taken += dsf
            tech = np.where(m, T_ANCHOR, tech)
        waste |= a(23) & ~m

        # ---- TNT minecart
        m = (a(24) & (E.minecarts > 0) & (E.use_lock <= 0.0) & (dist >= 3.0) & (dist <= 8.5))
        if m.any():
            E.minecarts = np.where(m, E.minecarts - 1, E.minecarts)
            E.use_lock = np.where(m, 0.35, E.use_lock)
            dtg, dsf, *_ = self._explode(L, E, 8.5, 2.0, 17.0, 5.0)
            dmg_dealt += dtg
            dmg_taken += dsf
            tech = np.where(m, T_MINECART, tech)
        waste |= a(24) & ~m

        # ---- obsidian cage
        m = a(25) & (E.obsidian >= 4) & (E.use_lock <= 0.0)
        if m.any():
            E.obsidian = np.where(m, E.obsidian - 4, E.obsidian)
            E.cage_until = np.where(m, 4.0, E.cage_until)
            E.use_lock = np.where(m, 0.3, E.use_lock)
            tech = np.where(m, T_CAGE, tech)
        waste |= a(25) & ~m

        # ---- W-tap (attack + reduced cooldown / no knockback, handled by caller)
        m = a(26) & (dist <= REACH + 0.2) & (E.cd <= 0.03)
        want_attack |= m
        if m.any():
            E.cd = np.where(m, E.cd_time() * 0.7, E.cd)
            tech = np.where(m, T_WTAP, tech)
        waste |= a(26) & ~m

        # ---- pearl + crystal
        m = (a(27) & (E.pearls > 0) & (E.crystals > 0) & (E.obsidian > 0)
             & (E.pearl_cd <= 0.0) & (E.use_lock <= 0.0) & (dist >= 3.6) & (dist <= 12.0))
        if m.any():
            E.pearls = np.where(m, E.pearls - 1, E.pearls)
            E.crystals = np.where(m, E.crystals - 1, E.crystals)
            E.obsidian = np.where(m, E.obsidian - 1, E.obsidian)
            E.pearl_cd = np.where(m, 1.5, E.pearl_cd)
            E.pos = np.where(m[:, None], np.clip(L.pos - fwd * 1.9, -ARENA_BOUND, ARENA_BOUND), E.pos)
            dtg, dsf, *_ = self._explode(L, E, 12.0, 3.0, 24.0, 7.0)
            dmg_dealt += dtg
            dmg_taken += dsf
            tech = np.where(m, T_PEARL_CRYSTAL, tech)
        waste |= a(27) & ~m

        # ---- combo break (R): shield/water/pearl escape from the AI's chain
        reeling_e = E.combo_taken > 0
        escape_ready_e = reeling_e & (E.escape_cd <= 0.0) & (E.shield_disabled <= 0.0)
        m = a(28) & escape_ready_e
        if m.any():
            shield_first = m & E.has_shield
            water_next = m & (~shield_first) & (E.water_bk > 0)
            pearl_next = m & (~shield_first) & (~water_next) & (E.pearls > 0)
            E.shield_hold = np.where(shield_first, np.maximum(E.shield_hold, 0.6), E.shield_hold)
            E.water_bk = np.where(water_next, np.maximum(0.0, E.water_bk - 1), E.water_bk)
            E.pearls = np.where(pearl_next, E.pearls - 1, E.pearls)
            E.fire = np.where(water_next, 0.0, E.fire)
            E.web = np.where(water_next, 0.0, E.web)
            E.pos = np.where(pearl_next[:, None],
                             np.clip(E.pos - fwd * 4.0, -ARENA_BOUND, ARENA_BOUND), E.pos)
            E.combo_taken = np.where(m, 0, E.combo_taken)
            E.combo_window = np.where(m, 0.0, E.combo_window)
            E.stun = np.where(m, 0.0, E.stun)
            E.hurt_cd = np.where(m, COMBO_BREAK_LOCK, E.hurt_cd)
            E.escape_cd = np.where(m, 1.2, E.escape_cd)
            E.pos = np.where(m[:, None],
                             np.clip(E.pos - fwd * 1.2, -ARENA_BOUND, ARENA_BOUND), E.pos)
            E.cd = np.where(m, np.minimum(E.cd, 0.02), E.cd)
            E.counter_until = np.where(m, COUNTER_WINDOW, E.counter_until)
            L.combo_taken = np.where(m, 0, L.combo_taken)
            L.stun = np.where(m, np.maximum(L.stun, 0.6), L.stun)
            E.vel -= fwd * np.where(m, 5.0, 0.0)[:, None]
            tech = np.where(m, T_COMBO_BREAK, tech)
            self._human_broke |= m
        waste |= a(28) & ~m

        # ---- combo counter (T): buffered punish on the same terms as the learner
        punish_window_e = (E.counter_until > 0.0) | (L.stun > 0.0)
        request_e = a(29) & (punish_window_e | (E.counter_armed > 0.0))
        E.counter_armed = np.where(request_e, 1.2, E.counter_armed)
        m = (E.counter_armed > 0.0) & (dist <= REACH + 0.75) & (E.cd <= 0.05)
        if m.any():
            E.counter_armed = np.where(m, 0.0, E.counter_armed)
            E.vel += fwd * np.where(m, 3.0, 0.0)[:, None]
            want_attack |= m
            counter_mult = np.where(m, 1.6, 1.0)
            tech = np.where(m, T_COMBO_COUNTER, tech)
            self._human_countered |= m
        waste |= a(29) & ~m

        # ---- vertical physics for the human
        jump_ok = want_jump & (E.y <= 1e-4) & (E.web <= 0)
        E.vy = np.where(jump_ok, 8.4, E.vy)
        prev_vy = E.vy.copy()
        E.y = E.y + E.vy * DT
        E.vy = np.where(E.y > 0, E.vy - 28.0 * DT, 0.0)
        E.y = np.maximum(E.y, 0.0)

        # Action 9's queued attack lands on the descending part of the jump.
        falling = (E.y > 0.05) & (prev_vy < 0.0) & (~sprinting)
        crit_auto = (E.crit_armed & (E.crit_window > 0.0) & falling
                     & (E.cd <= 0.05) & (np.linalg.norm(L.pos - E.pos, axis=1) <= REACH + 0.2))
        want_attack |= crit_auto
        E.crit_armed = np.where(crit_auto, False, E.crit_armed)

        # ---- melee (human -> AI)
        re_dist = np.linalg.norm(L.pos - E.pos, axis=1)
        hit_dir = (L.pos - E.pos) / np.maximum(re_dist, 1e-6)[:, None]
        cover = self._obstacle_between(E.pos, L.pos)
        eff_reach = REACH + np.where(E.pillar > 0, 0.30, 0.0)
        vertical_delta = self.terrain.height(L.pos) - self.terrain.height(E.pos) + L.y - E.y
        swing = (want_attack & (E.use_lock <= 0.0) & (E.cd <= 0.04) & (re_dist <= eff_reach)
                 & (np.abs(vertical_delta) <= 2.2)
                 & ((~cover) | (E.pillar > 0)) & (E.stun <= 0.0))
        l_shield = L.has_shield & L.shield_up & (L.shield_disabled <= 0)
        break_shield = swing & l_shield & self._axe_of(E)
        blocked = swing & l_shield & (~self._axe_of(E))
        real = swing & (~l_shield | break_shield)
        crit = ((E.y > 0.05) & (prev_vy < 0.0) & (~sprinting)) | ((E.pillar > 0) & (~sprinting))
        wtap = a(26) & real
        mult = np.where(crit, 1.5, 1.0)
        mult = np.where(wtap, mult * 1.15, mult)
        bonus = np.where(E.buff > 0, 3.0, 0.0)
        e_chain = np.minimum(1.4, 1.0 + COMBO_RAMP * L.combo_taken)
        raw = np.where(real, (E.dmg() + bonus) * mult * e_chain * counter_mult, 0.0)
        dealt, pop = self._damage(L, raw)
        dmg_dealt += dealt
        L.fire = np.where((dealt > 0) & (E.fire_sec() > 0), np.maximum(L.fire, E.fire_sec()), L.fire)
        kb = np.where(real & (dealt > 0), 4.4 * E.kb_mult() * np.where(sprinting, 1.35, 1.0), 0.0)
        kb = np.where(wtap, 0.0, kb)
        L.vel += hit_dir * kb[:, None]
        if break_shield.any():
            L.shield_disabled = np.where(break_shield, SHIELD_AXE_DISABLE, L.shield_disabled)
            L.shield_hold = np.where(break_shield, 0.0, L.shield_hold)
            L.shield_disabled = np.where(break_shield, 5.0, L.shield_disabled)
        E.vel -= hit_dir * np.where(blocked, 2.0, 0.0)[:, None]
        E.cd = np.where(swing, np.maximum(E.cd, E.cd_time()), E.cd)
        # the human can chain too: landing hits reel the AI and stun it
        e_hit = real & (dealt > 0.0)
        L.combo_taken = np.where(e_hit, L.combo_taken + 1, L.combo_taken)
        L.combo_window = np.where(e_hit, COMBO_WINDOW, L.combo_window)
        L.stun = np.where(e_hit, np.maximum(L.stun, COMBO_STUN), L.stun)

        # ---- apply human movement (mirrors _enemy_brain's tail)
        E.vel = E.vel * 0.45 + move * speed[:, None] * 0.55
        old_pos = E.pos.copy()
        E.pos, terrain_blocked, pit_blocked = self._move_with_terrain(old_pos, old_pos + E.vel * DT)
        E.vel = np.where(terrain_blocked[:, None], E.vel * 0.15, E.vel)
        waste &= ~ranged_busy_at_start

        return {
            "move": move, "dist": np.linalg.norm(L.pos - E.pos, axis=1), "fwd": fwd,
            "acted": np.zeros(n, bool), "dmg_dealt": dmg_dealt,
            "dmg_taken": dmg_taken, "healed": healed, "tech": tech, "waste": waste,
            "terrain_blocked": terrain_blocked, "pit_blocked": pit_blocked,
        }

    def _axe_of(self, B) -> np.ndarray:
        return WEAPON_AXE[B._idx(B.weapon)] > 0.5

    def step(self, actions: np.ndarray):
        act = np.asarray(actions, np.int32)
        self._got_comboed = np.zeros(self.n, bool)
        if not hasattr(self, "_prev_chain"):
            self._prev_chain = np.zeros(self.n, np.int32)
        n = self.n
        L, E = self.L, self.E
        ranged_busy_at_start = L.ranged_charge > 0.0
        self.step_count += 1
        self.t += DT

        dmg_dealt = np.zeros(n, np.float32)
        dmg_taken = np.zeros(n, np.float32)
        healed = np.zeros(n, np.float32)
        tech = np.zeros(n, np.int32)
        waste = np.zeros(n, bool)
        flags = {
            "shield_broken": np.zeros(n, bool),
            "blocked_hit": np.zeros(n, bool),
            "trapped_enemy": np.zeros(n, bool),
            "tactical_cover": np.zeros(n, bool),
            "crystal_hit": np.zeros(n, bool),
            "anchor_hit": np.zeros(n, bool),
            "minecart_hit": np.zeros(n, bool),
            "cage_blocked": np.zeros(n, bool),
            "wtap_combo": np.zeros(n, bool),
            "bow_shot": np.zeros(n, bool),
            "crossbow_shot": np.zeros(n, bool),
            "bow_hit": np.zeros(n, bool),
            "crossbow_hit": np.zeros(n, bool),
            "ranged_charge_started": np.zeros(n, bool),
            "critical_hit": np.zeros(n, bool),
            "combo_hit": np.zeros(n, bool),
            "combo_followup": np.zeros(n, bool),
            "combo_broken": np.zeros(n, bool),
            "combo_countered": np.zeros(n, bool),
            "enemy_combo_broken": np.zeros(n, bool),
            "got_comboed": np.zeros(n, bool),
            "self_blast": np.zeros(n, bool),
            "terrain_blocked": np.zeros(n, bool),
            "pit_blocked": np.zeros(n, bool),
            "enemy_terrain_blocked": np.zeros(n, bool),
            "totem_popped_learner": np.zeros(n, bool),
            "totem_popped_enemy": np.zeros(n, bool),
        }
        L.shield_up[:] = False

        vec = E.pos - L.pos
        dist = np.linalg.norm(vec, axis=1)
        initial_dist = dist.copy()
        initial_learner_pos = L.pos.copy()
        initial_enemy_pos = E.pos.copy()
        fwd = vec / np.maximum(dist, 1e-6)[:, None]
        right = np.stack([-fwd[:, 1], fwd[:, 0]], 1)

        move = np.zeros((n, 2), np.float32)
        speed_mult = self._speed_mult(L)
        speed = np.full(n, WALK, np.float32) * speed_mult
        want_jump = np.zeros(n, bool)
        want_attack = np.zeros(n, bool)
        sprinting = np.zeros(n, bool)

        def a(*ids):
            m = np.zeros(n, bool)
            for i in ids:
                m |= act == i
            return m

        m = a(1)
        move = np.where(m[:, None], fwd, move)
        m = a(2)
        move = np.where(m[:, None], -fwd, move)
        m = a(3)
        move = np.where(m[:, None], -right, move)
        m = a(4)
        move = np.where(m[:, None], right, move)
        m = a(5)
        move = np.where(m[:, None], fwd, move)
        want_attack |= m
        m = a(6)
        move = np.where(m[:, None], -right, move)
        want_attack |= m
        m = a(7)
        move = np.where(m[:, None], right, move)
        want_attack |= m
        want_jump |= a(8)
        m = a(9)
        move = np.where(m[:, None], fwd, move)
        want_jump |= m
        # Action 9 queues a deliberate jump-crit; it must not sprint or swing on takeoff.
        L.crit_armed = np.where(m, True, L.crit_armed)
        L.crit_window = np.where(m, 0.8, L.crit_window)
        m = a(10)
        move = np.where(m[:, None], fwd, move)
        sprinting |= m
        speed = np.where(m, SPRINT * speed_mult, speed)
        m = a(11)
        move = np.where(m[:, None], -fwd, move)
        want_attack |= m

        # --- 12 shield
        m = a(12)
        ok = m & L.has_shield & (L.shield_disabled <= 0.0) & (L.ranged_charge <= 0.0)
        # holding the shield keeps it up; releasing the button (or any other action)
        # lets the hold timer run out, so the shield is not permanent
        L.shield_hold = np.where(ok, np.maximum(L.shield_hold, 0.45), L.shield_hold)
        L.shield_raise = np.where(ok & (L.shield_hold <= 0.0), SHIELD_RAISE_TIME, L.shield_raise)
        L.shield_up = (L.shield_hold > 0.0) & (L.shield_raise <= 0.0) & \
            (L.shield_disabled <= 0.0) & L.has_shield
        L.shield_held = L.shield_up
        move = np.where(ok[:, None], -fwd * 0.45, move)
        tech = np.where(ok, T_SHIELD, tech)
        waste |= m & ~ok

        # --- 13 golden apple
        m = a(13) & (L.gaps > 0) & (L.use_lock <= 0.0) & (L.food_cd <= 0.0)
        waste |= a(13) & (L.hp >= 19.5) & (L.abs >= 2.0)
        if m.any():
            L.gaps = np.where(m, L.gaps - 1, L.gaps)
            L.regen = np.where(m, 5.0, L.regen)
            before = L.hp + L.abs
            L.abs = np.where(m, np.maximum(L.abs, 4.0), L.abs)
            healed += np.where(m, np.maximum(0.0, (L.hp + L.abs) - before), 0.0)
            L.use_lock = np.where(m, GAP_EAT_TIME, L.use_lock)
            L.food_cd = np.where(m, FOOD_COOLDOWN + GAP_EAT_TIME, L.food_cd)
            move = np.where(m[:, None], -fwd * 0.35, move)
            tech = np.where(m, T_GAP, tech)
        waste |= a(13) & ~(m | (a(13) & (L.hp >= 19.5) & (L.abs >= 2.0)))

        # --- 14 instant heal splash
        m = a(14) & (L.splashes > 0) & (L.use_lock <= 0.0)
        waste |= a(14) & (L.hp >= 18.5)
        if m.any():
            L.splashes = np.where(m, L.splashes - 1, L.splashes)
            before = L.hp
            L.hp = np.where(m, np.minimum(20.0, L.hp + 7.5), L.hp)
            healed += np.where(m, L.hp - before, 0.0)
            L.use_lock = np.where(m, 0.2, L.use_lock)
            tech = np.where(m, T_HEAL, tech)
        waste |= a(14) & ((L.splashes <= 0) | (L.use_lock > 0.0))

        # --- 15 ender pearl
        m = a(15) & (L.pearls > 0) & (L.pearl_cd <= 0.0) & (L.ranged_charge <= 0.0)
        if m.any():
            L.pearls = np.where(m, L.pearls - 1, L.pearls)
            L.pearl_cd = np.where(m, 1.5, L.pearl_cd)
            L.web = np.where(m, 0.0, L.web)
            L.lava = np.where(m, 0.0, L.lava)
            low_hp = L.hp <= 12.0
            tgt = np.where(low_hp[:, None], E.pos - fwd * 8.0, E.pos - fwd * 2.1)
            far = dist > 3.8
            tgt = np.where(far[:, None], tgt, L.pos - fwd * 4.0)
            L.pos = np.where(m[:, None], np.clip(tgt, -ARENA_BOUND, ARENA_BOUND), L.pos)
            pearl_dmg, _ = self._damage(L, np.where(m, 1.5, 0.0), bypass=True)
            dmg_taken += pearl_dmg
            L.hp = np.where(m & low_hp, L.hp, L.hp)
            tech = np.where(m, T_PEARL, tech)
            waste |= m & ~far & ~low_hp
        waste |= a(15) & ((L.pearls <= 0) | (L.pearl_cd > 0.0))

        # --- 16 buff potion
        m = a(16) & (L.buffs > 0) & (L.buff <= 1.0) & (L.use_lock <= 0.0)
        if m.any():
            L.buffs = np.where(m, L.buffs - 1, L.buffs)
            L.buff = np.where(m, 15.0, L.buff)
            L.use_lock = np.where(m, 0.25, L.use_lock)
            move = np.where(m[:, None], -fwd * 0.4, move)
            tech = np.where(m, T_BUFF, tech)
        waste |= a(16) & ~(m)

        # Match the Forge navigation assist: action 17 may draw/load while still
        # advancing toward a target outside melee reach, instead of wasting a tick
        # standing still. The following draw ticks remain fully policy-controlled.
        ranged_pursuit = a(17) & (dist > 3.0)
        move = np.where(ranged_pursuit[:, None], fwd, move)

        # --- 17 ranged
        ranged = self._ranged_action(L, E, a(17), dist, fwd)
        dmg_dealt += ranged["damage"]
        flags["totem_popped_enemy"] |= ranged["popped"]
        flags["blocked_hit"] |= ranged["blocked"]
        flags["bow_shot"] |= ranged["bow_shot"]
        flags["crossbow_shot"] |= ranged["crossbow_shot"]
        flags["bow_hit"] |= ranged["bow_hit"]
        flags["crossbow_hit"] |= ranged["crossbow_hit"]
        flags["ranged_charge_started"] |= ranged["charge_started"]
        tech = np.where(ranged["tech"], T_RANGED, tech)
        waste |= ranged["waste"]

        # --- 18 barricade
        m = (a(18) & (L.blocks >= 2) & (L.use_lock <= 0.0) & (dist >= 1.6) & (dist <= 7.5)
             & (self.obstacle_n < MAX_OBSTACLES))
        if m.any():
            L.blocks = np.where(m, L.blocks - 2, L.blocks)
            mid = np.clip((L.pos + E.pos) * 0.5, -8.0, 8.0)
            self._add_obstacle(mid, 12.0, mask=m)
            L.use_lock = np.where(m, 0.25, L.use_lock)
            move = np.where(m[:, None], -fwd * 0.65, move)
            tech = np.where(m, T_BARRICADE, tech)
            flags["tactical_cover"] |= m & (L.hp <= 15.5)
        waste |= a(18) & ~m

        # --- 19 cobweb / lava trap
        m_web = (a(19) & (L.cobwebs > 0) & (L.use_lock <= 0.0) & (dist <= 4.5)
                 & (L.lava_bk <= 0))
        m_lava = (a(19) & ~m_web & (L.lava_bk > 0) & (L.use_lock <= 0.0)
                  & (dist >= 1.9) & (dist <= 4.2))
        if m_web.any():
            L.cobwebs = np.where(m_web, L.cobwebs - 1, L.cobwebs)
            L.use_lock = np.where(m_web, 0.25, L.use_lock)
            E.web = np.where(m_web, 2.6, E.web)
            tech = np.where(m_web, T_COBWEB, tech)
            flags["trapped_enemy"] |= m_web
        if m_lava.any():
            L.lava_bk = np.where(m_lava, L.lava_bk - 1, L.lava_bk)
            L.use_lock = np.where(m_lava, 0.3, L.use_lock)
            E.lava = np.where(m_lava, 1.6, E.lava)
            E.fire = np.where(m_lava, np.maximum(E.fire, 3.5), E.fire)
            close = m_lava & (dist < 2.2)
            L.fire = np.where(close, np.maximum(L.fire, 2.5), L.fire)
            tech = np.where(m_lava, T_LAVA, tech)
            flags["trapped_enemy"] |= m_lava
            move = np.where(m_lava[:, None], -fwd * 0.7, move)
        waste |= a(19) & ~(m_web | m_lava)

        # --- 20 water bucket
        m = a(20) & (L.water_bk > 0) & (L.use_lock <= 0.0)
        hazard = (L.fire > 0) | (L.lava > 0) | (L.web > 0)
        close_push = dist <= 3.4
        use = m & (hazard | close_push)
        if use.any():
            L.water_bk = np.where(use, L.water_bk - 1, L.water_bk)
            L.use_lock = np.where(use, 0.25, L.use_lock)
            L.fire = np.where(use, 0.0, L.fire)
            L.lava = np.where(use, 0.0, L.lava)
            L.web = np.where(use, 0.0, L.web)
            push = use & close_push
            E.vel += fwd * np.where(push, 4.5, 0.0)[:, None]
            E.slow = np.where(push, np.maximum(E.slow, 1.2), E.slow)
            tech = np.where(use, T_WATER, tech)
        waste |= (a(20) & ~use) | (m & ~use)

        # --- 21 pillar jump
        m = (a(21) & (L.blocks > 0) & (L.use_lock <= 0.0) & (L.y <= 1e-4)
             & (L.pillar <= 0.0))
        if m.any():
            L.blocks = np.where(m, L.blocks - 1, L.blocks)
            L.use_lock = np.where(m, 0.2, L.use_lock)
            L.pillar = np.where(m, 1.8, L.pillar)
            want_jump |= m
            tech = np.where(m, T_PILLAR, tech)
            waste |= m & (dist > 4.5) & (L.ranged <= 0)
        waste |= a(21) & ~m

        # --- 22 END CRYSTAL (the pro finisher)
        m = (a(22) & (L.crystals > 0) & (L.obsidian > 0) & (L.use_lock <= 0.0)
             & (dist >= 2.4) & (dist <= 5.5))
        if m.any():
            L.crystals = np.where(m, L.crystals - 1, L.crystals)
            L.obsidian = np.where(m, L.obsidian - 1, L.obsidian)
            L.use_lock = np.where(m, 0.3, L.use_lock)
            dtg, dsf, raw_t, raw_c, _ = self._explode(E, L, 10.5, 3.0, 24.0, 7.0)
            dmg_dealt += dtg
            dmg_taken += dsf
            flags["crystal_hit"] |= dtg >= 6.0
            flags["self_blast"] |= dsf >= 4.0
            flags["cage_blocked"] |= (E.cage_until > 0.0) & (raw_t >= 8.0)
            tech = np.where(m, T_CRYSTAL, tech)
            move = np.where(m[:, None], -fwd * 0.6, move)
        waste |= (a(22) & ((L.crystals <= 0) | (L.obsidian <= 0) | (dist < 2.4) | (dist > 5.5))
                  & ~m)

        # --- 23 respawn anchor
        m = (a(23) & (L.anchors > 0) & (L.use_lock <= 0.0) & (dist >= 1.5) & (dist <= 4.8))
        if m.any():
            L.anchors = np.where(m, L.anchors - 1, L.anchors)
            L.use_lock = np.where(m, 0.3, L.use_lock)
            dtg, dsf, raw_t, _, _ = self._explode(E, L, 9.0, 2.5, 20.0, 6.0)
            dmg_dealt += dtg
            dmg_taken += dsf
            flags["anchor_hit"] |= dtg >= 5.0
            flags["self_blast"] |= dsf >= 4.0
            flags["cage_blocked"] |= (E.cage_until > 0.0) & (raw_t >= 8.0)
            tech = np.where(m, T_ANCHOR, tech)
        waste |= a(23) & ((L.anchors <= 0) | (dist < 1.5) | (dist > 4.8))

        # --- 24 TNT minecart
        m = (a(24) & (L.minecarts > 0) & (L.use_lock <= 0.0) & (dist >= 3.0) & (dist <= 8.5))
        if m.any():
            L.minecarts = np.where(m, L.minecarts - 1, L.minecarts)
            L.use_lock = np.where(m, 0.35, L.use_lock)
            dtg, dsf, raw_t, _, _ = self._explode(E, L, 7.5, 2.0, 17.0, 5.0)
            dmg_dealt += dtg
            dmg_taken += dsf
            flags["minecart_hit"] |= dtg >= 5.0
            flags["self_blast"] |= dsf >= 4.0
            flags["cage_blocked"] |= (E.cage_until > 0.0) & (raw_t >= 8.0)
            E.slow = np.where(m, np.maximum(E.slow, 1.2), E.slow)
            tech = np.where(m, T_MINECART, tech)
        waste |= a(24) & ((L.minecarts <= 0) | (dist < 3.0) | (dist > 8.5))

        # --- 25 obsidian blast cage
        m = a(25) & (L.obsidian >= 4) & (L.use_lock <= 0.0)
        if m.any():
            L.obsidian = np.where(m, L.obsidian - 4, L.obsidian)
            L.cage_until = np.where(m, 4.0, L.cage_until)
            L.use_lock = np.where(m, 0.3, L.use_lock)
            tech = np.where(m, T_CAGE, tech)
        waste |= a(25) & (L.obsidian < 4)

        # --- 26 W-tap sprint-reset combo (attack resolved later, bonus & no knockback)
        m = a(26) & (dist <= REACH + 0.2) & (L.cd <= 0.03)
        wtap_attack = m.copy()
        want_attack |= m
        if m.any():
            L.cd = np.where(m, L.cd_time() * 0.7, L.cd)
            tech = np.where(m, T_WTAP, tech)
        waste |= a(26) & ~m

        # --- 27 pearl + crystal combo
        m = (a(27) & (L.pearls > 0) & (L.crystals > 0) & (L.obsidian > 0)
             & (L.pearl_cd <= 0.0) & (L.use_lock <= 0.0) & (dist >= 3.6) & (dist <= 12.0))
        if m.any():
            L.pearls = np.where(m, L.pearls - 1, L.pearls)
            L.crystals = np.where(m, L.crystals - 1, L.crystals)
            L.obsidian = np.where(m, L.obsidian - 1, L.obsidian)
            L.pearl_cd = np.where(m, 1.5, L.pearl_cd)
            L.use_lock = np.where(m, 0.35, L.use_lock)
            L.pos = np.where(m[:, None],
                             np.clip(E.pos - fwd * 1.9, -ARENA_BOUND, ARENA_BOUND), L.pos)
            dtg, dsf, raw_t, _, _ = self._explode(E, L, 10.5, 3.0, 24.0, 7.0)
            dmg_dealt += dtg
            dmg_taken += dsf
            flags["crystal_hit"] |= m & (dtg >= 6.0)
            flags["self_blast"] |= m & (dsf >= 4.0)
            flags["cage_blocked"] |= m & (E.cage_until > 0.0) & (raw_t >= 8.0)
            tech = np.where(m, T_PEARL_CRYSTAL, tech)
            move = np.zeros((n, 2), np.float32)
        waste |= a(27) & ~m

        # --- 28 combo break: escape a combo chain (shield/water bucket/pearl)
        reeling = L.combo_taken > 0
        escape_ready = reeling & (L.escape_cd <= 0.0) & (L.shield_disabled <= 0.0)
        m = a(28) & escape_ready
        if m.any():
            # consume the cheapest available escape tool
            shield_first = m & L.has_shield
            water_next = m & (~shield_first) & (L.water_bk > 0)
            pearl_next = m & (~shield_first) & (~water_next) & (L.pearls > 0)
            L.shield_up = np.where(shield_first, True, L.shield_up)
            L.water_bk = np.where(water_next, np.maximum(0.0, L.water_bk - 1), L.water_bk)
            L.pearls = np.where(pearl_next, L.pearls - 1, L.pearls)
            L.fire = np.where(water_next, 0.0, L.fire)
            L.web = np.where(water_next, 0.0, L.web)
            # blink away from the attacker when a pearl is spent
            L.pos = np.where(pearl_next[:, None],
                             np.clip(L.pos - fwd * 4.0, -ARENA_BOUND, ARENA_BOUND), L.pos)
            # reset the chain, gain brief i-frames and a punishment window
            L.combo_taken = np.where(m, 0, L.combo_taken)
            L.combo_window = np.where(m, 0.0, L.combo_window)
            L.stun = np.where(m, 0.0, L.stun)
            L.hurt_cd = np.where(m, COMBO_BREAK_LOCK, L.hurt_cd)
            L.escape_cd = np.where(m, 1.2, L.escape_cd)
            # the escape physically creates the gap the counter needs
            L.pos = np.where(m[:, None],
                             np.clip(L.pos - fwd * 1.2, -ARENA_BOUND, ARENA_BOUND), L.pos)
            L.cd = np.where(m, np.minimum(L.cd, 0.02), L.cd)
            L.counter_until = np.where(m, COUNTER_WINDOW, L.counter_until)
            E.combo_taken = np.where(m, 0, E.combo_taken)  # the chain is broken
            E.stun = np.where(m, np.maximum(E.stun, 0.6), E.stun)
            L.vel -= fwd * np.where(m, 5.0, 0.0)[:, None]
            if FAIR_ESCAPE_GRANTS_GAP:
                # A real escape shoves the attacker back too; without it the pro keeps
                # pressing through the escape and the counter window is pure fiction.
                E.vel += fwd * np.where(m, 4.0, 0.0)[:, None]
            tech = np.where(m, T_COMBO_BREAK, tech)
            flags["combo_broken"] |= m
        waste |= a(28) & ~m

        # --- 29 combo counter: punish while the attacker is recovering.
        # The request is buffered: it fires as soon as the swing cooldown allows,
        # which makes the behaviour learnable instead of a 1-frame race.
        punish_window = (L.counter_until > 0.0) | (E.stun > 0.0)
        request = a(29) & (punish_window | (L.counter_armed > 0.0))
        L.counter_armed = np.where(request, 1.2, L.counter_armed)
        m = (L.counter_armed > 0.0) & (dist <= REACH + 0.75) & (L.cd <= 0.05)
        if m.any():
            L.counter_armed = np.where(m, 0.0, L.counter_armed)
            bonus_mult = 1.6
            L.vel += fwd * np.where(m, 3.0, 0.0)[:, None]
            counter_attack = m.copy()
            want_attack |= m          # the punish is a real swing, not just a flag
            tech = np.where(m, T_COMBO_COUNTER, tech)
            flags["combo_countered"] |= m
        else:
            counter_attack = np.zeros(n, bool)
        waste |= a(29) & ~m

        # ---- learner vertical physics
        jump_ok = want_jump & (L.y <= 1e-4) & (L.web <= 0)
        L.vy = np.where(jump_ok, 8.4, L.vy)
        prev_vy = L.vy.copy()
        L.y = L.y + L.vy * DT
        L.vy = np.where(L.y > 0, L.vy - 28.0 * DT, 0.0)
        L.y = np.maximum(L.y, 0.0)

        # ---- player horizontal movement
        # Diagonals caused in-row feedback loops (`move` is built with np.where, so a
        # second component can survive next to a pure fwd/back vector). One action has
        # to mean exactly one direction for the same command to behave the same in
        # every arena; normalise anything longer than a unit vector.
        move_len = np.linalg.norm(move, axis=1, keepdims=True)
        move = np.where(move_len > 1.0, move / np.maximum(move_len, 1e-6), move)
        L.vel = L.vel * 0.45 + move * speed[:, None] * 0.55
        old_learner_pos = L.pos.copy()
        L.pos, terrain_blocked, pit_blocked = self._move_with_terrain(
            old_learner_pos, old_learner_pos + L.vel * DT
        )
        L.vel = np.where(terrain_blocked[:, None], L.vel * 0.15, L.vel)
        flags["terrain_blocked"] |= terrain_blocked
        flags["pit_blocked"] |= pit_blocked
        target_dir_start = (initial_enemy_pos - initial_learner_pos) / np.maximum(
            initial_dist[:, None], 1e-6
        )
        aggressive_approach = np.sum(
            (L.pos - initial_learner_pos) * target_dir_start, axis=1
        )

        # ---- enemy decides & moves
        if self.pve and self._human_action is not None:
            brain = self._human_brain(dmg_dealt, dmg_taken, healed)
            self.human_tech = brain["tech"]
        else:
            brain = self._enemy_brain(act, dmg_dealt, dmg_taken, healed, None)
        dmg_dealt, dmg_taken, healed = brain["dmg_dealt"], brain["dmg_taken"], brain["healed"]
        flags["blocked_hit"] |= brain.get("blocked_hit", np.zeros(n, bool))
        flags["shield_broken"] |= brain.get("shield_broken", np.zeros(n, bool))
        flags["enemy_terrain_blocked"] |= brain.get("terrain_blocked", np.zeros(n, bool))

        # ---- obstacles & timers
        self.obstacle_ttl = np.maximum(0.0, self.obstacle_ttl - DT)
        for s in range(MAX_OBSTACLES):
            gone = (self.obstacle_ttl[:, s] <= 0) & (self.obstacle_n > s)
            self.obstacle_n = np.where(gone, np.maximum(0, self.obstacle_n - 1), self.obstacle_n)
        for B in (L, E):
            B.cd = np.maximum(0.0, B.cd - DT)
            B.hurt_cd = np.maximum(0.0, B.hurt_cd - DT)
            B.shield_disabled = np.maximum(0.0, B.shield_disabled - DT)
            B.buff = np.maximum(0.0, B.buff - DT)
            B.slow = np.maximum(0.0, B.slow - DT)
            B.web = np.maximum(0.0, B.web - DT)
            B.lava = np.maximum(0.0, B.lava - DT)
            B.fire = np.maximum(0.0, B.fire - DT)
            B.pillar = np.maximum(0.0, B.pillar - DT)
            B.pearl_cd = np.maximum(0.0, B.pearl_cd - DT)
            B.use_lock = np.maximum(0.0, B.use_lock - DT)
            B.food_cd = np.maximum(0.0, B.food_cd - DT)
            B.shield_raise = np.maximum(0.0, B.shield_raise - DT)
            B.shield_hold = np.maximum(0.0, B.shield_hold - DT)
            B.ranged_charge = np.maximum(0.0, B.ranged_charge - DT)
            B.regen = np.maximum(0.0, B.regen - DT)
            B.cage_until = np.maximum(0.0, B.cage_until - DT)
            B.stun = np.maximum(0.0, B.stun - DT)
            B.combo_window = np.maximum(0.0, B.combo_window - DT)
            B.escape_cd = np.maximum(0.0, B.escape_cd - DT)
            B.counter_until = np.maximum(0.0, B.counter_until - DT)
            B.counter_armed = np.maximum(0.0, B.counter_armed - DT)
            B.crit_window = np.maximum(0.0, B.crit_window - DT)
            B.crit_armed &= B.crit_window > 0.0
            # a chain that is not continued (or escaped) expires
            B.combo_taken = np.where(B.combo_window <= 0.0, 0, B.combo_taken)

        # regen
        before = L.hp
        L.hp = np.where(L.regen > 0, np.minimum(20.0, L.hp + 0.35), L.hp)
        healed += np.maximum(0.0, L.hp - before)
        E.hp = np.where(E.regen > 0, np.minimum(20.0, E.hp + 0.35), E.hp)

        # lava / fire ticks
        ld, lp = self._damage(L, np.where(L.lava > 0, 0.45, 0.0), iframes=False)
        dmg_taken += ld
        flags["totem_popped_learner"] |= lp
        ed, ep = self._damage(E, np.where(E.lava > 0, 0.45, 0.0), iframes=False)
        dmg_dealt += ed
        flags["totem_popped_enemy"] |= ep
        ld, lp = self._damage(L, np.where(L.fire > 0, 0.12, 0.0), bypass=True, iframes=False)
        dmg_taken += ld
        flags["totem_popped_learner"] |= lp
        ed, ep = self._damage(E, np.where(E.fire > 0, 0.12, 0.0), bypass=True, iframes=False)
        dmg_dealt += ed
        flags["totem_popped_enemy"] |= ep

        # ---- learner melee resolution
        re_dist = np.linalg.norm(E.pos - L.pos, axis=1)
        hit_dir = (E.pos - L.pos) / np.maximum(re_dist, 1e-6)[:, None]
        cover = self._obstacle_between(L.pos, E.pos)
        eff_reach = REACH + np.where(L.pillar > 0, 0.30, 0.0)
        vertical_delta = self.terrain.height(E.pos) - self.terrain.height(L.pos) + E.y - L.y
        falling = (L.y > 0.05) & (prev_vy < 0.0) & (~sprinting)
        crit_auto = (L.crit_armed & (L.crit_window > 0.0) & falling
                     & (L.cd <= 0.05) & (re_dist <= REACH + 0.2))
        want_attack |= crit_auto
        L.crit_armed = np.where(crit_auto, False, L.crit_armed)
        swing = (want_attack & (L.use_lock <= 0.0) & (L.cd <= 0.04) & (re_dist <= eff_reach)
                 & (np.abs(vertical_delta) <= 2.2)
                 & ((~cover) | (L.pillar > 0)) & (L.stun <= 0.0))
        e_shield = E.has_shield & E.shield_up & (E.shield_disabled <= 0)
        break_shield = swing & e_shield & L.is_axe()
        blocked = swing & e_shield & (~L.is_axe())
        real = swing & (~e_shield | break_shield)
        crit = ((L.y > 0.05) & (prev_vy < 0.0) & (~sprinting)) | ((L.pillar > 0) & (~sprinting))
        mult = np.where(crit, 1.5, 1.0)
        mult = np.where(wtap_attack & real, mult * 1.15, mult)
        bonus = np.where(L.buff > 0, 3.0, 0.0)
        combo_ramp = np.minimum(1.4, 1.0 + COMBO_RAMP * E.combo_taken)
        counter_mult = np.where(counter_attack, 1.6, 1.0)
        raw = np.where(real, (L.dmg() + bonus) * mult * combo_ramp * counter_mult, 0.0)
        dealt, pop = self._damage(E, raw, blast=False)
        dmg_dealt += dealt
        flags["totem_popped_enemy"] |= pop
        E.fire = np.where((dealt > 0) & (L.fire_sec() > 0), np.maximum(E.fire, L.fire_sec()), E.fire)
        base_kb = 4.4 * L.kb_mult() * np.where(sprinting, 1.35, 1.0)
        kb = np.where(real & (dealt > 0), base_kb, 0.0)
        kb = np.where(wtap_attack, 0.0, kb)  # W-tap cancels knockback
        E.vel += hit_dir * kb[:, None]
        hit_landed = real & (dealt > 0.0)
        flags["combo_followup"] |= hit_landed & (E.combo_taken > 0)
        E.combo_taken = np.where(hit_landed, E.combo_taken + 1, E.combo_taken)
        E.combo_window = np.where(hit_landed, COMBO_WINDOW, E.combo_window)
        E.stun = np.where(hit_landed, np.maximum(E.stun, COMBO_STUN), E.stun)
        flags["combo_hit"] |= hit_landed
        flags["critical_hit"] |= hit_landed & crit
        flags["wtap_combo"] |= wtap_attack & real
        flags["shield_broken"] |= break_shield
        flags["blocked_hit"] |= blocked
        L.vel -= hit_dir * np.where(blocked, 2.0, 0.0)[:, None]
        L.cd = np.where(swing, np.maximum(L.cd, L.cd_time() * np.where(wtap_attack, 0.7, 1.0)),
                        L.cd)

        L.cobwebs = np.maximum(L.cobwebs, 0.0)

        # ---- combo bookkeeping (done centrally so nothing gets lost between dicts)
        if not self.pve:
            self._got_comboed = self._got_comboed | (self._prev_chain > 0) | (L.combo_taken > 0)
            self._prev_chain = L.combo_taken.copy()

        # ---- termination
        learner_dead = L.hp <= DEATH
        enemy_dead = E.hp <= DEATH
        timeout = self.step_count >= MAX_STEPS
        terminated = (learner_dead | enemy_dead) & ~timeout
        truncated = timeout & ~terminated

        # ---- rewards
        reward = np.full(n, -0.01, np.float32)
        damage_penalty = 1.4 - 0.25 * self.player_aggression
        if self.fair:
            # Asymmetric coefficients made passivity optimal: a trade inside the
            # opponent's reach costs damage_penalty * ~6 while the hit only pays
            # 2.5 * ~2.5 (armour mitigation), so the best-looking policy was "kite and
            # lose slowly". Measured: the argmax of a 50k model was a pure strafe while
            # the same policy sampled stochastically won 78% of fights. In fair mode a
            # trade has to be worth taking.
            reward += dmg_dealt * 3.2 - dmg_taken * 0.9 + healed * 0.3
            # Engagement shaping: standing in striking distance is the sub-goal every
            # combo needs, and stalling far away is now a small cost instead of a tie.
            in_zone = re_dist <= REACH + 0.5
            reward += np.where(in_zone, 0.04, np.where(re_dist > 6.0, -0.03, 0.0))
            # Tempo shape: a swing that was available and not taken is the single most
            # common way to lose this arena. Small enough to leave tactics free.
            could_swing = (in_zone & (L.cd <= 0.04) & (L.stun <= 0.0)
                           & (L.use_lock <= 0.0) & ~swing)
            reward -= np.where(could_swing, 0.05, 0.0)
        else:
            reward += dmg_dealt * 2.5 - dmg_taken * damage_penalty + healed * 0.4
        reward += np.where(flags["shield_broken"], 4.0, 0.0)
        reward += np.where(flags["blocked_hit"], 2.5, 0.0)
        reward += np.where(flags["trapped_enemy"], 3.0, 0.0)
        reward += np.where(flags["tactical_cover"], 2.0, 0.0)
        reward += np.where(flags["crystal_hit"], 5.0, 0.0)
        reward += np.where(flags["anchor_hit"], 4.0, 0.0)
        reward += np.where(flags["minecart_hit"], 4.0, 0.0)
        reward += np.where(flags["cage_blocked"], 1.5 if self.fair else 4.0, 0.0)
        reward += np.where(flags["wtap_combo"], 3.0, 0.0)
        reward += np.where(flags["critical_hit"], 2.0, 0.0)
        reward += np.where(flags["ranged_charge_started"], 4.0, 0.0)
        reward += np.where(flags["bow_shot"] | flags["crossbow_shot"], 4.0, 0.0)
        reward += np.where(flags["bow_hit"] | flags["crossbow_hit"], 8.0, 0.0)
        reward += np.where(flags["combo_followup"], 1.5, 0.0)
        # Dense sub-goal: landing a clean hit is where all the damage comes from, and it
        # needs the right attack timing during the small window in which the opponent is
        # in reach, off cooldown and not blocking. Without this the only learning signal
        # for the hardest skill in the game is the +-100 terminal reward.
        if self.fair:
            reward += np.where(flags["combo_hit"], 0.6, 0.0)
        reward += np.where(flags["totem_popped_enemy"], 8.0, 0.0)
        reward -= np.where(flags["self_blast"], 3.0, 0.0)
        reward -= np.where(flags["terrain_blocked"], 0.35, 0.0)
        reward -= np.where(flags["pit_blocked"], 0.85, 0.0)
        reward -= np.where(waste, 1.5, 0.0)
        # --- combo play ---
        reward += np.where(flags["combo_hit"], 1.2, 0.0)
        reward += np.where(flags["combo_broken"], 7.0, 0.0)
        reward += np.where(flags["combo_countered"], 8.0, 0.0)
        reward -= np.where(flags["enemy_combo_broken"], 4.0, 0.0)
        # While an arrow is being drawn/loaded the runtime suppresses fresh actions;
        # do not train the actor to regard those ignored policy outputs as mistakes.
        waste &= ~ranged_busy_at_start

        prev_dist = brain["dist"]
        new_dist = re_dist
        reward += np.where(new_dist > 3.0, np.clip((prev_dist - new_dist) * 0.05, -0.05, 0.05), 0.0)
        if self.player_aggression > 0.0:
            approach_bonus = np.clip(aggressive_approach, -0.75, 0.75) * 0.60
            reward += self.player_aggression * np.where(initial_dist > REACH, approach_bonus, 0.0)
        reward += np.where(enemy_dead, 100.0, 0.0)
        reward -= np.where(learner_dead, 100.0, 0.0)
        reward = reward.astype(np.float32)

        run = np.ones(n, bool)
        cnt = np.minimum(len(TECHNIQUES) - 1, tech).astype(np.int32)
        self.consumed[np.arange(n), cnt] += (tech > 0).astype(np.int32)
        self.last_tech = tech

        done = terminated | truncated
        info = {
            "learner_dead": learner_dead, "enemy_dead": enemy_dead, "timeout": truncated,
            "learner_hp": L.hp.copy(), "enemy_hp": E.hp.copy(), "distance": re_dist.copy(),
            "damage_dealt": dmg_dealt, "damage_taken": dmg_taken, "healed": healed,
            "tech": tech, "waste": waste,
            "human_tech": (self.human_tech.copy() if self._human_action is not None
                           and self.pve else np.zeros(n, np.int32)),
            "combo_taken": L.combo_taken.copy(), "combo_landed": E.combo_taken.copy(),
            "human_combo_broken": self._human_broke.copy(),
            "human_combo_countered": self._human_countered.copy(),
            "got_comboed": self._got_comboed.copy(),
            "terrain_blocked": flags["terrain_blocked"].copy(),
            "pit_blocked": flags["pit_blocked"].copy(),
            "enemy_terrain_blocked": flags["enemy_terrain_blocked"].copy(),
            "terrain_kind": self.terrain.kind.copy(),
            "stun": L.stun.copy(),
            **{k: v for k, v in flags.items()},
        }
        obs = self._obs()
        return obs, reward, terminated, truncated, done, info

    def kits(self) -> list[tuple[str, str, str, str]]:
        out = []
        for i in range(self.n):
            lw = MELEE_POOL[int(self.L.weapon[i])].weapon_id
            la = ARMOR_TIERS[int(self.L.armor[i])].name
            ew = MELEE_POOL[int(self.E.weapon[i])].weapon_id
            ea = ARMOR_TIERS[int(self.E.armor[i])].name
            out.append((f"{lw}+{la}+blk({int(self.L.blocks[i])})",
                        f"{ew}+{ea}+blk({int(self.E.blocks[i])})", lw, ew))
        return out


class ProPvPEnv(gym.Env):
    """Single-arena gym wrapper (used for evaluation / recording / play.py)."""

    metadata = {"render_modes": []}

    def __init__(
        self, max_steps: int = MAX_STEPS, seed: int | None = None,
        terrain_mix: float = 0.0, terrain_obs: bool = False, fair: bool = False,
        extra_obs: bool = False,
    ):
        super().__init__()
        self.terrain_obs = bool(terrain_obs)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.max_steps = max_steps
        self.fair = bool(fair)
        self.core = ProArena(1, seed=seed, terrain_mix=terrain_mix, terrain_obs=self.terrain_obs,
                             fair=self.fair, extra_obs=extra_obs)
        self.observation_space = spaces.Box(-1.0, 2.0, (self.core.obs_dim,), np.float32)
        self._prev_dist = 0.0
        self.consumables_used: dict[str, int] = {}
        self._kits: tuple[str, str, str, str] = ("", "", "", "")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.core.rng = np.random.default_rng(seed)
            self.core.terrain.rng = self.core.rng
        self.core.reset()
        self.consumables_used = {}
        self._kits = self.core.kits()[0]
        obs = self.core._obs()[0]
        self._prev_dist = float(obs[2]) * 20.0
        return obs, {
            "ready": True, "learner_kit": self._kits[0], "enemy_kit": self._kits[1],
            "learner_weapon": self._kits[2], "enemy_weapon": self._kits[3],
        }

    def step(self, action):
        act = np.array([int(action)], np.int32)
        obs, rew, term, trunc, done, info = self.core.step(act)
        tech = int(info["tech"][0])
        used = TECHNIQUES[tech] if tech > 0 else None
        if used:
            self.consumables_used[used] = self.consumables_used.get(used, 0) + 1
        out = {
            "ready": True,
            "learner_kit": self._kits[0], "enemy_kit": self._kits[1],
            "learner_weapon": self._kits[2], "enemy_weapon": self._kits[3],
            "damage_dealt": float(info["damage_dealt"][0]),
            "damage_taken": float(info["damage_taken"][0]),
            "healed": float(info["healed"][0]),
            "used_consumable": used,
            "placed_block": used if used in ("block_barricade", "pillar_jump") else None,
            "wasted_consumable": bool(info["waste"][0]),
            "terrain_blocked": bool(info["terrain_blocked"][0]),
            "pit_blocked": bool(info["pit_blocked"][0]),
            "terrain_kind": int(info["terrain_kind"][0]),
            "shield_broken": bool(info["shield_broken"][0]),
            "blocked_hit": bool(info["blocked_hit"][0]),
            "trapped_enemy": bool(info["trapped_enemy"][0]),
            "tactical_cover": bool(info["tactical_cover"][0]),
            "crystal_hit": bool(info["crystal_hit"][0]),
            "anchor_hit": bool(info["anchor_hit"][0]),
            "minecart_hit": bool(info["minecart_hit"][0]),
            "cage_blocked": bool(info["cage_blocked"][0]),
            "wtap_combo": bool(info["wtap_combo"][0]),
            "bow_shot": bool(info["bow_shot"][0]),
            "crossbow_shot": bool(info["crossbow_shot"][0]),
            "bow_hit": bool(info["bow_hit"][0]),
            "crossbow_hit": bool(info["crossbow_hit"][0]),
            "self_blast": bool(info["self_blast"][0]),
            "totem_popped_learner": bool(info["totem_popped_learner"][0]),
            "totem_popped_enemy": bool(info["totem_popped_enemy"][0]),
            "consumables_summary": dict(self.consumables_used),
            "learner_hp": float(info["learner_hp"][0]),
            "enemy_hp": float(info["enemy_hp"][0]),
            "distance": float(info["distance"][0]),
            "learner_dead": bool(info["learner_dead"][0]),
            "enemy_dead": bool(info["enemy_dead"][0]),
            "timeout": bool(info["timeout"][0]),
        }
        return obs[0], float(rew[0]), bool(term[0]), bool(trunc[0]), out

    def close(self):
        pass


class ProPvPVecEnv(VecEnv):
    """SB3 VecEnv over the vectorised PRO arena."""

    def __init__(
        self, n_envs: int = 128, seed: int = 0, difficulty: float = 1.0,
        terrain_mix: float = 0.0, terrain_obs: bool = False, fair: bool = False,
        extra_obs: bool = False,
    ):
        self.terrain_obs = bool(terrain_obs)
        self.fair = bool(fair)
        self.core = ProArena(n_envs, seed=seed, difficulty=difficulty,
                             terrain_mix=terrain_mix, terrain_obs=self.terrain_obs,
                             fair=self.fair, extra_obs=extra_obs)
        super().__init__(n_envs, spaces.Box(-1.0, 2.0, (self.core.obs_dim,), np.float32),
                         spaces.Discrete(N_ACTIONS))
        self._obs = self.core.reset()
        self._actions = np.zeros(n_envs, np.int32)
        self.episodes = 0
        self.fight_limit: int | None = None
        self.fight_quota: np.ndarray | None = None
        self.completed_by_env = np.zeros(n_envs, np.int32)
        self.wins = 0
        self.losses = 0
        self.draws = 0
        self.tech_counts = {name: 0 for name in TECHNIQUES if name != "none"}
        self.last_results: list[str] = []
        # combo bookkeeping (per fight, then averaged)
        self.combo_breaks = 0
        self.combo_counters = 0
        self.combo_hits = 0
        self.chains_suffered = 0
        self.chain_len_sum = 0
        self.terrain_blocked = 0
        self.pit_blocked = 0

    def set_ai_action(self, action) -> None:
        """Queue the action the AI opponent should execute on the next step."""
        self._ai_action = np.asarray(action, np.int32)

    def set_human_action(self, action) -> None:
        """Queue the action the human player executes on the next step (PvE mode)."""
        self._human_action = None if action is None else np.asarray(action, np.int32)

    def set_difficulty(self, value: float) -> None:
        self.core.set_difficulty(value)

    def set_enemy_skill(self, value: float) -> None:
        self.core.set_enemy_skill(value)

    def set_terrain_mix(self, value: float) -> None:
        self.core.set_terrain_mix(value)

    def set_fight_limit(self, value: int | None) -> None:
        """Allocate an exact fight quota across arenas and freeze each row at its quota."""
        if value is None:
            self.fight_limit = None
            self.fight_quota = None
            self.completed_by_env.fill(0)
            return
        self.fight_limit = max(0, int(value))
        base, remainder = divmod(self.fight_limit, self.num_envs)
        self.fight_quota = np.full(self.num_envs, base, np.int32)
        self.fight_quota[:remainder] += 1
        self.completed_by_env.fill(0)
        self.episodes = 0

    def set_aggression(self, value: float) -> None:
        self.core.set_aggression(value)

    def set_player_aggression(self, value: float) -> None:
        self.core.set_player_aggression(value)

    def set_combo_curriculum(self, share: float) -> None:
        self.core.set_combo_curriculum(share)

    def _snapshot_rows(self, mask: np.ndarray) -> dict:
        indices = np.flatnonzero(mask)
        snapshot = {}
        owners = {
            "core": self.core,
            "learner": self.core.L,
            "enemy": self.core.E,
            "terrain": self.core.terrain,
        }
        for owner_name, owner in owners.items():
            arrays = {}
            for name, value in vars(owner).items():
                if isinstance(value, np.ndarray) and value.ndim > 0 \
                        and value.shape[0] == self.num_envs:
                    arrays[name] = value[mask].copy()
            snapshot[owner_name] = arrays
        snapshot["events"] = [copy.deepcopy(self.core.events[i]) for i in indices]
        snapshot["indices"] = indices
        return snapshot

    def _restore_rows(self, mask: np.ndarray, snapshot: dict) -> None:
        owners = {
            "core": self.core,
            "learner": self.core.L,
            "enemy": self.core.E,
            "terrain": self.core.terrain,
        }
        for owner_name, owner in owners.items():
            for name, value in snapshot[owner_name].items():
                getattr(owner, name)[mask] = value
        for index, event in zip(snapshot["indices"], snapshot["events"]):
            self.core.events[int(index)] = event

    def reset(self):
        if self.fight_quota is not None:
            self.completed_by_env.fill(0)
            self.episodes = 0
        self._obs = self.core.reset()
        return self._obs.copy()

    def step_async(self, actions):
        self._actions = np.asarray(actions, np.int32)

    def step_wait(self):
        if self.fight_limit is not None and self.episodes >= self.fight_limit:
            # Let SB3 finish its current PPO rollout without simulating/counting extra fights.
            return (self._obs.copy(), np.zeros(self.num_envs, np.float32),
                    np.zeros(self.num_envs, bool), [{} for _ in range(self.num_envs)])
        frozen = (self.completed_by_env >= self.fight_quota
                  if self.fight_quota is not None else np.zeros(self.num_envs, bool))
        snapshot = self._snapshot_rows(frozen) if bool(frozen.any()) else None
        obs, rew, term, trunc, done, info = self.core.step(self._actions)
        if snapshot is not None:
            self._restore_rows(frozen, snapshot)
            obs[frozen] = self._obs[frozen]
            rew[frozen] = 0.0
            term[frozen] = False
            trunc[frozen] = False
            done[frozen] = False
        active = ~frozen
        self.combo_breaks += int(np.count_nonzero(info["combo_broken"] & active))
        self.combo_counters += int(np.count_nonzero(info["combo_countered"] & active))
        self.combo_hits += int(np.count_nonzero(info["combo_hit"] & active))
        self.terrain_blocked += int(np.count_nonzero(info["terrain_blocked"] & active))
        self.pit_blocked += int(np.count_nonzero(info["pit_blocked"] & active))
        infos: list[dict] = [{} for _ in range(self.num_envs)]
        done_idx = np.flatnonzero(done & active)
        if len(done_idx):
            kits = self.core.kits()
            row_mask = np.zeros(self.num_envs, bool)
            for i in done_idx:
                won = bool(info["enemy_dead"][i]) and not bool(info["learner_dead"][i])
                lost = bool(info["learner_dead"][i]) and not bool(info["enemy_dead"][i])
                self.episodes += 1
                if self.fight_quota is not None:
                    self.completed_by_env[i] += 1
                self.chain_len_sum += int(info["combo_taken"][i])
                if int(info["combo_taken"][i]) > 0:
                    self.chains_suffered += 1
                if won:
                    self.wins += 1
                    self.last_results.append("W")
                elif lost:
                    self.losses += 1
                    self.last_results.append("L")
                else:
                    self.draws += 1
                    self.last_results.append("T")
                if len(self.last_results) > 200:
                    self.last_results.pop(0)
                cons = {}
                for t in range(1, len(TECHNIQUES)):
                    c = int(self.core.consumed[i, t])
                    if c > 0:
                        self.tech_counts[TECHNIQUES[t]] += c
                        cons[TECHNIQUES[t]] = c
                        self.core.consumed[i, t] = 0
                infos[i] = {
                    "TimeLimit.truncated": bool(trunc[i]),
                    "terminal_observation": obs[i].copy(),
                    "learner_kit": kits[i][0], "enemy_kit": kits[i][1],
                    "learner_weapon": kits[i][2], "enemy_weapon": kits[i][3],
                    "learner_dead": bool(info["learner_dead"][i]),
                    "enemy_dead": bool(info["enemy_dead"][i]),
                    "timeout": bool(trunc[i]),
                    "learner_hp": float(info["learner_hp"][i]),
                    "enemy_hp": float(info["enemy_hp"][i]),
                    "crystal_hit": bool(info["crystal_hit"][i]),
                    "anchor_hit": bool(info["anchor_hit"][i]),
                    "minecart_hit": bool(info["minecart_hit"][i]),
                    "wtap_combo": bool(info["wtap_combo"][i]),
                    "cage_blocked": bool(info["cage_blocked"][i]),
                    "shield_broken": bool(info["shield_broken"][i]),
                    "totems_popped": int(info["totem_popped_enemy"][i]) + int(info["totem_popped_learner"][i]),
                    "combo_taken": int(info["combo_taken"][i]),
                    "combo_landed": int(info["combo_landed"][i]),
                    "combo_broken": bool(info["combo_broken"][i]),
                    "combo_countered": bool(info["combo_countered"][i]),
                    "terrain_kind": int(info["terrain_kind"][i]),
                    "terrain_blocked": bool(info["terrain_blocked"][i]),
                    "pit_blocked": bool(info["pit_blocked"][i]),
                    "consumables_summary": cons,
                }
                row_mask[i] = True
            self.core.reset(row_mask)
            obs = self.core._obs()
        self._obs = obs
        return obs.copy(), rew.copy(), done.copy(), infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.core, attr_name, None) for _ in range(self.num_envs)]

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
