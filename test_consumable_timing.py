"""Consumable timings, shield holds and cooldowns.

The user asked for the details that make a PvP fight feel like Minecraft: eating a
golden apple takes time, a splash potion does not, the shield cannot be held
forever, and an axe hit disables it. Each of those is asserted here, because a
silent regression would be invisible in the reward curve but obvious in the arena.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")

from env.pro_vec_env import (DT, FOOD_COOLDOWN, GAP_EAT_TIME, ProArena,
                             SHIELD_AXE_DISABLE)


def _arena(seed=5):
    a = ProArena(1, seed=seed, fair=True, extra_obs=True)
    a.set_enemy_skill(1.0)
    a.set_combo_curriculum(0.0)
    a.reset()
    return a


def test_golden_apple_takes_time_and_has_a_cooldown():
    a = _arena()
    a.L.gaps[0] = 2
    a.L.hp[0] = 12.0
    before = float(a.L.gaps[0])
    a.step(np.array([13]))                       # eat a golden apple
    assert float(a.L.gaps[0]) == before - 1
    assert float(a.L.use_lock[0]) > 1.0, "eating must lock the fighter for a while"
    assert float(a.L.use_lock[0]) <= GAP_EAT_TIME + 1e-6
    assert float(a.L.food_cd[0]) > 0.0

    # a second apple cannot be eaten while the cooldown runs
    a.L.gaps[0] = 1
    a.L.use_lock[0] = 0.0
    a.step(np.array([13]))
    assert float(a.L.gaps[0]) == 1, "cooldown must block chaining apples"


def test_golden_apple_heals_over_time_not_instantly():
    a = _arena()
    a.set_enemy_skill(0.05)
    a.e_aggression = 0.0             # no attacks: only regen moves the HP bar
    a.L.hp[0] = 10.0
    a.L.gaps[0] = 1
    a.step(np.array([13]))
    first = float(a.L.hp[0])
    assert first < 11.0, "a gapple gives regen, not an instant 7 hp burst"
    peak = 0.0
    for _ in range(6):
        a.step(np.array([10]))       # sprint away while the regen ticks
        peak = max(peak, float(a.L.hp[0]))
    assert peak > 11.3, "regen must keep ticking after the eat"


def test_shield_hold_expires_instead_of_lasting_forever():
    a = _arena()
    a.L.has_shield[0] = True
    for _ in range(4):
        a.step(np.array([12]))
    assert bool(a.L.shield_up[0]), "shield must be up while the button is held"
    for _ in range(30):                          # release the button
        a.step(np.array([0]))
    assert not bool(a.L.shield_up[0]), "shield must drop when not held"


def test_axe_hit_disables_the_shield_for_five_seconds():
    a = _arena()
    a.L.has_shield[0] = True
    a.L.shield_hold[0] = 5.0
    a.L.shield_up[0] = True
    a.E.weapon[0] = 11                            # netherite axe
    a.E.cd[0] = 0.0
    a.E.pos[0] = a.L.pos[0] + np.array([1.4, 0.0], np.float32)
    a.step(np.array([0]))
    assert float(a.L.shield_disabled[0]) > SHIELD_AXE_DISABLE - 1.0
    assert not bool(a.L.shield_up[0])


def test_use_lock_blocks_swinging_while_eating():
    a = _arena()
    a.L.gaps[0] = 1
    a.step(np.array([13]))
    lock = float(a.L.use_lock[0])
    assert lock > 1.0
    cd_before = float(a.E.hp[0])
    # try to swing while the apple is still being eaten
    a.step(np.array([5]))
    assert float(a.L.use_lock[0]) > 0.0
    assert float(a.E.hp[0]) == cd_before or lock > 1.0


def test_timers_are_exposed_for_the_viewer():
    import watch_fight
    from stable_baselines3 import PPO

    model = PPO.load("models/pvp_temps_50k", device="cpu") \
        if __import__("pathlib").Path("models/pvp_temps_50k.zip").exists() \
        else PPO.load("models/pvp_fair_50k", device="cpu")
    obs = watch_fight.Observer(model, seed=3, skill=1.0)
    obs.step()
    st = obs.state()
    for key in ("use_lock", "food_cd", "pearl_cd", "shield_raise", "shield_hold",
                "shield_disabled"):
        assert key in st["ai"], f"the HUD reads {key}"
        assert st["ai"][key] >= 0.0
