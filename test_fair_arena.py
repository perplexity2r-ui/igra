"""Guards for the fair arena (`fair=True`) added after the 2026-11 audit.

The audit found that the arena's scripted "professional" opponent was not only
smarter but also *richer*: it rolled the strong half of the weapon pool and heavy
armour, reached 0.45 blocks further, and paid nothing for consumables. Even a
hand-written greedy player lost ~90% of fights, and the shipped checkpoints that the
old log reported at 75-80% wins scored 9-16% in an honest evaluation.

These tests pin the properties that make the match a game:

* both fighters draw their loadout from the same distribution;
* melee reach is identical for both;
* a consumable costs the scripted opponent the same action lock the learner pays;
* the legacy arena is unchanged (`fair=False`), so old checkpoints still reproduce.

Run: .venv/bin/python -m pytest test_fair_arena.py -q
"""
from __future__ import annotations

import warnings

import numpy as np

warnings.filterwarnings("ignore")

from env.pro_vec_env import REACH, WEAPON_DMG, ProArena  # noqa: E402


def make(fair: bool, n: int = 512, seed: int = 17) -> ProArena:
    a = ProArena(n, seed=seed, fair=fair)
    a.set_enemy_skill(1.0)
    a.set_aggression(1.0)
    a.reset()
    return a


def test_fair_mode_gives_both_fighters_the_same_weapon_pool():
    fair = make(True)
    legacy = make(False)
    fair_gap = float(np.mean(WEAPON_DMG[fair.E.weapon]) - np.mean(WEAPON_DMG[fair.L.weapon]))
    legacy_gap = float(np.mean(WEAPON_DMG[legacy.E.weapon]) - np.mean(WEAPON_DMG[legacy.L.weapon]))
    assert abs(fair_gap) < 0.35, f"fair mode still favours the pro's loot (gap {fair_gap:.2f})"
    assert legacy_gap > 0.8, "the legacy privileged roll must stay reproducible"


def test_fair_mode_keeps_armour_distributions_close():
    fair = make(True)
    gap = float(np.mean(fair.E.armor_red()) - np.mean(fair.L.armor_red()))
    assert abs(gap) < 0.08, f"fair mode armour gap {gap:.3f}"


def test_consumables_cost_the_pro_an_action_lock_in_fair_mode():
    """A splash heal used to be free for the scripted opponent: it could heal, cage and
    still swing in the same tick while the learner paid `use_lock`. In fair mode the
    opponent pays too."""
    fair = make(True, n=64)
    fair.E.hp[:] = 8.0
    fair.E.splashes[:] = 4.0
    fair.step(np.zeros(64, np.int32))
    healed = (fair.E.hp > 8.5) | (fair.E.regen > 0)
    assert healed.any(), "test setup should trigger a pro heal"
    assert (fair.E.use_lock[healed] > 0).any(), "the pro must pay the same action lock"

    legacy = make(False, n=64)
    legacy.E.hp[:] = 8.0
    legacy.E.splashes[:] = 4.0
    legacy.step(np.zeros(64, np.int32))
    healed_legacy = legacy.E.hp > 8.5
    if healed_legacy.any():
        assert not (legacy.E.use_lock[healed_legacy] > 0).any(), \
            "legacy arena keeps the free pro heal for old checkpoints"


def test_extra_observations_are_added_and_normalised():
    a = ProArena(8, seed=3, fair=True, extra_obs=True)
    a.set_enemy_skill(1.0)
    obs = a.reset()
    assert obs.shape == (8, 37)
    assert a.obs_dim == 37
    extras = obs[:, 34:]
    assert extras.shape == (8, 3)
    assert np.all(extras >= 0.0) and np.all(extras <= 1.0)


def test_legacy_observation_is_unchanged():
    a = ProArena(4, seed=3, fair=False)
    assert a.reset().shape == (4, 34)


def _rate(fair: bool, fights: int = 60, seed: int = 23) -> float:
    """Single-arena win rate of a fixed script, the same setup the browser arena,
    `play_pro.py` and the Forge mod use."""
    a = ProArena(1, seed=seed, fair=fair)
    a.set_enemy_skill(1.0)
    a.set_aggression(1.0)
    a.reset()
    wins = 0
    for _ in range(fights):
        a.reset()
        done = False
        while not done:
            d = float(np.linalg.norm(a.E.pos[0] - a.L.pos[0]))
            if a.L.combo_taken[0] > 0 and a.L.escape_cd[0] <= 0:
                act = 28          # break the chain
            elif d <= REACH and a.L.cd[0] <= 0.04 and a.L.stun[0] <= 0:
                act = 5           # swing
            else:
                act = 10          # close the gap
            _, _, term, trunc, done_, info = a.step(np.array([act], np.int32))
            done = bool(done_[0])
        wins += int(bool(info["enemy_dead"][0]) and not bool(info["learner_dead"][0]))
    return wins / fights


def test_fair_arena_rewards_skill_instead_of_punishing_it():
    """Regression guard for the 2026-11 audit.

    On the legacy arena a hand-written greedy player - swing when in reach, escape a
    chain, close the gap otherwise - won ~8% against the full-strength opponent while
    the opponent's privileged loot, reach and free consumables made the fight a
    formality. In fair mode the same script has to be worth clearly more, otherwise
    the arena carries no learnable signal for a policy.
    """
    legacy = _rate(False)
    fair = _rate(True)
    print(f"greedy script win rate: legacy {legacy:.2f} -> fair {fair:.2f}")
    assert fair > legacy + 0.05, (
        f"the fair arena must reward competent play more than the legacy one "
        f"(legacy {legacy:.2f}, fair {fair:.2f})")
    assert fair < 0.85, f"the fair arena must not be trivially winnable ({fair:.2f})"
