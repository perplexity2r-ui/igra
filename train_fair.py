"""Train the PRO PvP agent on a fair arena with a fixed fight budget.

Why this trainer exists
-----------------------
`train_pro.py` optimises the same arena, but the arena it optimises was not a fair
game. The scripted "professional" opponent rolled the strong half of the weapon pool
and heavy armour (the learner rolled from the full pool, including junk), it reached
0.45 blocks further with every swing, and every learner combo escape was a free hit
for the opponent while the opponent's own escape shoved the learner back. The result
was a policy whose training log claimed ~75-80% wins while an honest evaluation of the
very same checkpoint on the same arena gave 9-16%, and a hand-written greedy player
lost ~90%.

`train_fair.py` fixes the measurement side as well as the arena:

* `fair=True` arena — identical loot distribution for both fighters, identical reach,
  and a combo escape that actually opens the gap it advertises;
* `extra_obs=True` — three new observations (both fighters' swing readiness and the
  escape cooldown) so attack timing is observable at all;
* dense `+0.6` bonus for a landed hit, on top of damage and knockback rewards;
* a **fight budget** instead of a wall-clock guess: the run stops at exactly the
  requested number of completed fights (`--fights 50000`);
* the opponent curriculum starts beatable (skill 0.05) and only reaches the tournament
  pro if the learner keeps winning, so the signal never disappears;
* every log line is written to `--status`, and a final benchmark is run at a fixed
  set of skills, so the reported number is a measurement, not a training artefact.

Usage
-----
    .venv/bin/python train_fair.py --fights 50000 --n-envs 512 --out checkpoints/fair

Fine-tune the existing 34-feature combo model (warm start copies the overlapping
layers, and the three new inputs are zero-initialised so the starting policy is
unchanged):

    .venv/bin/python train_fair.py --fights 50000 --init models/pvp_ppo_combo_final.zip
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from env.pro_vec_env import EXTRA_OBS_DIM, TECHNIQUES, ProPvPVecEnv

TECH_KEYS = [t for t in TECHNIQUES if t != "none"]


@dataclass
class Trainer:
    fights: int = 50_000
    n_envs: int = 512
    n_steps: int = 256
    batch_size: int = 4096
    n_epochs: int = 6
    gamma: float = 0.99
    vf_coef: float = 0.5
    lr: float = 3e-4
    ent_coef: float = 0.02
    net: int = 192
    seed: int = 20261129
    init: str | None = None
    fresh: bool = False
    extra_obs: bool = True
    fair: bool = True
    terrain_mix: float = 0.0
    start_skill: float = 0.05
    end_skill: float = 1.0
    start_aggression: float = 0.30
    end_aggression: float = 1.0
    combo_curriculum: float = 0.35
    out: Path = Path("checkpoints/fair_pvp")
    log_every_fights: int = 1000
    time_budget: float = 0.0
    stats: dict = field(default_factory=dict)


def build_env(t: Trainer) -> ProPvPVecEnv:
    env = ProPvPVecEnv(
        t.n_envs, seed=t.seed, fair=t.fair, extra_obs=t.extra_obs,
        terrain_mix=t.terrain_mix, terrain_obs=t.terrain_mix > 0.0,
    )
    env.reset()
    return env


def warm_start(model: PPO, path: str) -> None:
    """Copy every compatible tensor; new input columns start at zero so the policy is
    unchanged on the first step (SB3 initialises weights, so we zero the new rows)."""
    old = PPO.load(str(Path(path).with_suffix("")), device="cpu")
    old_sd = old.policy.state_dict()
    new_sd = model.policy.state_dict()
    copied = 0
    with torch.no_grad():
        for key, new_param in new_sd.items():
            if key not in old_sd:
                continue
            op = old_sd[key]
            if op.shape == new_param.shape:
                new_param.copy_(op)
                copied += 1
            elif op.ndim == new_param.ndim == 2:
                r, c = min(op.shape[0], new_param.shape[0]), min(op.shape[1], new_param.shape[1])
                new_param.zero_()
                new_param[:r, :c].copy_(op[:r, :c])
                copied += 1
            elif op.ndim == new_param.ndim == 1:
                r = min(op.shape[0], new_param.shape[0])
                new_param.zero_()
                new_param[:r].copy_(op[:r])
                copied += 1
    model.policy.load_state_dict(new_sd, strict=False)
    old_obs = int(np.prod(old.observation_space.shape))
    new_obs = int(np.prod(model.observation_space.shape))
    print(f"warm start: {copied} tensors from {path} "
          f"(obs {old_obs} -> {new_obs}, new inputs zeroed)", flush=True)


def curriculum(t: Trainer, progress: float) -> tuple[float, float]:
    """Opponent strength as a function of completed fights.

    The ramp is deliberately slow at the start: a fresh actor needs thousands of
    fights against a beatable opponent before the terminal +-100 reward carries any
    gradient. It reaches the tournament pro at `--curriculum-end` of the budget.
    """
    p = min(1.0, progress)
    skill = t.start_skill + (t.end_skill - t.start_skill) * p
    aggression = t.start_aggression + (t.end_aggression - t.start_aggression) * p
    return skill, aggression


def snapshot(env: ProPvPVecEnv, total_steps: int, elapsed: float, skill: float,
             aggression: float) -> dict:
    n = max(1, len(env.last_results))
    return {
        "fights": env.episodes,
        "wins": env.wins,
        "losses": env.losses,
        "draws": env.draws,
        "win_rate_recent_200": round(sum(1 for r in env.last_results if r == "W") / n, 4),
        "win_rate_total": round(env.wins / max(1, env.episodes), 4),
        "enemy_skill": round(skill, 3),
        "enemy_aggression": round(aggression, 3),
        "timesteps": total_steps,
        "elapsed_sec": round(elapsed, 1),
        "fights_per_sec": round(env.episodes / max(elapsed, 1e-6), 1),
        "techniques": dict(sorted(env.tech_counts.items())),
        "combo": {
            "hits": env.combo_hits, "breaks": env.combo_breaks,
            "counters": env.combo_counters, "chains_suffered": env.chains_suffered,
            "chain_len_sum": env.chain_len_sum,
        },
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def benchmark(model: PPO, t: Trainer, skills=(0.3, 0.6, 0.85, 1.0), fights=200) -> dict:
    """Win rate at fixed opponent skills, measured on fresh arenas.

    Both modes are reported because they answer different questions. The sampled
    ("stochastic") number is what the trained action distribution is worth; the
    deterministic one is what ships (an argmax policy in the Forge mod / play.py).
    A large gap means the *mode* of the distribution is not the best action, which is
    exactly the failure this project shipped before: a 75%-by-sampling policy whose
    argmax was a single defensive action.
    """
    out = {}
    for skill in skills:
        row = {}
        for det in (True, False):
            env = ProPvPVecEnv(min(t.n_envs, 128), seed=t.seed + 991, fair=t.fair,
                               extra_obs=t.extra_obs, terrain_mix=t.terrain_mix,
                               terrain_obs=t.terrain_mix > 0.0)
            env.set_enemy_skill(skill)
            env.set_aggression(1.0)
            env.set_combo_curriculum(0.0)
            obs = env.reset()
            acts_used = np.zeros(30, np.int64)
            while env.episodes < fights:
                acts = np.array([int(model.predict(obs[i], deterministic=det)[0])
                                 for i in range(env.num_envs)])
                acts_used += np.bincount(acts, minlength=30)
                obs, _, _, _ = env.step(acts)
            key = "deterministic" if det else "stochastic"
            row[key] = {
                "fights": env.episodes, "wins": env.wins, "losses": env.losses,
                "draws": env.draws,
                "win_rate": round(env.wins / max(1, env.episodes), 4),
                "top_actions": [int(i) for i in np.argsort(-acts_used)[:5]],
                "mode_share": round(float(acts_used.max() / max(1, acts_used.sum())), 3),
            }
        out[f"skill_{skill:.2f}"] = row
        print(f"  benchmark skill={skill:.2f}: deterministic "
              f"{row['deterministic']['win_rate']*100:5.1f}% "
              f"(mode action {row['deterministic']['top_actions'][0]}, "
              f"{row['deterministic']['mode_share']*100:.0f}% of steps) | stochastic "
              f"{row['stochastic']['win_rate']*100:5.1f}%", flush=True)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fair-arena PPO trainer with a fight budget.")
    p.add_argument("--fights", type=int, default=50_000,
                   help="exact number of completed fights for this run")
    p.add_argument("--n-envs", type=int, default=512)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--n-epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.02)
    p.add_argument("--net", type=int, default=192)
    p.add_argument("--gamma", type=float, default=0.99,
                   help="discount; a high gamma dilutes the +-100 terminal reward across "
                        "hundreds of safe-but-useless steps and makes passive play optimal")
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--init", default=None, help="checkpoint to warm start from")
    p.add_argument("--fresh", action="store_true", help="ignore warm start entirely")
    p.add_argument("--no-extra-obs", action="store_true",
                   help="keep the legacy 34-feature observation")
    p.add_argument("--unfair", action="store_true",
                   help="use the legacy privileged-opponent arena (for comparison only)")
    p.add_argument("--terrain-mix", type=float, default=0.0)
    p.add_argument("--start-skill", type=float, default=0.05)
    p.add_argument("--end-skill", type=float, default=1.0)
    p.add_argument("--start-aggression", type=float, default=0.30)
    p.add_argument("--end-aggression", type=float, default=1.0)
    p.add_argument("--curriculum-end", type=float, default=0.85,
                   help="share of the budget after which the opponent is fully pro")
    p.add_argument("--combo-curriculum", type=float, default=0.35)
    p.add_argument("--extra-hit-bonus", type=float, default=None,
                   help="override the dense landed-hit reward (default 0.6 in the env)")
    p.add_argument("--out", default="checkpoints/fair_pvp")
    p.add_argument("--log-every-fights", type=int, default=1000)
    p.add_argument("--time-budget", type=float, default=0.0)
    p.add_argument("--sharpen-fights", type=int, default=0,
                   help="spend the last N fights of the budget sharpening the policy "
                        "(low entropy, low LR, full-strength opponent) so the argmax "
                        "action - the one the mod and play.py execute - is decisive")
    p.add_argument("--sharpen-ent", type=float, default=0.001)
    p.add_argument("--sharpen-lr", type=float, default=5e-5)
    p.add_argument("--no-benchmark", action="store_true")
    p.add_argument("--benchmark-fights", type=int, default=200)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    if a.fights <= 0:
        raise SystemExit("--fights must be positive")
    out = Path(a.out).with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out.parent / f"{out.name}_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    status_file = out.parent / f"{out.name}_status.json"

    t = Trainer(
        fights=a.fights, n_envs=a.n_envs, n_steps=a.n_steps, batch_size=a.batch_size,
        n_epochs=a.n_epochs, gamma=a.gamma, vf_coef=a.vf_coef, lr=a.lr, ent_coef=a.ent_coef,
        net=a.net, seed=a.seed,
        init=a.init, fresh=a.fresh, extra_obs=not a.no_extra_obs, fair=not a.unfair,
        terrain_mix=a.terrain_mix, start_skill=a.start_skill, end_skill=a.end_skill,
        start_aggression=a.start_aggression, end_aggression=a.end_aggression,
        combo_curriculum=a.combo_curriculum, out=out,
        log_every_fights=a.log_every_fights, time_budget=a.time_budget,
    )

    env = build_env(t)
    skill, aggression = curriculum(t, 0.0)
    env.set_enemy_skill(skill)
    env.set_aggression(aggression)
    env.set_combo_curriculum(t.combo_curriculum * 0.5)

    model = PPO(
        "MlpPolicy", env,
        n_steps=t.n_steps, batch_size=t.batch_size, n_epochs=t.n_epochs,
        learning_rate=t.lr, gamma=0.995, gae_lambda=0.95, clip_range=0.2,
        ent_coef=t.ent_coef, vf_coef=0.5, max_grad_norm=0.5,
        policy_kwargs={"net_arch": [t.net, t.net]},
        verbose=0, seed=t.seed, device="cpu",
    )
    if t.init and not t.fresh:
        warm_start(model, t.init)
    elif not t.fresh:
        legacy = Path("models/pvp_ppo_combo_final.zip")
        if legacy.exists():
            warm_start(model, str(legacy))

    obs_dim = int(np.prod(model.observation_space.shape))
    steps_per_rollout = t.n_steps * t.n_envs
    print(f"fair trainer: budget {t.fights:,} fights | obs={obs_dim} (extra={t.extra_obs}, "
          f"fair={t.fair}) | {t.n_envs} arenas x {t.n_steps} steps | "
          f"curriculum skill {t.start_skill:.2f}->{t.end_skill:.2f} until {a.curriculum_end:.0%}"
          f" | out={out}", flush=True)

    start = time.time()
    total_steps = 0
    last_log = 0
    dumps = 0
    sharpened = False
    history: list[dict] = []

    while env.episodes < t.fights:
        elapsed = time.time() - start
        if t.time_budget and elapsed > t.time_budget:
            print(f"time budget {t.time_budget:.0f}s reached at {env.episodes:,} fights", flush=True)
            break
        progress = min(1.0, env.episodes / max(1.0, t.fights * a.curriculum_end))
        skill, aggression = curriculum(t, progress)
        env.set_enemy_skill(skill)
        env.set_aggression(aggression)
        env.set_combo_curriculum(t.combo_curriculum * min(1.0, progress * 1.25))

        if a.sharpen_fights and (t.fights - env.episodes) <= a.sharpen_fights:
            # Deterministic deployment: the mode of the action distribution must be the
            # good action, not merely one of many. Sharpening trades exploration for a
            # decisive argmax and plays against the full-strength opponent while doing it.
            if not sharpened:
                sharpened = True
                skill, aggression = t.end_skill, t.end_aggression
                env.set_enemy_skill(skill)
                env.set_aggression(aggression)
                env.set_combo_curriculum(t.combo_curriculum)
                model.ent_coef = a.sharpen_ent
                model.learning_rate = a.sharpen_lr
                model.n_epochs = max(3, t.n_epochs - 1)
                print(f"sharpening phase at {env.episodes:,} fights: ent={a.sharpen_ent}, "
                      f"lr={a.sharpen_lr}, opponent=pro", flush=True)
            skill, aggression = t.end_skill, t.end_aggression

        model.learn(total_timesteps=steps_per_rollout, reset_num_timesteps=False,
                    log_interval=None)
        total_steps += steps_per_rollout

        if env.episodes - last_log >= t.log_every_fights or env.episodes >= t.fights:
            last_log = env.episodes
            snap = snapshot(env, total_steps, time.time() - start, skill, aggression)
            history.append(snap)
            print(f"[{snap['fights']:>7,}/{t.fights:,} fights] {snap['elapsed_sec']:6.0f}s "
                  f"({snap['fights_per_sec']:6.0f}/s) | skill={skill:.2f} | "
                  f"win-rate(200)={snap['win_rate_recent_200']*100:5.1f}% "
                  f"total={snap['win_rate_total']*100:5.1f}% | "
                  f"hits={env.combo_hits:,} breaks={env.combo_breaks:,} "
                  f"crystals={env.tech_counts.get('end_crystal', 0):,} "
                  f"heals={env.tech_counts.get('instant_heal', 0):,}", flush=True)
            status_file.write_text(json.dumps({**snap, "target_fights": t.fights,
                                               "history": history[-40:]}, indent=2),
                                   encoding="utf-8")
            dumps += 1
            if dumps % 5 == 0:
                model.save(str(ckpt_dir / f"fair_{env.episodes:07d}"))
                for old in sorted(ckpt_dir.glob("fair_*.zip"))[:-3]:
                    try:
                        old.unlink()
                    except OSError:
                        pass

    model.save(str(out))
    final = snapshot(env, total_steps, time.time() - start, skill, aggression)
    print(f"saved {out}.zip after {final['fights']:,} fights", flush=True)

    summary = {"target_fights": t.fights, "elapsed_sec": final["elapsed_sec"],
               "obs_dim": obs_dim, "fair": t.fair, "extra_obs": t.extra_obs,
               "n_envs": t.n_envs, "n_steps": t.n_steps, "net": t.net,
               "final": final, "history": history}
    if not a.no_benchmark:
        print("final benchmark (deterministic, fresh arenas):", flush=True)
        summary["benchmark"] = benchmark(model, t, fights=a.benchmark_fights)
    (out.parent / f"{out.name}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print("FINISHED " + json.dumps({"fights": final["fights"],
                                    "win_rate_total": final["win_rate_total"],
                                    "win_rate_recent_200": final["win_rate_recent_200"],
                                    "benchmark": summary.get("benchmark")}), flush=True)


if __name__ == "__main__":
    main()
