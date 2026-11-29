#!/usr/bin/env python3
"""Единый скрипт для обучения PvP-нейросетей проекта igra (Minecraft 1.16.5).

Автоматически определяет корень репозитория и Python-окружение (.venv/bin/python при наличии).

Поддерживаемые режимы обучения PvP:
  list        Показать доступные PvP-нейросети, примеры команд и статус окружения
  pro         PRO PvP 1v1 PPO — кристаллы Края, якоря, TNT-вагонетки, W-tap и комбо (train_pro.py)
  multi       Multi-Opponent PvP 1vN PPO — бой против толпы с рельефом для AI Pilot 7 (train_multi.py)
  ranged-bc   Behavior Cloning стрельбы из лука и арбалета поверх PPO-модели (train_ranged_bc.py)
  sim         Классический локальный симулятор PvP 1v1 (train.py --mode sim)
  live        Обучение на живом сервере Minecraft через WebSocket (train.py --mode live)
  export-mod  Экспорт обученной 52-признаковой PvP-модели в ppo_policy.bin для Forge-мода

Примеры использования:
  python3 обучение/train_pvp.py list
  python3 обучение/train_pvp.py pro --fights 50000 --n-envs 256 --terrain-mix 0.5
  python3 обучение/train_pvp.py multi --fights 10000 --n-envs 128 --load models/pvp_ppo_combo_final.zip
  python3 обучение/train_pvp.py ranged-bc --model models/pvp_ppo_combo_final.zip --save models/terrain_finetune/pvp_ppo_ranged_bc
  python3 обучение/train_pvp.py sim --episodes 5000 --n-envs 12
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class PvPTarget:
    key: str
    title: str
    summary: str
    default_artifact: str
    script: str
    preset_args: tuple[str, ...] = field(default_factory=tuple)
    example: str = ""


PVP_TARGETS: dict[str, PvPTarget] = {
    "pro": PvPTarget(
        key="pro",
        title="PvP PRO 1v1 PPO",
        summary="PRO-мета 1v1: кристаллы Края, respawn-якоря, TNT-вагонетки, обсидиан, W-tap и комбо",
        default_artifact="models/pvp_ppo_pro_500k.zip",
        script="train_pro.py",
        example="--fights 50000 --n-envs 256 --terrain-mix 0.5",
    ),
    "multi": PvPTarget(
        key="multi",
        title="PvP Multi-Opponent PPO (AI Pilot 7)",
        summary="Бой 1 против толпы с рельефом (Box(52) / Discrete(30)) для клиентского Forge-мода",
        default_artifact="models/terrain_finetune/pvp_ppo_terrain_multi_aggressive_pressure_50k.zip",
        script="train_multi.py",
        example="--fights 10000 --n-envs 128 --load models/pvp_ppo_combo_final.zip",
    ),
    "ranged-bc": PvPTarget(
        key="ranged-bc",
        title="PvP Ranged Behavior Cloning (лук / арбалет)",
        summary="Дообучение PvP PPO-актора стрельбе из лука и арбалета на валидных дистанциях",
        default_artifact="models/terrain_finetune/pvp_ppo_ranged_bc.zip",
        script="train_ranged_bc.py",
        example="--model models/pvp_ppo_combo_final.zip --save models/terrain_finetune/pvp_ppo_ranged_bc --epochs 8",
    ),
    "sim": PvPTarget(
        key="sim",
        title="PvP Classic Simulator PPO",
        summary="Классический локальный симулятор PvP 1v1 (Box(24) / Discrete(22), env/sim_env.py)",
        default_artifact="models/pvp_ppo_latest.zip",
        script="train.py",
        preset_args=("--mode", "sim"),
        example="--episodes 5000 --n-envs 12",
    ),
    "live": PvPTarget(
        key="live",
        title="PvP Live Server PPO",
        summary="Обучение PvP-агента на живом сервере Minecraft 1.16.5 через WebSocket (bot/bot.js)",
        default_artifact="models/pvp_ppo_latest.zip",
        script="train.py",
        preset_args=("--mode", "live"),
        example="--episodes 500 --ws-url ws://127.0.0.1:8765",
    ),
    "export-mod": PvPTarget(
        key="export-mod",
        title="Экспорт PvP-весов в Forge-мод",
        summary="Конвертация обученного 52-признакового PvP PPO-актора в бинарный ресурс ppo_policy.bin",
        default_artifact="forge-mod/src/main/resources/com/arena/aipilot/ppo_policy.bin",
        script="forge-mod/tools/export_ppo_weights.py",
        example="--model models/terrain_finetune/pvp_ppo_terrain_multi_aggressive_pressure_50k.zip",
    ),
}


def resolve_python_executable(explicit_python: str | None = None) -> str:
    """Выбирает интерпретатор Python: явный -> .venv проекта -> текущий sys.executable."""
    if explicit_python:
        return explicit_python
    candidates = [
        ROOT_DIR / ".venv" / "bin" / "python",
        ROOT_DIR / ".venv" / "Scripts" / "python.exe",
        ROOT_DIR / "venv" / "bin" / "python",
        ROOT_DIR / "venv" / "Scripts" / "python.exe",
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return sys.executable


def check_ml_dependencies(python_exe: str) -> tuple[bool, str]:
    """Проверяет наличие библиотек обучения PvP (gymnasium, numpy, torch, stable-baselines3)."""
    probe = (
        "import gymnasium, numpy, torch, stable_baselines3; "
        "print(f'torch={torch.__version__}, sb3={stable_baselines3.__version__}, "
        "gymnasium={gymnasium.__version__}')"
    )
    proc = subprocess.run(
        [python_exe, "-c", probe],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return True, proc.stdout.strip()
    err_line = (proc.stderr or proc.stdout).strip().splitlines()[-1:]
    detail = err_line[0] if err_line else "зависимости не найдены"
    return False, detail


def build_command(
    target: PvPTarget,
    extra_args: list[str],
    python_exe: str,
) -> list[str]:
    """Формирует команду запуска выбранного скрипта обучения PvP."""
    script_path = ROOT_DIR / target.script
    if not script_path.is_file():
        raise FileNotFoundError(f"Не найден скрипт обучения PvP: {script_path}")
    # Если пользователь явно передал --mode в extra_args, не дублируем preset_args
    preset = list(target.preset_args)
    if "--mode" in extra_args and "--mode" in preset:
        preset = []
    if "--help" in extra_args or "-h" in extra_args:
        preset = []
    return [python_exe, str(script_path), *preset, *extra_args]


def print_catalog(python_exe: str) -> None:
    ok, info = check_ml_dependencies(python_exe)
    status = f"готово ({info})" if ok else f"требуется установка зависимостей ({info})"
    print("Доступные режимы обучения PvP-нейросетей (проект igra):\n")
    for key, target in PVP_TARGETS.items():
        print(f"  {key:<12} — {target.title}")
        print(f"               {target.summary}")
        print(f"               Выход по умолчанию: {target.default_artifact}")
        if target.example:
            print(f"               Пример: python3 обучение/train_pvp.py {key} {target.example}")
        print()
    print(f"Корень проекта : {ROOT_DIR}")
    print(f"Python         : {python_exe}")
    print(f"Статус ML-среды: {status}")
    if not ok:
        print(
            "\nПодсказка: создайте виртуальное окружение и установите зависимости:\n"
            "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
        )


def build_parser() -> argparse.ArgumentParser:
    target_lines = "\n".join(
        f"  {k:<12} {t.summary}" for k, t in PVP_TARGETS.items()
    )
    parser = argparse.ArgumentParser(
        prog="обучение/train_pvp.py",
        description="Скрипт для обучения PvP-нейросетей Minecraft 1.16.5 (PPO / Behavior Cloning).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Режимы PvP-обучения:\n"
            "  list         Показать список всех PvP-режимов, примеры команд и статус окружения\n"
            f"{target_lines}\n\n"
            "Справка по параметрам конкретного режима:\n"
            "  python3 обучение/train_pvp.py pro --target-help\n"
            "  python3 обучение/train_pvp.py multi --target-help"
        ),
    )
    parser.add_argument(
        "mode",
        nargs="?",
        default="pro",
        choices=["list", *PVP_TARGETS.keys()],
        help="Режим обучения PvP (по умолчанию: pro)",
    )
    parser.add_argument(
        "--python",
        dest="python_exe",
        default=None,
        help="Путь к интерпретатору Python (по умолчанию .venv/bin/python или текущий Python)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Только вывести итоговую команду запуска без старта обучения",
    )
    parser.add_argument(
        "--target-help",
        action="store_true",
        help="Показать встроенную справку (--help) выбранного PvP-скрипта",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not raw_args:
        parser.print_help()
        return 0

    known, passthrough = parser.parse_known_args(raw_args)
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]

    python_exe = resolve_python_executable(known.python_exe)

    if known.mode == "list":
        print_catalog(python_exe)
        return 0

    target = PVP_TARGETS[known.mode]
    if known.target_help and "--help" not in passthrough and "-h" not in passthrough:
        passthrough = ["--help", *passthrough]

    cmd = build_command(target, passthrough, python_exe)

    if known.dry_run:
        print("Команда запуска:", " ".join(cmd))
        return 0

    is_help_only = "--help" in passthrough or "-h" in passthrough
    ok, info = check_ml_dependencies(python_exe)
    if not ok and not is_help_only:
        print(
            f"[Ошибка окружения] В интерпретаторе '{python_exe}' отсутствуют ML-библиотеки ({info}).\n"
            "Установите зависимости перед запуском обучения PvP:\n"
            "  python3 -m venv .venv\n"
            "  .venv/bin/pip install -r requirements.txt\n"
            "После этого повторите команду.",
            file=sys.stderr,
        )
        return 1

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{ROOT_DIR}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(ROOT_DIR)
    )

    print(f"=== Запуск обучения PvP: {target.title} ({target.key}) ===", flush=True)
    print(f"Рабочая папка: {ROOT_DIR}", flush=True)
    print(f"Команда      : {' '.join(cmd)}\n", flush=True)

    completed = subprocess.run(cmd, cwd=ROOT_DIR, env=env, check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
