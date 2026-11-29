# Обучение PvP-нейросетей (`обучение/`)

В этой папке находится скрипт [`train_pvp.py`](train_pvp.py) **только для обучения PvP-нейросетей** Minecraft 1.16.5 (PPO-агенты ближнего/дальнего боя, кристаллы, комбо, бой против толпы и экспорт в PvP Forge-мод).

Скрипт автоматически находит корень репозитория и виртуальное окружение `.venv/bin/python` (если оно создано), проверяет зависимости и передаёт аргументы в соответствующий PvP-тренер.

## Подготовка окружения

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Посмотреть все PvP-режимы

```bash
python3 обучение/train_pvp.py list
```

## Режимы обучения PvP

| Режим | Описание PvP-модели | Базовый скрипт | Модель по умолчанию |
|---|---|---|---|
| `pro` | PRO PvP 1v1 PPO (кристаллы Края, якоря, вагонетки, W-tap, комбо) | `train_pro.py` | `models/pvp_ppo_pro_500k.zip` |
| `multi` | Multi-Opponent PvP 1vN PPO с рельефом (AI Pilot 7, `Box(52)`/`Discrete(30)`) | `train_multi.py` | `models/terrain_finetune/pvp_ppo_terrain_multi_aggressive_pressure_50k.zip` |
| `ranged-bc` | Дообучение стрельбе из лука и арбалета (Behavior Cloning) | `train_ranged_bc.py` | задаётся через `--save` |
| `sim` | Классический локальный симулятор PvP 1v1 (`Box(24)`/`Discrete(22)`) | `train.py --mode sim` | `models/pvp_ppo_latest.zip` |
| `live` | Обучение PvP на живом сервере Minecraft через WebSocket | `train.py --mode live` | `models/pvp_ppo_latest.zip` |
| `export-mod` | Экспорт обученной 52-признаковой PvP-сети в `ppo_policy.bin` для Forge-мода | `forge-mod/tools/export_ppo_weights.py` | `forge-mod/src/main/resources/com/arena/aipilot/ppo_policy.bin` |

## Примеры запуска

```bash
# 1. PRO PvP 1v1 (векторизованная арена с кристаллами и комбо)
python3 обучение/train_pvp.py pro --fights 50000 --n-envs 256 --terrain-mix 0.5

# 2. Multi-Opponent PvP (бой 1 против толпы для клиентского мода AI Pilot 7)
python3 обучение/train_pvp.py multi --fights 10000 --n-envs 128 --load models/pvp_ppo_combo_final.zip

# 3. Дообучение стрельбе из лука и арбалета
python3 обучение/train_pvp.py ranged-bc \
  --model models/pvp_ppo_combo_final.zip \
  --save models/terrain_finetune/pvp_ppo_ranged_bc \
  --epochs 8

# 4. Экспорт весов обученного PvP-актора в клиентский Forge-мод
python3 обучение/train_pvp.py export-mod \
  --model models/terrain_finetune/pvp_ppo_terrain_multi_aggressive_pressure_50k.zip

# 5. Классический симулятор или живой сервер
python3 обучение/train_pvp.py sim --episodes 5000 --n-envs 12
python3 обучение/train_pvp.py live --episodes 500 --ws-url ws://127.0.0.1:8765
```

## Справка по параметрам и проверка команды

```bash
# Показать флаги конкретного PvP-тренера
python3 обучение/train_pvp.py pro --target-help

# Проверить итоговую команду без запуска обучения
python3 обучение/train_pvp.py multi --dry-run --fights 5000 --n-envs 64
```
