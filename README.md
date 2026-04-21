# OPTIMIZATION2026 — Experiments branch

Экспериментальное исследование переносимости состязательных атак Frank-Wolfe.

> **Гипотеза**: если сначала сгенерировать атаку на белом ящике (ResNet-50, FW),
> а затем подать зашумлённое изображение как начальную точку для черноящичного
> FW-алгоритма на другой модели, то черноящичная атака сойдётся за меньшее
> число итераций, чем при старте с чистого изображения.

## Структура репозитория

```
OPTIMIZATION2026/
├── white_box/                       # White-box FW attack (PyTorch порт)
│   ├── fw_attack.py                 # 1:1 порт FW.py из AAAI'20
│   ├── main.py                      # standalone WB CLI
│   └── generate_attacks.sh          # скрипт генерации WB-атак
├── black_box/                       # Black-box FW attack + pipeline
│   ├── common/
│   │   ├── config.py                # YAML конфиг (dataclasses)
│   │   ├── cli.py                   # argparse, logging
│   │   ├── fw_black.py              # FrankWolfeBlackBoxAttack
│   │   ├── fw_white.py              # WB FW (для hybrid stage)
│   │   ├── models.py                # NormalizedModel + backends
│   │   ├── pipeline.py              # фильтрация, label remap
│   │   ├── metrics.py               # IterationTracker
│   │   └── runner.py                # BB eval loop + JSONL logging
│   ├── baseline/main.py             # standalone baseline pipeline
│   ├── hybrid/main.py               # standalone hybrid pipeline
│   └── eval/plot.py                 # визуализация результатов
├── scripts/                         # скрипты экспериментов
│   └── run_loss_vs_iter.py          # Loss vs Iteration эксперимент
├── configs/                         # YAML конфиги экспериментов
│   ├── experiment_inception.yaml    # target = Inception v3
│   ├── experiment_vit.yaml          # target = ViT (HuggingFace)
│   └── smoke_experiment.yaml        # быстрый smoke test
├── data.py                          # загрузчик Imagenette (shared)
└── requirements.txt
```

## Быстрый старт

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
# Для эксперимента с ViT:
pip install transformers
```

### 2. Скачивание датасета

```bash
# Автоматически при первом запуске, или вручную:
curl -L -o imagenette2-320.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
tar -xzf imagenette2-320.tgz
```

### 3. Запуск эксперимента

```bash
# Smoke test (~1-3 мин на GPU):
python3 scripts/run_loss_vs_iter.py --config configs/smoke_experiment.yaml

# Полный эксперимент — target Inception v3:
python3 scripts/run_loss_vs_iter.py --config configs/experiment_inception.yaml

# Полный эксперимент — target ViT:
python3 scripts/run_loss_vs_iter.py --config configs/experiment_vit.yaml
```

Каждый запуск сохраняет в `results_dir` из конфига:
- `baseline.pt` — результаты cold-start BB (включая `loss_per_iter[N, T]`)
- `hybrid.pt` — результаты WB warm-start → BB
- `loss_curves.pt` — усреднённые по датасету кривые loss для обоих pipeline

### 4. Визуализация (опционально)

```bash
python3 -m black_box.eval.plot --config configs/experiment_inception.yaml
```

## Эксперимент: Loss vs Iteration

**Что делает скрипт `run_loss_vs_iter.py`:**

1. Загружает surrogate-модель (ResNet-50) и target-модель (Inception v3 или ViT)
2. Загружает Imagenette, фильтрует по обеим моделям (fair comparison)
3. Генерирует целевые классы для направленной (targeted) атаки
4. **Baseline**: FW Black-Box с чистого изображения на target-модели
5. **Hybrid**: FW White-Box на surrogate → зашумлённое изображение → FW Black-Box на target
6. Сохраняет `loss_per_iter[N, T]` для каждого pipeline — loss на каждой итерации для каждого семпла

**Ключевая метрика**: средний loss (cross-entropy) по всем изображениям на каждой итерации BB-алгоритма. Если hybrid-кривая ниже baseline на ранних итерациях — гипотеза подтверждается.

## Конфигурация

Все параметры задаются через YAML-конфиг. Можно переопределять через `--set`:

```bash
python3 scripts/run_loss_vs_iter.py --config configs/experiment_inception.yaml \
    --set runtime.num_samples=10 \
    --set attack.att_iter=500
```

| Секция | Описание |
|--------|----------|
| `paths` | `data_dir`, `results_dir` |
| `runtime` | `seed`, `num_samples`, `log_every` |
| `attack` | BB FW: `eps`, `order`, `targeted`, `att_iter`, `att_lr`, `grad_est_batch_size`, `delta`, `q_limit`, `beta1` |
| `white_box` | WB FW (hybrid): `eps`, `iter`, `lr`, `beta1`, `batch` |
| `target_model` | `backend` (torchvision/transformers), `name` |
| `surrogate_model` | `backend`, `name` |

## Алгоритм

Порт статьи AAAI'20: *"A Frank-Wolfe Framework for Efficient and Effective Adversarial Attacks"*
(Chen, Zhou, Yi, Gu — [arXiv:1811.10828](https://arxiv.org/abs/1811.10828)).

**BB gradient estimator** (antithetic Gaussian):
`q = (1/b) Σᵢ [f(x + δuᵢ) − f(x − δuᵢ)] / (2δ) · uᵢ`, `uᵢ ~ N(0, I)`.

**FW step**: `m_t ← β m_{t-1} + (1-β) q_t` → normalize → FW vertex → step + clamp.
