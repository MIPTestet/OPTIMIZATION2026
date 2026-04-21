#!/bin/bash
# Скрипт для скачивания датасета (Imagenette - подмножество ImageNet) 
# и автоматической генерации датасета атак.

set -e

DATA_URL="https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
DATA_ARCHIVE="imagenette2-320.tgz"
DATA_DIR="imagenette2-320/val"
OUTPUT_FILE="attacks_dataset.pt"

echo "=== Шаг 1: Подготовка датасета (Imagenette) ==="
if [ ! -d "$DATA_DIR" ]; then
    if [ ! -f "$DATA_ARCHIVE" ]; then
        echo "Скачивание датасета Imagenette..."
        curl -L -o "$DATA_ARCHIVE" "$DATA_URL"
    fi
    echo "Распаковка датасета..."
    tar -xzf "$DATA_ARCHIVE"
else
    echo "Датасет уже скачан и распакован."
fi

echo ""
echo "=== Шаг 2: Генерация датасета атак (Frank-Wolfe) ==="
echo "Запуск атаки... Это может занять некоторое время в зависимости от мощности вашей системы."

# Запускаем питоновский скрипт для генерации атак.
# Измените --num_samples, если вам нужно большее количество картинок для черного ящика.
python3 -m white_box.main \
    --data_dir "$DATA_DIR" \
    --num_samples 100 \
    --eps 0.05 \
    --att_lr 0.1 \
    --att_iter 20 \
    --beta1 0.9 \
    --order inf \
    --targeted 1 \
    --batch 1 \
    --output "$OUTPUT_FILE"

echo ""
echo "=== Готово! ==="
echo "Ваш датасет атак сохранен в файл: $OUTPUT_FILE"
