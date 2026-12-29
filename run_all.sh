#!/bin/bash
# The whole chain after the download. Trains one network for every left-out monsoon, two at a time.
set -e
python3 pack.py && python3 features.py && python3 consistency.py && python3 rain_check.py
python3 low_cloud.py && python3 low_cloud_pairs.py && python3 low_cloud.py --planner
for pair in "2021 2025" "2024 2026" "2022 2020"; do
  set -- $pair
  python3 train.py --leave $1 --threads 2 --epochs 4 > work/train_$1.log 2>&1 &
  python3 train.py --leave $2 --threads 2 --epochs 4 > work/train_$2.log 2>&1 &
  wait
done
python3 train.py --leave 2021 --threads 2 --epochs 4 --no-look --name _nolook > work/train_2021_nolook.log 2>&1 &
python3 train.py --leave 2025 --threads 2 --epochs 4 --no-look --name _nolook > work/train_2025_nolook.log 2>&1 &
wait
for y in 2020 2021 2022 2024 2025 2026; do python3 baselines.py $y; python3 evaluate.py $y; done
python3 summarize.py && python3 skill.py && python3 booking.py && python3 stress.py && python3 ablation.py
python3 make_figures.py && python3 make_diagram.py && python3 export_replay.py && python3 make_demo.py
