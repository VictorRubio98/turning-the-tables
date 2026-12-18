#!/bin/sh
# Everything of the paper for one dataset: tables, training, evaluation and attack.
#   sh scripts/run_all.sh porto cuda
set -eu
cd "$(dirname "$0")/.."
ds=${1:?usage: run_all.sh geolife|porto [device]}
dev=${2:-cuda}
py=${PYTHON:-python}
m=configs/${ds}_v1_m.json

rl() {      # config, group, then the options of train/rl.py
    cfg=$1; group=$2; shift 2
    for s in 0 1 2 3 4; do
        [ -f "runs/$ds/${group}_s$s/ckpt_400.pt" ] || "$py" train/rl.py --config "$cfg" --name "${group}_s$s" --seed "$s" --device "$dev" "$@"
    done
}

attack() {  # config, name of the run, then the options of attack/run_routemia.py
    cfg=$1; run=$2; shift 2
    "$py" attack/run_routemia.py --config "$cfg" --run "$run" --device "$dev" "$@"
}

# 1. Released tables
for cfg in "$m" configs/${ds}_v1_f2s1_k0.json configs/${ds}_v1_f2s1_k5.json configs/${ds}_v1_f2s1_k10.json; do
    "$py" data/build_m.py --config "$cfg"
    "$py" data/build_turn.py --config "$cfg"
done

# 2. Training
rl "$m" B_fv_m
rl "$m" B_turn_m --turn_reward --turn_head
rl "$m" B_turn_rw_m --turn_reward
for k in 0 5 10; do rl configs/${ds}_v1_f2s1_k$k.json B_turn_f2s1k$k --turn_reward --turn_head; done
for s in 0 1 2 3 4; do
    [ -f "runs/$ds/T_s$s/last.pt" ] || "$py" baseline/train_trips.py --config "$m" --name "T_s$s" --seed "$s" --device "$dev"
done

# 3. Utility, turning behavior and corridors
groups=B_fv_m,B_turn_m,B_turn_rw_m,T:best.pt
"$py" eval/evaluate.py --config "$m" --groups $groups --device "$dev"
"$py" eval/corridors.py --config "$m" --groups $groups --device "$dev"
for k in 0 5 10; do
    cfg=configs/${ds}_v1_f2s1_k$k.json
    "$py" eval/evaluate.py --config "$cfg" --groups B_turn_f2s1k$k --device "$dev"
    "$py" eval/corridors.py --config "$cfg" --corridors_from "$m" --groups B_turn_f2s1k$k --device "$dev"
done

# 4. Membership inference
attack "$m" A
attack "$m" A_turn
attack "$m" A_planted --plant 0.1
for s in 0 1 2 3 4; do
    attack "$m" B_fv_m_s$s --ckpt runs/$ds/B_fv_m_s$s/ckpt_400.pt
    attack "$m" B_turn_m_s$s --ckpt runs/$ds/B_turn_m_s$s/ckpt_400.pt
    attack "$m" T_s$s --ckpt runs/$ds/T_s$s/best.pt
    attack "$m" T_last_s$s --ckpt runs/$ds/T_s$s/last.pt
done
attack configs/${ds}_v1_f2s1_k0.json A_planted --plant 0.1
for k in 0 5 10; do
    cfg=configs/${ds}_v1_f2s1_k$k.json
    attack "$cfg" A
    attack "$cfg" A_turn
    for s in 0 1 2 3 4; do attack "$cfg" B_turn_f2s1k${k}_s$s --ckpt runs/$ds/B_turn_f2s1k${k}_s$s/ckpt_400.pt; done
done
