#!/usr/bin/env bash
# Reproduce every result. Usage:  bash scripts/run_all.sh [digits|mnist|transformer|progress|report|all]
# All seeds are fixed in the scripts' defaults / arguments below.
set -euo pipefail
cd "$(dirname "$0")"
STAGE=${1:-all}

mlp_suite () {  # $1 = dataset (digits | mnist), $2 = epochs, $3 = milestones, $4 = large batch
  D=$1; EP=$2; MS=$3; LB=$4; R=../runs/${D}_mlp
  python3 train_mlp.py --data $D --out ${R}_sb_wd       --batch 64  --wd 5e-4 --epochs $EP --milestones $MS
  python3 train_mlp.py --data $D --out ${R}_sb_nowd     --batch 64  --wd 0    --epochs $EP --milestones $MS
  python3 train_mlp.py --data $D --out ${R}_lb_wd       --batch $LB --wd 5e-4 --epochs $EP --milestones $MS
  python3 train_mlp.py --data $D --out ${R}_lb_nowd     --batch $LB --wd 0    --epochs $EP --milestones $MS
  python3 train_mlp.py --data $D --out ${R}_sb_wd_seed1 --batch 64  --wd 5e-4 --epochs $EP --milestones $MS --seed 1
  # E1 interpolation
  python3 exp_interpolation.py --a ${R}_sb_wd@0 --b ${R}_sb_wd --label-a init --label-b final --tag $D/E1_init_to_final
  python3 exp_interpolation.py --a ${R}_sb_wd --b ${R}_lb_wd --label-a "batch 64" --label-b "batch $LB" --tag $D/E1_sb_lb_wd
  python3 exp_interpolation.py --a ${R}_sb_nowd --b ${R}_lb_nowd --label-a "batch 64" --label-b "batch $LB" --tag $D/E1_sb_lb_nowd
  # E2 train / val slices around checkpoints (epoch 1, 5, mid, final)
  python3 exp_slices.py --run ${R}_sb_wd --ckpts 1 5 $((EP / 2)) $EP --tag $D/E2_slices
  # E3 normalization & plotting scale
  python3 exp_normalization.py --ref ${R}_sb_wd --tag $D/E3_normalization
  # E4 trajectories
  python3 exp_trajectory.py --run ${R}_sb_wd   --tag $D/E4_trajectory_sb_wd
  python3 exp_trajectory.py --run ${R}_sb_nowd --tag $D/E4_trajectory_sb_nowd
  # E2b train vs val over 5 independent directions (mean +- sd)
  python3 exp_trainval.py --run ${R}_sb_wd --ckpts 1 5 $((EP / 2)) $EP --tag $D/E2b_trainval
  # X1 (optional extension) independently trained models: seed 0 vs seed 1
  python3 exp_interpolation.py --a ${R}_sb_wd --b ${R}_sb_wd_seed1 --label-a "seed 0" --label-b "seed 1" \
    --tag $D/X1_seed0_seed1
  # E5 batch size x weight decay sharpness (paper Fig. 2 vs Fig. 3)
  python3 exp_sharpness.py --runs ${R}_sb_wd ${R}_lb_wd ${R}_sb_nowd ${R}_lb_nowd \
    --labels "bs64 wd" "bs$LB wd" "bs64 no-wd" "bs$LB no-wd" --tag $D/E5_sharpness
}

if [[ $STAGE == digits || $STAGE == all ]]; then mlp_suite digits 60 "30 50" 512; fi
if [[ $STAGE == mnist || $STAGE == all ]]; then
  python3 fetch_mnist.py
  mlp_suite mnist 30 "15 25" 4096
fi
if [[ $STAGE == transformer || $STAGE == all ]]; then
  T=../runs/tfm_L2_d64
  python3 train_transformer.py --out $T --steps 3000
  python3 exp_interpolation.py --a $T@0 --b $T --label-a init --label-b final --tag transformer/E1_init_to_final
  python3 exp_interpolation.py --a $T@500 --b $T --label-a "step 500" --label-b final --tag transformer/E1_500_to_final
  python3 exp_slices.py --run $T --ckpts 250 1000 3000 --n 17 --tag transformer/E2_slices
  python3 exp_normalization.py --ref $T --tag transformer/E3_normalization --k 4 --n1 13 --n2 17
  python3 exp_trajectory.py --run $T --tag transformer/E4_trajectory --n 17
  python3 exp_trainval.py --run $T --ckpts 250 1000 3000 --tag transformer/E2b_trainval
fi
# Progress-report stage: only what is new or was affected by the curvature-step fix
# (needs the MNIST runs from `run_all.sh mnist`; about 10 minutes on a laptop CPU).
if [[ $STAGE == progress ]]; then
  R=../runs/mnist_mlp
  python3 exp_trainval.py --run ${R}_sb_wd --ckpts 1 5 15 30 --tag mnist/E2b_trainval
  python3 exp_normalization.py --ref ${R}_sb_wd --tag mnist/E3_normalization --parts A
  python3 exp_sharpness.py --runs ${R}_sb_wd ${R}_lb_wd ${R}_sb_nowd ${R}_lb_nowd \
    --labels "bs64 wd" "bs4096 wd" "bs64 no-wd" "bs4096 no-wd" --tag mnist/E5_sharpness
  python3 exp_interpolation.py --a ${R}_sb_wd --b ${R}_sb_wd_seed1 --label-a "seed 0" --label-b "seed 1" \
    --tag mnist/X1_seed0_seed1
fi
if [[ $STAGE == progress || $STAGE == report || $STAGE == all ]]; then
  python3 make_report_assets.py
fi
