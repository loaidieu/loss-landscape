# Large-batch training budget (MNIST MLP).
#
# At equal epochs (30), batch 4096 takes 64x fewer steps than batch 64 and stops at a much
# higher training loss, which confounds the E5 comparison. So batch 4096 is retrained with
# longer budgets and the same schedule shape (lr drops at 1/2 and 5/6 of training). The
# matched run is the one whose training loss is closest to the batch-64 run's: 960 epochs
# with weight decay, 384 without (384 was found by log-log interpolation between 240 and 480).

# lb_budget <weight-decay name> <weight decay> <seed> <epoch budgets...>
lb_budget () {
  local W=$1 WD=$2 SEED=$3; shift 3
  for E in "$@"; do
    py train.mlp --data mnist --out runs/mnist_mlp_lb_${W}_e$E$(seed_suffix $SEED) --batch 4096 --wd $WD \
      --epochs $E --milestones $((E / 2)) $((5 * E / 6)) --ckpt-every-epochs $((E / 4)) --seed $SEED
  done
}

mnist_budget_train () {
  lb_budget wd 5e-4 0 60 120 240 480 960
  lb_budget nowd 0 0 60 120 240 384 480 960
}

# E5 / E5b at matched training loss (needs mlp_suite mnist and mnist_budget_train)
mnist_budget_analysis () {
  local R=runs/mnist_mlp
  py experiments.batch_budget \
    --sb ${R}_sb_wd --lb ${R}_lb_wd ${R}_lb_wd_e60 ${R}_lb_wd_e120 ${R}_lb_wd_e240 ${R}_lb_wd_e480 ${R}_lb_wd_e960 \
    --sb ${R}_sb_nowd --lb ${R}_lb_nowd ${R}_lb_nowd_e60 ${R}_lb_nowd_e120 ${R}_lb_nowd_e240 ${R}_lb_nowd_e384 \
    ${R}_lb_nowd_e480 ${R}_lb_nowd_e960 --names wd no-wd --tag mnist/E5b_lb_budget
  py experiments.sharpness --runs ${R}_sb_wd ${R}_lb_wd ${R}_lb_wd_e960 ${R}_sb_nowd ${R}_lb_nowd ${R}_lb_nowd_e384 \
    --labels "bs64 wd" "bs4096 wd, 30 ep" "bs4096 wd, 960 ep" "bs64 no-wd" "bs4096 no-wd, 30 ep" \
    "bs4096 no-wd, 384 ep" --tag mnist/E5_sharpness
  py experiments.interpolation --a ${R}_sb_wd --b ${R}_lb_wd_e960 --label-a "batch 64" \
    --label-b "batch 4096 (960 ep)" --tag mnist/E1_sb_lbmatched_wd
  py experiments.interpolation --a ${R}_sb_nowd --b ${R}_lb_nowd_e384 --label-a "batch 64" \
    --label-b "batch 4096 (384 ep)" --tag mnist/E1_sb_lbmatched_nowd
}
