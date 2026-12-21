# Final-report additions for the MNIST MLP: seeds 1 and 2, the weight-scale check (E1b),
# per-seed repeats of E2b / E3-A / E4, permutation alignment (X2) and Hessians (E6).

# Seeds 1 and 2 of every batch-size setting (the matched budgets were chosen on seed 0).
mnist_seeds_train () {
  local R=runs/mnist_mlp S
  for S in 1 2; do
    if [[ $S == 2 ]]; then  # seed 1 of this run is already trained by mlp_suite
      py train.mlp --data mnist --out ${R}_sb_wd_seed$S --batch 64 --wd 5e-4 --epochs 30 --milestones 15 25 --seed $S
    fi
    py train.mlp --data mnist --out ${R}_sb_nowd_seed$S --batch 64 --wd 0 --epochs 30 --milestones 15 25 --seed $S
    py train.mlp --data mnist --out ${R}_lb_wd_seed$S --batch 4096 --wd 5e-4 --epochs 30 --milestones 15 25 --seed $S
    py train.mlp --data mnist --out ${R}_lb_nowd_seed$S --batch 4096 --wd 0 --epochs 30 --milestones 15 25 --seed $S
    lb_budget wd 5e-4 $S 960
    lb_budget nowd 0 $S 384
  done
}

mnist_seed_analysis () {
  local R=runs/mnist_mlp S

  # E1 / E1b  why training loss keeps falling past the final checkpoint
  py experiments.interpolation --a ${R}_sb_nowd@0 --b ${R}_sb_nowd --label-a init --label-b final \
    --tag mnist/E1_init_to_final_nowd
  py experiments.weight_scale --runs ${R}_sb_wd ${R}_sb_nowd --labels "batch 64, wd" "batch 64, no wd" \
    --tag mnist/E1b_scale

  # E2b, E4, E3-A for seeds 1 and 2
  for S in 1 2; do
    py experiments.train_vs_val --run ${R}_sb_wd_seed$S --ckpts 1 5 15 30 --tag mnist/E2b_trainval_seed$S
    py experiments.trajectory --run ${R}_sb_wd_seed$S --tag mnist/E4_trajectory_sb_wd_seed$S
    py experiments.symmetries --ref ${R}_sb_wd_seed$S --tag mnist/E3_normalization_seed$S
  done

  # X2  permutation alignment between every pair of seeds
  py experiments.seed_alignment --group "wd" ${R}_sb_wd ${R}_sb_wd_seed1 ${R}_sb_wd_seed2 \
    --group "no wd" ${R}_sb_nowd ${R}_sb_nowd_seed1 ${R}_sb_nowd_seed2 --tag mnist/X2_alignment

  # E6  Hessian eigenvalues of every batch-size setting and seed (labels "<setting>|<seed>")
  local refs=() labels=() pair
  for pair in "bs64 wd:sb_wd" "bs4096 wd, 30 ep:lb_wd" "bs4096 wd, 960 ep:lb_wd_e960" "bs64 no-wd:sb_nowd" \
              "bs4096 no-wd, 30 ep:lb_nowd" "bs4096 no-wd, 384 ep:lb_nowd_e384"; do
    for S in 0 1 2; do
      refs+=("${R}_${pair##*:}$(seed_suffix $S)")
      labels+=("${pair%%:*}|$S")
    done
  done
  py experiments.hessian_spectrum --refs "${refs[@]}" --labels "${labels[@]}" --tag mnist/E6_hessian
}
