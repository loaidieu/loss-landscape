# Everything for the transformer: 3 seeds (about 2.5 minutes of training each), then the
# experiments on seed 0 and the per-seed repeats on seeds 1 and 2.

transformer_suite () {
  local T=runs/tfm_L2_d64 S

  py train.transformer --out $T --steps 3000
  for S in 1 2; do py train.transformer --out $T$(seed_suffix $S) --steps 3000 --seed $S; done

  # E1  1-D interpolation
  py experiments.interpolation --a $T@0 --b $T --label-a init --label-b final --tag transformer/E1_init_to_final
  py experiments.interpolation --a $T@500 --b $T --label-a "step 500" --label-b final \
    --tag transformer/E1_500_to_final
  # E2 / E2b  train vs validation
  py experiments.slices --run $T --ckpts 250 1000 3000 --tag transformer/E2_slices
  py experiments.train_vs_val --run $T --ckpts 250 1000 3000 --tag transformer/E2b_trainval
  # E3  normalization
  py experiments.symmetries     --ref $T --tag transformer/E3_normalization --k 4 --n1 13
  py experiments.normalizations --ref $T --tag transformer/E3_normalization
  py experiments.plot_settings  --ref $T --tag transformer/E3_normalization
  # E4  training path
  py experiments.trajectory --run $T --tag transformer/E4_trajectory

  # seeds 1 and 2
  for S in 1 2; do
    py experiments.train_vs_val --run $T$(seed_suffix $S) --ckpts 250 1000 3000 \
      --tag transformer/E2b_trainval$(seed_suffix $S)
    py experiments.trajectory --run $T$(seed_suffix $S) --tag transformer/E4_trajectory$(seed_suffix $S)
    py experiments.symmetries --ref $T$(seed_suffix $S) --tag transformer/E3_normalization$(seed_suffix $S) \
      --k 4 --n1 13
  done

  # E6  Hessian eigenvalues at three checkpoints, one result file per seed
  for S in 0 1 2; do
    local TS=$T$(seed_suffix $S)
    py experiments.hessian_spectrum --refs $TS@250 $TS@1000 $TS@3000 \
      --labels "step 250|$S" "step 1000|$S" "step 3000|$S" --tag transformer/E6_hessian_seed$S
  done
}
