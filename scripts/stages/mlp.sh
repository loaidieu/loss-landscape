# The MLP experiments for one dataset (digits stand-in or MNIST), seed 0.
#   mlp_suite <dataset> <epochs> <lr milestones> <large batch>

mlp_suite () {
  local D=$1 EP=$2 MS=$3 LB=$4
  local R=runs/${D}_mlp

  # five training runs: batch 64 / large batch, with / without weight decay, and a second seed
  py train.mlp --data $D --out ${R}_sb_wd       --batch 64  --wd 5e-4 --epochs $EP --milestones $MS
  py train.mlp --data $D --out ${R}_sb_nowd     --batch 64  --wd 0    --epochs $EP --milestones $MS
  py train.mlp --data $D --out ${R}_lb_wd       --batch $LB --wd 5e-4 --epochs $EP --milestones $MS
  py train.mlp --data $D --out ${R}_lb_nowd     --batch $LB --wd 0    --epochs $EP --milestones $MS
  py train.mlp --data $D --out ${R}_sb_wd_seed1 --batch 64  --wd 5e-4 --epochs $EP --milestones $MS --seed 1

  # E1  1-D interpolation
  py experiments.interpolation --a ${R}_sb_wd@0 --b ${R}_sb_wd --label-a init --label-b final --tag $D/E1_init_to_final
  py experiments.interpolation --a ${R}_sb_wd --b ${R}_lb_wd --label-a "batch 64" --label-b "batch $LB" --tag $D/E1_sb_lb_wd
  py experiments.interpolation --a ${R}_sb_nowd --b ${R}_lb_nowd --label-a "batch 64" --label-b "batch $LB" \
    --tag $D/E1_sb_lb_nowd

  # E2  train / validation slices around checkpoints (epoch 1, 5, mid, final)
  py experiments.slices --run ${R}_sb_wd --ckpts 1 5 $((EP / 2)) $EP --tag $D/E2_slices
  # E2b the same question over 5 independent directions
  py experiments.train_vs_val --run ${R}_sb_wd --ckpts 1 5 $((EP / 2)) $EP --tag $D/E2b_trainval

  # E3  normalization: symmetries (A), the four normalizations (B), plot settings (C)
  py experiments.symmetries     --ref ${R}_sb_wd --tag $D/E3_normalization
  py experiments.normalizations --ref ${R}_sb_wd --tag $D/E3_normalization
  py experiments.plot_settings  --ref ${R}_sb_wd --tag $D/E3_normalization

  # E4  training paths
  py experiments.trajectory --run ${R}_sb_wd   --tag $D/E4_trajectory_sb_wd
  py experiments.trajectory --run ${R}_sb_nowd --tag $D/E4_trajectory_sb_nowd

  # X1  (optional extension) two independently trained models
  py experiments.interpolation --a ${R}_sb_wd --b ${R}_sb_wd_seed1 --label-a "seed 0" --label-b "seed 1" \
    --tag $D/X1_seed0_seed1

  # E5  batch size x weight decay at equal epochs (for MNIST, mnist_batch_budget redoes it at matched loss)
  py experiments.sharpness --runs ${R}_sb_wd ${R}_lb_wd ${R}_sb_nowd ${R}_lb_nowd \
    --labels "bs64 wd" "bs$LB wd" "bs64 no-wd" "bs$LB no-wd" --tag $D/E5_sharpness
}
