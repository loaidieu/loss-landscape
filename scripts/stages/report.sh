# Summaries and report material, built only from saved results (no training).

seed_summary () {
  py report.summarize_seeds   # results/seeds/summary.txt
}

report_assets () {
  py report.report_assets     # report/figures, report/generated
}

# The progress-report stage: what changed after the first MNIST run, plus the progress
# report's own figures (progress_report/figures; that report is a submitted snapshot).
progress_stage () {
  local R=runs/mnist_mlp
  py experiments.train_vs_val --run ${R}_sb_wd --ckpts 1 5 15 30 --tag mnist/E2b_trainval
  py experiments.symmetries --ref ${R}_sb_wd --tag mnist/E3_normalization
  mnist_budget_analysis
  py experiments.interpolation --a ${R}_sb_wd --b ${R}_sb_wd_seed1 --label-a "seed 0" --label-b "seed 1" \
    --tag mnist/X1_seed0_seed1
  report_assets
  py report.progress_figures
}
