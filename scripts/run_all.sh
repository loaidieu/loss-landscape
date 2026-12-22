#!/usr/bin/env bash
# Reproduce every result of the project.
#
#   bash scripts/run_all.sh [stage]            run one stage (default: all)
#   DRY_RUN=1 bash scripts/run_all.sh mnist    only print the commands of a stage
#   PYTHON=/path/to/python bash scripts/run_all.sh ...   use a specific interpreter
#
# Stages (rough CPU times on a laptop):
#   digits       the MLP experiments on the small UCI-digits stand-in            (~5 min)
#   mnist        MNIST MLP: base runs, large-batch budget, seeds, alignment, Hessians (~1 h)
#   transformer  transformer: 3 seeds and every experiment                         (~45 min)
#   final        only the final-report additions (needs the base mnist runs)
#   progress     the progress-report stage (needs the mnist runs)
#   report       only rebuild the seed summary and report material from results/
#   all          digits + mnist + transformer + report
#
# Every command runs from the project root as `python3 -m scripts.<folder>.<script>`;
# the stages themselves are in scripts/stages/.
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE=${1:-all}

source scripts/stages/common.sh              # run, py, seed_suffix
source scripts/stages/mlp.sh                 # mlp_suite
source scripts/stages/mnist_batch_budget.sh  # lb_budget, mnist_budget_train, mnist_budget_analysis
source scripts/stages/mnist_seeds.sh         # mnist_seeds_train, mnist_seed_analysis
source scripts/stages/transformer.sh         # transformer_suite
source scripts/stages/report.sh              # seed_summary, report_assets, progress_stage

case $STAGE in
  digits)
    mlp_suite digits 60 "30 50" 512 ;;
  mnist)
    py train.fetch_mnist
    mlp_suite mnist 30 "15 25" 4096
    mnist_budget_train
    mnist_budget_analysis
    mnist_seeds_train
    mnist_seed_analysis
    seed_summary ;;
  transformer)
    transformer_suite
    seed_summary ;;
  final)
    mnist_seeds_train
    mnist_seed_analysis
    transformer_suite
    seed_summary
    report_assets ;;
  progress)
    progress_stage ;;
  report)
    seed_summary
    report_assets ;;
  all)
    mlp_suite digits 60 "30 50" 512
    py train.fetch_mnist
    mlp_suite mnist 30 "15 25" 4096
    mnist_budget_train
    mnist_budget_analysis
    mnist_seeds_train
    mnist_seed_analysis
    transformer_suite
    seed_summary
    report_assets ;;
  *)
    echo "unknown stage '$STAGE' (use digits, mnist, transformer, final, progress, report or all)" >&2
    exit 1 ;;
esac
