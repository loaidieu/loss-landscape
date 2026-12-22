# Helpers used by every stage (sourced by scripts/run_all.sh).

PY=${PYTHON:-python3}  # set PYTHON=/path/to/python to use another interpreter

# Print a command, then run it (only print it when DRY_RUN=1).
run () {
  echo "+ $*"
  if [[ ${DRY_RUN:-0} != 1 ]]; then "$@"; fi
}

# Run a script of this project as a module:  py experiments.slices --run ...
py () {
  local module=$1; shift
  run "$PY" -m "scripts.$module" "$@"
}

# Seed 0 has no suffix; seeds 1 and 2 add _seed1 / _seed2 to run folders and result tags.
seed_suffix () {
  if [[ $1 == 0 ]]; then echo ""; else echo "_seed$1"; fi
}
