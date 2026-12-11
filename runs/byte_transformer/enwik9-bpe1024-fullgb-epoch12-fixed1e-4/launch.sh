set -eu
run_dir="$(cd "$(dirname "$0")" && pwd)"
cd "$run_dir/../../.."
source /tmp/hutter-inkling-sink-env.sh
export PYTHONPATH="$PWD/forks/pre-output-gate:$PYTHONPATH"
export HUTTER_TURING_GROUPED_LIB="$PWD/forks/pre-output-gate/src/kernels/turing/inkling_bookend_moe/hutter_grouped.so"
exec /usr/bin/python3 -u "$run_dir/run-epoch.py"
