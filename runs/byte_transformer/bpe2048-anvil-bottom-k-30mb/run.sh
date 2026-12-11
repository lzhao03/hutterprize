set -eu
root="$PWD"
source /tmp/hutter-inkling-sink-env.sh
export PYTHONPATH="$root/forks/inkling-output-gate:$PYTHONPATH"
export HUTTER_TURING_GROUPED_LIB="$root/forks/inkling-output-gate/src/kernels/turing/inkling_bookend_moe/hutter_grouped.so"
out="$root/runs/byte_transformer/bpe2048-gate-rms-50mb-dynamics"
cd "$root/forks/inkling-output-gate"
exp="$root/runs/byte_transformer/bpe2048-anvil-bottom-k-30mb"
export PYTHONPATH="$out:$PYTHONPATH"
for k in 0 16 64 128; do
 export TRUNCATE_K="$k"
 /usr/bin/python3 -u "$exp/experiment.py" --data "$exp/slice/data" --out "$exp/k$k" --seed 42 --inkling-attention-residuals --inkling-capped-swiglu --bookend-passes 2 --inkling-loop-message-gates --inkling-attention-sink --untie-bookend --inkling-attention-output-gate --inkling-value-rms --overlap-microbatches --fast-score --score-train
done
