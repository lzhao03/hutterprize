set -eu
root="$PWD"
source /tmp/hutter-inkling-sink-env.sh
export PYTHONPATH="$root/forks/inkling-output-gate:$PYTHONPATH"
export HUTTER_TURING_GROUPED_LIB="$root/forks/inkling-output-gate/src/kernels/turing/inkling_bookend_moe/hutter_grouped.so"
out="$root/runs/byte_transformer/bpe2048-gate-rms-50mb-dynamics"
cd "$root/forks/inkling-output-gate"
export PYTHONPATH="$out:$out/momentum-gram:$PYTHONPATH"
for arm in fresh; do
 args=()
 if [[ "$arm" == continued ]]; then args+=(--resume-from "$root/runs/byte_transformer/enwik9-raw-bpe2048-output-gate-value-rms-fullgb-1ep-20261210a/epoch-01/latest.pt"); fi
 /usr/bin/python3 -u "$out/momentum-gram-matched/experiment.py" --data "$out/$arm/data" --out "$out/momentum-gram-matched/result" --seed 42 --inkling-attention-residuals --inkling-capped-swiglu --bookend-passes 2 --inkling-loop-message-gates --inkling-attention-sink --untie-bookend --inkling-attention-output-gate --inkling-value-rms --overlap-microbatches --fast-score --score-train "${args[@]}"
done
