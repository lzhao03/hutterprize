# Per-matrix update-norm control

This fresh 50 MB experiment reuses the baseline seed, minibatches, learning-rate schedule and evaluation windows. At each optimizer step it computes both candidate updates from the same live weights and blended momentum. The reference uses the baseline FP16 ANVIL II polynomial with its own lane statistics. The alternative uses the symmetric inverse square root of the bias-corrected running left Gram matrix, beta 0.95 and ridge 1e-10, with its own lane statistics.

Each candidate runs the original parameter-update kernel on temporary copies, including lane equalization, shape scaling, learning rate, cautious weight decay and FP32 rounding. The experiment scales each matrix's running-Gram weight change to the corresponding reference Frobenius norm. A zero target keeps the weight fixed. If FP32 rounding would violate the relative tolerance of 1e-5, the experiment uses the reference candidate for that matrix and counts the fallback. Model updates are verified each step.

In result/norms.jsonl each named matrix has five values in order: reference Frobenius norm, running-Gram norm before matching, relative norm error after matching, dot product of applied and reference deltas divided by the reference squared norm (cosine to within matching precision; zero when the reference is zero), and fallback indicator. The weighted mean of the fourth column, weighted by squared reference norm, gives the analogous whole-model directional agreement.

The reference runs on the matched model's current trajectory. Target norms may differ from a separately trained baseline after the models diverge. Use norms.jsonl for matrix diagnostics and probes.jsonl, steps.jsonl, and progress.json for loss metrics.
