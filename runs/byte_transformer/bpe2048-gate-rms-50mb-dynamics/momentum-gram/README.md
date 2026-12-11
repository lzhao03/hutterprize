# Running momentum Gram experiment

Fresh BPE-2048 model on raw enwik9 bytes [0, 50,000,000), with the seed, shuffle, architecture, batch, training horizon, 50-update warmup, and 0.001 peak learning rate used by the sibling fresh run.

For every trainable weight matrix, the existing ANVIL kernel forms the matrix M by blending the current gradient with the scheduled fast and slow momentum terms. The experimental optimizer stores a separate FP32 left Gram EMA per matrix. At successful update t it accumulates 0.95 S + 0.05 M Mᵀ. It divides by 1 − 0.95ᵗ for bias correction and adds a ridge of 1e−10 before applying the inverse square root to M. An eigendecomposition computes the symmetric inverse square root, with negative roundoff eigenvalues of the Gram matrix clamped to zero. The optimizer then applies the usual lane equalization, parameter-shape scaling, and cautious decay.

The left Gram orientation is used for every shape. In the baseline the smaller of the two instantaneous Gram matrices suffices for the polar transform. With an EMA, swapping sides generally gives a different update. The reference implementation recomputes the eigendecomposition each step. Wall time includes matched diagnostic logging.

The baseline uses a polynomial spectral map. This comparison measures the combined optimizer change on one seed. The two optimizers can produce different update norms at the same nominal learning rate.

Run run.sh from the project root using the original experiment environment. The probes and fixed training score follow the sibling fresh run. compare.py reads both sets of finished scores.
