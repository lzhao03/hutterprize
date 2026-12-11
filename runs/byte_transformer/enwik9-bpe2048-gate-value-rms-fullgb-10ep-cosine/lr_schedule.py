import math

EPOCHS = 10
UPDATES = 12036
TOTAL = EPOCHS * UPDATES
WARMUP = 50
START = 1e-4
PEAK = 1e-3
FLOOR = 1e-5


def learning_rate(update):
    if not 1 <= update <= TOTAL:
        raise ValueError(f"Global update {update} is outside the run")
    if update <= WARMUP:
        return START + (PEAK - START) * ((update - 1) / (WARMUP - 1))
    phase = (update - WARMUP) / (TOTAL - WARMUP)
    return FLOOR + (PEAK - FLOOR) * (1 + math.cos(math.pi * phase)) / 2
