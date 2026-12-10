"""Group the FP16 spectral products of same-width ANVIL II matrices on SM75."""

import ctypes
import os
from collections.abc import Sequence

import torch

from experiments.byte_transformer.anvil2 import MAPS, _equalize_lanes, _normalize_spectral_fp16


class BatchedSpectralUpdate:
    width = 256
    max_shapes = 8

    def __init__(self, launch):
        self.launch = launch
        self.normalize = torch.compile(_normalize_spectral_fp16, fullgraph=True, dynamic=False)
        self.equalize = torch.compile(_equalize_lanes, fullgraph=True, dynamic=False)

    @classmethod
    def from_library(cls, device: torch.device):
        if not os.environ.get("HUTTER_TURING_GROUPED_LIB") or torch.cuda.get_device_capability(device) != (7, 5):
            return None
        from .turing_moe import _load_grouped_library

        try:
            launch = getattr(_load_grouped_library(), "hutter_batch_anvil", None)
        except OSError:
            return None
        if launch is None:
            return None
        launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]
        launch.restype = ctypes.c_int
        return cls(launch)

    @classmethod
    def supports(cls, matrices: torch.Tensor) -> bool:
        rows, cols = matrices.shape[-2:]
        return (min(rows, cols) == cls.width and max(rows, cols) % 8 == 0
                and matrices.size(0) * cls.max_shapes <= 65535)

    def _matmul(self, inputs, outputs, squares, *, gram, beta=0.0):
        banks = len(inputs)
        pointers = ctypes.c_void_p * banks
        sizes = ctypes.c_int * banks
        status = self.launch(pointers(*(x.data_ptr() for x in inputs)),
                             pointers(*(x.data_ptr() for x in outputs)),
                             sizes(*(x.size(0) for x in inputs)), sizes(*(x.size(2) for x in inputs)),
                             squares.data_ptr(), banks, int(gram), beta,
                             torch.cuda.current_stream(squares.device).cuda_stream)
        if status:
            raise RuntimeError(f"SM75 ANVIL II spectral product failed with status {status}")

    def __call__(self, matrices: Sequence[torch.Tensor], lanes: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        directions = []
        for start in range(0, len(matrices), self.max_shapes):
            end = start + self.max_shapes
            groups = matrices[start:end]
            transposed = [x.size(1) > x.size(2) for x in groups]
            inputs = [self.normalize(x.mT if flip else x) for x, flip in zip(groups, transposed, strict=True)]
            outputs = [torch.empty_like(x) for x in inputs]
            gram = inputs[0].new_empty((sum(x.size(0) for x in inputs), self.width, self.width))
            for a, b, c in MAPS:
                self._matmul(inputs, inputs, gram, gram=True)
                polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                self._matmul(inputs, outputs, polynomial, gram=False, beta=a)
                inputs, outputs = outputs, inputs
            directions.extend(self.equalize(x.mT if flip else x, lane, True)
                              for x, lane, flip in zip(inputs, lanes[start:end], transposed, strict=True))
        return directions
