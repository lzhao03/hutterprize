"""Bounded lookahead for shuffled compact PPMd/match windows on a CUDA training worker."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from types import TracebackType

import numpy as np
import torch

from .loop_classical_features import LoopClassicalFeatures


@dataclass
class _Slot:
    host_prior: torch.Tensor
    host_match: torch.Tensor
    gpu_prior: torch.Tensor
    gpu_match: torch.Tensor


class PrefetchWaitTrace:
    """Benchmark-only markers on the consumer and copy streams; resolve after the final sync."""

    def start(self, batches: int, consumer: torch.cuda.Stream) -> None:
        self.origin = torch.cuda.Event(enable_timing=True)
        def events() -> list[torch.cuda.Event]:
            result = [torch.cuda.Event(enable_timing=True) for _ in range(batches)]
            # CUDA creates an event on its first record; pay that overhead before the hot loop.
            for event in result:
                event.record(consumer)
            return result
        self.request, self.wait_enter, self.wait_exit = events(), events(), events()
        self.copy_start, self.copy_done = events(), events()
        self.host_ms = [0.] * batches
        self.origin.record(consumer)

    def wait(self, batch: int, future: Future[torch.cuda.Event],
             consumer: torch.cuda.Stream) -> torch.cuda.Event:
        self.request[batch].record(consumer)
        start = perf_counter()
        copied = future.result()
        self.host_ms[batch] = (perf_counter() - start) * 1000
        self.wait_enter[batch].record(consumer)
        consumer.wait_event(copied)
        self.wait_exit[batch].record(consumer)
        return copied

    def measurements(self, update_ends: list[torch.cuda.Event] | None = None) -> list[dict[str, float]]:
        if update_ends is not None and len(update_ends) != len(self.host_ms):
            raise ValueError("Expected one update-end marker per traced batch")
        result = []
        for i, host in enumerate(self.host_ms):
            # A common origin gives signed ordering even for independent streams.
            request, enter, exit_, start, done = (
                self.origin.elapsed_time(markers[i]) for markers in
                (self.request, self.wait_enter, self.wait_exit, self.copy_start, self.copy_done)
            )
            row = dict(host_future_ms=host, consumer_submit_gap_ms=enter-request,
                       consumer_wait_gate_ms=exit_-enter, consumer_total_gate_ms=exit_-request,
                       copy_late_at_request_ms=max(0., done-request), copy_late_at_wait_ms=max(0., done-enter),
                       copy_ready_lead_ms=request-done, dma_ms=done-start)
            if update_ends is not None:
                prev = self.origin.elapsed_time(update_ends[i-1]) if i else request
                row["copy_late_after_prev_update_ms"] = max(0., done-prev) if i else 0.
                row["prev_update_to_request_ms"] = request-prev if i else 0.
            result.append(row)
        return result


class PrefetchedLoopBatches:
    """Yield device indices and decoded features on the consumer's current CUDA stream."""

    def __init__(self, features: LoopClassicalFeatures, order: np.ndarray, batch_size: int, context: int,
                 device: torch.device, depth: int = 4, wait_trace: PrefetchWaitTrace | None = None) -> None:
        order = np.asarray(order)
        self.device = torch.device(device)
        if self.device.type != "cuda" or min(batch_size, context, depth) <= 0:
            raise ValueError("Feature prefetch requires CUDA and positive batch size, context and depth")
        if order.ndim != 1 or not order.size or not np.issubdtype(order.dtype, np.integer):
            raise ValueError("Expected a nonempty one-dimensional array of integer window IDs")
        if order.min() < 0 or order.max() > (len(features.prior) - 1) // context:
            raise ValueError("Window outside the cached raw slice")
        self.features, self.order = features, order.astype(np.int64, copy=False)
        self.batch_size, self.context = batch_size, context
        self.batches = (len(order) + batch_size - 1) // batch_size
        self.depth = min(depth, self.batches)
        self.wait_trace = wait_trace

    def __enter__(self) -> Iterator[tuple[torch.Tensor, dict[str, torch.Tensor]]]:
        self.ids = torch.from_numpy(self.order).to(self.device)
        self.positions = torch.arange(self.context, device=self.device)
        self.features.byte_lookup = self.features.byte_lookup.to(self.device)
        self.stream = torch.cuda.Stream(device=self.device)
        self.slots: list[_Slot] = []
        for _ in range(self.depth):
            shape = (self.batch_size, self.context)
            hp = torch.empty((*shape, self.features.prior.shape[-1]), dtype=torch.float16, pin_memory=True)
            hm = torch.empty((*shape, 2), dtype=torch.uint8, pin_memory=True)
            self.slots.append(_Slot(hp, hm, torch.empty_like(hp, device=self.device),
                                    torch.empty_like(hm, device=self.device)))
        consumer = torch.cuda.current_stream(self.device)
        if self.wait_trace is not None:
            self.wait_trace.start(self.batches, consumer)
        self.stream.wait_stream(consumer)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="loop-feature-prefetch")
        self.pending = [self.pool.submit(self._copy, i, None, None) for i in range(self.depth)]
        self.iterator = self._iterate()
        return self.iterator

    def _copy(self, batch: int, prior_copy: torch.cuda.Event | None,
              prior_read: torch.cuda.Event | None) -> torch.cuda.Event:
        slot = self.slots[batch % self.depth]
        lo = batch * self.batch_size
        ids = self.order[lo:lo + self.batch_size]
        if prior_copy is not None:
            # A CPU writer may reuse pinned memory only after its prior DMA finishes.
            prior_copy.synchronize()
        hp, hm = slot.host_prior.numpy(), slot.host_match.numpy()
        for j, row in enumerate(ids):
            start = int(row) * self.context
            n = min(self.context, len(self.features.prior) - start)
            hp[j, :n] = self.features.prior[start:start + n]
            hm[j, :n] = self.features.match[start:start + n]
            if n < self.context:
                hp[j, n:] = 0
                hm[j, n:] = 0

        with torch.cuda.stream(self.stream):
            if prior_read is not None:
                # The previous decode must finish reading this slot before rewriting it.
                self.stream.wait_event(prior_read)
            if self.wait_trace is not None:
                self.wait_trace.copy_start[batch].record(self.stream)
            slot.gpu_prior[:len(ids)].copy_(slot.host_prior[:len(ids)], non_blocking=True)
            slot.gpu_match[:len(ids)].copy_(slot.host_match[:len(ids)], non_blocking=True)
            return self.stream.record_event(None if self.wait_trace is None else self.wait_trace.copy_done[batch])

    def _iterate(self) -> Generator[tuple[torch.Tensor, dict[str, torch.Tensor]], None, None]:
        last_row, tail = divmod(len(self.features.prior), self.context)
        for batch in range(self.batches):
            i = batch % self.depth
            slot = self.slots[i]
            consumer = torch.cuda.current_stream(self.device)
            if self.wait_trace is None:
                copied = self.pending[i].result()
                consumer.wait_event(copied)
            else:
                copied = self.wait_trace.wait(batch, self.pending[i], consumer)
            # Allow a caller to consume on a stream different from the allocating stream.
            slot.gpu_prior.record_stream(consumer)
            slot.gpu_match.record_stream(consumer)
            lo = batch * self.batch_size
            ids = self.ids[lo:lo + self.batch_size]
            padding = None
            if tail and last_row in self.order[lo:lo + len(ids)]:
                padding = (ids[:, None] == last_row) & (self.positions[None, :] >= tail)
            kwargs = self.features.decode(slot.gpu_prior[:len(ids)], slot.gpu_match[:len(ids)], padding)
            if batch + self.depth < self.batches:
                self.pending[i] = self.pool.submit(self._copy, batch + self.depth, copied, consumer.record_event())
            yield ids, kwargs

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self.iterator.close()
        self.pool.shutdown(wait=True)
        try:
            for task in self.pending:
                # Surface worker failures even if the caller stopped iteration early.
                task.result()
        finally:
            self.stream.synchronize()
            self.slots.clear()
