"""Maps read back from the graphics card while the program goes on.

A copy from the card into an ordinary array may be *asked for* without waiting (``is_blocking=False``), but the
driver decides whether the call returns at once: OpenCL does not promise it. NVIDIA's driver kept the caller in the
call until every kernel queued before the copy had run (measured on an RTX 3070 Ti: 385 of the 994 s in which Make
mesh follows the camera, VALIDATION.md "Where Make mesh spends its time"), so the depth begun one frame ahead ran
while the program stood still. A copy into memory the driver itself allocated (``ALLOC_HOST_PTR``, mapped) is one the
card can write by itself. :class:`HostStage` is that memory, as ``ohs.track.volume_gpu``'s ray cast already uses it.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


class HostStage:
    """One map (``shape``, ``dtype``) in memory of the driver's, for copies back from ``queue``.

    :meth:`start` queues the copy and returns its event; once that is done, :meth:`take` gives the map as an array of
    the caller's own. One copy at a time: the next :meth:`start` writes over the last one.
    """

    def __init__(self, dev: Any, queue: Any, shape: tuple[int, ...], dtype: Any = np.float32) -> None:
        cl = dev.cl
        self.cl, self.queue = cl, queue
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        self._buf = cl.Buffer(dev.ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.ALLOC_HOST_PTR, size=nbytes)
        self.host, _ = cl.enqueue_map_buffer(queue, self._buf, cl.map_flags.READ | cl.map_flags.WRITE, 0,
                                             tuple(shape), np.dtype(dtype), is_blocking=True)

    def start(self, src: Any) -> Any:
        """Queue the copy of the device buffer ``src``; the event to wait for (keep it: pyopencl waits for one that is
        dropped)."""
        return self.cl.enqueue_copy(self.queue, self.host, src, is_blocking=False)

    def take(self) -> np.ndarray:
        """The map copied last, as a new array (after the event of :meth:`start`)."""
        if self.host is None:  # closed in between: never hand out something that is no map
            raise RuntimeError("the staging memory was given back before its copy was taken")
        return np.array(self.host)

    def close(self) -> None:
        """Give the memory back (no copy may be on its way)."""
        if self.host is not None:
            host, self.host = self.host, None
            try:
                host.base.release(self.queue)
                self._buf.release()
            except Exception as exc:  # noqa: BLE001 - a card that is gone: its owner still closes the rest
                log.debug("the staging memory could not be given back (%s)", exc)
