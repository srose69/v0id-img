"""The networks that a step of training does not need stay in the RAM: C-RADIO and the encoder of the VAE make the pictures of the pool and are idle while the model learns, and the
card holds them (about 0.9 GiB) next to the weights, the gradients, the states of the optimizer and the decoder of the colour loss.

``Parked`` keeps the weights of a frozen module in pinned memory and puts them on the card only inside ``with parked.on(device):`` (a copy of the weights to the card, nothing back: they
do not change). ``Turn`` makes the card go to one of the builder of the pool and the step of training at a time, in the order they ask, so that what the builder puts on the card is
never there at the peak of a step."""
import collections
import contextlib
import threading

import torch


class Parked:
    """The parameters and buffers of ``module`` (frozen) in pinned RAM; the module itself keeps its structure and is on the card only inside ``on``."""
    def __init__(self, module, store=None, run=None):
        """store: the dtype the floating weights wait in (half of the bytes to copy); run: the dtype they are given on the card (the module computes in it)."""
        self.module, self.run = module, run
        self.tensors = [t for t in list(module.parameters()) + list(module.buffers())]
        self.home = []
        for t in self.tensors:
            home = t.data.detach().cpu()
            if store is not None and home.is_floating_point():
                home = home.to(store)
            self.home.append(home.pin_memory() if torch.cuda.is_available() else home)
        for tensor, home in zip(self.tensors, self.home):
            tensor.data = home                                                    # the card gets nothing until it is asked

    @contextlib.contextmanager
    def on(self, device):
        for tensor, home in zip(self.tensors, self.home):
            tensor.data = home.to(device, dtype=self.run if self.run is not None and home.is_floating_point() else None, non_blocking=True)
        try:
            yield self.module
        finally:
            for tensor, home in zip(self.tensors, self.home):
                tensor.data = home                                                # the copy on the card is let go; the weights did not change

    @property
    def nbytes(self):
        return sum(h.numel() * h.element_size() for h in self.home)


class Turn:
    """The card, one holder at a time, served in the order of asking: ``with turn(): ...``. A plain lock may leave a thread that asks while the other one releases and asks again
    waiting for good; here the next in line takes it."""
    def __init__(self):
        self._condition, self._queue, self._holder = threading.Condition(), collections.deque(), None

    @contextlib.contextmanager
    def __call__(self):
        ticket = object()
        with self._condition:
            self._queue.append(ticket)
            while self._holder is not None or self._queue[0] is not ticket:
                self._condition.wait()
            self._queue.popleft()
            self._holder = ticket
        try:
            yield
        finally:
            with self._condition:
                self._holder = None
                self._condition.notify_all()
