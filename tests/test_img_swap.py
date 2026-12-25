"""The encoders of the pool wait in the RAM, and the card goes to the builder of the pool and to the step of training one at a time."""
import contextlib
import threading
import time

import pytest
import torch
from torch import nn

from training import imgsft as S
from training.imgswap import Parked, Turn
from .test_img_sft import tiny  # noqa: F401  (the fixture)


def test_parked_weights_wait_as_half_and_are_given_as_float():
    layer = nn.Linear(8, 4)
    reference = layer.weight.detach().clone()
    parked = Parked(layer, store=torch.float16, run=torch.float32)
    assert layer.weight.dtype == torch.float16 and parked.nbytes == (8 * 4 + 4) * 2                                  # half of the bytes to keep and to copy
    with parked.on('cpu'):
        assert layer.weight.dtype == torch.float32 and layer.bias.dtype == torch.float32
        assert torch.equal(layer.weight, reference.half().float())                                                   # the weights are the half ones, computed in float
        assert layer(torch.ones(2, 8)).dtype == torch.float32
    assert layer.weight.dtype == torch.float16


def test_the_turn_lets_one_in_at_a_time_in_the_order_of_asking():
    turn, inside, order, errors = Turn(), [0], [], []

    def worker(name, wait):
        time.sleep(wait)
        with turn():
            inside[0] += 1
            if inside[0] != 1:
                errors.append(name)
            order.append(name)
            time.sleep(0.05)
            inside[0] -= 1

    first = threading.Thread(target=worker, args=('a', 0.0))
    first.start()
    time.sleep(0.02)                                                       # a holds it
    others = [threading.Thread(target=worker, args=(name, 0.0)) for name in 'bcd']
    for thread in others:                                                  # b, c, d ask in this order while a holds it
        thread.start()
        time.sleep(0.01)
    for thread in [first] + others:
        thread.join()
    assert not errors and order == ['a', 'b', 'c', 'd']


def test_a_thread_that_asks_again_at_once_does_not_starve_the_one_that_waits():
    turn, order = Turn(), []
    stop = threading.Event()

    def greedy():
        while not stop.is_set():
            with turn():
                order.append('g')
                time.sleep(0.01)

    thread = threading.Thread(target=greedy)
    thread.start()
    time.sleep(0.03)
    started = time.time()
    with turn():
        waited = time.time() - started
        order.append('w')
    stop.set()
    thread.join()
    assert waited < 0.1                                                    # the next in line takes it: not after the greedy one has run out


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_a_parked_module_is_on_the_card_only_inside_the_with_and_gives_the_same_output():
    torch.manual_seed(0)
    module = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8)).cuda().eval().requires_grad_(False)
    x = torch.randn(5, 16, device='cuda')
    reference = module(x)
    parked = Parked(module)
    assert all(p.device.type == 'cpu' and p.is_pinned() for p in module.parameters()) and parked.nbytes == sum(p.numel() * 4 for p in module.parameters())
    before = torch.cuda.memory_allocated()
    with parked.on(torch.device('cuda')) as inside:
        assert all(p.device.type == 'cuda' for p in inside.parameters())
        torch.testing.assert_close(inside(x), reference)
        assert torch.cuda.memory_allocated() > before                      # the weights are on the card while it runs
    assert all(p.device.type == 'cpu' for p in module.parameters())
    assert torch.cuda.memory_allocated() <= before + 1024                  # and let go of after it
    with parked.on(torch.device('cuda')) as inside:                         # again, and again the same
        torch.testing.assert_close(inside(x), reference)


def test_the_builder_takes_the_turn_for_what_it_does_on_the_card(tiny):
    taken = []

    @contextlib.contextmanager
    def counting():
        taken.append(1)
        yield
    builder = tiny['builder']
    original = builder.turn
    builder.turn = counting
    try:
        stream = S.SftStream(tiny['dataset'], builder, pool=6, rotate=2, batch_size=3, seed=1, lookahead=4, log=None)
        stream.build(0)                                                    # the source of the record at the position 0 and then the record itself
    finally:
        builder.turn = original
    assert len(taken) == 2                                                 # the encoders of the source, then the encoder of the target
