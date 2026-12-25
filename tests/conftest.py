import os
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# The generated kernels go to kernels/<name>/ of the repository; the tests build into their own folder instead and keep the builds between runs.
os.environ.setdefault('V0ID_KERNEL_DIR', str(ROOT / 'tests' / '.kernels'))
# The cache of the first pool of a run goes to runs/cache/pools; the tests keep theirs apart, so that they leave nothing in the folder of a real run.
os.environ.setdefault('V0ID_IMG_POOL_CACHE', str(ROOT / 'tests' / '.pools'))

from training import data as D  # noqa: E402
from training import imgteacher as _teacher  # noqa: E402


@pytest.fixture(autouse=True)
def keep_the_presets_of_the_teacher():
    """What a test makes known to the teacher (``use``, reading a dataset) is forgotten after it."""
    before = dict(_teacher.REGISTRY)
    yield
    _teacher.REGISTRY.clear()
    _teacher.REGISTRY.update(before)


@pytest.fixture
def tokenizer():
    texts = ['hello there my friend', 'hi how are you today', 'fine thanks and you', 'привет, как дела'] * 4
    return D.train_tokenizer(texts, 400)


CUDA = torch.cuda.is_available()
