import os
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# The generated kernels go to kernels/<name>/ of the repository; the tests build into their own folder instead and keep the builds between runs.
os.environ.setdefault('V0ID_KERNEL_DIR', str(ROOT / 'tests' / '.kernels'))

from training import data as D  # noqa: E402


@pytest.fixture
def tokenizer():
    texts = ['hello there my friend', 'hi how are you today', 'fine thanks and you', 'привет, как дела'] * 4
    return D.train_tokenizer(texts, 400)


CUDA = torch.cuda.is_available()
