"""NVFP4: the CPU decoder of the bundles is bit-exact with nvfp4effma, and a QAT layer packs into a bundle and comes back unchanged.
Needs CUDA, mlops-optimizers and nvfp4effma (device: V0ID_TEST_DEVICE, default cuda). The packing of a whole trained model is tested in test_img_serve.py."""
import os

import numpy as np
import pytest
import torch

from training import imgbundle
from .conftest import CUDA

pytestmark = pytest.mark.skipif(not CUDA, reason='needs CUDA')
DEVICE = torch.device(os.environ.get('V0ID_TEST_DEVICE', 'cuda'))


@pytest.mark.parametrize('scale_dtype', ['ue5m3', 'e4m3'])
def test_decoder_equals_the_library(scale_dtype):
    from mlops.optim import QATLinear
    torch.manual_seed(0)
    layer = QATLinear(128, 48, init_std=.05, scale_dtype=scale_dtype, device=DEVICE)
    packed = imgbundle.pack_state({f'x.{k}': v for k, v in layer.state_dict().items()}, 'nvfp4')
    assert set(packed) == {'x.q4', 'x.q4_scales', 'x.q4_amax', 'x.q4_fmt'}
    reference = layer.dequantized(torch.float32).detach().cpu().numpy()
    np.testing.assert_array_equal(imgbundle.dense_state(packed)['x.weight'].numpy(), reference)
