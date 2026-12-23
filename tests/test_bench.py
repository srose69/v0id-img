"""bench.py: the time of a pass of inference in every mode the weights allow and of a step of training, on the toy config."""
import copy
import shutil

import pytest
import torch
import yaml

import bench
from .conftest import ROOT

TOY = ROOT / 'configs/v0id-img-test.yaml'
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (shutil.which('nvcc') or __import__('os').path.exists('/usr/local/cuda-12.0/bin/nvcc')),
                                reason='needs CUDA and nvcc')


def check(rows, modes):
    assert list(rows) == modes
    for row in rows.values():
        assert 0 < row['min'] <= row['median'] and row['peak_gib'] > 0


def test_the_inference_modes_of_dense_weights_are_timed():
    results = bench.main([str(TOY), '--tokens', '20', '--rounds', '2'])
    check(results[20], ['pytorch', 'kernels, cuBLAS', 'kernels'])


def test_a_step_of_training_is_timed_with_the_kernels_and_without():
    results = bench.main([str(TOY), '--tokens', '20', '--rounds', '2', '--train'])
    check(results[20], ['pytorch', 'kernels'])


def test_random_nvfp4_experts_make_the_two_modes_of_the_nvfp4_gemms(tmp_path):
    pytest.importorskip('nvfp4effma')
    data = copy.deepcopy(yaml.safe_load(open(TOY)))
    data['bank']['read_dim'] = 64                                              # the sizes NVFP4 takes: inputs of the GEMMs a multiple of 64
    for block in data['blocks']:
        block['ffn']['hidden'], block['shared']['hidden'] = 64, 128
    config = tmp_path / 'sized.yaml'
    config.write_text(yaml.safe_dump(data))
    out = tmp_path / 'table.json'
    results = bench.main([str(config), '--weights', 'nvfp4', '--tokens', '20', '--rounds', '2', '--json', str(out)])
    check(results[20], ['NVFP4 W4A16', 'NVFP4 W4A8'])
    assert out.exists()
