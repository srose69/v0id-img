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


def test_an_inference_model_keeps_its_text_part_in_ram_and_lends_it_to_the_card_for_the_prompt():
    device = torch.device('cuda')
    model, cfg = bench.build(str(TOY), 'dense', False, device)
    ids, stat, _ = bench.make_inputs(model, cfg, 20, device, torch.float32)
    assert model._text is not None and model.text_layers[0].mlp.up_proj.weight.device.type == 'cpu' and model.stat_proj.weight.device.type == 'cpu'
    assert model.noisy_in.weight.device.type == 'cuda'                                               # the weights of the trunk stay on the card
    with torch.no_grad():
        parked = model.encode_prompt(ids, stat, cache_kv=True)
        assert parked.P.device.type == 'cuda' and model.stat_proj.weight.device.type == 'cpu'        # lent for the call, taken back after it
        model.disable_kernels()
        assert model._text is None and model.stat_proj.weight.device.type == 'cuda'
        plain = model.encode_prompt(ids, stat, cache_kv=True)
    assert torch.equal(parked.P, plain.P) and set(parked.kv) == set(plain.kv)


def sized(tmp_path, read_dim, first_reads_memory=True):
    """The toy with the sizes NVFP4 takes (the inputs of the GEMMs a multiple of 64), except ``bank.read_dim`` and whether its first block reads the bank."""
    data = copy.deepcopy(yaml.safe_load(open(TOY)))
    data['bank']['read_dim'] = read_dim
    for block in data['blocks']:
        block['ffn']['hidden'], block['shared']['hidden'] = 64, 128
    data['blocks'][0]['memory'] = first_reads_memory
    config = tmp_path / 'sized.yaml'
    config.write_text(yaml.safe_dump(data))
    return config


def test_random_nvfp4_experts_make_the_two_modes_of_the_nvfp4_gemms(tmp_path):
    pytest.importorskip('nvfp4effma')
    out = tmp_path / 'table.json'
    results = bench.main([str(sized(tmp_path, 64)), '--weights', 'nvfp4', '--tokens', '20', '--rounds', '2', '--json', str(out)])
    check(results[20], ['NVFP4 W4A16', 'NVFP4 W4A8'])
    assert out.exists()


def test_a_config_that_has_no_nvfp4_form_is_benched_on_the_decoded_weights_and_says_so(tmp_path, capsys):
    pytest.importorskip('nvfp4effma')
    results = bench.main([str(sized(tmp_path, 48)), '--weights', 'nvfp4', '--tokens', '20', '--rounds', '2'])            # a memory of 48 numbers: no block takes the NVFP4 GEMMs
    check(results[20], ['kernels'])
    assert "('bank.read_dim', 48)" in capsys.readouterr().out
    results = bench.main([str(sized(tmp_path, 48, first_reads_memory=False)), '--weights', 'nvfp4', '--tokens', '20', '--rounds', '2'])      # one block that does
    check(results[20], ['NVFP4 W4A16', 'NVFP4 W4A8'])
    assert '1 of 2 blocks keep their experts as NVFP4' in capsys.readouterr().out
