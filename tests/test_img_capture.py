"""The capture of a DSMoE donor (training/imgcapture.py): where its MoE layers go, what a donor checkpoint may contain, and a run on a small donor built from the real code of
the donor (python fetch.py donor-code) with a small VAE; that run is skipped without the code, diffusers or omegaconf."""
import pytest
import torch

from training import imgcapture as C
from .conftest import ROOT

CODE = ROOT / 'data/models/EfficientMoE'


def test_the_moe_layers_of_a_donor_spread_over_the_depth_of_the_model():
    assert C.spread(5, 8) == [0, 2, 4, 5, 7] and C.spread(1, 1) == [0] and C.spread(3, 3) == [0, 1, 2] and C.spread(2, 12) == [2, 8]
    with pytest.raises(ValueError, match='--blocks'):
        C.spread(5, 4)


class NotAllowed:
    pass


def test_a_donor_checkpoint_may_hold_tensors_and_the_config_objects_and_nothing_else(tmp_path):
    plain = tmp_path / 'plain.pt'
    torch.save({'ema': {'w': torch.ones(2)}, 'args': {'seed': 1, 'names': ['a']}}, plain)
    assert torch.equal(C.load_donor_checkpoint(plain)['ema']['w'], torch.ones(2))
    omegaconf = pytest.importorskip('omegaconf')
    config = tmp_path / 'config.pt'
    torch.save({'ema': {'w': torch.zeros(1)}, 'cfg': omegaconf.OmegaConf.create({'model': {'depth': 2}})}, config)
    assert C.load_donor_checkpoint(config)['cfg'].model.depth == 2
    evil = tmp_path / 'evil.pt'
    torch.save({'ema': NotAllowed()}, evil)
    with pytest.raises(ValueError, match='not on the list'):
        C.load_donor_checkpoint(evil)


def test_the_code_of_the_donor_is_looked_for_where_fetch_puts_it(tmp_path):
    with pytest.raises(FileNotFoundError, match='fetch.py donor-code'):
        with C.donor_code(tmp_path):
            pass


@pytest.fixture
def small_donor(tmp_path):
    """A DSMoE DiT of 4 layers (MoE in the 2nd and the 4th) with 4 experts, its config and checkpoint, a VAE of 8x, and pictures."""
    if not (CODE / 'DSMoE/models/models_DSMoE.py').is_file():
        pytest.skip('the code of the donor is not fetched (python fetch.py donor-code)')
    omegaconf = pytest.importorskip('omegaconf')
    diffusers = pytest.importorskip('diffusers')
    pytest.importorskip('timm')
    moe = {'num_experts': 4, 'hidden_size': 32, 'moe_intermediate_size': 16, 'n_group': 2, 'topk_group': 2, 'num_experts_per_tok': 2, 'routed_scaling_factor': 2.0,
           'capacity': 1, 'init_MoeMLP': False, 'interleave': True, 'skip_first2': False, 'skip_last2': False, 'use_shared_expert': True}
    params = {'input_size': 32, 'num_classes': 10, 'patch_size': 2, 'depth': 4, 'hidden_size': 32, 'num_heads': 2, 'mlp_ratio': 4, 'rope_type': 'none', 'MoE_config': moe}
    donor = tmp_path / 'donor'
    (donor / 'checkpoints').mkdir(parents=True)
    omegaconf.OmegaConf.save(omegaconf.OmegaConf.create({'model': {'params': params}}), donor / 'config_test.yaml')
    torch.manual_seed(0)
    with C.donor_code(CODE) as module:
        model = module.DiT(**omegaconf.OmegaConf.create(params))
    torch.save({'ema': model.state_dict()}, donor / 'checkpoints' / '0700000.pt')
    vae = tmp_path / 'vae'
    diffusers.AutoencoderKL(in_channels=3, out_channels=3, down_block_types=('DownEncoderBlock2D',) * 4, up_block_types=('UpDecoderBlock2D',) * 4,
                            block_out_channels=(8, 8, 8, 8), layers_per_block=1, latent_channels=4, norm_num_groups=4, sample_size=256).save_pretrained(vae)
    from PIL import Image
    photos = tmp_path / 'photos'
    photos.mkdir()
    generator = torch.Generator().manual_seed(1)
    for i in range(3):
        Image.fromarray((torch.rand(300, 400, 3, generator=generator) * 255).byte().numpy()).save(photos / f'{i}.png')
    return donor, vae, photos, model


def test_a_small_donor_gives_its_experts_and_the_rows_they_received(small_donor):
    donor, vae, photos, model = small_donor
    lines = []
    got = C.capture(donor, CODE, vae, photos, blocks=[1, 3], noise_levels=3, per_expert=40, log=lines.append)
    assert sorted(got['blocks']) == [1, 3] and any('3/3 pictures' in line for line in lines)
    for layer, block in ((1, 1), (3, 3)):
        part = got['blocks'][block]
        assert len(part['donor']['experts']) == 4 and len(part['calibration']['experts']) == 4
        for (gate, up, down), original in zip(part['donor']['experts'], model.blocks[layer].mlp.experts.blocks):
            assert gate.shape == up.shape == (16, 32) and down.shape == (32, 16) and gate.dtype == torch.half
            torch.testing.assert_close(gate.float(), original.gate_proj.weight.half().float())
        assert part['donor']['shared'][0].shape == (16, 32)
        rows = [r for r in part['calibration']['experts'] if r is not None]
        assert rows and all(r.shape[1] == 32 and len(r) <= 40 and r.dtype == torch.half for r in rows)
        assert 0 < len(part['calibration']['shared']) <= 160 and part['calibration']['shared'].shape[1] == 32


def test_the_blocks_are_spread_when_not_named_and_a_wrong_number_is_refused(small_donor):
    donor, vae, photos, _ = small_donor
    got = C.capture(donor, CODE, vae, photos, model_blocks=6, limit=1, noise_levels=1, log=lambda line: None)
    assert sorted(got['blocks']) == C.spread(2, 6)
    with pytest.raises(ValueError, match='MoE layers'):
        C.capture(donor, CODE, vae, photos, blocks=[0], limit=1, noise_levels=1, log=lambda line: None)
    with pytest.raises(ValueError, match='name the blocks'):
        C.capture(donor, CODE, vae, photos, limit=1, noise_levels=1, log=lambda line: None)
