"""The parts of v0id-img that come from other repositories are checked against their reference code: the addressing of the bank against
deepseek-ai/Engram (engram_demo_v1.py, fetched into tests/reference/engram) and the pieces of FLUX.2 (RoPE, patchify, the time embedding, the
sampler) against diffusers. A test is skipped when its reference is not installed or not fetched (tests/reference/ is not in the repository: it holds the third-party code and
a test picture, ``test.png``); run them in an environment that has diffusers, transformers and sympy: ``python -m pytest tests/test_img_reference.py``."""
import importlib.util

import numpy as np
import pytest
import torch

from model import load_config
from model.common import sinusoid
from model.rope import apply_rope, axial_cos_sin, grid_positions
from training import chatml as C
from training import data as D
from training import imgcodec as K
from training import imgflow as FL
from training import imgprompt as P
from .conftest import ROOT

REF = load_config(ROOT / 'configs/v0id-img-ref.yaml')
ENGRAM = ROOT / 'tests/reference/engram/engram_demo_v1.py'


@pytest.fixture(scope='module')
def tok():
    texts = ['Make it warmer, keep the skin tones', 'Сделай ТЕПЛЕЕ, не трогай небо', 'A portrait of a girl on a beach at sunset', 'héllo wörld'] * 8
    return D.train_tokenizer(texts, 700)


# ---------------------------------------------------------------------------------------------------------- Engram
def load_engram():
    pytest.importorskip('sympy')
    pytest.importorskip('transformers')
    if not ENGRAM.exists():
        pytest.skip('the reference file is not fetched: gh api repos/deepseek-ai/Engram/contents/engram_demo_v1.py')
    spec = importlib.util.spec_from_file_location('engram_demo_v1', ENGRAM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_hash_of_the_bank_is_that_of_engram(tok, tmp_path):
    from transformers import PreTrainedTokenizerFast
    engram = load_engram()
    PreTrainedTokenizerFast(tokenizer_object=tok).save_pretrained(tmp_path)
    bank = REF.bank
    mapping = engram.NgramHashMapping(engram_vocab_size=[bank.table] * len(bank.orders), max_ngram_size=max(bank.orders), n_embed_per_ngram=512,
                                      n_head_per_ngram=bank.heads_per_order, layer_ids=[0], tokenizer_name_or_path=str(tmp_path), pad_id=C.PAD, seed=bank.seed)
    hasher = P.BankHasher(tok, bank)
    # the compressed vocabulary, the multipliers and the sizes of the tables
    np.testing.assert_array_equal(hasher.lookup, mapping.compressed_tokenizer.lookup_table)
    assert hasher.compressed_size == mapping.tokenizer_vocab_size
    np.testing.assert_array_equal(hasher.multipliers, mapping.layer_multipliers[0])
    assert hasher.sizes == [s for per_order in mapping.vocab_size_across_layers[0] for s in per_order]
    # the slots of every window
    rng = np.random.default_rng(5)
    tokens = rng.integers(len(C.SPECIAL_TOKENS), tok.get_vocab_size(), size=40)
    reference = mapping.hash(tokens[None])[0][0]                                          # [T, heads of order 2 then heads of order 3]
    heads = bank.heads_per_order
    expected = set()
    for j in range(len(tokens)):
        for oi, n in enumerate(bank.orders):
            if j >= n - 1:
                for h in range(heads):
                    expected.add(int(hasher.offsets[oi * heads + h]) + int(reference[j, oi * heads + h]))
    head = [C.IM_START, C.VG_SCENE, C.VG_EDIT] + tokens.tolist() + [C.VG_NOT, C.VG_NOTE, C.IM_END]
    ids = np.array(head + [C.PAD] * (REF.prompt.text_len - len(head)) + [C.VG_STATS] * REF.prompt.stats_len)
    got = P.bank_slots(ids, hasher, REF.prompt)
    assert set(got.tolist()) == expected and len(expected) > 100


# ---------------------------------------------------------------------------------------------------------- FLUX.2 (diffusers)
def test_axial_rope_is_the_rope_of_flux2():
    pytest.importorskip('diffusers')
    from diffusers.models.embeddings import apply_rotary_emb
    from diffusers.models.transformers.transformer_flux2 import Flux2PosEmbed
    positions = grid_positions(5, 7)
    torch.manual_seed(0)
    x = torch.randn(2, 3, 35, 128)
    reference = apply_rotary_emb(x, Flux2PosEmbed(theta=2000, axes_dim=[32, 32, 32, 32])(positions), sequence_dim=2)
    ours = apply_rope(x, *axial_cos_sin([32, 32, 32, 32], 2000.0, positions))
    torch.testing.assert_close(ours, reference, atol=1e-5, rtol=1e-5)


def test_patchify_and_packing_are_those_of_the_flux2_pipeline():
    pytest.importorskip('diffusers')
    from diffusers.pipelines.flux2.pipeline_flux2 import Flux2Pipeline
    latent = torch.randn(2, 32, 12, 8)
    reference = Flux2Pipeline._patchify_latents(latent)
    torch.testing.assert_close(K.patchify(latent), reference)
    torch.testing.assert_close(K.pack(K.patchify(latent)), Flux2Pipeline._pack_latents(reference))
    torch.testing.assert_close(K.unpatchify(reference), Flux2Pipeline._unpatchify_latents(reference))
    torch.testing.assert_close(K.unpatchify(K.patchify(latent)), latent)
    tokens = K.pack(K.patchify(latent))
    torch.testing.assert_close(K.unpack(tokens, (6, 4)), reference)


def test_time_embedding_is_the_sinusoid_of_flux2():
    pytest.importorskip('diffusers')
    from diffusers.models.embeddings import Timesteps
    t = torch.rand(5)
    reference = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)(t * 1000)
    torch.testing.assert_close(sinusoid(t * 1000, 256), reference, atol=1e-4, rtol=1e-4)


def test_sampler_is_the_flow_match_euler_scheduler_of_flux2():
    pytest.importorskip('diffusers')
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.flux2.pipeline_flux2 import compute_empirical_mu
    for tokens, steps in ((3600, 28), (576, 28), (1024, 10), (5000, 50)):
        assert FL.compute_empirical_mu(tokens, steps) == pytest.approx(compute_empirical_mu(tokens, steps))
        scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, time_shift_type='exponential')
        scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=compute_empirical_mu(tokens, steps))
        torch.testing.assert_close(FL.sigma_schedule(steps, tokens), scheduler.sigmas.float(), atol=1e-6, rtol=1e-5)
    scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, time_shift_type='exponential')
    scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / 6, 6), mu=compute_empirical_mu(100, 6))
    x, v = torch.randn(1, 10, 4), torch.randn(1, 10, 4)
    sigmas = FL.sigma_schedule(6, 100)
    out = FL.euler_sample(lambda s, sigma: v, x, sigmas[:2])
    torch.testing.assert_close(out, scheduler.step(v, scheduler.timesteps[0], x, return_dict=False)[0], atol=1e-6, rtol=1e-5)


def test_the_flux2_vae_round_trip_and_token_statistics():
    """The real VAE of the FLUX.2 family: tokens of 128 channels on a 16-pixel grid, normalised by the BatchNorm statistics of the VAE."""
    pytest.importorskip('diffusers')
    picture = ROOT / 'tests/reference/test.png'
    if not picture.exists():
        pytest.skip('tests/reference/test.png is missing')
    try:
        codec = K.Flux2Codec()
    except OSError as error:
        pytest.skip(f'the VAE is not available: {error}')
    from PIL import Image
    from training.imgdata import cover_crop
    x = torch.from_numpy(cover_crop(Image.open(picture), 256, 144)).permute(2, 0, 1)[None].float()
    tokens, grid = codec.encode(x * 2 - 1)
    assert tokens.shape == (1, 9 * 16, 128) and grid == (9, 16) and codec.pixels_per_token == 16
    assert abs(float(tokens.mean())) < 0.3 and 0.6 < float(tokens.std()) < 1.4                  # roughly unit scale after the normalisation
    rebuilt = (codec.decode(tokens, grid) * 0.5 + 0.5).clamp(0, 1)
    psnr = 10 * torch.log10(1 / (rebuilt - x).square().mean())
    assert psnr > 33, float(psnr)
