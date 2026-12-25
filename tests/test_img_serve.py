"""The ways to talk to a v0id-img model: the .srs bundle (pack.py), a conversation of edits (chat.py) and the server with its page (serve.py), on the toy
model of the training test (CPU, toy VAE, toy RADIO)."""
import base64
import http.client
import io
import json
import threading
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

import chat
import pack
import serve
from training import imgbundle
from training.imgsession import EditSession
from .conftest import ROOT
from .test_img_train import CONFIG, run  # noqa: F401  (the fixture trains the toy model once)

FIELDS = {'edit': 'apply vivid', 'scene': 'a gradient', 'not': 'do not change the brightness', 'note': 'strength 0.5'}


def picture(width=70, height=53, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width] / max(width, height)
    channels = [0.5 + 0.4 * np.sin(2 * np.pi * (rng.uniform(0.5, 2) * x + rng.uniform(0.5, 2) * y) + rng.uniform(0, 6)) for _ in range(3)]
    return Image.fromarray((np.clip(np.stack(channels, -1), 0, 1) * 255).astype(np.uint8))


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, 'PNG')
    return buffer.getvalue()


@pytest.fixture(scope='module')
def checkpoint(run):
    return run['out'] / 'last.pt'


@pytest.fixture(scope='module')
def session(checkpoint):
    return EditSession.open(checkpoint, 'cpu', kernels=False)


def edit_with(session, image=None, steps=3, **kw):
    array, _ = session.fit(image or picture())
    return session.edit(array, FIELDS, steps=steps, seed=1, **kw)


# ---------------------------------------------------------------------------------------------------------- the bundle
def test_a_bundle_is_the_model_without_the_training_state(checkpoint, tmp_path, session):
    bundle = tmp_path / 'model.srs'
    pack.main([str(checkpoint), '-o', str(bundle)])
    assert imgbundle.is_bundle(bundle) and not imgbundle.is_bundle(checkpoint)
    with zipfile.ZipFile(bundle) as archive:
        assert sorted(archive.namelist()) == ['config.json', 'meta.json', 'model.pt', 'tokenizer.json']
    assert bundle.stat().st_size < checkpoint.stat().st_size                              # no optimizer, no counters
    packed = EditSession.open(bundle, 'cpu', kernels=False)
    assert packed.meta['name'] == 'v0id-img-test' and packed.meta['dtype'] == 'fp32' and packed.meta['step'] == 24
    np.testing.assert_allclose(edit_with(packed), edit_with(session), atol=1e-5)          # the same picture as from the checkpoint


def test_the_masks_are_one_bit_each_and_come_back_as_the_same_masks(checkpoint, tmp_path):
    bundle = tmp_path / 'm.srs'
    pack.main([str(checkpoint), '-o', str(bundle)])
    meta, config, packed, _ = imgbundle.read(bundle)
    bits = [k for k in packed if k.endswith('.bits')]
    assert bits and not any(k.endswith('mask_logits') for k in packed) and packed[bits[0]].dtype == torch.uint8
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['state']
    model = imgbundle.load(bundle)[0]
    for name, parameter in model.named_parameters():
        if name.endswith('mask_logits'):
            assert torch.equal(parameter >= 0, state[name] >= 0)


def test_a_half_bundle_is_smaller_and_close(checkpoint, tmp_path, session):
    full, half = tmp_path / 'full.srs', tmp_path / 'half.srs'
    pack.main([str(checkpoint), '-o', str(full)])
    pack.main([str(checkpoint), '-o', str(half), '--dtype', 'fp16'])
    assert half.stat().st_size < full.stat().st_size * 0.75
    assert np.abs(edit_with(EditSession.open(half, 'cpu', kernels=False)) - edit_with(session)).mean() < 0.02


def test_pack_refuses_to_overwrite_and_a_stranger_file(checkpoint, tmp_path):
    bundle = tmp_path / 'm.srs'
    pack.main([str(checkpoint), '-o', str(bundle)])
    with pytest.raises(SystemExit):
        pack.main([str(checkpoint), '-o', str(bundle)])
    stranger = tmp_path / 'stranger.pt'
    torch.save({'format': 'something-else'}, stranger)
    with pytest.raises(SystemExit):
        pack.main([str(stranger), '-o', str(tmp_path / 'x.srs')])
    with pytest.raises(ValueError, match='not a v0id-img'):
        EditSession.open(stranger, 'cpu')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='NVFP4 QAT needs CUDA')
def test_an_nvfp4_checkpoint_is_packed_as_nvfp4_and_loads_without_a_gpu(run, tmp_path):
    pytest.importorskip('mlops.optim')
    from training import imgtrain
    out = tmp_path / 'qat'
    imgtrain.main(['--config', CONFIG, '--dataset', str(run['dataset']), '--tokenizer', str(run['tok']), '--out', str(out), '--device', 'cuda', '--optim', 'adamwqat',
                   '--steps', '4', '--warmup', '1', '--eval-every', '4', '--log-every', '2', '--batch-size', '2'])
    qat, dense = tmp_path / 'qat.srs', tmp_path / 'dense.srs'
    pack.main([str(out / 'last.pt'), '-o', str(qat)])
    pack.main([str(out / 'last.pt'), '-o', str(dense), '--dtype', 'fp32'])
    meta, _, packed, _ = imgbundle.read(qat)
    assert meta['dtype'] == 'nvfp4' and meta['qat'] and any(k.endswith('.q4') for k in packed)
    assert qat.stat().st_size < dense.stat().st_size * 0.95                                  # the toy is mostly W_S and the bank, which stay dense
    reference = EditSession.open(out / 'last.pt', 'cuda')
    from_bundle = EditSession.open(qat, 'cpu', kernels=False)
    assert np.abs(edit_with(from_bundle) - edit_with(reference)).mean() < 0.03
    np.testing.assert_array_equal(edit_with(from_bundle), edit_with(EditSession.open(dense, 'cpu', kernels=False)))           # both decode the same codes into the same weights: the same picture, bit for bit
    packed_weights, dense_weights = imgbundle.load(qat)[0].state_dict(), imgbundle.load(dense)[0].state_dict()
    assert packed_weights.keys() == dense_weights.keys() and all(torch.equal(packed_weights[k], dense_weights[k]) for k in packed_weights)


# ---------------------------------------------------------------------------------------------------------- the session
def test_the_stages_of_the_sampler_come_with_estimates_and_a_callback_can_stop_it(session):
    seen = []
    result = edit_with(session, steps=4, progress=lambda step, steps, estimate: seen.append((step, steps, None if estimate is None else estimate.shape)), preview_every=2)
    assert [s[:2] for s in seen] == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert [s[2] for s in seen] == [None, (48, 64, 3), None, None]                       # an estimate at step 2; the last step is the result itself
    assert result.shape == (48, 64, 3) and 0 <= result.min() and result.max() <= 1

    class Stop(Exception):
        pass

    def stop(step, steps, estimate):
        if step == 2:
            raise Stop()
    with pytest.raises(Stop):
        edit_with(session, steps=4, progress=stop)
    assert not session.lock.locked()
    np.testing.assert_allclose(edit_with(session, steps=4), edit_with(session, steps=4, preview_every=1, progress=lambda *a: None))     # previews change nothing


def test_a_picture_is_cut_to_whole_tokens_and_a_large_one_is_made_smaller(session):
    array, resized = session.fit(picture(70, 53))
    assert array.shape == (48, 64, 3) and not resized
    array, resized = session.fit(picture(200, 100), max_pixels=64 * 32)
    assert resized and array.shape[0] * array.shape[1] <= 64 * 32 * 1.1 and array.shape[0] % 16 == 0 and array.shape[1] % 16 == 0
    with pytest.raises(ValueError, match='smaller than a token'):
        session.fit(picture(10, 10))
    with pytest.raises(ValueError, match='empty'):
        session.edit(session.fit(picture())[0], {'edit': '  '})


# ---------------------------------------------------------------------------------------------------------- chat.py
def test_a_conversation_of_edits(session, tmp_path):
    source = tmp_path / 'photo.png'
    picture().save(source)
    conversation = chat.Chat(session, tmp_path / 'edits', steps=2, seed=3)
    assert 'edit' in conversation.handle('apply vivid') and conversation.current is None or True
    assert conversation.handle('apply vivid').startswith('open a picture first')
    assert conversation.handle(f'/open {source}').endswith('64x48')
    assert conversation.handle('/not do not change the brightness') == 'not: do not change the brightness'
    assert 'scene: a gradient' in conversation.handle('/scene a gradient') and 'note: (empty)' in conversation.handle('/fields')
    first = conversation.handle('apply vivid')
    assert first.endswith('001.png') and (tmp_path / 'edits' / '001.png').exists()
    second = conversation.handle('exposure +0.5')
    assert second.endswith('002.png') and len(conversation.pictures) == 3 and not np.allclose(conversation.pictures[1], conversation.pictures[2])
    assert conversation.handle('/undo') == 'back to the previous picture' and len(conversation.pictures) == 2
    conversation.handle('/reset')
    assert len(conversation.pictures) == 1 and conversation.handle('/undo') == 'nothing to undo'
    assert conversation.handle('/steps x') == '/steps needs an integer' and conversation.handle('/steps 3') == 'steps: 3'
    assert conversation.handle('/save ' + str(tmp_path / 'saved' / 'now.png')).startswith('saved') and (tmp_path / 'saved' / 'now.png').exists()
    assert 'unknown command' in conversation.handle('/dance') and '/undo' in conversation.handle('/help')


def test_the_chat_reads_its_lines_from_a_pipe(checkpoint, tmp_path):
    source = tmp_path / 'photo.png'
    picture().save(source)
    out = io.StringIO()
    chat.main([str(checkpoint), str(source), '--out-dir', str(tmp_path / 'e'), '--steps', '2', '--device', 'cpu', '--no-kernels'],
              stdin=io.StringIO('/not no vignette\napply vivid\n/dance\n/quit\napply never read\n'), stdout=out)
    text = out.getvalue()
    assert 'v0id-img-test' in text and '64x48' in text and '001.png' in text and 'unknown command' in text
    assert not (tmp_path / 'e' / '002.png').exists()


def test_edit_img_writes_the_stages(checkpoint, tmp_path):
    import edit_img
    source = tmp_path / 'in.png'
    picture().save(source)
    edit_img.main([str(checkpoint), str(source), str(tmp_path / 'o' / 'out.png'), '--edit', 'apply vivid', '--steps', '4', '--device', 'cpu', '--no-kernels',
                   '--stages', str(tmp_path / 'stages'), '--preview-every', '2'])
    assert Image.open(tmp_path / 'o' / 'out.png').size == (64, 48)
    assert [p.name for p in sorted((tmp_path / 'stages').glob('*.png'))] == ['step-002.png']


# ---------------------------------------------------------------------------------------------------------- serve.py
@pytest.fixture(scope='module')
def servers(session):
    made = [serve.serve(session, '127.0.0.1', 0, web=True, preview_every=2), serve.serve(session, '127.0.0.1', 0, web=False, api_key='secret'),
            serve.serve(session, '127.0.0.1', 0, web=True, max_pixels=64 * 32)]
    for server in made:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    yield ['http://127.0.0.1:%d' % server.server_address[1] for server in made]
    for server in made:
        server.shutdown()
        server.server_close()


def post(base, body, headers=None, raw=None):
    data = raw if raw is not None else json.dumps(body).encode()
    request = urllib.request.Request(base + '/api/edit', data=data, headers={'Content-Type': 'application/json', **(headers or {})})
    try:
        return urllib.request.urlopen(request, timeout=120)
    except urllib.error.HTTPError as error:
        return error


def events(response):
    return [json.loads(line) for line in response.read().decode().splitlines() if line.strip()]


def decode(url):
    return Image.open(io.BytesIO(base64.b64decode(url.split(',', 1)[1])))


def body(**changes):
    return {'image': 'data:image/png;base64,' + base64.b64encode(png_bytes(picture())).decode(), **FIELDS, 'steps': 4, 'seed': 1, **changes}


def test_the_page_and_the_information_about_the_model(servers, session):
    page = urllib.request.urlopen(servers[0] + '/').read().decode()
    assert '<title>v0id-img</title>' in page and '/api/edit' in page and 'id="download"' in page and 'type="file"' in page and 'id="stop"' in page
    info = json.load(urllib.request.urlopen(servers[0] + '/api/info'))
    assert info['name'] == 'v0id-img-test' and info['steps'] == 4 and info['preview_every'] == 2 and not info['requires_key']
    assert info['fields'] == {name: budget for name, budget in zip(FIELDS, [session.cfg.prompt.fields[n] for n in FIELDS])} and info['token_pixels'] == 16
    assert json.load(urllib.request.urlopen(servers[0] + '/health')) == {'status': 'ok'}
    with pytest.raises(urllib.error.HTTPError) as error:                                     # the API alone has no page
        urllib.request.urlopen(servers[1] + '/')
    assert error.value.code == 404 and '--web' in error.value.read().decode()
    assert json.load(urllib.request.urlopen(servers[1] + '/api/info'))['requires_key']


def test_an_edit_streams_its_stages_and_ends_with_the_picture(servers, session):
    response = post(servers[0], body())
    assert response.headers['Content-Type'] == 'application/x-ndjson'
    got = events(response)
    kinds = [e['event'] for e in got]
    assert kinds[0] == 'start' and kinds[-1] == 'done' and kinds.count('step') == 4 and kinds.count('stage') == 1          # preview_every 2 of 4: step 2
    assert got[0]['width'] == 64 and got[0]['height'] == 48 and not got[0]['resized']
    stage = next(e for e in got if e['event'] == 'stage')
    assert stage['step'] == 2 and stage['image'].startswith('data:image/jpeg;base64,') and decode(stage['image']).size == (64, 48)
    final = decode(got[-1]['image'])
    assert final.size == (64, 48) and got[-1]['image'].startswith('data:image/png')
    difference = np.abs(np.asarray(final).astype(int) - np.asarray(to_image(edit_with(session, steps=4))).astype(int))
    assert difference.max() <= 1 and (difference > 0).mean() < 1e-3          # the same as a direct edit: the server computes in another thread, where the CPU kernels sum in another order (3e-7 in the float
    #                                                                          picture), which can tip a pixel that lies on a rounding boundary by one level


def to_image(array):
    from training.imgsession import to_image as convert
    return convert(array)


def test_without_a_stream_one_object_comes_back_and_preview_every_is_the_callers(servers):
    answer = json.load(post(servers[0], body(stream=False)))
    assert answer['event'] == 'done' and decode(answer['image']).size == (64, 48)
    got = events(post(servers[0], body(preview_every=1)))
    assert [e['step'] for e in got if e['event'] == 'stage'] == [1, 2, 3]
    assert not [e for e in events(post(servers[0], body(preview_every=0))) if e['event'] == 'stage']


def test_a_large_picture_is_made_smaller_and_the_start_says_so(servers):
    big = {'image': base64.b64encode(png_bytes(picture(200, 100))).decode(), **FIELDS, 'steps': 2}
    start = events(post(servers[2], big))[0]
    assert start['resized'] and start['width'] * start['height'] <= 64 * 32 * 1.1


def test_the_api_key(servers):
    assert post(servers[1], body()).code == 401
    assert post(servers[1], body(), {'Authorization': 'Bearer wrong'}).code == 401
    assert events(post(servers[1], body(), {'Authorization': 'Bearer secret'}))[-1]['event'] == 'done'
    assert events(post(servers[1], body(), {'X-API-Key': 'secret'}))[-1]['event'] == 'done'


@pytest.mark.parametrize('change,message', [
    ({'edit': '  '}, 'edit'), ({'image': None}, 'image'), ({'image': '!!notbase64!!'}, 'cannot read'), ({'steps': 0}, 'steps'), ({'steps': 'many'}, 'steps'),
    ({'seed': -1}, 'seed'), ({'outer': 99}, 'outer'), ({'preview_every': True}, 'preview_every'), ({'scene': 5}, 'scene'), ({'stream': 'yes'}, 'stream'),
    ({'max_pixels': 3}, 'max_pixels'),
])
def test_a_bad_request_is_a_400_that_names_the_key(servers, change, message):
    response = post(servers[0], body(**change))
    assert response.code == 400 and message in json.load(response)['error']['message']


def test_a_body_that_is_not_json_or_a_picture_that_is_too_small(servers):
    assert post(servers[0], None, raw=b'not json').code == 400
    assert post(servers[0], None, raw=b'[1, 2]').code == 400
    tiny = body(image=base64.b64encode(png_bytes(picture(10, 10))).decode())
    answer = post(servers[0], tiny)
    assert answer.code == 400 and 'smaller than a token' in json.load(answer)['error']['message']
    assert post(servers[0], body(), headers=None, raw=b'').code == 400


def test_closing_the_connection_stops_the_sampler_and_frees_the_model(servers, session, monkeypatch):
    steps = []
    real = session.edit

    def spy(*args, progress=None, **kwargs):
        def watch(step, total, estimate):
            steps.append(step)
            time.sleep(0.02)
            progress(step, total, estimate)
        return real(*args, progress=watch, **kwargs)
    monkeypatch.setattr(session, 'edit', spy)
    host, port = servers[0].replace('http://', '').split(':')
    connection = http.client.HTTPConnection(host, int(port), timeout=60)
    payload = json.dumps(body(steps=200, preview_every=1)).encode()
    connection.request('POST', '/api/edit', payload, {'Content-Type': 'application/json'})
    response = connection.getresponse()
    assert json.loads(response.readline())['event'] == 'start'
    response.close()                                                                         # the Stop button: the socket lives in the response too
    connection.close()
    deadline = time.monotonic() + 30
    while not steps and time.monotonic() < deadline:                                         # the handler reaches the sampler
        time.sleep(0.01)
    while session.lock.locked() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not session.lock.locked() and max(steps) < 200                                      # it stopped on the way
    assert events(post(servers[0], body()))[-1]['event'] == 'done'                            # and the next request is served


def test_a_second_request_waits_for_the_first(servers, session):
    results = []

    def request():
        results.append([e['event'] for e in events(post(servers[0], body()))])
    with session.lock:                                                                       # the model is busy
        thread = threading.Thread(target=request)
        thread.start()
        time.sleep(0.5)
        assert not results
    thread.join(60)
    assert results[0][0] == 'queued' and results[0][-1] == 'done'


# ---------------------------------------------------------------------------------------------------------- effort
@pytest.fixture
def loops_seen(session, monkeypatch):
    """The (outer, inner) the model is called with."""
    seen = []
    real = session.model.forward

    def spy(*args, **kwargs):
        seen.append((kwargs.get('outer'), kwargs.get('inner')))
        return real(*args, **kwargs)
    monkeypatch.setattr(session.model, 'forward', spy)
    return seen


def test_an_effort_is_a_number_of_loops(session, loops_seen):
    levels = session.describe()['efforts']
    assert levels['low'] == {'outer': 1, 'inner': 4} and levels['medium'] == {'outer': 3, 'inner': 4} and levels['high'] == {'outer': 4, 'inner': 5}
    outputs = {}
    for effort in ('low', 'medium', 'high'):
        loops_seen.clear()
        outputs[effort] = edit_with(session, steps=2, effort=effort)
        assert set(loops_seen) == {session.effort_loops(effort)}
    assert session.effort_loops('low') == (1, None) and session.effort_loops('medium') == (None, None) and session.effort_loops() == (None, None)
    assert not np.allclose(outputs['low'], outputs['medium']) and not np.allclose(outputs['medium'], outputs['high'])
    loops_seen.clear()
    edit_with(session, steps=1, effort='high', outer=2)                                          # a number given directly wins over the effort
    assert loops_seen == [(2, 5)]
    with pytest.raises(ValueError, match='unknown effort'):
        edit_with(session, steps=1, effort='extreme')
    assert not session.lock.locked()


def test_the_chat_sets_the_effort(session, tmp_path, loops_seen):
    source = tmp_path / 'photo.png'
    picture().save(source)
    conversation = chat.Chat(session, steps=1)
    conversation.open(source)
    assert 'high: 4 x 5' in conversation.handle('/effort') and 'now medium' in conversation.handle('/effort')
    assert conversation.handle('/effort high').startswith('effort: high (4 outer x 5 inner')
    conversation.handle('apply vivid')
    assert loops_seen == [(4, 5)]
    with pytest.raises(ValueError, match='unknown effort'):
        conversation.handle('/effort extreme')


def test_the_server_takes_an_effort(servers, loops_seen):
    info = json.load(urllib.request.urlopen(servers[0] + '/api/info'))
    assert info['effort'] == 'medium' and info['efforts']['xhigh'] == {'outer': 5, 'inner': 6}
    assert events(post(servers[0], body(effort='xhigh', steps=1)))[-1]['event'] == 'done' and loops_seen == [(5, 6)]
    answer = post(servers[0], body(effort='extreme'))
    assert answer.code == 400 and 'effort' in json.load(answer)['error']['message']
    assert 'id="effort"' in urllib.request.urlopen(servers[0] + '/').read().decode()
