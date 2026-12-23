#!/usr/bin/env python3
"""A local server for a v0id-img model: a page in the browser (--web) and the HTTP API behind it. Standard library only, on top of what edit_img.py needs.

  python serve.py model.srs --web                    http://127.0.0.1:8000/   (--open opens the browser)
  python serve.py model.srs --web --port 9000 --device cuda --preview-every 2
  python serve.py model.srs --api-key SECRET --host 0.0.0.0          the API only, behind a key

The page: on the left the source picture and the fields of the prompt (scene, command, not, note) and the settings, on the right the result, which is replaced
by the estimate of the picture every few steps of the sampler and by the finished picture at the end; a button downloads what is shown. Stop closes the request
and the sampler stops.

  GET  /health            GET /api/info   (the model, the budgets of the fields, the defaults)
  POST /api/edit          {"image": base64 or a data URL, "edit": "...", "scene": "", "not": "", "note": "", "steps": 28, "seed": 0, "effort": "high",
                           "outer": null, "inner": null, "preview_every": 4, "stream": true}
      effort names the iterations of the loops (the levels are in /api/info: more effort, more time); outer and inner set them directly and win.
      stream: one JSON object per line: queued, start {width, height, steps}, step {step, steps}, stage {step, steps, image} (a JPEG data URL, every
      preview_every steps), done {image (a PNG data URL), seconds}, error {message}. Without a stream: one object with the finished picture.
      The sides of the picture are cut to whole tokens; a picture with more than --max-pixels is made smaller first (start says so).

One model, one picture at a time: a second request waits for the first.
"""
import argparse
import base64
import binascii
import hmac
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time
import webbrowser

import torch

from training.imgsession import FIELDS, EditSession, read_image, to_image

PAGE = Path(__file__).resolve().parent / 'web' / 'index.html'
MAX_BODY = 96 << 20
MAX_TEXT = 4000
LIMITS = {'steps': (1, 200), 'outer': (1, 16), 'inner': (1, 16), 'seed': (0, 2 ** 31 - 1), 'preview_every': (0, 200)}


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class ClientGone(Exception):
    pass


def data_url(image, kind):
    buffer = io.BytesIO()
    if kind == 'jpeg':
        image.save(buffer, 'JPEG', quality=88)
    else:
        image.save(buffer, 'PNG')
    return f'data:image/{kind};base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def decode_image(text):
    if not isinstance(text, str) or not text:
        raise ApiError(400, 'image: a base64 string or a data URL is required')
    payload = text.split(',', 1)[1] if text.startswith('data:') and ',' in text else text
    try:
        return read_image(base64.b64decode(payload, validate=False))
    except (binascii.Error, ValueError, OSError) as error:
        raise ApiError(400, f'image: cannot read the picture ({error})')


def parse_request(body, defaults):
    """The JSON of /api/edit -> the settings of one edit; a wrong value is an ApiError (400) that names the key."""
    if not isinstance(body, dict):
        raise ApiError(400, 'the body must be a JSON object')
    settings = {'fields': {}, 'stream': body.get('stream', True)}
    if not isinstance(settings['stream'], bool):
        raise ApiError(400, 'stream must be true or false')
    for name in FIELDS:
        value = body.get(name, '')
        if value is None:
            value = ''
        if not isinstance(value, str) or len(value) > MAX_TEXT:
            raise ApiError(400, f'{name} must be a text of at most {MAX_TEXT} characters')
        settings['fields'][name] = value
    if not settings['fields']['edit'].strip():
        raise ApiError(400, 'edit (the command) is required')
    for name, (low, high) in LIMITS.items():
        value = body.get(name)
        if value is None:
            value = defaults.get(name)
        if value is None:
            settings[name] = None
            continue
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ApiError(400, f'{name} must be an integer from {low} to {high}')
        settings[name] = value
    effort = body.get('effort')
    if effort is not None and effort not in defaults['efforts']:
        raise ApiError(400, f"effort must be one of {defaults['efforts']}")
    settings['effort'] = effort
    settings['max_pixels'] = defaults['max_pixels']
    if body.get('max_pixels') is not None:
        value = body['max_pixels']
        if isinstance(value, bool) or not isinstance(value, int) or value < 256:
            raise ApiError(400, 'max_pixels must be an integer, at least 256')
        settings['max_pixels'] = min(value, defaults['max_pixels'])
    settings['image'] = body.get('image')
    return settings


def make_handler(session, web, api_key, cors, defaults):
    class Handler(BaseHTTPRequestHandler):
        server_version = 'v0id-img'

        def log_message(self, *args):
            pass

        # ------------------------------------------------------------------------------------------------ replies
        def headers_out(self, status, kind, length=None):
            self.send_response(status)
            self.send_header('Content-Type', kind)
            if length is not None:
                self.send_header('Content-Length', str(length))
            if cors:
                self.send_header('Access-Control-Allow-Origin', cors)
                self.send_header('Access-Control-Allow-Headers', 'Authorization, Content-Type, X-API-Key')
                self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()

        def reply(self, status, payload, kind='application/json'):
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.headers_out(status, kind, len(data))
            self.wfile.write(data)

        def fail(self, error):
            self.reply(error.status, {'error': {'message': str(error), 'status': error.status}})

        def event(self, payload):
            try:
                self.wfile.write(json.dumps(payload).encode() + b'\n')
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                raise ClientGone()

        def authorized(self):
            if not api_key:
                return True
            given = self.headers.get('X-API-Key') or self.headers.get('Authorization', '').removeprefix('Bearer ').strip()
            return hmac.compare_digest(given.encode(), api_key.encode())

        # ------------------------------------------------------------------------------------------------ routes
        def do_OPTIONS(self):
            self.headers_out(204, 'text/plain')

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path == '/' and web:
                self.reply(200, PAGE.read_bytes(), 'text/html; charset=utf-8')
            elif path == '/health':
                self.reply(200, {'status': 'ok'})
            elif path == '/api/info':
                self.reply(200, {**session.describe(), 'requires_key': bool(api_key), 'max_pixels': defaults['max_pixels'],
                                 'preview_every': defaults['preview_every'], 'web': web})
            else:
                self.fail(ApiError(404, 'not found' + ('' if web else ' (start the server with --web for the page)')))

        def do_POST(self):
            if self.path.split('?', 1)[0] != '/api/edit':
                return self.fail(ApiError(404, 'not found'))
            try:
                if not self.authorized():
                    raise ApiError(401, 'a valid API key is required (Authorization: Bearer KEY or X-API-Key)')
                length = int(self.headers.get('Content-Length') or 0)
                if not 0 < length <= MAX_BODY:
                    raise ApiError(413 if length else 400, f'the body must be between 1 byte and {MAX_BODY >> 20} MiB')
                try:
                    body = json.loads(self.rfile.read(length))
                except (ValueError, UnicodeDecodeError):
                    raise ApiError(400, 'the body is not valid JSON')
                settings = parse_request(body, defaults)
                image = decode_image(settings['image'])
                try:
                    array, resized = session.fit(image, settings['max_pixels'])
                except ValueError as error:
                    raise ApiError(400, str(error))
            except ApiError as error:
                return self.fail(error)
            self.edit(settings, array, resized)

        def edit(self, settings, array, resized):
            stream = settings['stream']
            steps = settings['steps'] or session.cfg.flow.steps
            started = time.monotonic()
            if stream:
                self.headers_out(200, 'application/x-ndjson')
                if session.lock.locked():
                    self.event({'event': 'queued'})

            def progress(step, total, picture):
                if not stream:
                    return
                self.event({'event': 'step', 'step': step, 'steps': total})
                if picture is not None:
                    self.event({'event': 'stage', 'step': step, 'steps': total, 'image': data_url(to_image(picture), 'jpeg')})

            try:
                if stream:
                    self.event({'event': 'start', 'width': array.shape[1], 'height': array.shape[0], 'steps': steps, 'resized': resized})
                result = session.edit(array, settings['fields'], steps=settings['steps'], seed=settings['seed'] or 0, outer=settings['outer'],
                                      inner=settings['inner'], progress=progress, preview_every=settings['preview_every'] or 0, effort=settings['effort'])
                done = {'event': 'done', 'image': data_url(to_image(result), 'png'), 'width': array.shape[1], 'height': array.shape[0],
                        'seconds': round(time.monotonic() - started, 2)}
                if stream:
                    self.event(done)
                else:
                    self.reply(200, done)
            except ClientGone:
                return                                          # the page was closed or Stop was pressed: the sampler has stopped
            except (ValueError, RuntimeError) as error:
                message = str(error)
                if stream:
                    try:
                        self.event({'event': 'error', 'message': message})
                    except ClientGone:
                        pass
                else:
                    self.fail(ApiError(500 if isinstance(error, RuntimeError) else 400, message))
    return Handler


def serve(session, host='127.0.0.1', port=8000, web=True, api_key=None, cors=None, max_pixels=1280 * 720, preview_every=4):
    """-> a ThreadingHTTPServer (call serve_forever); port 0 picks a free one."""
    defaults = {'max_pixels': max_pixels, 'preview_every': preview_every, 'efforts': list(session.cfg.effort_levels)}
    return ThreadingHTTPServer((host, port), make_handler(session, web, api_key, cors, defaults))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', help='a checkpoint (.pt) or a bundle (.srs)')
    parser.add_argument('--web', action='store_true', help='serve the page at / (without it only the API)')
    parser.add_argument('--open', action='store_true', help='open the page in the browser')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--api-key', help='require this key for /api/edit')
    parser.add_argument('--cors', help='an origin that may call the API from a page (Access-Control-Allow-Origin)')
    parser.add_argument('--max-pixels', type=int, default=1280 * 720, help='a larger picture is made smaller (default 1280 x 720)')
    parser.add_argument('--preview-every', type=int, default=4, help='the default of the estimates shown during the sampling, in steps (0: only the end)')
    parser.add_argument('--vae', help='a hub id or a folder of the FLUX.2 VAE (default: the files of a full .srs, else where the run that made the checkpoint kept it)')
    parser.add_argument('--radio', help='a hub id or a folder of C-RADIO (default: as --vae; its code runs only with --trust-remote-code)')
    parser.add_argument('--tiling', action='store_true', help='the VAE works in tiles: large pictures on a small GPU')
    parser.add_argument('--trust-remote-code', action='store_true', help='C-RADIO runs the code of its repository: allow it')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--no-kernels', action='store_true')
    parser.add_argument('--fp4', choices=['auto', 'off'], default='auto', help='keep the NVFP4 weights of the experts of a bundle as NVFP4 on the card (auto) or decode them (off)')
    parser.add_argument('--fp4-act', choices=['exact', 'int8'], default='exact', help='activations of the NVFP4 GEMMs: as they are (W4A16) or int8 (W4A8, faster, noisier)')
    args = parser.parse_args(argv)
    if args.open and not args.web:
        parser.error('--open needs --web')

    session = EditSession.open(args.model, args.device, args.vae, args.trust_remote_code, kernels=not args.no_kernels, tiling=args.tiling,
                                 fp4=args.fp4, fp4_act=args.fp4_act, radio=args.radio)
    server = serve(session, args.host, args.port, args.web, args.api_key, args.cors, args.max_pixels, args.preview_every)
    url = f'http://{args.host}:{server.server_address[1]}/'
    print(f'{session.cfg.name} on {session.device}: {url}' + ('' if args.web else 'api/edit (the page needs --web)'), flush=True)
    if args.open:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
