#!/usr/bin/env python3
"""A conversation of edits with a v0id-img model: the picture you get is the picture the next command works on.

  python chat.py model.srs photo.png                  # a checkpoint (.pt) works as well
  python chat.py model.srs photo.png --out-dir edits  # every result is written there as 001.png, 002.png, ...

  > apply warm_sunset                 a line that does not start with / is a command: the picture becomes the result
  > /not do not change the colors     the fields of the prompt: /scene /not /note (an empty text clears), /fields shows them
  > /effort high                     how many iterations of the loops (/effort alone lists the levels); /outer N and /inner N set them directly
  > /undo   /reset   /save PATH   /open PATH   /steps N   /seed N   /help   /quit

Lines are read from the standard input, so a file or a pipe works as well. The model, the VAE and C-RADIO are loaded once.
"""
import argparse
from pathlib import Path
import sys
import time

import torch

from training.imgsession import EditSession, read_image, to_image

HELP = __doc__.split('\n\n', 1)[1].strip()


class Chat:
    """The state of a conversation: the pictures (a stack, ``/undo`` pops), the fields and the settings. ``handle(line)`` gives the text to print."""
    def __init__(self, session, out_dir=None, steps=None, seed=0, progress=None):
        self.session, self.out_dir, self.progress = session, Path(out_dir) if out_dir else None, progress
        self.settings = {'steps': steps, 'seed': seed, 'outer': None, 'inner': None, 'effort': None}
        self.fields = {'scene': '', 'not': '', 'note': ''}
        self.pictures, self.opened, self.count = [], None, 0

    def open(self, path):
        array, resized = self.session.fit(read_image(path))
        self.pictures, self.opened = [array], array
        return f'{path}: {array.shape[1]}x{array.shape[0]}'

    @property
    def current(self):
        return self.pictures[-1] if self.pictures else None

    def edit(self, command):
        if self.current is None:
            return 'open a picture first: /open PATH'
        started = time.monotonic()
        result = self.session.edit(self.current, {**self.fields, 'edit': command}, steps=self.settings['steps'], seed=self.settings['seed'],
                                   outer=self.settings['outer'], inner=self.settings['inner'], effort=self.settings['effort'], progress=self.progress)
        self.pictures.append(result)
        self.count += 1
        saved = ''
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            path = self.out_dir / f'{self.count:03d}.png'
            to_image(result).save(path)
            saved = f' -> {path}'
        return f'{time.monotonic() - started:.1f} s{saved}'

    def handle(self, line):
        line = line.strip()
        if not line:
            return ''
        if not line.startswith('/'):
            return self.edit(line)
        name, _, rest = line[1:].partition(' ')
        rest = rest.strip()
        if name in self.fields:
            self.fields[name] = rest
            return f'{name}: {rest or "(empty)"}'
        if name == 'fields':
            return '\n'.join(f'{key}: {value or "(empty)"}' for key, value in self.fields.items())
        if name in ('steps', 'seed', 'outer', 'inner'):
            try:
                self.settings[name] = int(rest)
            except ValueError:
                return f'/{name} needs an integer'
            return f'{name}: {self.settings[name]}'
        if name == 'effort':
            levels = self.session.describe()['efforts']
            if not rest:
                return ', '.join(f"{level}: {loops['outer']} x {loops['inner']}" for level, loops in levels.items()) + f" (now {self.settings['effort'] or self.session.cfg.effort.default})"
            self.session.effort_loops(rest)
            self.settings['effort'] = rest
            return f"effort: {rest} ({levels[rest]['outer']} outer x {levels[rest]['inner']} inner iterations)"
        if name == 'open':
            return self.open(rest)
        if name == 'undo':
            if len(self.pictures) < 2:
                return 'nothing to undo'
            self.pictures.pop()
            return 'back to the previous picture'
        if name == 'reset':
            self.pictures = [self.opened] if self.opened is not None else []
            return 'back to the opened picture'
        if name == 'save':
            if self.current is None or not rest:
                return '/save PATH, after a picture is opened'
            Path(rest).parent.mkdir(parents=True, exist_ok=True)
            to_image(self.current).save(rest)
            return f'saved {rest}'
        if name == 'help':
            return HELP
        return f'unknown command /{name}, /help lists them'


def main(argv=None, stdin=None, stdout=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', help='a checkpoint (.pt) or a bundle (.srs)')
    parser.add_argument('image', nargs='?', help='the picture to start from (or /open one later)')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--vae', help='a hub id or a folder of the FLUX.2 VAE (default: the files of a full .srs, else where the run that made the checkpoint kept it)')
    parser.add_argument('--radio', help='a hub id or a folder of C-RADIO (default: as --vae; its code runs only with --trust-remote-code)')
    parser.add_argument('--tiling', action='store_true')
    parser.add_argument('--trust-remote-code', action='store_true', help='C-RADIO runs the code of its repository: allow it')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--no-kernels', action='store_true')
    parser.add_argument('--fp4', choices=['auto', 'off'], default='auto', help='keep the NVFP4 weights of the experts of a bundle as NVFP4 on the card (auto) or decode them (off)')
    parser.add_argument('--fp4-act', choices=['exact', 'int8'], default='exact', help='activations of the NVFP4 GEMMs: as they are (W4A16) or int8 (W4A8, faster, noisier)')
    args = parser.parse_args(argv)
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout

    session = EditSession.open(args.model, args.device, args.vae, args.trust_remote_code, kernels=not args.no_kernels, tiling=args.tiling,
                                 fp4=args.fp4, fp4_act=args.fp4_act, radio=args.radio)
    live = stdout.isatty() if hasattr(stdout, 'isatty') else False

    def progress(step, steps, picture):
        if live:
            print(f'\r  step {step}/{steps}', end='' if step < steps else '\r', file=stdout, flush=True)

    chat = Chat(session, args.out_dir, args.steps, args.seed, progress)
    print(f"{session.cfg.name} on {session.device}; /help lists the commands", file=stdout)
    if args.image:
        print(chat.open(args.image), file=stdout)
    prompt = '> ' if getattr(stdin, 'isatty', lambda: False)() else ''
    while True:
        print(prompt, end='', file=stdout, flush=True)
        line = stdin.readline()
        if not line:
            break
        if line.strip() in ('/quit', '/exit'):
            break
        try:
            reply = chat.handle(line)
        except (ValueError, OSError) as error:
            reply = f'error: {error}'
        if reply:
            print(reply, file=stdout, flush=True)


if __name__ == '__main__':
    main()
