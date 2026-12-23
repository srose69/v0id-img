#!/usr/bin/env python3
"""Edit a picture with a v0id-img model: a checkpoint of the trainer or a .srs bundle (pack.py).

  python edit_img.py RUN/best.pt in.png out.png --edit "apply warm_sunset, then exposure +0.5" --not "do not change the colors"
  python edit_img.py model.srs in.png out.png --edit "..." --stages out_stages --preview-every 4

The fields of the prompt: --scene (what is in the picture), --edit (the command), --not (what not to do), --note (details). The sides of the picture are cut
to a multiple of the pixels of a token (16). ``--effort high`` runs more iterations of the loops (the levels are the model's, ``effort`` in its config),
``--outer`` and ``--inner`` set the iterations themselves. ``--stages DIR`` writes the
estimate of the picture every ``--preview-every`` steps of the sampler. For a conversation of edits see chat.py, for a page in the browser serve.py.
"""
import argparse
from pathlib import Path

import torch

from training.imgsession import EditSession, read_image, to_image


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', help='a checkpoint (.pt) or a bundle (.srs)')
    parser.add_argument('source')
    parser.add_argument('target')
    parser.add_argument('--edit', required=True)
    parser.add_argument('--scene', default='')
    parser.add_argument('--not', dest='negation', default='')
    parser.add_argument('--note', default='')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--effort', help='how many iterations of the loops: a level of the model (low, medium, high, xhigh by default; more effort, more time)')
    parser.add_argument('--outer', type=int, help='iterations of the outer loop (default: the effort)')
    parser.add_argument('--inner', type=int, help='iterations of the inner loop of every block (default: the effort)')
    parser.add_argument('--stages', type=Path, help='a folder for the estimates of the picture during the sampling')
    parser.add_argument('--preview-every', type=int, default=4, help='with --stages: every N steps (default 4)')
    parser.add_argument('--vae', help='a hub id or a folder of the FLUX.2 VAE (default: the files of a full .srs, else where the run that made the checkpoint kept it)')
    parser.add_argument('--radio', help='a hub id or a folder of C-RADIO (default: as --vae; its code runs only with --trust-remote-code)')
    parser.add_argument('--tiling', action='store_true', help='the VAE works in tiles: large pictures on a small GPU (the latents change a little at the seams)')
    parser.add_argument('--trust-remote-code', action='store_true', help='C-RADIO runs the code of its repository: allow it')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--no-kernels', action='store_true', help='run the blocks in PyTorch instead of the CUDA kernels')
    parser.add_argument('--fp4', choices=['auto', 'off'], default='auto', help='keep the NVFP4 weights of the experts of a bundle as NVFP4 on the card (auto) or decode them (off)')
    parser.add_argument('--fp4-act', choices=['exact', 'int8'], default='exact', help='activations of the NVFP4 GEMMs: as they are (W4A16) or int8 (W4A8, faster, noisier)')
    args = parser.parse_args(argv)

    session = EditSession.open(args.model, args.device, args.vae, args.trust_remote_code, kernels=not args.no_kernels, tiling=args.tiling,
                                 fp4=args.fp4, fp4_act=args.fp4_act, radio=args.radio)
    try:
        array, _ = session.fit(read_image(args.source))
    except ValueError as error:
        raise SystemExit(str(error))
    progress = None
    if args.stages:
        args.stages.mkdir(parents=True, exist_ok=True)

        def progress(step, steps, picture):
            if picture is not None:
                to_image(picture).save(args.stages / f'step-{step:03d}.png')

    result = session.edit(array, {'scene': args.scene, 'edit': args.edit, 'not': args.negation, 'note': args.note}, steps=args.steps, seed=args.seed,
                          outer=args.outer, inner=args.inner, progress=progress, preview_every=args.preview_every if args.stages else 0, effort=args.effort)
    Path(args.target).parent.mkdir(parents=True, exist_ok=True)
    to_image(result).save(args.target)
    print(f'{args.target}: {array.shape[1]}x{array.shape[0]}')


if __name__ == '__main__':
    main()
