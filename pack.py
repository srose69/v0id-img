#!/usr/bin/env python3
"""Pack a v0id-img checkpoint into an inference-only .srs bundle for edit_img.py, chat.py and serve.py.

  python pack.py runs/img-sft-.../best.pt                    # -> best.srs: NVFP4 stays NVFP4, otherwise fp32
  python pack.py best.pt -o model.srs --dtype fp16           # the dense weights in half precision
  python pack.py best.pt --dtype nvfp4                       # post-training NVFP4 of the experts and the attention (needs CUDA and nvfp4effma)

An .srs file is a stored zip: meta.json, config.json (the resolved model config), model.pt (the weights only, readable with torch.load) and tokenizer.json.
The masks of SwiMGLU are one bit per weight, NVFP4 weights are packed codes with block scales and amax. The optimizer, the balancing counters and the QAT
state are not in it. Loading needs neither mlops nor a GPU (training/imgbundle.py).
"""
import argparse
from pathlib import Path

import torch

from training import imgbundle


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('-o', '--output', type=Path, help='default: the checkpoint with the suffix .srs')
    parser.add_argument('--dtype', choices=('auto', 'fp32', 'fp16', 'nvfp4'), default='auto', help='auto: NVFP4 for a QAT checkpoint, fp32 otherwise')
    parser.add_argument('--tokenizer', type=Path, help='replace the tokenizer of the checkpoint (the vocabulary must have the same size)')
    args = parser.parse_args(argv)
    output = args.output or args.checkpoint.with_suffix('.srs')
    if output.exists():
        parser.error(f'refusing to overwrite {output}')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    try:
        imgbundle.write(checkpoint, output, args.dtype, args.tokenizer.read_text(encoding='utf-8') if args.tokenizer else None)
    except ValueError as error:
        parser.error(str(error))
    meta = imgbundle.read(output)[0]
    print(f"{output}: {output.stat().st_size / 2**20:.1f} MiB | {meta['name']} | {meta['dtype']} | stage={meta['stage']} step={meta['step']}")


if __name__ == '__main__':
    main()
