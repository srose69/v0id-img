#!/usr/bin/env python3
"""Train v0id-img, the editor of pictures by a text command (training/imgtrain.py). One mode flag chooses what to do; without one it trains:

  python train.py --config configs/v0id-img-125m-a35m.yaml --build-tokenizer --tokenizer runs/tok/tokenizer.json
  python train.py --config configs/v0id-img-125m-a35m.yaml --prepare photos/ --cache runs/cache --stage sft
  python train.py --config configs/v0id-img-125m-a35m.yaml --cache runs/cache --tokenizer runs/tok/tokenizer.json --out runs/img
  python train.py --config configs/v0id-img-125m-a35m.yaml --evaluate runs/img/best.pt --cache runs/cache --out runs/report
"""
from training.imgtrain import main

if __name__ == '__main__':
    main()
