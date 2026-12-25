#!/usr/bin/env python3
"""Train v0id-img, the editor of pictures by a text command (training/imgtrain.py). One mode flag chooses what to do; without one it trains:

  python train.py --config configs/v0id-img-140m-a32m.yaml --make-dataset photos/ --out runs/dataset --stage sft
  python train.py --config configs/v0id-img-140m-a32m.yaml --build-tokenizer --dataset runs/dataset --tokenizer runs/tok.json
  python train.py --config configs/v0id-img-140m-a32m.yaml --dataset runs/dataset --tokenizer runs/tok.json --out runs/img
  python train.py --config configs/v0id-img-140m-a32m.yaml --evaluate runs/img/best.pt --dataset runs/dataset --out runs/report
"""
from training.imgtrain import main

if __name__ == '__main__':
    main()
