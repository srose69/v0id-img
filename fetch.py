#!/usr/bin/env python3
"""Download what the model runs on besides its own weights (the FLUX.2 VAE, C-RADIO, donors of the initialisation) and check the libraries they need (training/imgfetch.py).

  python fetch.py --list
  python fetch.py --check
  python fetch.py train                       # the VAE and C-RADIO into data/models/
  python fetch.py donor-b donor              # a donor, the VAE it was trained with and the code that runs it
"""
import sys

from training.imgfetch import main

if __name__ == '__main__':
    sys.exit(main())
