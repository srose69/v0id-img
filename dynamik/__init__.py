"""Dynamic kernels: the build of the CUDA kernels of v0id-img (build.py: nvcc, the cache, a file lock) and their generator and loader (cuda_img.py), the NVFP4
decoder (nvfp4.py). Hand-written primitives live in ``primitives/cuda/``; the generated source composes them with the constants of the model."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
