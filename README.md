# Face relighting dataset research

This branch records the PhotoCraft teacher experiment for v0id-img. The model
and training interface are not available in this repository yet. The dataset
schema in this branch is a proposed interchange format and is not a tested
v0id-img loader.

Each record identifies an RGB input, a mask, a target, a source-level split,
scene description `p`, edit instruction `q`, recipe, source attribution and
SHA-256 digests. The targets are identity, a 50% curve and a 100% curve.
Preserve all variants and all photographs of the same person in one split.

The existing local pilot has five accepted source images, three in training,
one in development and one in test. It is suitable for a loader smoke test,
not model training or an evaluation of generalization. The original source
images and generated pairs are not committed here. Their licensing and usage
rights must be retained for any future distribution.

PhotoCraft CLI 0.23.1 is the teacher. Its current face detector and elliptical
mask fail on some profiles and occluded faces. A hand-drawn polygon produced a
visible transition. Do not accept those cases based on a zero-clipping metric
alone. Review full images and mask boundaries, include occluders and hair in
the review, and reject unsuitable masks. Report any visible effect on the
background even inside the mask. Verify the pixel metrics in the masks and
retain reviewer decisions separately from regenerated manifests.

Current sampling, mask inspection and initial outputs are documented in the
local PhotoCraft expansion. The proposed next step is a face-part segmentation
baseline followed by manual inspection. The model should distinguish skin,
hair, background and occlusions. The BiSeNet/CelebAMask-HQ option has a
research-only training-data limitation recorded by its model card, so verify
fitness for the intended use before adopting its outputs. Compare it with the
existing ellipses on the same held-out difficult cases, including profile,
hair, hands and glasses. A segmentation model output is a candidate mask,
not a ground truth.

No model training was run as part of this branch. Before training, establish
the actual v0id-img input contract, the path for encoding real photos,
zero-edit reconstruction quality and whether masks are supported as an input.

## Candidate face parsing check

`segment_candidate.py` runs facexlib BiSeNet 0.3.0 on CPU against a manually
selected crop. It verifies the upstream weight SHA-256, keeps facial labels and
excludes glasses, hair, background and neck. The result requires manual review.
Tested on the hand-occluded sample, the parser labelled part of the hand as
face, so that candidate was rejected. The output must not enter the training
set merely because the operation completed.

The separate public [v0id](https://github.com/srose69/v0id) project currently
describes text language-model training. It does not establish an image editing
input contract for this branch. Its repository states Apache 2.0 plus Commons
Clause. This experiment does not copy its implementation.
