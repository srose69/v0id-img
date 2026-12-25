"""The measurements of a v0id-img checkpoint: the accuracy of the colour (CIEDE2000), the preservation of the content (SSIM, PSNR), the identity
gate against the round trip of the VAE, the controllability (different commands, different pictures), the composition on held-out
combinations, the routes of the experts and the use of the bank. ``evaluate`` runs them on the records of a dataset and returns a report."""
import json
import math
import time
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from . import imgdata as ID
from . import imgdataset as DS
from . import imgprompt as P
from . import imgteacher as T
from .imgrun import edit, load_checkpoint, model_sources


# ------------------------------------------------------------------------------------------------------------------ pictures
def psnr(a, b):
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return float('inf') if mse == 0 else 10 * math.log10(1.0 / mse)


def ssim(a, b, window=11, sigma=1.5):
    """Structural similarity of two float pictures [H, W, 3] in [0, 1]: the mean over the channels of the usual Gaussian-window SSIM."""
    x = torch.as_tensor(np.asarray(a), dtype=torch.float32).permute(2, 0, 1)[None]
    y = torch.as_tensor(np.asarray(b), dtype=torch.float32).permute(2, 0, 1)[None]
    coords = torch.arange(window, dtype=torch.float32) - window // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    kernel = (g[:, None] * g[None, :] / g.sum() ** 2).expand(3, 1, window, window)
    blur = lambda t: F.conv2d(t, kernel, groups=3)
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float((((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))).mean())


def delta_e00(lab1, lab2):
    """CIEDE2000 (Sharma, Wu, Dalal 2005) between two arrays of Lab colours [..., 3]; kL = kC = kH = 1."""
    L1, a1, b1 = (np.asarray(lab1, np.float64)[..., i] for i in range(3))
    L2, a2, b2 = (np.asarray(lab2, np.float64)[..., i] for i in range(3))
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cbar7 = ((c1 + c2) / 2) ** 7
    g = 0.5 * (1 - np.sqrt(cbar7 / (cbar7 + 25.0 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, c2p - c1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(c1p * c2p == 0, 0.0, dh)
    dHp = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh / 2))
    Lbar, Cbar = (L1 + L2) / 2, (c1p + c2p) / 2
    hsum, hdiff = h1p + h2p, np.abs(h1p - h2p)
    hbar = np.where(c1p * c2p == 0, hsum, np.where(hdiff <= 180, hsum / 2, np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)))
    t = (1 - 0.17 * np.cos(np.radians(hbar - 30)) + 0.24 * np.cos(np.radians(2 * hbar)) + 0.32 * np.cos(np.radians(3 * hbar + 6))
         - 0.20 * np.cos(np.radians(4 * hbar - 63)))
    sl = 1 + 0.015 * (Lbar - 50) ** 2 / np.sqrt(20 + (Lbar - 50) ** 2)
    sc, sh = 1 + 0.045 * Cbar, 1 + 0.015 * Cbar * t
    rt = -2 * np.sqrt(Cbar ** 7 / (Cbar ** 7 + 25.0 ** 7)) * np.sin(np.radians(60 * np.exp(-(((hbar - 275) / 25) ** 2))))
    return np.sqrt((dLp / sl) ** 2 + (dCp / sc) ** 2 + (dHp / sh) ** 2 + rt * (dCp / sc) * (dHp / sh))


def color_error(a, b):
    """CIEDE2000 between two pictures [H, W, 3] in [0, 1]: mean and 95th percentile over the pixels."""
    e = delta_e00(P.srgb_to_lab(a), P.srgb_to_lab(b))
    return float(e.mean()), float(np.percentile(e, 95))


# ------------------------------------------------------------------------------------------------------------------ routes and the bank
class RouteProbe:
    """Records, for every (block, iteration), the experts chosen for every token and the slots of the bank that were read, while it is active."""
    def __init__(self, model):
        self.model, self.routes, self.bank = model, defaultdict(list), {'selected': 0, 'candidates': 0}
        self._patched = []

    def __enter__(self):
        for block in self.model.blocks:
            moe, original = block.moe, block.moe.observe

            def observe(indices, r, original=original, key=block.index):
                original(indices, r)
                self.routes[(key, r)].append(indices.detach().long().cpu())
            moe.observe = observe
            self._patched.append((moe, 'observe'))
        if self.model.bank is not None:
            bank, original = self.model.bank, self.model.bank.note

            def note(slots, valid, chosen, original=original):
                index = chosen.reshape(chosen.shape[0], -1)
                picked = slots.gather(1, index.clamp_min(0)).masked_fill(index < 0, -1)
                self.bank['selected'] += int(torch.unique(picked[picked >= 0]).numel())
                self.bank['candidates'] += int(torch.unique(slots[valid]).numel())
                original(slots, valid, chosen)
            bank.note = note
            self._patched.append((bank, 'note'))
        return self

    def __exit__(self, *exc):
        for module, name in self._patched:
            module.__dict__.pop(name, None)

    def report(self):
        """overlap: the share of the experts of an iteration that were also in the set of the previous one (at most (k - min_new) / k);
        entropy: of the load of the experts, as a share of the maximum log(E); bank_use: the share of the candidate slots that were read."""
        per, overlaps = {}, []
        experts = {b.index: b.moe.experts_n for b in self.model.blocks}
        for (block, r), chunks in sorted(self.routes.items()):
            indices = torch.cat(chunks)
            counts = torch.bincount(indices.reshape(-1), minlength=experts[block]).float()
            p = counts / counts.sum()
            entry = {'entropy': float(-(p[p > 0] * p[p > 0].log()).sum() / math.log(experts[block])), 'max_share': float(p.max())}
            if r >= 2 and (block, r - 1) in self.routes:
                previous = torch.cat(self.routes[(block, r - 1)])
                entry['overlap_with_previous'] = float((indices[..., :, None] == previous[..., None, :]).any(-1).float().mean())
                overlaps.append(entry['overlap_with_previous'])
            per[f'block{block + 1}/iteration{r}'] = entry
        use = self.bank['selected'] / self.bank['candidates'] if self.bank['candidates'] else None
        return {'routes': per, 'mean_overlap': float(np.mean(overlaps)) if overlaps else None, 'bank_use': use}


# ------------------------------------------------------------------------------------------------------------------ evaluation
def _items(dataset, crop, split, limit):
    """The pictures an evaluation edits, from a dataset. ``val``: the first phrasing of every record of the validation photos and of the held-out combinations (the composition test)
    of every photo, which training never meets; ``train``: the records that training meets. The source is the photo cut to ``crop`` at the centre, the target is what the teacher
    makes of it, both on the 8-bit grid; ``limit`` records are spread over the whole."""
    from PIL import Image
    _, records, root = DS.read(dataset)
    files = DS.photos_of(root)
    chosen = []
    for record in records:
        program = T.Program.from_dict(record['program'])
        held = T.is_held_out(program)
        if (record['split'] == 'val' or held) if split == 'val' else (record['split'] == 'train' and not held):
            chosen.append((record, program, held))
    if not chosen:
        raise SystemExit(f'{dataset}: no records for the split {split!r}')
    chosen.sort(key=lambda item: (item[0]['source'], json.dumps(item[0]['program'], sort_keys=True)))
    if limit and limit < len(chosen):
        chosen = chosen[::max(1, len(chosen) // limit)][:limit]
    for record, program, held in chosen:
        with Image.open(files[record['source']]) as image:
            x = ID.cover_crop(image, *crop)
        y = np.rint(np.clip(T.execute(program, x), 0, 1) * 255) / 255.0
        yield {'x': x, 'y': y, 'fields': dict(record['prompts'][0]), 'program': program, 'source': record['source'], 'held_out': held, 'kind': T.kind_of(program)}


@torch.no_grad()
def evaluate(checkpoint, dataset, crop=(512, 288), split='val', limit=None, steps=None, device='cpu', vae=None, trust_remote_code=False, seed=0, outer=None, inner=None, radio=None):
    """-> a report (dict). The checkpoint carries its config and tokenizer; the codec and RADIO come from the config; the pictures come from ``dataset`` (``_items``)."""
    from .imgcodec import make_codec, make_radio
    device = torch.device(device)
    model, cfg, tokenizer, payload = load_checkpoint(checkpoint, device)
    vae, radio = model_sources(checkpoint, payload, cfg, vae, radio)
    codec, radio = make_codec(cfg, vae, device), make_radio(cfg, trust_remote_code, device, radio)
    hasher = P.BankHasher(tokenizer, cfg.bank) if cfg.bank is not None else None
    vhasher = P.VGramHasher(tokenizer, cfg.vbank) if cfg.vbank is not None else None
    rows, by_source = [], defaultdict(list)
    started = time.monotonic()
    with RouteProbe(model) as probe:
        for item in _items(dataset, crop, split, limit):
            out = edit(model, cfg, codec, radio, tokenizer, hasher, item['x'], item['fields'], steps=steps, seed=seed, outer=outer, inner=inner, device=device, vhasher=vhasher)
            row = {'kind': item['kind'], 'held_out': item['held_out'], 'psnr_target': psnr(out, item['y']), 'ssim_source': ssim(out, item['x']),
                   'ssim_target': ssim(out, item['y'])}
            row['de00_mean'], row['de00_p95'] = color_error(out, item['y'])
            row['de00_unedited'], _ = color_error(item['x'], item['y'])               # what doing nothing would score
            if item['program'].identity:                                                # the identity gate: against the ceiling of the VAE
                tokens, grid = codec.encode(torch.from_numpy(item['x']).permute(2, 0, 1)[None].float().to(device) * 2 - 1)
                ceiling = (codec.decode(tokens, grid) * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
                row['identity_psnr'], row['vae_roundtrip_psnr'] = psnr(out, item['x']), psnr(ceiling, item['x'])
            rows.append(row)
            by_source[item['source']].append((out, item['y'], item['fields']['edit']))
        seconds = time.monotonic() - started
    return {'checkpoint': str(checkpoint), 'step': payload.get('step'), 'split': split, 'samples': len(rows), 'seconds_per_picture': seconds / max(1, len(rows)),
            'color': _color_summary(rows), 'content': {'ssim_source': _mean(rows, 'ssim_source'), 'ssim_target': _mean(rows, 'ssim_target')},
            'identity_gate': {'identity_psnr': _mean(rows, 'identity_psnr'), 'vae_roundtrip_psnr': _mean(rows, 'vae_roundtrip_psnr'),
                              'pairs': sum('identity_psnr' in r for r in rows)},
            'controllability': _controllability(by_source), 'composition': _composition(rows), 'routes': probe.report() if probe.routes else {}}


def _mean(rows, key, where=lambda r: True):
    values = [r[key] for r in rows if key in r and where(r) and math.isfinite(r[key])]
    return float(np.mean(values)) if values else None


def _color_summary(rows):
    edits = lambda r: r['kind'] != 'identity'
    return {'de00_mean': _mean(rows, 'de00_mean', edits), 'de00_p95': _mean(rows, 'de00_p95', edits), 'de00_unedited': _mean(rows, 'de00_unedited', edits),
            'psnr_target': _mean(rows, 'psnr_target', edits),
            'by_kind': {k: _mean(rows, 'de00_mean', lambda r, k=k: r['kind'] == k) for k in sorted({r['kind'] for r in rows})}}


def _controllability(by_source):
    """For every source with several commands: the mean difference between the pictures the commands produced against the difference between their
    targets. A model that ignores the command has a ratio near 0, a model that follows it near 1."""
    ours, targets = [], []
    for items in by_source.values():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[i][2] != items[j][2]:
                    ours.append(float(np.abs(items[i][0] - items[j][0]).mean()))
                    targets.append(float(np.abs(items[i][1] - items[j][1]).mean()))
    ratio = (np.mean(ours) / np.mean(targets)) if targets and np.mean(targets) > 0 else None
    return {'pairs': len(ours), 'output_difference': float(np.mean(ours)) if ours else None, 'target_difference': float(np.mean(targets)) if targets else None,
            'ratio': float(ratio) if ratio is not None else None}


def _composition(rows):
    held = [r for r in rows if r['held_out']]
    seen = [r for r in rows if not r['held_out'] and r['kind'] in ('blend', 'preset_ops')]
    return {'held_out_samples': len(held), 'de00_held_out': _mean(held, 'de00_mean'), 'de00_seen_combinations': _mean(seen, 'de00_mean')}


def format_report(report):
    c, g, k, o = report['color'], report['identity_gate'], report['controllability'], report['composition']
    f = lambda v, p=3: 'n/a' if v is None else f'{v:.{p}f}'
    lines = [f"v0id-img checkpoint {report['checkpoint']} (step {report['step']}), {report['samples']} samples of {report['split']}, {report['seconds_per_picture']:.2f} s per picture",
             f"colour      : dE00 {f(c['de00_mean'])} (p95 {f(c['de00_p95'])}), doing nothing scores {f(c['de00_unedited'])}; PSNR to the target {f(c['psnr_target'], 2)} dB",
             f"content     : SSIM to the source {f(report['content']['ssim_source'])}, to the target {f(report['content']['ssim_target'])}",
             f"identity    : PSNR {f(g['identity_psnr'], 2)} dB over {g['pairs']} pairs, ceiling of the VAE round trip {f(g['vae_roundtrip_psnr'], 2)} dB",
             f"commands    : {k['pairs']} pairs, outputs differ by {f(k['output_difference'])}, targets by {f(k['target_difference'])}, ratio {f(k['ratio'], 2)}",
             f"composition : held-out dE00 {f(o['de00_held_out'])} ({o['held_out_samples']} samples), seen combinations {f(o['de00_seen_combinations'])}"]
    if report['routes']:
        lines.append(f"routes      : overlap of consecutive iterations {f(report['routes']['mean_overlap'])}, bank slots read {f(report['routes']['bank_use'])}")
    return '\n'.join(lines)
