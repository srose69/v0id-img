"""What a config costs: its parameters by group and the FLOPs of one step of the sampler, from the config alone (the model is built on the meta device, so a
billion parameters take no memory).

  python -m model.budget configs/*.yaml            a table
  python -m model.budget configs/v0id-img-ref.yaml --tokens 576 --radio-dim 1152

The FLOPs are the matrix products and the attention scores of one velocity (all outer passes, every inner iteration), 2 per multiply-add; the norms, the activations,
the convolutions and the kernels' elementwise work are left out (a few per cent). Parameters of the bank, of ``W_S`` and of the embeddings are looked up, not
multiplied by every token, so they count in the total and not in the work.
"""
import argparse
from pathlib import Path

import torch

from .config import head_sizes, load_config
from .model import V0IDImg

PREFIX = 261                         # the keys of the prefix: the sink, 256 tokens of the prompt, 4 of the statistics (a default prompt)


def build_meta(cfg, radio_dim=1152):
    with torch.device('meta'):
        return V0IDImg(cfg, radio_dim=radio_dim)


def groups(model):
    """{group: parameters}: the bank, W_S, the embeddings, the routed experts, the shared experts, the attention, the text layers, the rest."""
    out = {'experts': 0, 'shared': 0, 'attention': 0, 'bank': 0, 'stat_projection': 0, 'embeddings': 0, 'text_layers': 0, 'other': 0}
    for name, p in model.named_parameters():
        n = p.numel()
        if '.moe.experts.' in name:
            out['experts'] += n
        elif '.shared.' in name:
            out['shared'] += n
        elif '.attn.' in name and name.startswith('blocks.'):
            out['attention'] += n
        elif name in ('bank.rows', 'vbank.rows'):
            out['bank'] += n
        elif name.startswith('stat_proj'):
            out['stat_projection'] += n
        elif name in ('embedding.weight', 'text_ple.token_table.weight'):
            out['embeddings'] += n
        elif name.startswith('text_layers.'):
            out['text_layers'] += n
        else:
            out['other'] += n
    return out


PER_TOKEN = ('noisy_in', 'source_in', 'radio_in', 'proj_out', 'readout', 'trunk_ple')


def active_parameters(model, cfg):
    """The weights one token meets in one iteration of the inner loop: everything of the blocks except the experts, of which ``top_k`` of ``experts`` (and the router of
    one iteration), and the layers that read and write every token (the embeddings of the source, the head). The tables of the banks, the embeddings and the layers
    of the prompt are looked up or run once per picture and are not counted; the reuse of the weights by the loops is not counted either (see the FLOPs)."""
    total = 0.0
    for name, p in model.named_parameters():
        if name.startswith('blocks.'):
            block = cfg.blocks[int(name.split('.')[1])]
            if '.moe.experts.' in name:
                total += p.numel() * block.ffn.top_k / block.ffn.experts
            elif name.endswith('.moe.router_weight'):
                total += p.numel() / p.shape[0]
            else:
                total += p.numel()
        elif name.split('.')[0] in PER_TOKEN:
            total += p.numel()
    return total


def step_flops(cfg, tokens, radio_dim=1152):
    """The FLOPs of one velocity of the trunk for ``tokens`` image tokens."""
    d, t = cfg.dim, tokens
    outer = cfg.loops.infer
    total_once = 2 * t * (2 * cfg.vae.token_channels * d + (radio_dim * d if cfg.radio is not None else 0))      # E_n, E_s, W_r
    per_pass = 2 * t * d * cfg.vae.token_channels                                                                  # the head
    for block in cfg.blocks:
        f, inner = block.ffn, block.loops.infer
        mult = 3 if f.kind == 'swiglu' else 6                                                                      # SwiMGLU: F and four masked products, and down
        mem = (cfg.bank.read_dim if block.memory and cfg.bank else 0) + (cfg.vbank.read_dim if block.vmemory and cfg.vbank else 0)
        expert = mult * d * f.hidden + f.hidden * mem
        once = (mult * d * block.shared.hidden if block.shared else 0)
        if block.attn is not None:
            a = block.attn
            projections = d * (a.heads * a.head_dim * 3 + 2 * a.kv_heads * a.head_dim) if a.kv_from is None else d * a.heads * a.head_dim * 3
            per_pass += 2 * t * projections + 4 * t * (PREFIX + t) * a.heads * a.head_dim                         # and the scores and the weighted values
        per_iteration = 3 * d * f.experts + f.top_k * expert
        if block.ssm is not None:
            per_iteration += 2 * d * block.ssm.rank + 2 * d * block.ssm.rank + 2 * d * block.ssm.state
        if block.memory and cfg.bank is not None:
            per_iteration += 2 * 300 * d                                                                           # the scores against ~300 candidate keys
        if block.vmemory and cfg.vbank is not None:
            v = cfg.vbank
            per_iteration += d * v.row_dim + v.slots * v.row_dim + v.row_dim * v.read_dim                           # the query, the scores against the K candidates, W_v
        per_pass += 2 * t * (once + inner * per_iteration)
    return total_once + outer * per_pass


def report(path, tokens=(576, 3600), radio_dim=1152):
    cfg = load_config(path, vocab_size=16384)
    model = build_meta(cfg, radio_dim)
    g = groups(model)
    total = sum(g.values())
    return {'name': cfg.name, 'total': total, 'active': active_parameters(model, cfg), 'groups': g, 'bank_rows': sum(head_sizes(cfg.bank)) if cfg.bank else 0, 'flops': {n: step_flops(cfg, n, radio_dim) for n in tokens},
            'blocks': len(cfg.blocks), 'dim': cfg.dim, 'experts': cfg.blocks[0].ffn.experts, 'top_k': cfg.blocks[0].ffn.top_k}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('configs', nargs='+', type=Path)
    parser.add_argument('--tokens', type=int, nargs='+', default=[576, 3600], help='image tokens: 576 is 512 x 288, 3600 is 1280 x 720')
    parser.add_argument('--radio-dim', type=int, default=1152)
    args = parser.parse_args(argv)
    print(f'{"config":28s} {"params":>8s} {"active":>8s} {"experts":>8s} {"banks":>7s} {"other":>7s}  ' + '  '.join(f'GFLOP/step @{n}' for n in args.tokens))
    for path in args.configs:
        r = report(path, args.tokens, args.radio_dim)
        g = r['groups']
        other = r['total'] - g['experts'] - g['bank']
        print(f"{r['name']:28s} {r['total'] / 1e6:7.1f}M {r['active'] / 1e6:7.1f}M {g['experts'] / 1e6:7.1f}M {g['bank'] / 1e6:6.1f}M {other / 1e6:6.1f}M  "
              + '  '.join(f"{r['flops'][n] / 1e9:{len(str(n)) + 12}.0f}" for n in args.tokens))


if __name__ == '__main__':
    main()
