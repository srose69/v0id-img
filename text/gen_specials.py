"""Writes the special tokens and the chat format constants of training/chatml.py into the C text layer: the block between `BEGIN GENERATED specials` and
`END GENERATED specials` in text/c/v0id_text.h (a test fails if it is out of date). The tokens are those of Qwen4 (ids 0-32) and the ones of the v0id-img
prompt after them (the fields, the statistics block, the 32 quantization levels), all in one list.

  python text/gen_specials.py            rewrite the block
  python text/gen_specials.py --check    exit 1 if the block differs from what would be written
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training import chatml as C  # noqa: E402

BEGIN, END = 'BEGIN GENERATED specials (text/gen_specials.py from training/chatml.py, do not edit)', 'END GENERATED specials'
EFFORT_NAMES = [e.upper() for e in C.EFFORTS]
ROLE_NAMES = [r.upper() for r in C.ROLES]
FORMAT = [('SYSTEM', 'system\nReasoning effort is set to '), ('ASSISTANT', 'assistant\n'), ('TOOL', 'tool\n'), ('NEWLINE', '\n'),
          ('TOOLS_HEAD', C.TOOLS_HEAD), ('TOOLS_MID', C.TOOLS_MID), ('TOOLS_EXAMPLE', C.TOOLS_EXAMPLE)]


def token_name(token):
    core = token.strip('<>|/').strip('|')
    return ('END_' if token.startswith('</') else '') + core.upper()


NAMES = [token_name(t) for t in C.SPECIAL_TOKENS]
assert len(set(NAMES)) == len(NAMES)
BANNED = C.banned_ids()


def c_block():
    lines = ['enum {']
    lines += [f'    V0T_{n} = {i},' for i, n in enumerate(NAMES)] + [f'    V0T_SPECIALS = {len(NAMES)}', '};']
    lines += ['enum { V0T_PAD = V0T_ENDOFTEXT, V0T_EOS = V0T_IM_END };',
              'enum { ' + ', '.join(f'V0T_ROLE_{r} = {i}' for i, r in enumerate(ROLE_NAMES)) + ' };',
              'enum { ' + ', '.join(f'V0T_EFFORT_{e} = {i}' for i, e in enumerate(EFFORT_NAMES)) + ' };',
              f'#define V0T_N_BANNED {len(BANNED)}',
              'static const int32_t V0T_BANNED[V0T_N_BANNED] = {' + ', '.join(map(str, BANNED)) + '};']
    lines += [f'#define V0T_FMT_{n} {json.dumps(s)}' for n, s in FORMAT]
    lines += ['#define V0T_EFFORTS {' + ', '.join(json.dumps(e) for e in C.EFFORTS) + '}']
    return '\n'.join(lines)


# path -> (block text, comment opener, comment closer)
TARGETS = {
    'text/c/v0id_text.h': (c_block, '/* ', ' */'),
}


def replace_block(text, body, open_, close):
    begin, end = f'{open_}{BEGIN}{close}', f'{open_}{END}{close}'
    a, b = text.find(begin), text.find(end)
    if a < 0 or b < a:
        raise SystemExit(f'markers "{BEGIN}" / "{END}" not found')
    return text[:a] + begin + '\n' + body + '\n' + text[b:]


def main():
    check = '--check' in sys.argv
    stale = []
    for rel, (render, open_, close) in TARGETS.items():
        path = ROOT / rel
        old = path.read_text(encoding='utf-8')
        new = replace_block(old, render(), open_, close)
        if new != old:
            stale.append(rel)
            if not check:
                path.write_text(new, encoding='utf-8')
    if check and stale:
        print('out of date:', ', '.join(stale), '(run python text/gen_specials.py)')
        sys.exit(1)
    print('specials: ' + ('up to date' if check else f'{len(TARGETS)} files, {len(NAMES)} tokens'))


if __name__ == '__main__':
    main()
