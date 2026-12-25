"""Turn darktable styles (``.dtstyle``, what the Styles module exports and the packs of styles are made of) into presets of the ``darktable`` backend of v0id-img.

    python tools/dtstyle_to_preset.py STYLE_OR_FOLDER [...] --out presets/darktable

For each style it writes ``<name>_darktable.xmp`` (the same modules and parameters as a history that ``darktable-cli`` applies), ``<name>_darktable_command.txt`` and a file of phrases
``<name>_darktable_phrases.txt`` with the name of the style in five languages. The phrases are a start: say in them what the look is (docs/guide.md, "Presets"). The name of a preset is
the part of the name of the style after ``|`` (a pack writes ``pack - Group|Look``), as lower case letters, digits and underscores.
"""
import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import quoteattr

ROOT = Path(__file__).resolve().parent.parent
HEAD = ('<?xml version="1.0" encoding="UTF-8"?>\n<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:darktable="http://darktable.sf.net/" xmp:Rating="1" darktable:xmp_version="5" darktable:raw_params="0"\n'
        ' darktable:auto_presets_applied="1" darktable:history_end="%d"><darktable:history><rdf:Seq>\n')
TAIL = '</rdf:Seq></darktable:history></rdf:Description></rdf:RDF></x:xmpmeta>\n'
ITEM = ('<rdf:li darktable:num="%d" darktable:operation=%s darktable:enabled=%s darktable:modversion=%s darktable:params=%s\n'
        ' darktable:multi_name=%s darktable:multi_priority=%s darktable:blendop_version=%s darktable:blendop_params=%s/>\n')
COMMAND = 'darktable-cli {src} %s {dst} --core --configdir {tmp}/dt --library :memory:\ntimeout: 180\n'
PHRASES = {'ru': ('{n}', 'вид {n}', 'примени стиль {n}'), 'es': ('{n}', 'aspecto {n}', 'aplica el estilo {n}'), 'de': ('{n}', '{n}-Look', 'wende den Stil {n} an'),
           'fr': ('{n}', 'look {n}', 'applique le style {n}')}


def convert(style, out, overwrite=False):
    """One ``.dtstyle`` -> its three files in ``out``; -> the name of the preset."""
    root = ET.parse(style).getroot()
    title = (root.findtext('info/name') or style.stem).split('|')[-1].strip()
    name = re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_')
    if not re.fullmatch(r'[a-z][a-z0-9_]*', name):
        raise ValueError(f'{style}: the name {title!r} makes no name of a preset (it must start with a letter)')
    if (out / f'{name}_darktable.xmp').exists() and not overwrite:
        raise FileExistsError(f'{style}: {name}_darktable.xmp is already in {out} (another style of the same name, or --overwrite)')
    plugins = sorted(root.findall('style/plugin'), key=lambda p: int(p.findtext('num')))
    if not plugins:
        raise ValueError(f'{style}: no modules in the style')
    items = []
    for i, plugin in enumerate(plugins):
        field = lambda tag: quoteattr(plugin.findtext(tag) or '')
        items.append(ITEM % (i, field('operation'), field('enabled'), field('module'), field('op_params'), field('multi_name'), field('multi_priority'), field('blendop_version'),
                             field('blendop_params')))
    xmp = out / f'{name}_darktable.xmp'
    shown = xmp.resolve().relative_to(ROOT) if xmp.resolve().is_relative_to(ROOT) else xmp.resolve()                       # commands run in the folder of the repository
    xmp.write_text(HEAD % len(items) + ''.join(items) + TAIL)
    (out / f'{name}_darktable_command.txt').write_text(COMMAND % shown)
    lines = ['# What a person would say for this look, a phrase a line; [ru], [es], [de], [fr] start the phrases of another language. The first of each language is its short name.',
             f'# Made from the darktable style {title!r} by tools/dtstyle_to_preset.py: say in your own words what the look is.',
             title, f'{title} look', f'apply the {title} style']
    for lang, texts in PHRASES.items():
        lines += [f'[{lang}]'] + [t.format(n=title) for t in texts]
    (out / f'{name}_darktable_phrases.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return name


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('styles', nargs='+', type=Path, help='.dtstyle files, or folders of them')
    p.add_argument('--out', type=Path, required=True, help='the folder of presets to write to (made if it is not there)')
    p.add_argument('--overwrite', action='store_true', help='replace the files of a preset that is already there')
    args = p.parse_args(argv)
    files = sorted(f for path in args.styles for f in ([path] if path.is_file() else path.rglob('*.dtstyle')))
    if not files:
        p.error('no .dtstyle files')
    args.out.mkdir(parents=True, exist_ok=True)
    names = []
    for style in files:
        name = convert(style, args.out, args.overwrite)
        if name in names:
            raise SystemExit(f'{style}: the name {name!r} is made by another style too')
        names.append(name)
    print(f'{len(names)} presets in {args.out}: ' + ', '.join(names[:8]) + (' ...' if len(names) > 8 else ''))
    return names


if __name__ == '__main__':
    main()
