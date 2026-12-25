"""Readable terminal / train.log text plus lossless history.jsonl events. A step is a small block: a line with the progress bar, then a row for each kind of number (the losses, the anchors,
the schedule, the speed). The columns line up from row to row, from step to step and between a step and a validation: the same term is in the same place, the ``color`` of the anchors under the
``color`` of the loss. An arrow after a number says which way is better, ``↓`` the lower and ``↑`` the higher, and none that it is not a matter of better or worse; in a terminal a number is
green when it moved the better way since the last line of its kind and red when it moved the worse way (``NO_COLOR`` turns the colour off, train.log never has it)."""
import json
import os
import sys
import time
from pathlib import Path

BAR = 24
ROW, LABEL, VALUE = 9, 5, 9                            # the widths of the name of a row, of the name of a number and of a number: a column is LABEL + VALUE + 2, the same in every row
TERMS = ('fm', 'color', 'stat', 'align')               # the terms of the loss of an image model, in the columns after the total
ANCHORS = ('anchor', 'anchor_color', 'anchor_pos', 'anchor_level')          # the terms of the anchors (docs/config.md, train.loss.anchor), in the columns under fm, color, stat and align
NAMES = {'anchor': 'flow', 'anchor_color': 'color', 'anchor_pos': 'pos', 'anchor_level': 'level'}
CODES = {'dim': '2', 'bold': '1', 'green': '32', 'cyan': '36', 'yellow': '33', 'red': '31'}
ARROWS = {-1: '↓', 0: ' ', 1: '↑'}
INDENT = ' ' * 12


def duration(seconds):
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def paint(text, color, *styles):
    """``text`` in the given styles when ``color`` is on."""
    return f"\033[{';'.join(CODES[s] for s in styles)}m{text}\033[0m" if color and styles else text


def bar(fraction, color):
    filled = round(BAR * fraction)
    return paint('█' * filled, color, 'green') + paint('░' * (BAR - filled), color, 'dim')


def cell(label, number, direction=-1, shown=None):
    return (label, number, direction, f'{number:.4f}' if shown is None else shown)


def anchors_total(terms, loss):
    """What the anchors add to the total loss, by the coefficients of the run (``loss``: the ``train.loss`` section): the weight of the anchors on the flow loss, the colour at the anchors and the
    position and the level, or None when the run has no anchors or the coefficients are not known."""
    anchor = (loss or {}).get('anchor')
    if not anchor or not any(k.startswith('anchor') for k in terms):
        return None
    return loss['fm'] * terms.get('anchor', 0.0) + anchor['color'] * terms.get('anchor_color', 0.0) + anchor['position'] * (terms.get('anchor_pos', 0.0) + terms.get('anchor_level', 0.0))


def loss_rows(terms, total=None, anchors=None):
    """The terms of a loss -> [('loss', cells), ('anchors', cells)]; a cell is (name, number, direction, shown) or None for a column that is empty. Every term is a loss, lower is better.
    ``total``: the whole loss, ``anchors``: the part of it that the anchors are (the first column of their row)."""
    loss = [cell('total', total) if total is not None else None] + [cell(k, terms[k]) if k in terms else None for k in TERMS]
    loss += [cell(k, terms[k]) for k in sorted(terms) if k not in TERMS and not k.startswith('anchor')]
    anchors = [cell('total', anchors) if anchors is not None else None] + [cell(NAMES[k], terms[k]) if k in terms else None for k in ANCHORS]
    anchors += [cell(k.removeprefix('anchor_'), terms[k]) for k in sorted(terms) if k.startswith('anchor') and k not in ANCHORS]
    rows = [('loss', loss), ('anchors', anchors)]
    return [(name, cells) for name, cells in rows if any(cells)]


def table(rows, color, previous, event):
    """Rows ``[(name, cells)]`` -> lines. A number is in the colour of how it moved since ``previous[(event, name, label)]``."""
    lines = []
    for name, cells in rows:
        for start in range(0, len(cells), 5):
            parts = []
            for item in cells[start:start + 5]:
                if item is None:
                    parts.append(' ' * (LABEL + VALUE + 2))
                    continue
                label, number, direction, shown = item
                before = previous.get((event, name, label))
                style = ()
                if direction and before is not None and number != before:
                    style = ('green',) if (number < before) == (direction < 0) else ('red',)
                parts.append(' ' + paint(f'{label:<{LABEL}}', color, 'dim') + ' ' + paint(f'{shown:>{VALUE - 1}}', color, *style) + (paint(ARROWS[direction], color, 'dim') if direction else ' '))
            rule = paint('│', color, 'dim')
            lines.append(INDENT + (paint(f'{name if start == 0 else "":<{ROW}}', color, 'dim') + rule + rule.join(parts)).rstrip())
    return lines


def remember(previous, event, rows):
    for name, cells in rows:
        for item in cells:
            if item is not None:
                previous[(event, name, item[0])] = item[1]


def best_of(v):
    """The monitored value of a validation or finished event: ``best_nll`` of a text model, ``best_loss`` of an image model."""
    return v['best_nll'] if 'best_nll' in v else v['best_loss']


def metric_rows(m, loss=None):
    """The numbers of a validation or a test: an image model's terms of the loss and of the anchors, or a text model's loss, perplexity and top-1."""
    if 'nll' in m:
        return [('loss', [cell('loss', m['nll']), cell('ppl', m['perplexity'], -1, f"{m['perplexity']:,.1f}"), cell('top1', m['top1'], 1, f"{m['top1']:.1%}"),
                          cell('tokens', m['tokens'], 0, f"{m['tokens']:,}")])]
    return loss_rows(m, anchors=anchors_total(m, loss))


def metrics_text(m):
    return '  '.join(f'{item[0]} {item[3]}' for _, cells in metric_rows(m) for item in cells if item)


class RunLogger:
    def __init__(self, output, json_lines=False):
        self.output, self.json_lines = Path(output), json_lines
        self.started, self.steps, self.patience, self.epochs = time.monotonic(), 0, 0, None
        self.color = sys.stdout.isatty() and not os.environ.get('NO_COLOR')
        self.previous = {}                             # the last number of every column, what the colour of the next one is judged by
        self.loss = None                               # the coefficients of the losses of the run (the ``train.loss`` section), from the start event

    def __call__(self, event, **v):
        blank = '' if event == 'start' else '\n'                  # a blank line between two blocks, and between the header and the first
        line = blank + self.render(event, v)
        shown = blank + self.render(event, v, color=True) if self.color and not self.json_lines else line
        with (self.output / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps({'event': event, **v}, ensure_ascii=False, allow_nan=False) + '\n')
        with (self.output / 'train.log').open('a', encoding='utf-8') as f:
            f.write(line + '\n')
        print(json.dumps({'event': event, **v}, ensure_ascii=False) if self.json_lines else shown, flush=True)
        remember(self.previous, event, self.rows(event, v))

    def rows(self, event, v):
        """The rows of a train or validation event."""
        if event == 'validation':
            return metric_rows(v['validation'], self.loss)
        if event != 'train':
            return []
        schedule = [cell('lr', v['lr'], 0, f"{v['lr']:.2e}"), cell('grad', v['grad_norm'], 0, f"{v['grad_norm']:.3f}")]
        if 'epoch' in v:
            schedule.append(cell('epoch', v['epoch'], 0, f"{v['epoch']:.2f}" + (f"/{self.epochs:.2f}" if self.epochs else '')))      # the last column of its row: it may be wider
        if 'nll' in v:
            rows = [('loss', [cell('loss', v['nll'])])]
            speed = [cell('tgt/s', v['tokens_per_second'], 1, f"{v['tokens_per_second']:,.0f}")]
        else:
            rows = loss_rows(v['terms'], v['loss'], anchors_total(v['terms'], self.loss))
            speed = [cell('img/s', v['samples_per_second'], 1, f"{v['samples_per_second']:.2f}")]
        if v.get('peak_gpu_mib') is not None:
            speed.append(cell('mem', v['peak_gpu_mib'], -1, f"{v['peak_gpu_mib'] / 1024:.2f} GiB"))
        return rows + [('schedule', schedule), ('speed', speed)]

    def render(self, event, v, color=False):
        seconds = v.get('seconds', time.monotonic() - self.started)
        prefix = paint(f'[{duration(seconds)}]', color, 'dim')
        label = lambda name: paint(f'{name:<7}', color, 'dim')
        if event == 'start':
            self.started, self.steps, self.patience = time.monotonic(), v['steps'], v['patience']
            self.epochs = (v.get('budget') or {}).get('planned_epochs')
            self.loss = v.get('loss')
            title = (f"{v['stage'].upper()}   {v['model']}   {v['parameters'] / 1e6:.2f}M parameters   {v['device']}   "
                     f"{v['optimizer']}{' (NVFP4 QAT)' if v['qat'] else ''}")
            lines = [f"━━━ {paint(title, color, 'bold')} ━━━",
                     f"  {label('train')}  {v['steps']:,} steps   batch {v['batch_size']} x {v['grad_accum']}   lr {v['lr']:.2e}   warmup {v['warmup']}"]
            data = [f'{k:<11}{x if isinstance(x, str) else json.dumps(x)}' for k, x in v['data'].items()]
            lines += [f"  {label('data' if i == 0 else '')}  {text}" for i, text in enumerate(data)]
            if v.get('budget'):
                b = v['budget']
                lines.append(f"  {label('budget')}  {b['train_target_tokens']:,} target tokens per pass over the data ({b['per_parameter']:.2f} per parameter)")
                lines.append(f"  {label('')}  {v['steps']:,} steps see {b['planned_target_tokens']:,} = TPP {b['tpp']:.2f} over {b['planned_epochs']:.2f} epochs")
            if self.loss:
                l, c, a = self.loss, self.loss['color'], self.loss['anchor']
                lines.append(f"  {label('loss')}  fm {l['fm']:g}   colour lab {c['lab']:g} de {c['de']:g} stats {c['stats']:g}   stat head {l['stat_head']:g}   align {l['align']:g}")
                lines.append(f"  {label('')}  total = fm + colour + stat + align, each by its coefficient, + the anchors")
                lines.append(f"  {label('anchors')}  " + (f"weight {a['weight']:g}   color {a['color']:g}   position {a['position']:g}   ({a['per_token']:g} per token, radius {a['radius']} px, coverage {a['coverage']:g}, "
                                                          f"tolerance {a['tolerance']:g} px)" if a['weight'] or a['color'] or a['position'] else 'off'))
            lines.append(f"  {label('output')}  {v['output']}")
            if v.get('init'):
                lines.append(f"  {label('init')}  {v['init']} (fresh optimizer)")
            lines.append(f"  {label('arrows')}  {paint('↓', color, 'bold')} lower is better   {paint('↑', color, 'bold')} higher is better   no arrow: not a matter of better or worse")
            lines.append(f"  {label('colour')}  {paint('green', color, 'green')} better and {paint('red', color, 'red')} worse than the last line of its kind")
            return '\n'.join(lines)
        if event == 'train':
            fraction = v['step'] / self.steps
            head = (f"{prefix}  {paint('TRAIN', color, 'bold', 'cyan')} {v['step']:>{len(str(self.steps))}} / {self.steps}   {bar(fraction, color)} "
                    f"{paint(f'{fraction:4.0%}', color, 'bold')}   {paint('ETA', color, 'dim')} {duration(v['seconds'] / v['step'] * (self.steps - v['step']))}")
            return '\n'.join([head] + table(self.rows(event, v), color, self.previous, event))
        if event == 'validation':
            head = f"{prefix}  {paint('VALID', color, 'bold', 'yellow')} step {v['step']}"
            if 'best_nll' in v or 'best_loss' in v:
                head += f"   {paint('best', color, 'dim')} {best_of(v):.4f}↓ @ {v['best_step']}"
            if v.get('improved'):
                head += '   ' + paint('NEW BEST -> best.pt', color, 'bold', 'green')
            if self.patience and 'stale' in v:
                head += f"   {paint('patience', color, 'dim')} {v['stale']}/{self.patience}"
            return '\n'.join([head] + table(self.rows(event, v), color, self.previous, event))
        if event == 'finished':
            lines = [f"{prefix}  {paint('FINISHED', color, 'bold', 'green')}  {v['reason']}   step {v['last_step']}   {paint('best', color, 'dim')} {best_of(v):.4f}↓ @ {v['best_step']}"]
            if 'test' in v:
                lines += table(metric_rows(v['test']), color, {}, event)
            return '\n'.join(lines)
        return f'{prefix}  {event.upper()}  {json.dumps(v, ensure_ascii=False)}'
