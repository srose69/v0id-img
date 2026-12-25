"""What the training log says about the budget (TPP, epochs) and where the run is: a block a step, with a bar, columns that line up and an arrow that says which way is better."""
import re

from training.logging import RunLogger


def start(**budget):
    return dict(stage='pt', model='m', parameters=10_000_000, device='cpu', optimizer='adamw', qat=False, steps=100, batch_size=4, grad_accum=4,
                lr=1e-3, warmup=10, patience=8, data={'train': {}}, output='out', init=None, budget=budget or None)


TERMS = {'stat': 0.2, 'anchor_pos': 0.01, 'color': 0.02, 'fm': 1.7, 'anchor': 0.03, 'align': 0.7, 'anchor_color': 0.01, 'anchor_level': 0.8}      # in the order that the step made them
TRAIN = dict(step=3, epoch=0.03, loss=1.8, terms=TERMS, lr=4e-4, grad_norm=0.7, samples_per_second=0.3, peak_gpu_mib=3700, seconds=235)


def column(line, word):
    return re.search(rf'(?<!\S){word}(?!\S)', line).start()


def test_the_header_states_the_tokens_per_parameter_and_the_epochs(tmp_path):
    log = RunLogger(tmp_path)
    text = log.render('start', start(train_target_tokens=20_000_000, per_parameter=2.0, planned_epochs=2.5, planned_target_tokens=50_000_000, tpp=5.0))
    assert 'TPP 5.00 over 2.50 epochs' in text and '2.00 per parameter' in text and '20,000,000 target tokens' in text


def test_train_lines_show_the_epoch_out_of_the_planned_ones(tmp_path):
    log = RunLogger(tmp_path)
    log.render('start', start(train_target_tokens=1, per_parameter=1.0, planned_epochs=2.5, planned_target_tokens=1, tpp=1.0))
    line = log.render('train', dict(step=40, epoch=1.0, nll=3.0, lr=1e-3, grad_norm=1.0, tokens_per_second=1000.0, seconds=40.0, peak_gpu_mib=None))
    assert re.search(r'epoch\s+1\.00/2\.50', line) and 'loss' in line and 'tgt/s' in line


def test_a_step_is_a_block_with_a_bar_and_a_row_for_each_kind_of_number(tmp_path):
    log = RunLogger(tmp_path)
    log.render('start', start())
    lines = log.render('train', TRAIN).splitlines()
    assert lines[0].count('█') == 1 and lines[0].count('░') == 23 and '3%' in lines[0] and 'ETA' in lines[0]                     # a bar of 24 cells, 3 of 100 steps
    assert [line.split()[0] for line in lines[1:]] == ['loss', 'anchors', 'schedule', 'speed'] and max(len(line) for line in lines) <= 108
    assert [line[12:].split('│')[0].strip() for line in lines[1:]] == ['loss', 'anchors', 'schedule', 'speed']                    # the name of a row, a rule, then a rule before every column
    assert [line.count('│') for line in lines[1:]] == [5, 5, 3, 2]
    full = log.render('train', dict(TRAIN, step=100)).splitlines()[0]
    assert full.count('█') == 24 and '100%' in full


def test_the_columns_line_up_between_rows_and_between_a_step_and_a_validation(tmp_path):
    log = RunLogger(tmp_path)
    log.render('start', start())
    loss, anchors = log.render('train', TRAIN).splitlines()[1:3]
    assert column(loss, 'color') == column(anchors, 'color') and column(loss, 'fm') == column(anchors, 'flow')                    # the color of the anchors is under the color of the loss
    valid = log.render('validation', dict(step=3, validation=TERMS, best_loss=1.7, best_step=3, improved=True, stale=0, seconds=235)).splitlines()
    assert column(valid[1], 'fm') == column(loss, 'fm') and column(valid[1], 'stat') == column(loss, 'stat') and column(valid[2], 'level') == column(anchors, 'level')
    assert 'total' not in valid[1] and column(valid[1], 'fm') > column(loss, 'total')                                             # a column that has no number stays empty


def test_the_terms_come_in_one_order_and_an_arrow_says_which_way_is_better(tmp_path):
    log = RunLogger(tmp_path)
    log.render('start', start())
    loss, anchors, schedule, speed = log.render('train', TRAIN).splitlines()[1:]
    assert [w for w in re.findall(r'[a-z]+', loss) if w != 'loss'] == ['total', 'fm', 'color', 'stat', 'align']
    assert re.findall(r'[a-z]+', anchors)[1:] == ['flow', 'color', 'pos', 'level']
    assert loss.count('↓') == 5 and anchors.count('↓') == 4 and anchors.strip().endswith('0.8000↓')                              # every term of the loss and of the anchors is better lower
    assert '↑' in speed and speed.count('↓') == 1 and '↑' not in loss and '↓' not in schedule and '↑' not in schedule              # the speed higher, the memory lower, the learning rate neither
    assert '↓' in log.render('start', start()) and '↑' in log.render('start', start())                                            # the header says what the arrows are


def test_the_colour_is_only_for_a_terminal_and_says_better_or_worse(tmp_path):
    log = RunLogger(tmp_path)
    log.render('start', start())
    plain = log.render('train', TRAIN)
    assert '\033' not in plain and '\033' not in log.render('validation', dict(step=3, validation=TERMS, best_loss=1.7, best_step=3, improved=True, stale=0, seconds=235))
    coloured = log.render('train', TRAIN, color=True)
    assert '\033[' in coloured and re.sub(r'\033\[[0-9;]*m', '', coloured) == plain                                              # the colour changes nothing but the colour
    log.previous = {('train', 'loss', 'fm'): 2.0, ('train', 'loss', 'stat'): 0.1, ('train', 'speed', 'img/s'): 0.1, ('train', 'schedule', 'lr'): 1.0}
    text = log.render('train', TRAIN, color=True)
    fm, stat, speed = (re.search(rf'\033\[(\d+)m\s*{value}', text) for value in ('1.7000', '0.2000', '0.30'))
    assert fm[1] == '32' and stat[1] == '31' and speed[1] == '32'                                                                 # lower fm is better, a higher stat is worse, a higher speed is better
    assert not re.search(r'\033\[3[12]m\s*4\.00e-04', text)                                                                       # the learning rate is no judgement: it has no colour


def test_the_blocks_of_the_log_are_apart_by_a_blank_line(tmp_path, capsys):
    log = RunLogger(tmp_path)
    log('start', **start())
    log('train', **TRAIN)
    log('validation', step=3, validation=TERMS, best_loss=1.7, best_step=3, improved=True, stale=0, seconds=235)
    log('train', **dict(TRAIN, step=4, seconds=300))
    for text in ((tmp_path / 'train.log').read_text(), capsys.readouterr().out):
        blocks = text.rstrip('\n').split('\n\n')
        assert len(blocks) == 4 and [b.splitlines()[0].split()[0] if b.startswith('[') else 'header' for b in blocks] == ['header', '[00:03:55]', '[00:03:55]', '[00:05:00]']
        assert all('\n\n' not in block for block in blocks) and not text.startswith('\n')


LOSS = {'fm': 1.0, 'color': {'lab': 0.5, 'de': 0.5, 'stats': 0.25}, 'stat_head': 0.1, 'align': 0.1,
        'anchor': {'weight': 1.0, 'color': 1.0, 'position': 1.0, 'per_token': 6.0, 'radius': 4, 'coverage': 0.98, 'tolerance': 16.0}}


def test_the_header_names_the_losses_and_the_anchors_and_a_row_says_what_the_anchors_add(tmp_path):
    log = RunLogger(tmp_path)
    text = log.render('start', dict(start(), loss=LOSS))
    assert re.search(r'loss\s+fm 1\s+colour lab 0\.5 de 0\.5 stats 0\.25\s+stat head 0\.1\s+align 0\.1', text) and 'total = fm + colour + stat + align' in text
    assert re.search(r'anchors\s+weight 1\s+color 1\s+position 1\s+\(6 per token, radius 4 px, coverage 0\.98, tolerance 16 px\)', text)
    off = dict(LOSS, anchor=dict(LOSS['anchor'], weight=0.0, color=0.0, position=0.0))
    assert re.search(r'anchors\s+off\n', RunLogger(tmp_path).render('start', dict(start(), loss=off)) + '\n')
    terms = {'fm': 1.8, 'color': 0.02, 'stat': 0.3, 'align': 0.9, 'anchor': 0.5, 'anchor_color': 0.004, 'anchor_pos': 0.005, 'anchor_level': 0.01}
    anchors = log.render('train', dict(TRAIN, terms=terms)).splitlines()[2]
    assert re.search(r'total\s+0\.5190', anchors)                                                                                # 1 x 0.5 + 1 x 0.004 + 1 x (0.005 + 0.01)
    log.loss = dict(LOSS, anchor=dict(LOSS['anchor'], color=0.0, position=2.0), fm=2.0)
    assert re.search(r'total\s+1\.0300', log.render('train', dict(TRAIN, terms=terms)).splitlines()[2])                          # by the coefficients of the run: 2 x 0.5 + 0 + 2 x 0.015
    bare = RunLogger(tmp_path)
    bare.render('start', start())                                                                                                # a run that did not say its coefficients
    assert re.search(r'total\s+\d', bare.render('train', dict(TRAIN, terms=terms)).splitlines()[2]) is None                      # has no total of the anchors


def test_the_data_of_a_run_is_a_line_a_part(tmp_path):
    log = RunLogger(tmp_path)
    text = log.render('start', dict(start(), data={'train': '1655 records', 'validation': '8 samples', 'crop': '512 x 288 px = 32 x 18 tokens of 16 px (width x height)'}))
    assert re.search(r'data\s+train\s+1655 records\n\s+validation 8 samples\n\s+crop\s+512 x 288 px = 32 x 18 tokens of 16 px \(width x height\)\n', text + '\n') and '{' not in text


def test_a_log_without_a_budget_still_renders(tmp_path):         # old callers and old history files
    log = RunLogger(tmp_path)
    assert 'budget' not in log.render('start', start())
    assert 'epoch' not in log.render('train', dict(step=1, nll=3.0, lr=1e-3, grad_norm=1.0, tokens_per_second=1.0, seconds=1.0, peak_gpu_mib=None))
