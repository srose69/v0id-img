"""What the training log says about the budget (TPP, epochs) and where the run is."""
from training.logging import RunLogger


def start(**budget):
    return dict(stage='pt', model='m', parameters=10_000_000, device='cpu', optimizer='adamw', qat=False, steps=100, batch_size=4, grad_accum=4,
                lr=1e-3, warmup=10, patience=8, data={'train': {}}, output='out', init=None, budget=budget or None)


def test_the_header_states_the_tokens_per_parameter_and_the_epochs(tmp_path):
    log = RunLogger(tmp_path)
    text = log.render('start', start(train_target_tokens=20_000_000, per_parameter=2.0, planned_epochs=2.5, planned_target_tokens=50_000_000, tpp=5.0))
    assert 'TPP 5.00 over 2.50 epochs' in text and '2.00 per parameter' in text and '20,000,000 target tokens' in text


def test_train_lines_show_the_epoch_out_of_the_planned_ones(tmp_path):
    log = RunLogger(tmp_path)
    log.render('start', start(train_target_tokens=1, per_parameter=1.0, planned_epochs=2.5, planned_target_tokens=1, tpp=1.0))
    line = log.render('train', dict(step=40, epoch=1.0, nll=3.0, lr=1e-3, grad_norm=1.0, tokens_per_second=1000.0, seconds=40.0, peak_gpu_mib=None))
    assert 'epoch 1.00/2.50' in line


def test_a_log_without_a_budget_still_renders(tmp_path):         # old callers and old history files
    log = RunLogger(tmp_path)
    assert 'budget' not in log.render('start', start())
    assert 'epoch' not in log.render('train', dict(step=1, nll=3.0, lr=1e-3, grad_norm=1.0, tokens_per_second=1.0, seconds=1.0, peak_gpu_mib=None))
