"""Corpora, tokenizer and examples for pretraining (--pt) and SFT (--sft).

Plain sources: ``.txt``/``.md`` (documents separated by blank lines), ``.jsonl`` ({"text": ...} per line for PT; for SFT
{"messages": [{"role", "content", "reasoning"?, "tool_calls"?}, ...], "tools"?: [...], "reasoning_effort"?: ...} ending with an
assistant message, see training/chatml.py for the format), ``.parquet`` and ``.arrow`` tables with the same columns, or a directory of
those. ``hf:owner/name`` streams a dataset from the Hugging Face Hub (``hf:owner/name/FILE`` one file of it) with range requests, the first ``limit`` rows.
Pretraining separates documents with <|endoftext|> and can rewrite a share of them as fill-in-the-middle.
"""
import json
import math
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from . import chatml
from .chatml import ENDOFTEXT, EOS, PAD, SPECIAL_TOKENS
SOURCE_SUFFIXES = ('.txt', '.md', '.jsonl', '.json', '.parquet', '.arrow')
HF_PREFIX = 'hf:'
THINK = re.compile(r'^\s*<think>(.*?)</think>(.*)$', re.S)


# ---------------------------------------------------------------------------- tokenizer
def train_tokenizer(texts, vocab_size):
    if vocab_size < 256 + len(SPECIAL_TOKENS):
        raise ValueError('vocab_size must fit the byte alphabet and the special tokens')
    tokenizer = Tokenizer(models.BPE())            # byte-level: nothing is ever unknown
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=SPECIAL_TOKENS))
    return load_tokenizer(tokenizer)


def load_tokenizer(source):
    tokenizer = source if isinstance(source, Tokenizer) else Tokenizer.from_file(str(source))
    if [tokenizer.token_to_id(s) for s in SPECIAL_TOKENS] != list(range(len(SPECIAL_TOKENS))):
        raise ValueError(f'tokenizer must have {SPECIAL_TOKENS} as ids 0..{len(SPECIAL_TOKENS) - 1}')
    # Text containing a literal "<|im_end|>" must not inject control tokens.
    tokenizer.encode_special_tokens = True
    return tokenizer


# ---------------------------------------------------------------------------- sources
def source_files(paths):
    """Paths of the files behind `paths` (directories are walked); an `hf:` source stays a string."""
    files = []
    for path in paths:
        if str(path).startswith(HF_PREFIX):
            files.append(str(path))
            continue
        path = Path(path)
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob('*') if p.suffix in SOURCE_SUFFIXES))
        elif path.exists():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    if not files:
        raise ValueError(f'no sources found in {list(map(str, paths))}')
    return files


def table_batches(handle, suffix, columns):
    """The record batches of a Parquet file or an Arrow IPC stream/file (a path or an open file), only the `columns` it has. Columnar, as pyarrow
    reads it: no row dicts of columns nobody asked for; Parquet is read by row groups, so a limit stops the reading early."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    if suffix == '.parquet':
        reader = pq.ParquetFile(handle)
        yield from reader.iter_batches(batch_size=256, columns=[c for c in columns if c in reader.schema_arrow.names])
        return
    if isinstance(handle, str):
        handle = pa.memory_map(handle)
    try:
        batches = iter(pa.ipc.open_stream(handle))                 # what `datasets` writes
    except pa.ArrowInvalid:
        handle.seek(0)
        reader = pa.ipc.open_file(handle)
        batches = (reader.get_batch(i) for i in range(reader.num_record_batches))
    for batch in batches:
        yield batch.select([c for c in columns if c in batch.schema.names])


def table_rows(handle, suffix, columns):
    for batch in table_batches(handle, suffix, columns):
        yield from batch.to_pylist()


def hf_files(owner, name, file):
    """The files to read of a dataset repository: the one asked for, else every .jsonl (or, failing that, .arrow or .parquet) file in name order.
    Parquet is last: it is read by row groups, and a file written as one row group (FSSFT1.parquet: 6 GB in one) cannot be streamed."""
    from huggingface_hub import HfApi
    if file:
        return ['/'.join(file)]
    listed = HfApi().list_repo_files(f'{owner}/{name}', repo_type='dataset')
    for suffix in ('.jsonl', '.arrow', '.parquet'):
        chosen = sorted(f for f in listed if f.endswith(suffix))
        if chosen:
            return chosen
    raise ValueError(f'hf:{owner}/{name} has no .jsonl, .arrow or .parquet files')


def hf_rows(spec, columns):
    """`hf:owner/name` (all its data files, one after another) or `hf:owner/name/FILE`: rows streamed from the Hugging Face Hub with range
    requests (HF_TOKEN or `huggingface-cli login` for a private dataset), only as many as are asked for. Needs `pip install huggingface_hub`."""
    try:
        from huggingface_hub import HfFileSystem
    except ImportError:
        raise ImportError(f'{spec}: streaming from the Hugging Face Hub needs `pip install huggingface_hub`') from None
    owner, name, *file = spec[len(HF_PREFIX):].split('/')
    fs = HfFileSystem()
    for path in hf_files(owner, name, file):
        with fs.open(f'datasets/{owner}/{name}/{path}', 'rb') as handle:
            suffix = Path(path).suffix
            if suffix == '.jsonl':
                yield from (json.loads(line) for line in handle if line.strip())          # split on \n only, like the local files
            elif suffix in ('.parquet', '.arrow'):
                yield from table_rows(handle, suffix, columns)
            else:
                raise ValueError(f'{spec}: {path} is not a .jsonl, .parquet or .arrow file')


def source_rows(source, limit=None, columns=()):
    """The rows (dicts) of one source: a .jsonl, .parquet or .arrow file or an `hf:` stream, at most `limit` of them; tables give only `columns`."""
    if isinstance(source, str):
        if not limit:
            raise ValueError(f'{source}: a streamed dataset can be huge, say how many rows to take with --limit N')
        rows = hf_rows(source, columns)
    elif source.suffix == '.jsonl':
        rows = (json.loads(line) for line in source.read_text(encoding='utf-8').split('\n') if line.strip())
    else:
        rows = table_rows(str(source), source.suffix, columns)
    try:
        for count, row in enumerate(rows):
            if limit and count >= limit:
                return
            yield row
    finally:
        rows.close()


def fold_thinking(message):
    """A message of the shape `<think>reasoning</think>answer` (how datasets such as FSSFT1 keep the thinking in `content`) -> the
    `reasoning` field train.py expects; anything else is returned as it is, without its empty (None) fields."""
    message = {k: v for k, v in message.items() if v is not None}
    found = THINK.match(message.get('content') or '') if message['role'] == 'assistant' and 'reasoning' not in message else None
    return {**message, 'reasoning': found.group(1).strip(), 'content': found.group(2).strip()} if found else message


def pt_documents(paths, limit=None, text_column='text'):
    """Plain texts in source order. `limit`: the rows to take of every table, .jsonl or streamed dataset; `text_column`: the column of a table
    with the text (else its `messages` joined)."""
    files = source_files(paths)
    texts = []
    for path in files:
        if isinstance(path, str) or path.suffix in ('.jsonl', '.parquet', '.arrow'):
            for row in source_rows(path, limit, (text_column, 'messages')):
                text = row.get(text_column) or '\n'.join(m['content'] for m in row.get('messages') or [] if m.get('content'))
                if text and text.strip():
                    texts.append(text.strip())
        elif path.suffix in ('.txt', '.md'):
            texts.extend(t.strip() for t in re.split(r'\n\s*\n', path.read_text(encoding='utf-8'))
                         if t.strip())
        else:
            raise ValueError(f'{path}: use .txt, .md, .jsonl, .parquet or .arrow')
    return texts


def sft_dialogues(paths, limit=None):
    """SFT dialogues of the .jsonl files, tables or streamed datasets in ``paths``; `limit`: the rows to take of each."""
    rows = []
    for path in source_files(paths):
        for row in source_rows(path, limit, ('messages', 'tools', 'reasoning_effort')):
            messages = [fold_thinking(m) for m in row['messages']]
            if len(messages) < 2 or messages[-1]['role'] != 'assistant':
                raise ValueError(f'{path}: every row needs messages ending with an assistant reply')
            bad = {m['role'] for m in messages} - set(chatml.ROLES)
            if bad:
                raise ValueError(f'{path}: unknown roles {sorted(bad)}; roles are {chatml.ROLES}')
            rows.append({**{k: row[k] for k in ('tools', 'reasoning_effort') if row.get(k)}, 'messages': messages})
    if len(rows) < 14:
        raise ValueError(f'need at least 14 dialogues for train/validation/test splits, found {len(rows)}')
    return rows


# ---------------------------------------------------------------------------- chat format
def row_effort(row):
    """The reasoning effort a row was written for: its own, else `high` if an assistant message thinks, else `off`."""
    if row.get('reasoning_effort'):
        return row['reasoning_effort']
    thinks = any(m.get('reasoning') or m.get('reasoning_content') for m in row['messages'] if m['role'] == 'assistant')
    return 'high' if thinks else 'off'


def encode_prompt(messages, tokenizer, cap=384, tools=None, effort='high'):
    """The ids that make the model answer `messages` (see chatml.chat_prompt); `tools` is a list of function schemas."""
    return chatml.chat_prompt(messages, tokenizer, cap, chatml.format_tool_specs(tools) if tools else None, effort)


def encode_dialogue(row, tokenizer, max_len):
    """A whole conversation as (ids, mask): the system turn, every message, no generation prompt; cut to `max_len` tokens. mask[t] = 1
    where ids[t] is produced by the model (every assistant turn: its thinking, answer, tool calls and <|im_end|>). None if nothing is."""
    effort = row_effort(row)
    ids = chatml.header(tokenizer, chatml.format_tool_specs(row['tools']) if row.get('tools') else None, effort)
    mask = [0] * len(ids)
    for message in row['messages']:
        turn_ids, turn_mask = chatml.turn(tokenizer, message, effort)
        ids += turn_ids
        mask += turn_mask
    ids, mask = ids[:max_len], mask[:max_len]
    if not any(mask):
        return None
    dtype = np.uint16 if tokenizer.get_vocab_size() <= 65536 else np.uint32
    return np.array(ids, dtype=dtype), np.array(mask, dtype=np.uint8)


def target_count(ids, n):
    """How many tokens of an example are supervised: `n` is the length of the unsupervised prefix, or a 0/1 mask."""
    return len(ids) - n if isinstance(n, int) else int(np.asarray(n)[1:].sum())


# ---------------------------------------------------------------------------- datasets
class Examples:
    """Sequence of (ids, n): ids[:-1] are inputs; the supervised tokens are ids[n:] (n an int) or those with mask[t] = 1 (n a 0/1 sequence)."""
    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, index):
        raise NotImplementedError

    @property
    def description(self):
        return {}

    @property
    def target_tokens(self):
        """How many tokens one pass over the data supervises."""
        return sum(target_count(ids, n) for ids, n in (self[i] for i in range(len(self))))


class TokenBlocks(Examples):
    """Next-token windows of a token stream, one every `stride` tokens (default: the block size, so they do not overlap), the last one
    possibly short. A smaller stride gives a small corpus many more windows: the model sees every text at many offsets, so it learns the
    text and not "block number k"."""
    def __init__(self, tokens, block_size, stride=None):
        if block_size < 1 or len(tokens) < 2 or (stride is not None and not 1 <= stride <= block_size):
            raise ValueError('need block_size >= 1, at least two tokens and a stride from 1 to block_size')
        self.tokens, self.block_size, self.stride = tokens, block_size, stride or block_size

    def __len__(self):
        return math.ceil(max(0, len(self.tokens) - 1 - self.block_size) / self.stride) + 1

    def __getitem__(self, index):
        start = index * self.stride
        return self.tokens[start:start + self.block_size + 1].tolist(), 1

    @property
    def description(self):
        return {'tokens': int(len(self.tokens)), 'blocks': len(self), 'block_size': self.block_size, **({'stride': self.stride} if self.stride != self.block_size else {})}

    @property
    def target_tokens(self):
        """What one pass over the windows supervises: every token but the first once, more when the windows overlap."""
        if self.stride == self.block_size:
            return int(len(self.tokens)) - 1
        last = (len(self) - 1) * self.stride
        return (len(self) - 1) * self.block_size + (len(self.tokens) - 1 - last)


class Dialogues(Examples):
    def __init__(self, rows):
        self.rows = rows  # (ids, mask) arrays: mask[t] = 1 where ids[t] is produced by the model

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        ids, mask = self.rows[index]
        return ids.tolist(), mask

    @property
    def description(self):
        return {'dialogues': len(self.rows), 'tokens': sum(len(ids) for ids, _ in self.rows), 'target_tokens': self.target_tokens}

    @property
    def target_tokens(self):
        return sum(int(mask[1:].sum()) for _, mask in self.rows)

    @property
    def longest_reply(self):
        """The longest run of supervised tokens: the longest thing the model has to say in one go."""
        longest = 0
        for _, mask in self.rows:
            padded = np.concatenate(([0], mask, [0]))
            edges = np.flatnonzero(np.diff(padded))
            if len(edges):
                longest = max(longest, int((edges[1::2] - edges[::2]).max()))
        return longest


def encode_stream(texts, tokenizer, fim_rate=0.0, seed=0):
    """Documents as one token stream, <|endoftext|> after each. A share `fim_rate` of them is rewritten as fill-in-the-middle:
    a random split of the text into prefix, middle and suffix, laid out prefix-suffix-middle (chatml.fim_ids)."""
    dtype = np.uint16 if tokenizer.get_vocab_size() <= 65536 else np.uint32
    rng = random.Random(seed)
    out = []
    for start in range(0, len(texts), 1024):
        batch = texts[start:start + 1024]
        for text, encoding in zip(batch, tokenizer.encode_batch(batch, add_special_tokens=False)):
            if fim_rate and len(text) > 1 and rng.random() < fim_rate:
                i, j = sorted((rng.randrange(len(text) + 1), rng.randrange(len(text) + 1)))
                ids = chatml.fim_ids(tokenizer, text[:i], text[j:], text[i:j])
            else:
                ids = encoding.ids + [ENDOFTEXT]
            out.append(np.array(ids, dtype=dtype))
    return np.concatenate(out)


def split_documents(texts, validation_fraction):
    if len(texts) < 2:
        raise ValueError('need at least two documents')
    cut = max(1, min(len(texts) - 1, int(len(texts) * (1 - validation_fraction))))
    return texts[:cut], texts[cut:]


def split_dialogues(rows, validation_fraction=.075, test_fraction=.075):
    """Chronological by input order: the newest dialogues are validation and test."""
    cut = int(len(rows) * (1 - validation_fraction - test_fraction))
    cut2 = cut + (len(rows) - cut) // 2
    return rows[:cut], rows[cut:cut2], rows[cut2:]


def encode_dialogues(rows, tokenizer, max_len):
    encoded = [pair for pair in (encode_dialogue(row, tokenizer, max_len) for row in rows) if pair is not None]
    return Dialogues(encoded)


def message_texts(rows):
    """Every piece of text of the rows, for training a tokenizer: the messages with the words the chat format puts around them (the
    system turn, the role names), as often as they occur in the training examples, so that the template costs a few tokens, not thirty."""
    for row in rows:
        yield 'system\nReasoning effort is set to ' + row_effort(row) + '.'
        for m in row['messages']:
            yield m['role'] + '\n' + (m.get('content') or '')
            yield m.get('reasoning') or m.get('reasoning_content') or ''
            for call in m.get('tool_calls') or []:
                yield chatml.call_body(call)
        if row.get('tools'):
            yield chatml.TOOLS_HEAD + chatml.format_tool_specs(row['tools']) + chatml.TOOLS_MID + chatml.TOOLS_EXAMPLE
    yield 'assistant\n'


def collate(examples, device='cpu'):
    """-> inputs, valid-token mask, labels (-100 where unsupervised)."""
    length = max(len(ids) - 1 for ids, _ in examples)
    inputs = torch.full((len(examples), length), PAD, dtype=torch.long)
    labels = torch.full_like(inputs, -100)
    valid = torch.zeros_like(inputs, dtype=torch.bool)
    for i, (ids, n) in enumerate(examples):
        size = len(ids) - 1
        inputs[i, :size] = torch.as_tensor(ids[:-1])
        if isinstance(n, int):
            labels[i, n - 1:size] = torch.as_tensor(ids[n:])
        else:
            targets = torch.as_tensor(ids[1:], dtype=torch.long)
            labels[i, :size] = torch.where(torch.as_tensor(np.asarray(n)[1:], dtype=torch.bool), targets, torch.full_like(targets, -100))
        valid[i, :size] = True
    return tuple(t.to(device) for t in (inputs, valid, labels))


def shuffled_batches(dataset, batch_size, rng, bucket=False):
    """One epoch of index batches. ``bucket`` groups similar lengths inside random pools of 50
    batches, so dialogues are not padded to the longest one while order stays random."""
    order = list(range(len(dataset)))
    rng.shuffle(order)
    if bucket:
        pool, batches = batch_size * 50, []
        for start in range(0, len(order), pool):
            part = sorted(order[start:start + pool], key=lambda i: len(dataset[i][0]))
            batches.extend(part[j:j + batch_size] for j in range(0, len(part), batch_size))
        rng.shuffle(batches)
        return batches
    return [order[j:j + batch_size] for j in range(0, len(order), batch_size)]
