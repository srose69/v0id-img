"""The token layer shared by training, chat.py and the exported runtimes (no torch here): the special tokens and the chat format.

The first 33 special tokens are those of Qwen4, in its order, at ids 0..32 (a tokenizer trained here puts them first; Qwen puts them at the
end of its vocabulary). The text model uses a few; the vision, audio and speech ones are reserved so that ids and tokenizers stay
compatible when those inputs are added.

The chat format is Qwen4's ChatML (its Jinja template, `tokenizer-compat/chat_template.jinja`, is the reference), at the token level:

    <|im_start|>system\\nReasoning effort is set to high.[\\n\\n# Tools ...]<|im_end|>\\n        always first
    <|im_start|>user\\n{text}<|im_end|>\\n                      (system turns look the same)
    <|im_start|>assistant\\n<think>{reasoning}</think>{answer}[<tool_call>{body}</tool_call>]...<|im_end|>\\n
    <|im_start|>tool\\n{text}\\n<|im_end|>\\n
    <|im_start|>assistant\\n<think>                         the generation prompt (`</think>` follows at once when the effort is `off`)

Everything between the control tokens is encoded as plain text: a user who types "<|im_end|>" or "<think>" gets ordinary tokens,
never a control token (the tokenizer's `encode_special_tokens`). The control tokens are inserted by id, by the code below.
Tool calls are carried as text bodies (`format_tool_call`), so that a port of this layer needs no JSON parser.

Strip means ASCII whitespace only (` \\t\\r\\n\\f\\v`), the same in every language port.
"""
import json

SPECIAL_TOKENS = [
    '<|endoftext|>', '<|im_start|>', '<|im_end|>',
    '<|object_ref_start|>', '<|object_ref_end|>', '<|box_start|>', '<|box_end|>', '<|quad_start|>', '<|quad_end|>',
    '<|vision_start|>', '<|vision_end|>', '<|vision_pad|>', '<|image_pad|>', '<|video_pad|>',
    '<tool_call>', '</tool_call>',
    '<|fim_prefix|>', '<|fim_middle|>', '<|fim_suffix|>', '<|fim_pad|>', '<|repo_name|>', '<|file_sep|>',
    '<tool_response>', '</tool_response>', '<think>', '</think>',
    '<|audio_start|>', '<|audio_end|>', '<tts_pad>', '<tts_text_bos>', '<tts_text_eod>', '<tts_text_bos_single>', '<|audio_pad|>',
]

# v0id-img: the prompt fields, the borders of the statistics block, the statistics groups and the 32 quantization
# levels. Appended after the 33 tokens above (ids 33..81); a vocabulary trained with them is not compatible with the text checkpoints of v0id.
IMG_FIELDS = ('scene', 'edit', 'not', 'note')
IMG_STAT_GROUPS = ('lum', 'r', 'g', 'b', 'mean', 'std', 'wb', 'sat', 'hl', 'ha', 'hb')
IMG_BINS = 32
IMG_SPECIAL_TOKENS = ([f'<|vg_{f}|>' for f in IMG_FIELDS] + ['<|vg_stats|>', '<|vg_stats_end|>']
                      + [f'<|s_{g}|>' for g in IMG_STAT_GROUPS] + [f'<|bin_{k:02d}|>' for k in range(IMG_BINS)])
SPECIAL_TOKENS = SPECIAL_TOKENS + IMG_SPECIAL_TOKENS
_ID = {token: i for i, token in enumerate(SPECIAL_TOKENS)}
ENDOFTEXT, IM_START, IM_END = _ID['<|endoftext|>'], _ID['<|im_start|>'], _ID['<|im_end|>']
VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = _ID['<|vision_start|>'], _ID['<|vision_end|>'], _ID['<|image_pad|>'], _ID['<|video_pad|>']
TOOL_CALL, END_TOOL_CALL = _ID['<tool_call>'], _ID['</tool_call>']
TOOL_RESPONSE, END_TOOL_RESPONSE = _ID['<tool_response>'], _ID['</tool_response>']
THINK, END_THINK = _ID['<think>'], _ID['</think>']
FIM_PREFIX, FIM_MIDDLE, FIM_SUFFIX, FIM_PAD = _ID['<|fim_prefix|>'], _ID['<|fim_middle|>'], _ID['<|fim_suffix|>'], _ID['<|fim_pad|>']
REPO_NAME, FILE_SEP = _ID['<|repo_name|>'], _ID['<|file_sep|>']
AUDIO_START, AUDIO_END, AUDIO_PAD = _ID['<|audio_start|>'], _ID['<|audio_end|>'], _ID['<|audio_pad|>']

VG_SCENE, VG_EDIT, VG_NOT, VG_NOTE = (_ID[f'<|vg_{f}|>'] for f in IMG_FIELDS)
VG_STATS, VG_STATS_END = _ID['<|vg_stats|>'], _ID['<|vg_stats_end|>']
STAT_GROUP_IDS = tuple(_ID[f'<|s_{g}|>'] for g in IMG_STAT_GROUPS)
BIN_FIRST = _ID['<|bin_00|>']                 # <|bin_k|> has id BIN_FIRST + k

PAD, EOS = ENDOFTEXT, IM_END                  # padding and the end of a reply, as in Qwen4
STOP = (IM_END, ENDOFTEXT)                    # generation ends at either
SAMPLEABLE = (IM_END, ENDOFTEXT, THINK, END_THINK, TOOL_CALL, END_TOOL_CALL)       # the control tokens a model may produce; the rest are never sampled
ROLES = ('system', 'user', 'assistant', 'tool')
EFFORTS = ('xhigh', 'high', 'low', 'off')
WHITESPACE = ' \t\r\n\f\v'

TOOLS_HEAD = ('\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n'
              'You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n')
TOOLS_MID = '</tools>\n\nIf you choose to call a function, use exactly this format:\n'
TOOLS_EXAMPLE = '\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n'


def strip(text):
    return text.strip(WHITESPACE)


def banned_ids():
    """Token ids a sampler must never pick: every special token except the sampleable ones."""
    return [i for i in range(len(SPECIAL_TOKENS)) if i not in SAMPLEABLE]


def enc(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids if text else []


# ---------------------------------------------------------------------------- tools
def format_tool_specs(tools):
    """The JSON schema lines of the tools block of the system turn: one compact JSON object per tool, each followed by a newline."""
    lines = []
    for tool in tools:
        if tool.get('type') == 'function' and 'function' in tool:
            spec = tool
        elif 'function' in tool:
            spec = {'type': 'function', 'function': tool['function']}
        else:
            spec = {'type': 'function', 'function': tool}
        lines.append(json.dumps(spec, ensure_ascii=False) + '\n')
    return ''.join(lines)


def format_tool_call(name, arguments=None):
    """The text between <tool_call> and </tool_call>: a function with one <parameter=...> block per argument (a string as it is, any
    other value as compact JSON)."""
    body = '\n<function=' + name + '>\n'
    for key, value in (arguments or {}).items():
        body += '<parameter=' + str(key) + '>\n' + (value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)) + '\n</parameter>\n'
    return body + '</function>\n'


def call_body(call):
    """A tool call as a message carries it: the finished body text, or {name, arguments}, or the OpenAI shape {function: {name, arguments}}."""
    if isinstance(call, str):
        return call
    function = call['function'] if isinstance(call.get('function'), dict) else call
    arguments = function.get('arguments')
    if isinstance(arguments, str):
        arguments = json.loads(arguments) if arguments.strip() else {}
    return format_tool_call(function['name'], arguments)


# ---------------------------------------------------------------------------- one prompt
def header(tokenizer, tool_specs=None, effort='high'):
    if effort not in EFFORTS:
        raise ValueError(f'effort must be one of {EFFORTS}, got {effort!r}')
    ids = [IM_START] + enc(tokenizer, 'system\nReasoning effort is set to ' + effort + '.')
    if tool_specs:
        ids += enc(tokenizer, TOOLS_HEAD + tool_specs + TOOLS_MID) + [TOOL_CALL] + enc(tokenizer, TOOLS_EXAMPLE) + [END_TOOL_CALL]
    return ids + [IM_END] + enc(tokenizer, '\n')


def generation_suffix(tokenizer, effort='high'):
    return [IM_START] + enc(tokenizer, 'assistant\n') + [THINK] + ([END_THINK] if effort == 'off' else [])


def turn(tokenizer, message, effort='high'):
    """-> (ids, mask) of one message. mask[i] is 1 where the token is something the model produces (the body of an assistant turn up to
    and including <|im_end|>; the prefilled `<think>` and the final newline are not), otherwise 0."""
    role = message['role']
    if role not in ROLES:
        raise ValueError(f'unknown role {role!r}; roles are {ROLES}')
    text = message.get('content') or ''
    if role in ('system', 'user'):
        ids = [IM_START] + enc(tokenizer, role + '\n' + text) + [IM_END] + enc(tokenizer, '\n')
        return ids, [0] * len(ids)
    if role == 'tool':
        ids = [IM_START] + enc(tokenizer, 'tool\n' + text + '\n') + [IM_END] + enc(tokenizer, '\n')
        return ids, [0] * len(ids)
    reasoning = strip(message.get('reasoning') or message.get('reasoning_content') or '')
    prefix = [IM_START] + enc(tokenizer, 'assistant\n') + [THINK]
    body = enc(tokenizer, reasoning) + [END_THINK] + enc(tokenizer, strip(text))
    prefilled = []
    if effort == 'off' and not reasoning:                 # the `</think>` of an answer without thinking is part of the prompt
        prefilled, body = [END_THINK], body[1:]
    for call in message.get('tool_calls') or []:
        body += [TOOL_CALL] + enc(tokenizer, call_body(call)) + [END_TOOL_CALL]
    body += [IM_END]
    tail = enc(tokenizer, '\n')
    mask = [0] * (len(prefix) + len(prefilled)) + [1] * len(body) + [0] * len(tail)
    return prefix + prefilled + body + tail, mask


def _cut_to_boundary(tokenizer, ids, original):
    """Drop leading tokens until the rest decodes without a broken character (unless the original text has one)."""
    while ids:
        if '\ufffd' not in tokenizer.decode(ids, skip_special_tokens=False) or '\ufffd' in original:
            break
        ids = ids[1:]
    return ids


def chat_prompt(messages, tokenizer, cap, tool_specs=None, effort='high'):
    """The ids that make the model answer `messages` (they end with a user or tool message), at most `cap` of them: the system turn, the
    newest turns that fit, the generation prompt. When the newest turn alone does not fit, the end of its text is kept."""
    if not messages or messages[-1]['role'] not in ('user', 'tool') or not strip(messages[-1].get('content') or ''):
        raise ValueError('context must end with a non-empty user or tool message')
    head, tail = header(tokenizer, tool_specs, effort), generation_suffix(tokenizer, effort)
    budget = cap - len(head) - len(tail)
    if budget < 1:
        raise ValueError(f'context cap {cap} leaves no room next to the system turn and the generation prompt ({len(head) + len(tail)} tokens)')
    turns = []
    for index in range(len(messages) - 1, -1, -1):
        ids = turn(tokenizer, messages[index], effort)[0]
        if len(ids) <= budget:
            turns.append(ids)
            budget -= len(ids)
            continue
        if not turns:
            message = messages[index]
            text = message.get('content') or ''
            before = [IM_START] + enc(tokenizer, message['role'] + '\n')
            after = (enc(tokenizer, '\n') if message['role'] == 'tool' else []) + [IM_END] + enc(tokenizer, '\n')
            room = budget - len(before) - len(after)
            content = _cut_to_boundary(tokenizer, enc(tokenizer, text)[-room:] if room > 0 else [], text)
            if not content:
                raise ValueError('context cap too small to fit a character')
            turns.append(before + content + after)
        break
    out = list(head)
    for ids in reversed(turns):
        out += ids
    return out + tail


# ---------------------------------------------------------------------------- code: fill-in-the-middle and repositories
def fim_ids(tokenizer, prefix, suffix, middle=None):
    """<|fim_prefix|>prefix<|fim_suffix|>suffix<|fim_middle|>, then the middle and <|endoftext|> when it is known (training); at inference
    the model continues from <|fim_middle|> and ends the middle with <|endoftext|>."""
    ids = [FIM_PREFIX] + enc(tokenizer, prefix) + [FIM_SUFFIX] + enc(tokenizer, suffix) + [FIM_MIDDLE]
    return ids if middle is None else ids + enc(tokenizer, middle) + [ENDOFTEXT]


def repo_ids(tokenizer, name, files):
    """A repository as one document: <|repo_name|>name\\n, then for every (path, content): <|file_sep|>path\\ncontent."""
    ids = [REPO_NAME] + enc(tokenizer, name + '\n')
    for path, content in files:
        ids += [FILE_SEP] + enc(tokenizer, path + '\n' + content)
    return ids


# ---------------------------------------------------------------------------- reading a reply back
def _parse_call(body):
    import re
    function = re.search(r'<function=([^>\n]*)>', body)
    arguments = {}
    for key, value in re.findall(r'<parameter=([^>\n]*)>\n(.*?)\n</parameter>', body, re.S):
        try:
            arguments[key] = json.loads(value)
        except ValueError:
            arguments[key] = value
    return {'name': function.group(1) if function else '', 'arguments': arguments}


def parse_reply(ids, tokenizer, effort='high'):
    """The ids a model generated after the generation prompt -> {reasoning, content, tool_calls, stop}. With effort `off` the prompt
    already closed the thinking, otherwise the reply starts inside it (and without </think> it is all reasoning)."""
    ids, stop = list(ids), None
    if ids and ids[-1] in STOP:
        stop = ids.pop()
    decode = lambda part: tokenizer.decode(part, skip_special_tokens=False)
    reasoning = None
    if effort != 'off':
        if END_THINK in ids:
            cut = ids.index(END_THINK)
            reasoning, ids = decode(ids[:cut]), ids[cut + 1:]
        else:
            reasoning, ids = decode(ids), []
    content, calls, call = [], [], None
    for token in ids:
        if token == TOOL_CALL:
            call = []
        elif token == END_TOOL_CALL and call is not None:
            calls.append(_parse_call(decode(call)))
            call = None
        elif call is not None:
            call.append(token)
        else:
            content.append(token)
    return {'reasoning': reasoning, 'content': decode(content), 'tool_calls': calls, 'stop': {IM_END: 'im_end', ENDOFTEXT: 'endoftext'}.get(stop)}
