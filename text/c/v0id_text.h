/* v0id text layer: byte-level BPE tokenizer (a Hugging Face tokenizer.json), the chat prompt format (Qwen4's ChatML: see
 * training/chatml.py), a streaming detokenizer and the sampler. Plain C99, no dependencies, no allocation after v0t_load
 * except in v0t_sample with a top_k above V0T_SMALL_K and in v0t_chat_prompt.
 *
 * Together with libv0id (forward pass + KV cache) this is a complete embeddable model:
 *
 *   tok = v0t_load(json, len);
 *   n = v0t_chat_prompt(tok, messages, count, V0T_EFFORT_HIGH, NULL, 0, 384, ids, cap);
 *   v0id_forward(ctx, ids, n, 0, 1, logits);
 *   loop: id = v0t_sample(logits, V, ...); if (id == V0T_IM_END || id == V0T_ENDOFTEXT) break;
 *         k = v0t_stream_push(tok, &st, id, text, sizeof text); v0id_forward(ctx, &id, 1, pos++, 1, logits);
 */
#ifndef V0ID_TEXT_H
#define V0ID_TEXT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The special tokens (ids 0..V0T_SPECIALS-1: the 33 of Qwen4, then the ones of the v0id-img prompt: VG_*, S_*, BIN_*), the roles, the reasoning efforts and the
 * pieces of the chat format. */
/* BEGIN GENERATED specials (text/gen_specials.py from training/chatml.py, do not edit) */
enum {
    V0T_ENDOFTEXT = 0,
    V0T_IM_START = 1,
    V0T_IM_END = 2,
    V0T_OBJECT_REF_START = 3,
    V0T_OBJECT_REF_END = 4,
    V0T_BOX_START = 5,
    V0T_BOX_END = 6,
    V0T_QUAD_START = 7,
    V0T_QUAD_END = 8,
    V0T_VISION_START = 9,
    V0T_VISION_END = 10,
    V0T_VISION_PAD = 11,
    V0T_IMAGE_PAD = 12,
    V0T_VIDEO_PAD = 13,
    V0T_TOOL_CALL = 14,
    V0T_END_TOOL_CALL = 15,
    V0T_FIM_PREFIX = 16,
    V0T_FIM_MIDDLE = 17,
    V0T_FIM_SUFFIX = 18,
    V0T_FIM_PAD = 19,
    V0T_REPO_NAME = 20,
    V0T_FILE_SEP = 21,
    V0T_TOOL_RESPONSE = 22,
    V0T_END_TOOL_RESPONSE = 23,
    V0T_THINK = 24,
    V0T_END_THINK = 25,
    V0T_AUDIO_START = 26,
    V0T_AUDIO_END = 27,
    V0T_TTS_PAD = 28,
    V0T_TTS_TEXT_BOS = 29,
    V0T_TTS_TEXT_EOD = 30,
    V0T_TTS_TEXT_BOS_SINGLE = 31,
    V0T_AUDIO_PAD = 32,
    V0T_VG_SCENE = 33,
    V0T_VG_EDIT = 34,
    V0T_VG_NOT = 35,
    V0T_VG_NOTE = 36,
    V0T_VG_STATS = 37,
    V0T_VG_STATS_END = 38,
    V0T_S_LUM = 39,
    V0T_S_R = 40,
    V0T_S_G = 41,
    V0T_S_B = 42,
    V0T_S_MEAN = 43,
    V0T_S_STD = 44,
    V0T_S_WB = 45,
    V0T_S_SAT = 46,
    V0T_S_HL = 47,
    V0T_S_HA = 48,
    V0T_S_HB = 49,
    V0T_BIN_00 = 50,
    V0T_BIN_01 = 51,
    V0T_BIN_02 = 52,
    V0T_BIN_03 = 53,
    V0T_BIN_04 = 54,
    V0T_BIN_05 = 55,
    V0T_BIN_06 = 56,
    V0T_BIN_07 = 57,
    V0T_BIN_08 = 58,
    V0T_BIN_09 = 59,
    V0T_BIN_10 = 60,
    V0T_BIN_11 = 61,
    V0T_BIN_12 = 62,
    V0T_BIN_13 = 63,
    V0T_BIN_14 = 64,
    V0T_BIN_15 = 65,
    V0T_BIN_16 = 66,
    V0T_BIN_17 = 67,
    V0T_BIN_18 = 68,
    V0T_BIN_19 = 69,
    V0T_BIN_20 = 70,
    V0T_BIN_21 = 71,
    V0T_BIN_22 = 72,
    V0T_BIN_23 = 73,
    V0T_BIN_24 = 74,
    V0T_BIN_25 = 75,
    V0T_BIN_26 = 76,
    V0T_BIN_27 = 77,
    V0T_BIN_28 = 78,
    V0T_BIN_29 = 79,
    V0T_BIN_30 = 80,
    V0T_BIN_31 = 81,
    V0T_SPECIALS = 82
};
enum { V0T_PAD = V0T_ENDOFTEXT, V0T_EOS = V0T_IM_END };
enum { V0T_ROLE_SYSTEM = 0, V0T_ROLE_USER = 1, V0T_ROLE_ASSISTANT = 2, V0T_ROLE_TOOL = 3 };
enum { V0T_EFFORT_XHIGH = 0, V0T_EFFORT_HIGH = 1, V0T_EFFORT_LOW = 2, V0T_EFFORT_OFF = 3 };
#define V0T_N_BANNED 76
static const int32_t V0T_BANNED[V0T_N_BANNED] = {1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81};
#define V0T_FMT_SYSTEM "system\nReasoning effort is set to "
#define V0T_FMT_ASSISTANT "assistant\n"
#define V0T_FMT_TOOL "tool\n"
#define V0T_FMT_NEWLINE "\n"
#define V0T_FMT_TOOLS_HEAD "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
#define V0T_FMT_TOOLS_MID "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
#define V0T_FMT_TOOLS_EXAMPLE "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"
#define V0T_EFFORTS {"xhigh", "high", "low", "off"}
/* END GENERATED specials */

typedef struct v0t_tokenizer v0t_tokenizer;

/* Parses a tokenizer.json (byte-level BPE). Returns NULL if it is not one. */
v0t_tokenizer* v0t_load(const char* json, size_t len);
void v0t_free(v0t_tokenizer* tok);
int v0t_vocab_size(const v0t_tokenizer* tok);
/* Longest token in bytes: the output buffer v0t_stream_push needs is this + 4. */
int v0t_max_token_bytes(const v0t_tokenizer* tok);

/* UTF-8 text -> ids, special-token spellings in the text are ordinary text. Returns the number of ids
 * (more than cap means the output was cut), or -1 on invalid UTF-8. */
int v0t_encode(const v0t_tokenizer* tok, const char* text, size_t len, int32_t* out, int cap);

/* ids -> UTF-8 bytes, no terminator; a special token is written as its spelling ("<think>"). Returns the byte count (more than cap means cut). */
size_t v0t_decode(const v0t_tokenizer* tok, const int32_t* ids, int n, char* out, size_t cap);

/* The ids that make the model answer a conversation that ends with a user or tool message:
 *   <|im_start|>system\nReasoning effort is set to E.[tools]<|im_end|>\n  then every message as <|im_start|>ROLE\n...<|im_end|>\n,
 *   then <|im_start|>assistant\n<think> (and </think> when the effort is off).
 * An assistant message carries its thinking (`reasoning`, may be NULL) and its tool calls as finished text bodies
 * (training/chatml.py format_tool_call: "\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n"). `tools` is the text of the tool
 * schemas (one JSON object per line, each followed by a newline) or NULL. Text is plain: it never becomes a control token. The newest
 * messages that fit max_context_tokens are kept (the newest one is cut from the left if it alone is too long).
 * Returns the id count, or a negative v0t_error. */
typedef struct {
    int role;                       /* V0T_ROLE_SYSTEM / USER / ASSISTANT / TOOL */
    const char* text;               /* UTF-8 */
    size_t len;
    const char* reasoning;          /* assistant only, or NULL */
    size_t reasoning_len;
    int n_calls;                    /* assistant only */
    const char* const* calls;       /* n_calls text bodies */
    const size_t* call_lens;
} v0t_message;

enum { V0T_E_ARGS = -1, V0T_E_UTF8 = -2, V0T_E_CAP = -3, V0T_E_ROLE = -4, V0T_E_EMPTY = -5 };
int v0t_chat_prompt(const v0t_tokenizer* tok, const v0t_message* messages, int count, int effort, const char* tools, size_t tools_len,
                    int max_context_tokens, int32_t* out, int cap);

/* Incremental detokenizer: emits only complete UTF-8 characters. */
typedef struct {
    uint8_t pending[4];
    int n;
} v0t_stream;
/* Appends the token's bytes; writes the complete characters now available to out (cap >= max_token_bytes + 4).
 * Returns the byte count. */
size_t v0t_stream_push(const v0t_tokenizer* tok, v0t_stream* st, int32_t id, char* out, size_t cap);
/* The unfinished tail as U+FFFD, 0 or 3 bytes. */
size_t v0t_stream_flush(v0t_stream* st, char* out, size_t cap);

/* xoshiro256** seeded through splitmix64; the same stream in every language port of this layer. */
typedef struct {
    uint64_t s[4];
} v0t_rng;
void v0t_rng_seed(v0t_rng* rng, uint64_t seed);
uint64_t v0t_rng_next(v0t_rng* rng);
double v0t_rng_uniform(v0t_rng* rng);   /* [0, 1), 53 bits */

typedef struct {
    float temperature;      /* 0 = greedy */
    float top_p;            /* keep the smallest head of the distribution whose mass reaches top_p */
    int top_k;              /* 0 = no limit */
} v0t_sampling;

#define V0T_SMALL_K 128
/* Next token from the logits: banned ids are excluded, temperature, then top-k, then top-p, then a draw.
 * Ties are ordered by id. Returns -1 if nothing can be chosen (all banned or non-finite logits). */
int v0t_sample(const float* logits, int n, const int32_t* banned, int n_banned, v0t_sampling cfg, v0t_rng* rng);
/* The ids a model must never emit: every special token but <|im_end|>, <|endoftext|>, <think>, </think>, <tool_call>, </tool_call>. */
int v0t_default_banned(int32_t* out);

#ifdef __cplusplus
}
#endif
#endif
