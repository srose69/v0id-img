/* v0id text layer, see v0id_text.h. Plain C99. */
#include "v0id_text.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "v0id_unicode.h"

/* ============================================================== Unicode classes */
static int in_ranges(const uint32_t (*table)[2], int n, uint32_t c) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (c < table[mid][0]) hi = mid - 1;
        else if (c > table[mid][1]) lo = mid + 1;
        else return 1;
    }
    return 0;
}
static int is_letter(uint32_t c) { return c < 128 ? ((c | 32) >= 'a' && (c | 32) <= 'z') : in_ranges(V0T_LETTER, V0T_LETTER_N, c); }
static int is_number(uint32_t c) { return c < 128 ? (c >= '0' && c <= '9') : in_ranges(V0T_NUMBER, V0T_NUMBER_N, c); }
/* White_Space, the class of \s in the pre-tokenizer pattern. */
static int is_space(uint32_t c) {
    return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
/* What Python's str.strip() removes. */

/* ============================================================== UTF-8 */
/* Length of the sequence starting at p (1..4) when it is valid. 0: invalid, err = bytes of the maximal invalid
 * prefix; -1: valid so far but cut off by the end of the input (err = bytes available). */
static int utf8_step(const uint8_t* p, size_t n, int* err) {
    uint8_t b = p[0];
    int need;
    uint8_t lo = 0x80, hi = 0xBF;
    if (b < 0x80) return 1;
    if (b >= 0xC2 && b <= 0xDF) need = 2;
    else if (b >= 0xE0 && b <= 0xEF) {
        need = 3;
        if (b == 0xE0) lo = 0xA0;
        if (b == 0xED) hi = 0x9F;
    } else if (b >= 0xF0 && b <= 0xF4) {
        need = 4;
        if (b == 0xF0) lo = 0x90;
        if (b == 0xF4) hi = 0x8F;
    } else {
        *err = 1;
        return 0;
    }
    for (int i = 1; i < need; ++i) {
        if ((size_t)i >= n) {
            *err = i;
            return -1;
        }
        if (p[i] < lo || p[i] > hi) {
            *err = i;
            return 0;
        }
        lo = 0x80;
        hi = 0xBF;
    }
    return need;
}

static int utf8_put(uint32_t c, uint8_t* o) {
    if (c < 0x80) { o[0] = (uint8_t)c; return 1; }
    if (c < 0x800) { o[0] = 0xC0 | (c >> 6); o[1] = 0x80 | (c & 63); return 2; }
    if (c < 0x10000) { o[0] = 0xE0 | (c >> 12); o[1] = 0x80 | ((c >> 6) & 63); o[2] = 0x80 | (c & 63); return 3; }
    o[0] = 0xF0 | (c >> 18); o[1] = 0x80 | ((c >> 12) & 63); o[2] = 0x80 | ((c >> 6) & 63); o[3] = 0x80 | (c & 63);
    return 4;
}

static uint32_t utf8_get(const uint8_t* p, int len) {
    if (len == 1) return p[0];
    if (len == 2) return ((p[0] & 31u) << 6) | (p[1] & 63u);
    if (len == 3) return ((p[0] & 15u) << 12) | ((p[1] & 63u) << 6) | (p[2] & 63u);
    return ((p[0] & 7u) << 18) | ((p[1] & 63u) << 12) | ((p[2] & 63u) << 6) | (p[3] & 63u);
}

/* ============================================================== JSON (just enough for a tokenizer.json) */
enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };
typedef struct {
    uint8_t t;
    uint8_t b;
    int32_t first, next, count;
    const char* key;
    uint32_t keylen;
    const char* str;
    uint32_t strlen;
    double num;
} jnode;

typedef struct {
    const char* s;
    size_t n, i;
    jnode* nodes;
    int count, cap;
    char* arena;
    size_t used;
    int fail;
} jparser;

static void j_ws(jparser* p) {
    while (p->i < p->n && (p->s[p->i] == ' ' || p->s[p->i] == '\n' || p->s[p->i] == '\t' || p->s[p->i] == '\r')) p->i++;
}

static int j_new(jparser* p) {
    if (p->count == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 1024;
        jnode* grown = (jnode*)realloc(p->nodes, sizeof(jnode) * (size_t)p->cap);
        if (!grown) { p->fail = 1; return -1; }
        p->nodes = grown;
    }
    memset(&p->nodes[p->count], 0, sizeof(jnode));
    p->nodes[p->count].first = p->nodes[p->count].next = -1;
    return p->count++;
}

static int hex4(const char* s) {
    int v = 0;
    for (int i = 0; i < 4; ++i) {
        char c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= c - '0';
        else if ((c | 32) >= 'a' && (c | 32) <= 'f') v |= (c | 32) - 'a' + 10;
        else return -1;
    }
    return v;
}

/* Parses a string at p->i (on the opening quote); the decoded text is copied to the arena. */
static int j_string(jparser* p, const char** out, uint32_t* outlen) {
    p->i++;
    char* dst = p->arena + p->used;
    size_t k = 0;
    while (p->i < p->n && p->s[p->i] != '"') {
        char c = p->s[p->i++];
        if (c != '\\') { dst[k++] = c; continue; }
        if (p->i >= p->n) return 0;
        c = p->s[p->i++];
        switch (c) {
            case 'n': dst[k++] = '\n'; break;
            case 't': dst[k++] = '\t'; break;
            case 'r': dst[k++] = '\r'; break;
            case 'b': dst[k++] = '\b'; break;
            case 'f': dst[k++] = '\f'; break;
            case 'u': {
                if (p->i + 4 > p->n) return 0;
                int u = hex4(p->s + p->i);
                if (u < 0) return 0;
                p->i += 4;
                uint32_t cp = (uint32_t)u;
                if (cp >= 0xD800 && cp < 0xDC00 && p->i + 6 <= p->n && p->s[p->i] == '\\' && p->s[p->i + 1] == 'u') {
                    int lo = hex4(p->s + p->i + 2);
                    if (lo >= 0xDC00 && lo < 0xE000) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + ((uint32_t)lo - 0xDC00);
                        p->i += 6;
                    }
                }
                k += (size_t)utf8_put(cp, (uint8_t*)dst + k);
                break;
            }
            default: dst[k++] = c;   /* \" \\ \/ */
        }
    }
    if (p->i >= p->n) return 0;
    p->i++;
    dst[k] = 0;
    p->used += k + 1;
    *out = dst;
    *outlen = (uint32_t)k;
    return 1;
}

static int j_value(jparser* p, int depth);

static int j_container(jparser* p, int depth, int obj) {
    int self = j_new(p);
    if (self < 0 || depth > 64) return -1;
    p->nodes[self].t = obj ? J_OBJ : J_ARR;
    p->i++;
    j_ws(p);
    int last = -1;
    if (p->i < p->n && p->s[p->i] == (obj ? '}' : ']')) { p->i++; return self; }
    for (;;) {
        const char* key = NULL;
        uint32_t keylen = 0;
        j_ws(p);
        if (obj) {
            if (p->i >= p->n || p->s[p->i] != '"' || !j_string(p, &key, &keylen)) return -1;
            j_ws(p);
            if (p->i >= p->n || p->s[p->i] != ':') return -1;
            p->i++;
        }
        int child = j_value(p, depth + 1);
        if (child < 0) return -1;
        p->nodes[child].key = key;
        p->nodes[child].keylen = keylen;
        if (last < 0) p->nodes[self].first = child; else p->nodes[last].next = child;
        last = child;
        p->nodes[self].count++;
        j_ws(p);
        if (p->i >= p->n) return -1;
        char c = p->s[p->i++];
        if (c == (obj ? '}' : ']')) return self;
        if (c != ',') return -1;
    }
}

static int j_value(jparser* p, int depth) {
    j_ws(p);
    if (p->i >= p->n) return -1;
    char c = p->s[p->i];
    if (c == '{') return j_container(p, depth, 1);
    if (c == '[') return j_container(p, depth, 0);
    int id = j_new(p);
    if (id < 0) return -1;
    if (c == '"') {
        p->nodes[id].t = J_STR;
        const char* s;
        uint32_t len;
        if (!j_string(p, &s, &len)) return -1;
        p->nodes[id].str = s;
        p->nodes[id].strlen = len;
        return id;
    }
    if (!strncmp(p->s + p->i, "true", 4) && p->i + 4 <= p->n) { p->nodes[id].t = J_BOOL; p->nodes[id].b = 1; p->i += 4; return id; }
    if (!strncmp(p->s + p->i, "false", 5) && p->i + 5 <= p->n) { p->nodes[id].t = J_BOOL; p->i += 5; return id; }
    if (!strncmp(p->s + p->i, "null", 4) && p->i + 4 <= p->n) { p->i += 4; return id; }
    char* end;
    p->nodes[id].t = J_NUM;
    p->nodes[id].num = strtod(p->s + p->i, &end);
    if (end == p->s + p->i) return -1;
    p->i = (size_t)(end - p->s);
    return id;
}

static int j_get(const jparser* p, int obj, const char* key) {
    if (obj < 0 || p->nodes[obj].t != J_OBJ) return -1;
    size_t kl = strlen(key);
    for (int c = p->nodes[obj].first; c >= 0; c = p->nodes[c].next)
        if (p->nodes[c].keylen == kl && !memcmp(p->nodes[c].key, key, kl)) return c;
    return -1;
}

/* ============================================================== tokenizer */
typedef struct {
    uint64_t key;
    int32_t rank;
} merge_slot;

struct v0t_tokenizer {
    int n_vocab, max_token_bytes;
    uint8_t* bytes;           /* raw bytes of every token, concatenated */
    uint32_t* off;            /* n_vocab + 1 offsets into bytes */
    uint8_t* special;         /* no bytes: skipped when decoding */
    char* mapped;             /* the byte-level spelling of every token, concatenated */
    uint32_t* moff;
    int32_t* vocab_slot;      /* hash of the spelling -> id + 1 */
    uint32_t vocab_mask;
    int32_t byte_id[256];
    merge_slot* merges;
    uint32_t merge_mask;
    int32_t* merged;          /* rank -> id of the merged token */
    int n_merges;
};

static uint32_t fnv(const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*)data;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 16777619u;
    return h;
}

static int32_t vocab_find(const v0t_tokenizer* t, const char* s, size_t n) {
    for (uint32_t h = fnv(s, n) & t->vocab_mask;; h = (h + 1) & t->vocab_mask) {
        int32_t v = t->vocab_slot[h];
        if (!v) return -1;
        int id = v - 1;
        if (t->moff[id + 1] - t->moff[id] == n && !memcmp(t->mapped + t->moff[id], s, n)) return id;
    }
}

static uint32_t pair_hash(uint64_t k) { return (uint32_t)((k * 0x9E3779B97F4A7C15ull) >> 32); }

static int32_t merge_rank(const v0t_tokenizer* t, int32_t a, int32_t b) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    for (uint32_t h = pair_hash(key) & t->merge_mask;; h = (h + 1) & t->merge_mask) {
        if (t->merges[h].rank < 0) return -1;
        if (t->merges[h].key == key) return t->merges[h].rank;
    }
}

void v0t_free(v0t_tokenizer* t) {
    if (!t) return;
    free(t->bytes); free(t->off); free(t->special); free(t->mapped); free(t->moff);
    free(t->vocab_slot); free(t->merges); free(t->merged);
    free(t);
}

int v0t_vocab_size(const v0t_tokenizer* t) { return t->n_vocab; }
int v0t_max_token_bytes(const v0t_tokenizer* t) { return t->max_token_bytes; }

/* GPT-2 byte <-> printable code point table. */
static void byte_tables(uint32_t to_cp[256], int16_t from_cp[512]) {
    int n = 0;
    for (int i = 0; i < 512; ++i) from_cp[i] = -1;
    for (int b = 0; b < 256; ++b) {
        int plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        to_cp[b] = plain ? (uint32_t)b : 256u + (uint32_t)n++;
        from_cp[to_cp[b]] = (int16_t)b;
    }
}

v0t_tokenizer* v0t_load(const char* json, size_t len) {
    jparser p;
    memset(&p, 0, sizeof p);
    p.s = json;
    p.n = len;
    p.arena = (char*)malloc(len * 2 + 64);
    v0t_tokenizer* t = (v0t_tokenizer*)calloc(1, sizeof *t);
    if (!p.arena || !t) goto fail;
    int root = j_value(&p, 0);
    if (root < 0 || p.fail) goto fail;
    int model = j_get(&p, root, "model");
    int vocab = j_get(&p, model, "vocab"), merges = j_get(&p, model, "merges");
    if (vocab < 0 || merges < 0 || p.nodes[vocab].t != J_OBJ || p.nodes[merges].t != J_ARR) goto fail;

    int max_id = -1;
    for (int c = p.nodes[vocab].first; c >= 0; c = p.nodes[c].next) {
        if (p.nodes[c].t != J_NUM || p.nodes[c].num < 0) goto fail;
        if ((int)p.nodes[c].num > max_id) max_id = (int)p.nodes[c].num;
    }
    t->n_vocab = max_id + 1;
    if (t->n_vocab < V0T_SPECIALS + 256) goto fail;
    size_t spell_bytes = 0;
    for (int c = p.nodes[vocab].first; c >= 0; c = p.nodes[c].next) spell_bytes += p.nodes[c].keylen;
    t->mapped = (char*)malloc(spell_bytes + 1);
    t->moff = (uint32_t*)calloc((size_t)t->n_vocab + 1, 4);
    t->bytes = (uint8_t*)malloc(spell_bytes + 1);
    t->off = (uint32_t*)calloc((size_t)t->n_vocab + 1, 4);
    t->special = (uint8_t*)calloc((size_t)t->n_vocab, 1);
    if (!t->mapped || !t->moff || !t->bytes || !t->off || !t->special) goto fail;

    /* spellings in id order */
    const jnode** by_id = (const jnode**)calloc((size_t)t->n_vocab, sizeof *by_id);
    if (!by_id) goto fail;
    for (int c = p.nodes[vocab].first; c >= 0; c = p.nodes[c].next) by_id[(int)p.nodes[c].num] = &p.nodes[c];
    uint32_t to_cp[256];
    int16_t from_cp[512];
    byte_tables(to_cp, from_cp);
    size_t mpos = 0, bpos = 0;
    for (int id = 0; id < t->n_vocab; ++id) {
        t->moff[id] = (uint32_t)mpos;
        t->off[id] = (uint32_t)bpos;
        if (by_id[id]) {
            memcpy(t->mapped + mpos, by_id[id]->key, by_id[id]->keylen);
            mpos += by_id[id]->keylen;
            const uint8_t* s = (const uint8_t*)by_id[id]->key;
            size_t i = 0, n = by_id[id]->keylen;
            int plain = 1;
            size_t start = bpos;
            while (i < n) {
                int err, l = utf8_step(s + i, n - i, &err);
                if (l <= 0) { plain = 0; break; }
                uint32_t cp = utf8_get(s + i, l);
                if (cp >= 512 || from_cp[cp] < 0) { plain = 0; break; }
                t->bytes[bpos++] = (uint8_t)from_cp[cp];
                i += (size_t)l;
            }
            if (!plain) { bpos = start; t->special[id] = 1; }
        } else {
            t->special[id] = 1;
        }
        if ((int)(bpos - t->off[id]) > t->max_token_bytes) t->max_token_bytes = (int)(bpos - t->off[id]);
    }
    t->moff[t->n_vocab] = (uint32_t)mpos;
    t->off[t->n_vocab] = (uint32_t)bpos;
    free(by_id);

    uint32_t size = 1;
    while (size < (uint32_t)t->n_vocab * 2) size <<= 1;
    t->vocab_mask = size - 1;
    t->vocab_slot = (int32_t*)calloc(size, 4);
    if (!t->vocab_slot) goto fail;
    for (int id = 0; id < t->n_vocab; ++id) {
        if (t->moff[id + 1] == t->moff[id]) continue;
        uint32_t h = fnv(t->mapped + t->moff[id], t->moff[id + 1] - t->moff[id]) & t->vocab_mask;
        while (t->vocab_slot[h]) h = (h + 1) & t->vocab_mask;
        t->vocab_slot[h] = id + 1;
    }
    for (int b = 0; b < 256; ++b) {
        uint8_t u[4];
        int l = utf8_put(to_cp[b], u);
        t->byte_id[b] = vocab_find(t, (const char*)u, (size_t)l);
        if (t->byte_id[b] < 0) goto fail;
    }

    size = 1;
    while (size < (uint32_t)p.nodes[merges].count * 2 + 2) size <<= 1;
    t->merge_mask = size - 1;
    t->merges = (merge_slot*)malloc(sizeof(merge_slot) * size);
    t->merged = (int32_t*)malloc(sizeof(int32_t) * (size_t)(p.nodes[merges].count + 1));
    if (!t->merges || !t->merged) goto fail;
    for (uint32_t i = 0; i < size; ++i) t->merges[i].rank = -1;
    char* joined = (char*)malloc(len + 1);
    if (!joined) goto fail;
    int rank = 0;
    for (int c = p.nodes[merges].first; c >= 0; c = p.nodes[c].next) {
        const char *a, *b;
        size_t al, bl;
        if (p.nodes[c].t == J_ARR && p.nodes[c].count == 2) {          /* ["a", "b"] */
            const jnode* x = &p.nodes[p.nodes[c].first];
            const jnode* y = &p.nodes[x->next];
            a = x->str; al = x->strlen; b = y->str; bl = y->strlen;
        } else if (p.nodes[c].t == J_STR) {                              /* "a b" */
            const char* sp = (const char*)memchr(p.nodes[c].str, ' ', p.nodes[c].strlen);
            if (!sp) continue;
            a = p.nodes[c].str; al = (size_t)(sp - a); b = sp + 1; bl = p.nodes[c].strlen - al - 1;
        } else continue;
        int32_t ia = vocab_find(t, a, al), ib = vocab_find(t, b, bl);
        memcpy(joined, a, al);
        memcpy(joined + al, b, bl);
        int32_t im = vocab_find(t, joined, al + bl);
        if (ia < 0 || ib < 0 || im < 0) continue;
        uint64_t key = ((uint64_t)(uint32_t)ia << 32) | (uint32_t)ib;
        uint32_t h = pair_hash(key) & t->merge_mask;
        while (t->merges[h].rank >= 0 && t->merges[h].key != key) h = (h + 1) & t->merge_mask;
        if (t->merges[h].rank >= 0) continue;                            /* the first occurrence of a pair wins */
        t->merges[h].key = key;
        t->merges[h].rank = rank;
        t->merged[rank++] = im;
    }
    free(joined);
    t->n_merges = rank;
    free(p.nodes);
    free(p.arena);
    return t;
fail:
    free(p.nodes);
    free(p.arena);
    v0t_free(t);
    return NULL;
}

/* ============================================================== encode */
typedef struct {
    int32_t rank, pos, a, b;
} heap_item;

static int heap_less(const heap_item* x, const heap_item* y) { return x->rank < y->rank || (x->rank == y->rank && x->pos < y->pos); }

static void heap_push(heap_item* h, int* n, heap_item v) {
    int i = (*n)++;
    while (i > 0) {
        int up = (i - 1) >> 1;
        if (!heap_less(&v, &h[up])) break;
        h[i] = h[up];
        i = up;
    }
    h[i] = v;
}

static heap_item heap_pop(heap_item* h, int* n) {
    heap_item top = h[0], v = h[--(*n)];
    int i = 0;
    for (;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        heap_item cur = v;
        if (l < *n && heap_less(&h[l], &cur)) { m = l; cur = h[l]; }
        if (r < *n && heap_less(&h[r], &cur)) { m = r; }
        if (m == i) break;
        h[i] = h[m];
        i = m;
    }
    if (*n > 0) h[i] = v;
    return top;
}

typedef struct {
    int32_t *id, *prev, *next;
    heap_item* heap;
    int cap;
} bpe_scratch;

/* BPE of the bytes of one pre-token; appends ids to out (counting beyond cap). */
static void bpe_word(const v0t_tokenizer* t, const uint8_t* w, int m, bpe_scratch* s, int32_t* out, int cap, int* count) {
    for (int i = 0; i < m; ++i) {
        s->id[i] = t->byte_id[w[i]];
        s->prev[i] = i - 1;
        s->next[i] = i + 1 < m ? i + 1 : -1;
    }
    int hn = 0;
    for (int i = 0; i + 1 < m; ++i) {
        int32_t r = merge_rank(t, s->id[i], s->id[i + 1]);
        if (r >= 0) heap_push(s->heap, &hn, (heap_item){r, i, s->id[i], s->id[i + 1]});
    }
    while (hn > 0) {
        heap_item top = heap_pop(s->heap, &hn);
        int l = top.pos, r = s->next[l];
        if (s->id[l] != top.a || r < 0 || s->id[r] != top.b) continue;       /* stale entry */
        s->id[l] = t->merged[top.rank];
        s->next[l] = s->next[r];
        if (s->next[r] >= 0) s->prev[s->next[r]] = l;
        s->id[r] = -1;
        if (s->prev[l] >= 0) {
            int32_t pr = merge_rank(t, s->id[s->prev[l]], s->id[l]);
            if (pr >= 0) heap_push(s->heap, &hn, (heap_item){pr, s->prev[l], s->id[s->prev[l]], s->id[l]});
        }
        if (s->next[l] >= 0) {
            int32_t nr = merge_rank(t, s->id[l], s->id[s->next[l]]);
            if (nr >= 0) heap_push(s->heap, &hn, (heap_item){nr, l, s->id[l], s->id[s->next[l]]});
        }
    }
    for (int i = 0; i >= 0 && i < m; i = s->next[i]) {
        if (*count < cap) out[*count] = s->id[i];
        ++*count;
        if (s->next[i] < 0) break;
    }
}

int v0t_encode(const v0t_tokenizer* t, const char* text, size_t len, int32_t* out, int cap) {
    const uint8_t* u = (const uint8_t*)text;
    uint32_t* cp = (uint32_t*)malloc(sizeof(uint32_t) * (len + 1) * 2);
    if (!cp) return -1;
    uint32_t* at = cp + len + 1;     /* byte offset of every code point, and one past the end */
    size_t n = 0;
    for (size_t i = 0; i < len;) {
        int err, l = utf8_step(u + i, len - i, &err);
        if (l <= 0) { free(cp); return -1; }
        cp[n] = utf8_get(u + i, l);
        at[n++] = (uint32_t)i;
        i += (size_t)l;
    }
    at[n] = (uint32_t)len;

    bpe_scratch s;
    s.cap = (int)len + 1;
    s.id = (int32_t*)malloc(sizeof(int32_t) * 3 * (size_t)s.cap);
    s.heap = (heap_item*)malloc(sizeof(heap_item) * 3 * (size_t)s.cap);
    if (!s.id || !s.heap) { free(cp); free(s.id); free(s.heap); return -1; }
    s.prev = s.id + s.cap;
    s.next = s.prev + s.cap;

    int count = 0;
    size_t i = 0;
    while (i < n) {
        size_t e = i;
        if (cp[i] == '\'' && i + 1 < n) {            /* 's 't 'm 'd 're 've 'll */
            uint32_t c1 = cp[i + 1], c2 = i + 2 < n ? cp[i + 2] : 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') e = i + 2;
            else if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) e = i + 3;
        }
        if (e == i) {
            size_t j = (cp[i] == ' ') ? i + 1 : i;   /* ` ?` */
            if (j < n && is_letter(cp[j])) { for (e = j; e < n && is_letter(cp[e]); ++e) {} }
            else if (j < n && is_number(cp[j])) { for (e = j; e < n && is_number(cp[e]); ++e) {} }
            else if (j < n && !is_space(cp[j])) { for (e = j; e < n && !is_space(cp[e]) && !is_letter(cp[e]) && !is_number(cp[e]); ++e) {} }
            else {                                   /* \s+(?!\S) | \s+ */
                for (e = i; e < n && is_space(cp[e]); ++e) {}
                if (e < n && e - i > 1) --e;
            }
        }
        bpe_word(t, u + at[i], (int)(at[e] - at[i]), &s, out, cap, &count);
        i = e;
    }
    free(cp);
    free(s.id);
    free(s.heap);
    return count;
}

/* ============================================================== decode, streaming */
typedef struct {
    char* out;
    size_t cap, pos;
} sink;

static void put(sink* k, uint8_t b) {
    if (k->pos < k->cap) k->out[k->pos] = (char)b;
    k->pos++;
}

/* Feeds bytes through the lossy UTF-8 decoder of st: complete characters go to the sink, an unfinished tail
 * stays pending, invalid sequences become U+FFFD (one per maximal invalid prefix, like Rust's from_utf8_lossy). */
static void feed(v0t_stream* st, const uint8_t* bytes, size_t n, sink* k) {
    uint8_t buf[4 + 4];
    size_t total = (size_t)st->n + n;
    uint8_t* all = (total <= sizeof buf) ? buf : (uint8_t*)malloc(total);
    if (!all) return;
    memcpy(all, st->pending, (size_t)st->n);
    memcpy(all + st->n, bytes, n);
    size_t i = 0;
    st->n = 0;
    while (i < total) {
        int err, l = utf8_step(all + i, total - i, &err);
        if (l > 0) {
            for (int j = 0; j < l; ++j) put(k, all[i + (size_t)j]);
            i += (size_t)l;
        } else if (l < 0) {
            memcpy(st->pending, all + i, total - i);
            st->n = (int)(total - i);
            break;
        } else {
            put(k, 0xEF); put(k, 0xBF); put(k, 0xBD);
            i += (size_t)err;
        }
    }
    if (all != buf) free(all);
}

static void token_bytes(const v0t_tokenizer* t, int32_t id, const uint8_t** p, size_t* n) {
    if (id < 0 || id >= t->n_vocab || t->special[id]) { *p = NULL; *n = 0; return; }
    *p = t->bytes + t->off[id];
    *n = t->off[id + 1] - t->off[id];
}

size_t v0t_decode(const v0t_tokenizer* t, const int32_t* ids, int n, char* out, size_t cap) {
    v0t_stream st = {{0}, 0};
    sink k = {out, cap, 0};
    for (int i = 0; i < n; ++i) {
        const uint8_t* p;
        size_t l;
        token_bytes(t, ids[i], &p, &l);
        if (l) feed(&st, p, l, &k);
    }
    if (st.n) { put(&k, 0xEF); put(&k, 0xBF); put(&k, 0xBD); }
    return k.pos;
}

size_t v0t_stream_push(const v0t_tokenizer* t, v0t_stream* st, int32_t id, char* out, size_t cap) {
    const uint8_t* p;
    size_t l;
    token_bytes(t, id, &p, &l);
    sink k = {out, cap, 0};
    if (l) feed(st, p, l, &k);
    return k.pos < cap ? k.pos : cap;
}

size_t v0t_stream_flush(v0t_stream* st, char* out, size_t cap) {
    if (!st->n || cap < 3) { st->n = 0; return 0; }
    st->n = 0;
    out[0] = (char)0xEF; out[1] = (char)0xBF; out[2] = (char)0xBD;
    return 3;
}

/* ============================================================== chat prompt */
static int has_fffd(const uint8_t* p, size_t n) {
    for (size_t i = 0; i + 2 < n; ++i)
        if (p[i] == 0xEF && p[i + 1] == 0xBF && p[i + 2] == 0xBD) return 1;
    return 0;
}

/* ids growing on demand */
typedef struct {
    int32_t* p;
    int n, cap;
    int oom;
} ivec;

static void iv_push(ivec* v, int32_t id) {
    if (v->oom) return;
    if (v->n == v->cap) {
        int cap = v->cap ? v->cap * 2 : 64;
        int32_t* q = (int32_t*)realloc(v->p, sizeof(int32_t) * (size_t)cap);
        if (!q) { v->oom = 1; return; }
        v->p = q;
        v->cap = cap;
    }
    v->p[v->n++] = id;
}

static void iv_append(ivec* v, const int32_t* ids, int n) {
    for (int i = 0; i < n; ++i) iv_push(v, ids[i]);
}

/* Encodes the concatenation a + b + c and appends the ids (one string, as the reference does). 0, or a negative error. */
static int enc3(const v0t_tokenizer* t, ivec* v, const char* a, size_t al, const char* b, size_t bl, const char* c, size_t cl) {
    size_t total = al + bl + cl;
    if (!total) return 0;
    char* buf = (char*)malloc(total);
    int32_t* tmp = (int32_t*)malloc(sizeof(int32_t) * (total + 1));
    if (!buf || !tmp) { free(buf); free(tmp); return V0T_E_ARGS; }
    if (al) memcpy(buf, a, al);
    if (bl) memcpy(buf + al, b, bl);
    if (cl) memcpy(buf + al + bl, c, cl);
    int n = v0t_encode(t, buf, total, tmp, (int)total + 1);
    free(buf);
    if (n < 0) { free(tmp); return V0T_E_UTF8; }
    iv_append(v, tmp, n);
    free(tmp);
    return 0;
}

#define LIT(s) (s), sizeof(s) - 1

static int ascii_ws(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v'; }

/* str.strip(" \t\r\n\f\v"): ASCII whitespace only, in every language port */
static void strip_ascii(const char** s, size_t* n) {
    while (*n && ascii_ws((*s)[0])) { ++*s; --*n; }
    while (*n && ascii_ws((*s)[*n - 1])) --*n;
}

static const char* const ROLE_NAMES[4] = {"system\n", "user\n", "assistant\n", "tool\n"};
static const size_t ROLE_NAME_LENS[4] = {7, 5, 10, 5};

/* one message as ids; 0 or a negative error */
static int render_turn(const v0t_tokenizer* t, ivec* v, const v0t_message* m) {
    int err;
    iv_push(v, V0T_IM_START);
    if (m->role == V0T_ROLE_SYSTEM || m->role == V0T_ROLE_USER) {
        if ((err = enc3(t, v, ROLE_NAMES[m->role], ROLE_NAME_LENS[m->role], m->text, m->len, NULL, 0))) return err;
    } else if (m->role == V0T_ROLE_TOOL) {
        if ((err = enc3(t, v, LIT("tool\n"), m->text, m->len, LIT("\n")))) return err;
    } else {
        const char* r = m->reasoning;
        size_t rl = r ? m->reasoning_len : 0;
        const char* c = m->text;
        size_t cl = m->len;
        strip_ascii(&r, &rl);
        strip_ascii(&c, &cl);
        if ((err = enc3(t, v, LIT(V0T_FMT_ASSISTANT), NULL, 0, NULL, 0))) return err;
        iv_push(v, V0T_THINK);
        if ((err = enc3(t, v, r, rl, NULL, 0, NULL, 0))) return err;
        iv_push(v, V0T_END_THINK);
        if ((err = enc3(t, v, c, cl, NULL, 0, NULL, 0))) return err;
        for (int i = 0; i < m->n_calls; ++i) {
            iv_push(v, V0T_TOOL_CALL);
            if ((err = enc3(t, v, m->calls[i], m->call_lens[i], NULL, 0, NULL, 0))) return err;
            iv_push(v, V0T_END_TOOL_CALL);
        }
    }
    iv_push(v, V0T_IM_END);
    return enc3(t, v, LIT(V0T_FMT_NEWLINE), NULL, 0, NULL, 0);
}

int v0t_chat_prompt(const v0t_tokenizer* t, const v0t_message* msgs, int count, int effort, const char* tools, size_t tools_len,
                    int max_ctx, int32_t* out, int cap) {
    static const char* const efforts[] = V0T_EFFORTS;
    if (count < 1 || !msgs || effort < 0 || effort > 3 || max_ctx < 1) return V0T_E_ARGS;
    for (int i = 0; i < count; ++i)
        if (msgs[i].role < 0 || msgs[i].role > 3) return V0T_E_ROLE;
    const v0t_message* last = &msgs[count - 1];
    if (last->role != V0T_ROLE_USER && last->role != V0T_ROLE_TOOL) return V0T_E_ROLE;
    const char* lt = last->text;
    size_t ll = last->len;
    strip_ascii(&lt, &ll);
    if (!ll) return V0T_E_EMPTY;

    int err = 0;
    ivec head = {0}, tail = {0}, body = {0};
    ivec* turns = NULL;
    int n_turns = 0;
    iv_push(&head, V0T_IM_START);
    if ((err = enc3(t, &head, LIT(V0T_FMT_SYSTEM), efforts[effort], strlen(efforts[effort]), LIT("."))) != 0) goto done;
    if (tools && tools_len) {
        if ((err = enc3(t, &head, LIT(V0T_FMT_TOOLS_HEAD), tools, tools_len, LIT(V0T_FMT_TOOLS_MID))) != 0) goto done;
        iv_push(&head, V0T_TOOL_CALL);
        if ((err = enc3(t, &head, LIT(V0T_FMT_TOOLS_EXAMPLE), NULL, 0, NULL, 0)) != 0) goto done;
        iv_push(&head, V0T_END_TOOL_CALL);
    }
    iv_push(&head, V0T_IM_END);
    if ((err = enc3(t, &head, LIT(V0T_FMT_NEWLINE), NULL, 0, NULL, 0)) != 0) goto done;
    iv_push(&tail, V0T_IM_START);
    if ((err = enc3(t, &tail, LIT(V0T_FMT_ASSISTANT), NULL, 0, NULL, 0)) != 0) goto done;
    iv_push(&tail, V0T_THINK);
    if (effort == V0T_EFFORT_OFF) iv_push(&tail, V0T_END_THINK);
    if (head.oom || tail.oom) { err = V0T_E_ARGS; goto done; }

    int budget = max_ctx - head.n - tail.n;
    if (budget < 1) { err = V0T_E_CAP; goto done; }
    turns = (ivec*)calloc((size_t)count, sizeof(ivec));
    if (!turns) { err = V0T_E_ARGS; goto done; }
    for (int m = count - 1; m >= 0; --m) {
        ivec* v = &turns[n_turns];
        if ((err = render_turn(t, v, &msgs[m])) != 0) { n_turns++; goto done; }
        if (v->oom) { n_turns++; err = V0T_E_ARGS; goto done; }
        if (v->n <= budget) { budget -= v->n; ++n_turns; continue; }
        if (n_turns == 0) {                                   /* the newest turn alone is too long: keep the end of its text */
            const v0t_message* mm = &msgs[m];
            ivec before = {0}, after = {0}, content = {0};
            int e2 = 0;
            iv_push(&before, V0T_IM_START);
            e2 = enc3(t, &before, ROLE_NAMES[mm->role], ROLE_NAME_LENS[mm->role], NULL, 0, NULL, 0);
            if (!e2 && mm->role == V0T_ROLE_TOOL) e2 = enc3(t, &after, LIT("\n"), NULL, 0, NULL, 0);
            iv_push(&after, V0T_IM_END);
            if (!e2) e2 = enc3(t, &after, LIT(V0T_FMT_NEWLINE), NULL, 0, NULL, 0);
            if (!e2) e2 = enc3(t, &content, mm->text, mm->len, NULL, 0, NULL, 0);
            if (!e2 && (before.oom || after.oom || content.oom)) e2 = V0T_E_ARGS;
            if (!e2) {
                int room = budget - before.n - after.n;
                int from = room > 0 && content.n > room ? content.n - room : (room > 0 ? 0 : content.n);
                int n = content.n - from;
                int original_has = has_fffd((const uint8_t*)mm->text, mm->len);
                while (n > 0) {                                /* ...starting at a UTF-8 boundary */
                    size_t cap_bytes = (size_t)n * (size_t)(t->max_token_bytes + 1) + 8;
                    char* buf = (char*)malloc(cap_bytes);
                    if (!buf) { e2 = V0T_E_ARGS; break; }
                    size_t w = v0t_decode(t, content.p + from, n, buf, cap_bytes);
                    int ok = original_has || !has_fffd((const uint8_t*)buf, w);
                    free(buf);
                    if (ok) break;
                    ++from;
                    --n;
                }
                if (!e2 && n <= 0) e2 = V0T_E_CAP;
                if (!e2) {
                    v->n = 0;
                    iv_append(v, before.p, before.n);
                    iv_append(v, content.p + from, n);
                    iv_append(v, after.p, after.n);
                    if (v->oom) e2 = V0T_E_ARGS;
                }
            }
            free(before.p); free(after.p); free(content.p);
            if (e2) { n_turns++; err = e2; goto done; }
            budget -= v->n;
            ++n_turns;
        }
        break;
    }
    iv_append(&body, head.p, head.n);
    for (int k = n_turns - 1; k >= 0; --k) iv_append(&body, turns[k].p, turns[k].n);
    iv_append(&body, tail.p, tail.n);
    if (body.oom) { err = V0T_E_ARGS; goto done; }
    if (body.n > cap) { err = V0T_E_CAP; goto done; }
    memcpy(out, body.p, sizeof(int32_t) * (size_t)body.n);
    err = body.n;
done:
    for (int k = 0; k < n_turns; ++k) free(turns[k].p);
    free(turns);
    free(head.p); free(tail.p); free(body.p);
    return err;
}

/* ============================================================== sampler */
static uint64_t splitmix(uint64_t* x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

void v0t_rng_seed(v0t_rng* r, uint64_t seed) {
    for (int i = 0; i < 4; ++i) r->s[i] = splitmix(&seed);
}

static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

uint64_t v0t_rng_next(v0t_rng* r) {
    uint64_t result = rotl(r->s[1] * 5, 7) * 9, t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl(r->s[3], 45);
    return result;
}

double v0t_rng_uniform(v0t_rng* r) { return (double)(v0t_rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }

int v0t_default_banned(int32_t* out) {
    for (int i = 0; i < V0T_N_BANNED; ++i) out[i] = V0T_BANNED[i];
    return V0T_N_BANNED;
}

typedef struct {
    float v;
    int32_t i;
} cand;

static int cand_cmp(const void* a, const void* b) {
    const cand *x = (const cand*)a, *y = (const cand*)b;
    if (x->v != y->v) return x->v > y->v ? -1 : 1;
    return x->i < y->i ? -1 : x->i > y->i;
}

int v0t_sample(const float* logits, int n, const int32_t* banned, int nb, v0t_sampling cfg, v0t_rng* rng) {
    for (int i = 0; i < n; ++i)
        if (!isfinite(logits[i])) return -1;
    const float inv = cfg.temperature > 0 ? 1.0f / cfg.temperature : 1.0f;
    cand small[V0T_SMALL_K], *c = small;
    int k = 0, limit = cfg.top_k > 0 ? cfg.top_k : n, allocated = 0;
    if (cfg.temperature <= 0) limit = 1;
    if (limit > V0T_SMALL_K) {
        c = (cand*)malloc(sizeof(cand) * (size_t)n);
        if (!c) return -1;
        allocated = 1;
    }
    if (!allocated) {
        for (int i = 0; i < n; ++i) {
            int skip = 0;
            for (int b = 0; b < nb; ++b) skip |= banned[b] == i;
            if (skip) continue;
            float v = cfg.temperature > 0 ? logits[i] * inv : logits[i];
            if (k == limit && !(v > c[k - 1].v)) continue;           /* equal values keep the lower id */
            int j = k < limit ? k++ : k - 1;
            while (j > 0 && v > c[j - 1].v) { c[j] = c[j - 1]; --j; }
            c[j].v = v;
            c[j].i = i;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            int skip = 0;
            for (int b = 0; b < nb; ++b) skip |= banned[b] == i;
            if (skip) continue;
            c[k].v = cfg.temperature > 0 ? logits[i] * inv : logits[i];
            c[k++].i = i;
        }
        qsort(c, (size_t)k, sizeof(cand), cand_cmp);
        if (k > limit) k = limit;
    }
    int pick = -1;
    if (k > 0) {
        if (cfg.temperature <= 0 || k == 1) pick = c[0].i;
        else {
            double sum = 0, top = c[0].v, p[1];
            double* prob = (double*)malloc(sizeof(double) * (size_t)k);
            if (!prob) prob = p, k = 1;
            for (int j = 0; j < k; ++j) { prob[j] = exp((double)c[j].v - top); sum += prob[j]; }
            double cum = 0, kept = 0;
            int keep = 0;
            for (int j = 0; j < k; ++j) {                             /* exclusive cumulative mass below top_p */
                prob[j] /= sum;
                if (j > 0 && !(cum < (double)cfg.top_p)) break;
                cum += prob[j];
                kept = cum;
                keep = j + 1;
            }
            double u = v0t_rng_uniform(rng) * kept, acc = 0;
            pick = c[keep - 1].i;
            for (int j = 0; j < keep; ++j) {
                acc += prob[j];
                if (acc > u) { pick = c[j].i; break; }
            }
            if (prob != p) free(prob);
        }
    }
    if (allocated) free(c);
    return pick;
}
