#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>

#define N_LAYERS 40
#define D_MODEL 2048

struct ggml_tensor {
    int32_t type;
    void * buffer;
    int64_t ne[4];
    size_t nb[4];
    int32_t op;
    int32_t op_params[16];
    int32_t flags;
    struct ggml_tensor * src[10];
    struct ggml_tensor * view_src;
    size_t view_offs;
    void * data;
    char name[64];
    void * extra;
    char padding[8];
};

typedef bool (*ggml_backend_sched_eval_callback)(struct ggml_tensor * t, bool ask, void * user_data);

struct llama_model_params_raw { uint8_t bytes[0x68]; };
struct llama_context_params_raw { uint8_t bytes[0xa8]; };

struct llama_batch {
    int32_t n_tokens;
    int32_t * token;
    float * embd;
    int32_t * pos;
    int32_t * n_seq_id;
    int32_t ** seq_id;
    int8_t * logits;
};

typedef void (*fn_tensor_get)(const struct ggml_tensor *, void *, size_t, size_t);
static fn_tensor_get g_tensor_get = NULL;

struct collect_state {
    bool active;
    bool seen[N_LAYERS];
    float buf[N_LAYERS][D_MODEL];
};

static bool collect_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    struct collect_state * st = (struct collect_state *)user_data;
    if (!st || !st->active) return true;
    if (ask) {
        if (strncmp(t->name, "hc_mixed-", 9) == 0 && strchr(t->name, ' ') == NULL) {
            int l = atoi(t->name + 9);
            if (l >= 0 && l < N_LAYERS && !st->seen[l] && t->ne[0] == D_MODEL && t->type == 0) {
                return true;
            }
        }
        return false;
    }
    if (strncmp(t->name, "hc_mixed-", 9) == 0 && strchr(t->name, ' ') == NULL) {
        int l = atoi(t->name + 9);
        if (l >= 0 && l < N_LAYERS && !st->seen[l] && t->ne[0] == D_MODEL && t->type == 0) {
            int64_t n_tok = t->ne[1];
            if (n_tok > 0) {
                size_t offset = (size_t)(n_tok - 1) * (size_t)D_MODEL * sizeof(float);
                g_tensor_get(t, st->buf[l], offset, D_MODEL * sizeof(float));
                st->seen[l] = true;
            }
        }
    }
    return true;
}

static void unescape_line(char * s) {
    char * r = s, * w = s;
    while (*r) {
        if (r[0] == '\\' && r[1] == 'n') { *w++ = '\n'; r += 2; }
        else if (r[0] == '\\' && r[1] == 't') { *w++ = '\t'; r += 2; }
        else if (r[0] == '\\' && r[1] == '\\') { *w++ = '\\'; r += 2; }
        else { *w++ = *r++; }
    }
    *w = '\0';
}

static void write_json_escaped(FILE * f, const char * s) {
    fputc('"', f);
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"') fputs("\\\"", f);
        else if (c == '\\') fputs("\\\\", f);
        else if (c == '\n') fputs("\\n", f);
        else if (c == '\r') fputs("\\r", f);
        else if (c == '\t') fputs("\\t", f);
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
    fputc('"', f);
}

int main(int argc, char ** argv) {
    const char * mode = NULL;
    const char * model_path = "/storage/emulated/0/Download/IRIDIS/models/Qwen4-35B-A3B-gguf-hexagon-q2k/models/qwen4-les-hexagon.gguf";
    const char * experts_dir = "/storage/emulated/0/Download/IRIDIS/models/Qwen4-35B-A3B-gguf-hexagon-q2k/experts-htp-tiled";
    const char * prompts_path = NULL;
    const char * out_path = NULL;
    int max_tokens = 120;
    int no_think = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--experts") == 0 && i + 1 < argc) experts_dir = argv[++i];
        else if (strcmp(argv[i], "--prompts") == 0 && i + 1 < argc) prompts_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--think") == 0) no_think = 0;
    }

    if (!mode || !prompts_path) {
        fprintf(stderr, "Usage: %s --mode collect|generate|ppl --prompts FILE [--out FILE] [--model GGUF] [--experts DIR] [--max-tokens N]\n", argv[0]);
        return 1;
    }

    const char * lib_dir = "/data/app/~~ggNH3AbX9ZSjTtDVnezn2A==/com.iridis.debug-019sUJTyk2bPW0rlT744uw==/lib/arm64";
    char lib_llama[512], lib_ggml[512];
    snprintf(lib_llama, sizeof(lib_llama), "%s/libllama.so", lib_dir);
    snprintf(lib_ggml, sizeof(lib_ggml), "%s/libggml-base.so", lib_dir);

    void * hg = dlopen(lib_ggml, RTLD_NOW | RTLD_GLOBAL);
    void * h = dlopen(lib_llama, RTLD_NOW | RTLD_GLOBAL);
    if (!hg || !h) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }

    g_tensor_get = (fn_tensor_get)dlsym(hg, "ggml_backend_tensor_get");

    typedef void (*fn_backend_init)(void);
    typedef void (*fn_backend_free)(void);
    typedef struct llama_model_params_raw (*fn_mparams)(void);
    typedef struct llama_context_params_raw (*fn_cparams)(void);
    typedef void * (*fn_load_model)(const char *, struct llama_model_params_raw);
    typedef void * (*fn_init_ctx)(void *, struct llama_context_params_raw);
    typedef const void * (*fn_get_vocab)(void *);
    typedef int32_t (*fn_vocab_n_tokens)(const void *);
    typedef bool (*fn_vocab_is_eog)(const void *, int32_t);
    typedef int32_t (*fn_tokenize)(const void *, const char *, int32_t, int32_t *, int32_t, bool, bool);
    typedef int32_t (*fn_token_to_piece)(const void *, int32_t, char *, int32_t, int32_t, bool);
    typedef struct llama_batch (*fn_batch_get_one)(int32_t *, int32_t);
    typedef int32_t (*fn_decode)(void *, struct llama_batch);
    typedef float * (*fn_get_logits_ith)(void *, int32_t);
    typedef void * (*fn_get_memory)(void *);
    typedef void (*fn_memory_clear)(void *, bool);
    typedef void (*fn_free_ctx)(void *);
    typedef void (*fn_free_model)(void *);

    fn_backend_init backend_init = (fn_backend_init)dlsym(h, "llama_backend_init");
    fn_backend_free backend_free = (fn_backend_free)dlsym(h, "llama_backend_free");
    fn_mparams mparams_fn = (fn_mparams)dlsym(h, "llama_model_default_params");
    fn_cparams cparams_fn = (fn_cparams)dlsym(h, "llama_context_default_params");
    fn_load_model load_model = (fn_load_model)dlsym(h, "llama_model_load_from_file");
    fn_init_ctx init_ctx = (fn_init_ctx)dlsym(h, "llama_init_from_model");
    fn_get_vocab get_vocab = (fn_get_vocab)dlsym(h, "llama_model_get_vocab");
    fn_vocab_n_tokens vocab_n_tokens = (fn_vocab_n_tokens)dlsym(h, "llama_vocab_n_tokens");
    fn_vocab_is_eog vocab_is_eog = (fn_vocab_is_eog)dlsym(h, "llama_vocab_is_eog");
    fn_tokenize tokenize = (fn_tokenize)dlsym(h, "llama_tokenize");
    fn_token_to_piece token_to_piece = (fn_token_to_piece)dlsym(h, "llama_token_to_piece");
    fn_batch_get_one batch_get_one = (fn_batch_get_one)dlsym(h, "llama_batch_get_one");
    fn_decode decode = (fn_decode)dlsym(h, "llama_decode");
    fn_get_logits_ith get_logits_ith = (fn_get_logits_ith)dlsym(h, "llama_get_logits_ith");
    fn_get_memory get_memory = (fn_get_memory)dlsym(h, "llama_get_memory");
    fn_memory_clear memory_clear = (fn_memory_clear)dlsym(h, "llama_memory_clear");
    fn_free_ctx free_ctx = (fn_free_ctx)dlsym(h, "llama_free");
    fn_free_model free_model = (fn_free_model)dlsym(h, "llama_model_free");

    backend_init();

    struct llama_model_params_raw mp = mparams_fn();
    int32_t ngl = 99;
    int32_t slot_bank = 160;
    memcpy(mp.bytes + 0x10, &ngl, 4);
    memcpy(mp.bytes + 0x40, &experts_dir, 8);
    memcpy(mp.bytes + 0x48, &slot_bank, 4);

    void * model = load_model(model_path, mp);
    if (!model) { fprintf(stderr, "load_model failed\n"); return 3; }

    struct collect_state cstate;
    memset(&cstate, 0, sizeof(cstate));

    struct llama_context_params_raw cp = cparams_fn();
    uint32_t n_ctx = 1024;
    uint32_t n_batch = 512;
    uint32_t n_ubatch = 64;
    int32_t n_threads = 6;
    memcpy(cp.bytes + 0x00, &n_ctx, 4);
    memcpy(cp.bytes + 0x04, &n_batch, 4);
    memcpy(cp.bytes + 0x08, &n_ubatch, 4);
    memcpy(cp.bytes + 0x14, &n_threads, 4);
    memcpy(cp.bytes + 0x18, &n_threads, 4);
    if (strcmp(mode, "collect") == 0) {
        ggml_backend_sched_eval_callback cb = collect_cb;
        void * ud = &cstate;
        memcpy(cp.bytes + 0x50, &cb, 8);
        memcpy(cp.bytes + 0x58, &ud, 8);
    }

    void * ctx = init_ctx(model, cp);
    if (!ctx) { fprintf(stderr, "init_ctx failed\n"); return 4; }

    const void * vocab = get_vocab(model);
    int32_t n_vocab = vocab_n_tokens(vocab);
    void * mem = get_memory(ctx);

    FILE * fp = fopen(prompts_path, "r");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", prompts_path); return 5; }

    FILE * fout = out_path ? fopen(out_path, strcmp(mode, "collect") == 0 ? "wb" : "w") : stdout;
    if (!fout) { fprintf(stderr, "Cannot open %s\n", out_path); return 6; }

    char line[8192];
    int idx = 0;
    double total_nll = 0.0;
    long total_pred_tokens = 0;

    while (fgets(line, sizeof(line), fp)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len-1] == '\n' || line[len-1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        unescape_line(line);

        memory_clear(mem, true);

        if (strcmp(mode, "collect") == 0) {
            char formatted[9000];
            if (no_think)
                snprintf(formatted, sizeof(formatted), "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think></think>", line);
            else
                snprintf(formatted, sizeof(formatted), "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>", line);

            int32_t tokens[512];
            int32_t n_tok = tokenize(vocab, formatted, (int32_t)strlen(formatted), tokens, 512, false, true);
            if (n_tok <= 0) continue;

            // Decode prefix without hook if n_tok > 1, then last token with hook?
            // Even simpler: if n_tok <= n_ubatch (64), single ubatch! Hook captures last token directly!
            if (n_tok > (int32_t)n_ubatch) {
                cstate.active = false;
                struct llama_batch b1 = batch_get_one(tokens, n_tok - 1);
                if (decode(ctx, b1) != 0) { fprintf(stderr, "decode failed at %d\n", idx); return 7; }
                memset(cstate.seen, 0, sizeof(cstate.seen));
                cstate.active = true;
                struct llama_batch b2 = batch_get_one(tokens + n_tok - 1, 1);
                if (decode(ctx, b2) != 0) { fprintf(stderr, "decode2 failed at %d\n", idx); return 7; }
            } else {
                memset(cstate.seen, 0, sizeof(cstate.seen));
                cstate.active = true;
                struct llama_batch b = batch_get_one(tokens, n_tok);
                if (decode(ctx, b) != 0) { fprintf(stderr, "decode failed at %d\n", idx); return 7; }
            }
            cstate.active = false;
            int seen_cnt = 0;
            for (int l = 0; l < N_LAYERS; l++) seen_cnt += cstate.seen[l];
            if (seen_cnt != N_LAYERS) {
                fprintf(stderr, "WARN idx=%d seen=%d/%d\n", idx, seen_cnt, N_LAYERS);
            }
            fwrite(cstate.buf, sizeof(float), N_LAYERS * D_MODEL, fout);
            idx++;
            if (idx % 8 == 0) fprintf(stderr, "  collected %d\n", idx);
        } else if (strcmp(mode, "generate") == 0) {
            char formatted[9000];
            if (no_think)
                snprintf(formatted, sizeof(formatted), "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think></think>", line);
            else
                snprintf(formatted, sizeof(formatted), "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>", line);

            int32_t tokens[512];
            int32_t n_tok = tokenize(vocab, formatted, (int32_t)strlen(formatted), tokens, 512, false, true);
            struct llama_batch b = batch_get_one(tokens, n_tok);
            if (decode(ctx, b) != 0) { fprintf(stderr, "prefill failed at %d\n", idx); return 7; }

            char out_text[16384];
            size_t out_len = 0;
            out_text[0] = '\0';

            for (int step = 0; step < max_tokens; step++) {
                float * logits = get_logits_ith(ctx, -1);
                int32_t best = 0;
                float best_v = logits[0];
                for (int32_t v = 1; v < n_vocab; v++) {
                    if (logits[v] > best_v) { best_v = logits[v]; best = v; }
                }
                if (vocab_is_eog(vocab, best)) break;
                char piece[256];
                int32_t n = token_to_piece(vocab, best, piece, sizeof(piece) - 1, 0, false);
                if (n > 0 && out_len + (size_t)n < sizeof(out_text) - 1) {
                    memcpy(out_text + out_len, piece, (size_t)n);
                    out_len += (size_t)n;
                    out_text[out_len] = '\0';
                }
                struct llama_batch b1 = batch_get_one(&best, 1);
                if (decode(ctx, b1) != 0) break;
            }
            fprintf(fout, "{\"idx\":%d,\"prompt\":", idx);
            write_json_escaped(fout, line);
            fprintf(fout, ",\"output\":");
            write_json_escaped(fout, out_text);
            fprintf(fout, "}\n");
            fflush(fout);
            idx++;
            fprintf(stderr, "  generated %d\n", idx);
        } else if (strcmp(mode, "ppl") == 0) {
            int32_t tokens[512];
            int32_t n_tok = tokenize(vocab, line, (int32_t)strlen(line), tokens, 512, false, false);
            if (n_tok < 2) continue;
            // Decode token-by-token or in chunks with all logits enabled
            int32_t pos[512];
            int32_t n_seq_id[512];
            int32_t seq0 = 0;
            int32_t * seq_id[512];
            int8_t logits_flag[512];
            for (int i = 0; i < n_tok; i++) {
                pos[i] = i;
                n_seq_id[i] = 1;
                seq_id[i] = &seq0;
                logits_flag[i] = (i < n_tok - 1) ? 1 : 0;
            }
            struct llama_batch b;
            b.n_tokens = n_tok;
            b.token = tokens;
            b.embd = NULL;
            b.pos = pos;
            b.n_seq_id = n_seq_id;
            b.seq_id = seq_id;
            b.logits = logits_flag;
            if (decode(ctx, b) != 0) { fprintf(stderr, "ppl decode failed at %d\n", idx); return 7; }

            double sample_nll = 0.0;
            for (int i = 0; i < n_tok - 1; i++) {
                float * logits = get_logits_ith(ctx, i);
                int32_t target = tokens[i + 1];
                float max_l = logits[0];
                for (int32_t v = 1; v < n_vocab; v++) if (logits[v] > max_l) max_l = logits[v];
                double sum_exp = 0.0;
                for (int32_t v = 0; v < n_vocab; v++) sum_exp += exp((double)(logits[v] - max_l));
                double log_prob = (double)(logits[target] - max_l) - log(sum_exp);
                sample_nll += -log_prob;
            }
            total_nll += sample_nll;
            total_pred_tokens += (n_tok - 1);
            idx++;
        }
    }

    if (strcmp(mode, "ppl") == 0) {
        double mean_nll = total_nll / (double)(total_pred_tokens > 0 ? total_pred_tokens : 1);
        fprintf(fout, "{\"n_samples\":%d,\"n_tokens\":%ld,\"mean_nll\":%.6f,\"ppl\":%.4f}\n",
                idx, total_pred_tokens, mean_nll, exp(mean_nll));
    }

    if (out_path) fclose(fout);
    fclose(fp);
    free_ctx(ctx);
    free_model(model);
    backend_free();
    return 0;
}
