/* ============================================================================
 * HARDCORE/FLEX — C Reference Model: MoE Transformer Forward Pass
 * ============================================================================
 *
 * Bare-metal implementation of a Transformer forward pass with Mixture-of-
 * Experts (MoE) top-K routing.  No frameworks, no external dependencies
 * beyond the C standard library.
 *
 * Purpose (Phase 0):
 *   1. Golden reference for RTL verification (matches cocotb reference_models.py)
 *   2. Profile: where does time go?  What is bytes-per-token for gpt-oss-20b?
 *   3. Validate the HARDCORE/FLEX dataflow on real numbers before writing Verilog
 *
 * Parameterised via model_config_t — ships with two presets:
 *   - GPT-2 Small  (117 M params, fits KV260)
 *   - gpt-oss-20b  (21 B params, 3.6 B active, ZCU104 target)
 *
 * Matches RTL parameterisation in rtl/common/hardcore_flex_defs.vh:
 *   d_model, n_heads, d_head, n_layers, seq_len, vocab_size,
 *   n_experts, top_k, d_expert_ff
 *
 * Build:  make -C src/c        (see accompanying Makefile)
 * Run:    ./moe_transformer [--gpt2 | --gpt-oss-20b] [--seq-len N]
 *
 * ============================================================================
 * Copyright (c) 2026  HARDCORE/FLEX Project.  MIT License.
 * ============================================================================
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ========================================================================== */
/*  Model Configuration                                                       */
/* ========================================================================== */

typedef struct {
    /* Attention geometry */
    int d_model;
    int n_heads;
    int d_head;
    int n_layers;
    int seq_len;        /* current sequence length (autoregressive position) */
    int max_seq_len;
    int vocab_size;

    /* MoE */
    int n_experts;
    int top_k;
    int d_expert_ff;    /* expert FFN hidden dim */

    /* Attention variant: 0=MHA, 1=GQA, 2=MQA */
    int attn_variant;
    int n_kv_heads;     /* for GQA; MHA => n_heads, MQA => 1 */

    /* Activation: 0=SiLU, 1=GeLU */
    int activation_fn;

    /* Quantization (for byte-count profiling, not compute) */
    int quant_bytes_per_param;  /* 1 for INT8, 0.5 for INT4/MXFP4 */
    float quant_bytes_frac;     /* fractional: 0.5 for INT4 */
} model_config_t;

/* Presets matching rtl/common/hardcore_flex_defs.vh */
static model_config_t CONFIG_GPT2_SMALL = {
    .d_model       = 768,
    .n_heads       = 12,
    .d_head        = 64,
    .n_layers      = 12,
    .seq_len       = 1,
    .max_seq_len   = 1024,
    .vocab_size    = 50257,
    .n_experts     = 1,       /* dense model: 1 expert = standard FFN */
    .top_k         = 1,
    .d_expert_ff   = 3072,    /* 4 * d_model for GPT-2 */
    .attn_variant  = 0,       /* MHA */
    .n_kv_heads    = 12,
    .activation_fn = 1,       /* GeLU */
    .quant_bytes_per_param = 1,
    .quant_bytes_frac      = 1.0f,
};

static model_config_t CONFIG_GPT_OSS_20B = {
    .d_model       = 2304,
    .n_heads       = 32,
    .d_head        = 72,
    .n_layers      = 28,
    .seq_len       = 1,
    .max_seq_len   = 4096,
    .vocab_size    = 131072,
    .n_experts     = 64,      /* MoE: 64 experts, top-4 routing */
    .top_k         = 4,
    .d_expert_ff   = 5120,
    .attn_variant  = 1,       /* GQA */
    .n_kv_heads    = 8,
    .activation_fn = 0,       /* SiLU */
    .quant_bytes_per_param = 1,
    .quant_bytes_frac      = 0.5f,  /* INT4 / MXFP4 */
};

/* ========================================================================== */
/*  Profiling                                                                 */
/* ========================================================================== */

typedef struct {
    double rmsnorm_sec;
    double attn_proj_sec;
    double attn_score_sec;
    double attn_softmax_sec;
    double attn_output_sec;
    double router_sec;
    double expert_ffn_sec;
    double total_sec;

    /* Memory traffic (bytes streamed from external memory per token) */
    int64_t attn_weight_bytes;
    int64_t router_weight_bytes;
    int64_t expert_weight_bytes;
    int64_t total_weight_bytes;
    int64_t active_param_count;
    int64_t total_param_count;
} profile_t;

static profile_t g_profile;

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ========================================================================== */
/*  Memory helpers                                                            */
/* ========================================================================== */

static float *alloc_f32(size_t n)
{
    float *p = (float *)calloc(n, sizeof(float));
    if (!p) {
        fprintf(stderr, "FATAL: alloc_f32 failed for %zu floats\n", n);
        exit(1);
    }
    return p;
}

static void rand_init(float *buf, size_t n, float scale)
{
    for (size_t i = 0; i < n; i++)
        buf[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f * scale;
}

/* ========================================================================== */
/*  Primitive ops  (mirrors tb/cocotb_common/reference_models.py)             */
/* ========================================================================== */

/* ---- matmul: C[M,K] = A[M,N] @ B[N,K] ---- */
static void matmul(const float *A, const float *B, float *C,
                   int M, int N, int K)
{
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < K; k++) {
            double acc = 0.0;
            for (int n = 0; n < N; n++)
                acc += (double)A[m * N + n] * (double)B[n * K + k];
            C[m * K + k] = (float)acc;
        }
    }
}

/* ---- vector += vector ---- */
static void vec_add(float *dst, const float *src, int n)
{
    for (int i = 0; i < n; i++)
        dst[i] += src[i];
}

/* ---- vector *= scalar ---- */
static __attribute__((unused)) void vec_scale(float *v, float s, int n)
{
    for (int i = 0; i < n; i++)
        v[i] *= s;
}


/* ---- softmax (numerically stable, in-place) ---- */
static void softmax(float *x, int n)
{
    float max_val = x[0];
    for (int i = 1; i < n; i++)
        if (x[i] > max_val) max_val = x[i];

    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - max_val);
        sum += (double)x[i];
    }
    float inv_sum = (float)(1.0 / sum);
    for (int i = 0; i < n; i++)
        x[i] *= inv_sum;
}

/* ---- RMSNorm: y = (x / RMS(x)) * gamma ---- */
static void rmsnorm(float *out, const float *x, const float *gamma,
                    int d, float eps)
{
    double ss = 0.0;
    for (int i = 0; i < d; i++)
        ss += (double)x[i] * (double)x[i];
    float inv_rms = 1.0f / sqrtf((float)(ss / d) + eps);
    for (int i = 0; i < d; i++)
        out[i] = x[i] * inv_rms * gamma[i];
}

/* ---- SiLU: y = x * sigmoid(x) ---- */
static float silu(float x)
{
    return x / (1.0f + expf(-x));
}

/* ---- GeLU (tanh approx): y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) ---- */
static float gelu(float x)
{
    float c = 0.7978845608f; /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

/* ---- RoPE positional encoding (applied to Q and K) ---- */
static void rope_embed(float *vec, int d_head, int pos)
{
    for (int i = 0; i < d_head; i += 2) {
        float freq = 1.0f / powf(10000.0f, (float)i / (float)d_head);
        float theta = (float)pos * freq;
        float cos_t = cosf(theta);
        float sin_t = sinf(theta);
        float v0 = vec[i];
        float v1 = vec[i + 1];
        vec[i]     = v0 * cos_t - v1 * sin_t;
        vec[i + 1] = v0 * sin_t + v1 * cos_t;
    }
}

/* ========================================================================== */
/*  Model Weights (randomly initialised — correctness verified by structure)  */
/* ========================================================================== */

typedef struct {
    /* Per-layer weights, laid out as flat arrays */
    float *ln1_gamma;       /* [n_layers * d_model] */
    float *ln2_gamma;       /* [n_layers * d_model] */

    float *wq;              /* [n_layers * d_model * (n_heads * d_head)] */
    float *wk;              /* [n_layers * d_model * (n_kv_heads * d_head)] */
    float *wv;              /* [n_layers * d_model * (n_kv_heads * d_head)] */
    float *wo;              /* [n_layers * (n_heads * d_head) * d_model] */

    /* Expert router: per MoE layer */
    float *router_w;        /* [n_layers * d_model * n_experts] */

    /* Expert FFN weights: gate, up, down  per expert per layer
     * gate: [d_model, d_expert_ff]   — SiLU gating
     * up:   [d_model, d_expert_ff]   — linear up-projection
     * down: [d_expert_ff, d_model]   — down-projection
     */
    float *expert_gate;     /* [n_layers * n_experts * d_model * d_expert_ff] */
    float *expert_up;       /* [n_layers * n_experts * d_model * d_expert_ff] */
    float *expert_down;     /* [n_layers * n_experts * d_expert_ff * d_model] */

    /* Embedding + output head */
    float *tok_embed;       /* [vocab_size * d_model] */
    float *ln_final_gamma;  /* [d_model] */
    float *lm_head;         /* [d_model * vocab_size] */
} model_weights_t;

static size_t weight_offset_expert_gate(const model_config_t *cfg, int layer, int expert)
{
    size_t per_expert = (size_t)cfg->d_model * cfg->d_expert_ff;
    size_t per_layer  = (size_t)cfg->n_experts * per_expert;
    return (size_t)layer * per_layer + (size_t)expert * per_expert;
}

static size_t weight_offset_expert_down(const model_config_t *cfg, int layer, int expert)
{
    size_t per_expert = (size_t)cfg->d_expert_ff * cfg->d_model;
    size_t per_layer  = (size_t)cfg->n_experts * per_expert;
    return (size_t)layer * per_layer + (size_t)expert * per_expert;
}

/* ========================================================================== */
/*  KV Cache  (autoregressive decode)                                         */
/* ========================================================================== */

typedef struct {
    float *k_cache;  /* [n_layers * n_kv_heads * max_seq_len * d_head] */
    float *v_cache;  /* [n_layers * n_kv_heads * max_seq_len * d_head] */
} kv_cache_t;

static size_t kv_offset(const model_config_t *cfg, int layer, int head, int pos)
{
    size_t per_head  = (size_t)cfg->max_seq_len * cfg->d_head;
    size_t per_layer = (size_t)cfg->n_kv_heads * per_head;
    return (size_t)layer * per_layer + (size_t)head * per_head
         + (size_t)pos * cfg->d_head;
}

/* ========================================================================== */
/*  Attention  (single-token decode, one layer)                               */
/* ========================================================================== */

/*
 * Implements the Zone A attention engine dataflow:
 *   QKV projection → RoPE → KV cache write → Q·K^T scoring →
 *   causal mask → softmax → attn_weights · V → output projection
 *
 * For decode (seq_len=1), Q is a single vector; K,V are the full cache.
 */
static void attention_layer(
    const model_config_t *cfg,
    const model_weights_t *w,
    kv_cache_t *kv,
    int layer,
    int pos,              /* current token position in sequence */
    const float *hidden,  /* [d_model] input */
    float *output         /* [d_model] output */
)
{
    int d_model  = cfg->d_model;
    int n_heads  = cfg->n_heads;
    int n_kv     = cfg->n_kv_heads;
    int d_head   = cfg->d_head;
    int q_dim    = n_heads * d_head;
    int kv_dim   = n_kv * d_head;

    /* --- Weight pointers for this layer --- */
    size_t lw_q = (size_t)layer * d_model * q_dim;
    size_t lw_k = (size_t)layer * d_model * kv_dim;
    size_t lw_v = (size_t)layer * d_model * kv_dim;
    size_t lw_o = (size_t)layer * q_dim * d_model;

    float *q_vec = alloc_f32(q_dim);
    float *k_vec = alloc_f32(kv_dim);
    float *v_vec = alloc_f32(kv_dim);

    double t0 = now_sec();

    /* QKV projection: hidden[d_model] @ W[d_model, dim] */
    matmul(hidden, &w->wq[lw_q], q_vec, 1, d_model, q_dim);
    matmul(hidden, &w->wk[lw_k], k_vec, 1, d_model, kv_dim);
    matmul(hidden, &w->wv[lw_v], v_vec, 1, d_model, kv_dim);

    g_profile.attn_proj_sec += now_sec() - t0;

    /* RoPE on Q and K, per head */
    for (int h = 0; h < n_heads; h++)
        rope_embed(&q_vec[h * d_head], d_head, pos);
    for (int h = 0; h < n_kv; h++)
        rope_embed(&k_vec[h * d_head], d_head, pos);

    /* Write K, V to cache at current position */
    for (int h = 0; h < n_kv; h++) {
        memcpy(&kv->k_cache[kv_offset(cfg, layer, h, pos)],
               &k_vec[h * d_head], d_head * sizeof(float));
        memcpy(&kv->v_cache[kv_offset(cfg, layer, h, pos)],
               &v_vec[h * d_head], d_head * sizeof(float));
    }

    /* --- Attention scoring --- */
    float *attn_out = alloc_f32(q_dim);
    float scale = 1.0f / sqrtf((float)d_head);
    int group_size = n_heads / n_kv;  /* heads sharing one KV group */

    t0 = now_sec();

    for (int h = 0; h < n_heads; h++) {
        int kv_h = h / group_size;

        /* Score: Q[h] · K_cache[kv_h, 0..pos]^T   → scores[0..pos] */
        float *scores = alloc_f32(pos + 1);

        for (int t = 0; t <= pos; t++) {
            double dot = 0.0;
            const float *k_t = &kv->k_cache[kv_offset(cfg, layer, kv_h, t)];
            for (int d = 0; d < d_head; d++)
                dot += (double)q_vec[h * d_head + d] * (double)k_t[d];
            scores[t] = (float)dot * scale;
        }

        g_profile.attn_score_sec += now_sec() - t0;
        t0 = now_sec();

        /* Causal mask is implicit: we only computed scores[0..pos] */
        softmax(scores, pos + 1);

        g_profile.attn_softmax_sec += now_sec() - t0;
        t0 = now_sec();

        /* Weighted sum of V cache */
        for (int d = 0; d < d_head; d++) {
            double acc = 0.0;
            for (int t = 0; t <= pos; t++)
                acc += (double)scores[t]
                     * (double)kv->v_cache[kv_offset(cfg, layer, kv_h, t)
                                           + d];
            attn_out[h * d_head + d] = (float)acc;
        }

        g_profile.attn_output_sec += now_sec() - t0;
        t0 = now_sec();

        free(scores);
    }

    /* Output projection: attn_out[q_dim] @ Wo[q_dim, d_model] */
    matmul(attn_out, &w->wo[lw_o], output, 1, q_dim, d_model);
    g_profile.attn_proj_sec += now_sec() - t0;

    free(q_vec);
    free(k_vec);
    free(v_vec);
    free(attn_out);
}

/* ========================================================================== */
/*  Expert Router  (MoE top-K selection — the Zone A novel contribution)      */
/* ========================================================================== */

/*
 * Pipeline matching RTL expert_router.v:
 *   1. COMPUTE_LOGITS:  hidden @ router_weights → logit vector
 *   2. SOFTMAX:         softmax(logits) → routing probabilities
 *   3. TOP_K:           select top-K expert indices from probabilities
 *   4. EMIT_PREFETCH:   (in hardware, emit prefetch hints to Zone B)
 *
 * Returns expert indices and normalised routing weights.
 */
static void expert_route(
    const model_config_t *cfg,
    const float *hidden,          /* [d_model] */
    const float *router_w,        /* [d_model * n_experts] */
    int   *out_expert_indices,    /* [top_k] selected expert IDs */
    float *out_expert_weights,    /* [top_k] normalised routing weights */
    float *logit_buf              /* [n_experts] scratch */
)
{
    int d_model   = cfg->d_model;
    int n_experts = cfg->n_experts;
    int top_k     = cfg->top_k;

    double t0 = now_sec();

    /* Step 1: router logits = hidden @ router_weights */
    matmul(hidden, router_w, logit_buf, 1, d_model, n_experts);

    /* Step 2: softmax → probabilities (in-place) */
    softmax(logit_buf, n_experts);

    /* Step 3: top-K selection (simple linear scan — n_experts ≤ 128) */
    /* Initialise with -inf values so any real prob wins */
    for (int k = 0; k < top_k; k++) {
        out_expert_indices[k] = -1;
        out_expert_weights[k] = -1.0f;
    }

    for (int e = 0; e < n_experts; e++) {
        /* Find the min in the current top-K buffer */
        int min_idx = 0;
        float min_val = out_expert_weights[0];
        for (int k = 1; k < top_k; k++) {
            if (out_expert_weights[k] < min_val) {
                min_val = out_expert_weights[k];
                min_idx = k;
            }
        }
        /* Replace if current probability is larger */
        if (logit_buf[e] > min_val) {
            out_expert_indices[min_idx] = e;
            out_expert_weights[min_idx] = logit_buf[e];
        }
    }

    /* Renormalise top-K weights to sum to 1 */
    float wsum = 0.0f;
    for (int k = 0; k < top_k; k++)
        wsum += out_expert_weights[k];
    if (wsum > 0.0f) {
        float inv = 1.0f / wsum;
        for (int k = 0; k < top_k; k++)
            out_expert_weights[k] *= inv;
    }

    g_profile.router_sec += now_sec() - t0;

    /* Step 4: EMIT_PREFETCH — in real hardware, this is a prefetch hint
     * pulse on the bus to Zone B.  In C, it's a printf trace. */
#ifdef TRACE_PREFETCH
    printf("  [PREFETCH] layer router: top-%d experts = {", top_k);
    for (int k = 0; k < top_k; k++)
        printf(" %d(%.3f)", out_expert_indices[k], out_expert_weights[k]);
    printf(" }\n");
#endif
}

/* ========================================================================== */
/*  MoE FFN  (Expert Feed-Forward with gated SiLU/GeLU)                      */
/* ========================================================================== */

/*
 * For each selected expert:
 *   gate_out = hidden @ W_gate       [d_model] → [d_expert_ff]
 *   up_out   = hidden @ W_up         [d_model] → [d_expert_ff]
 *   mid      = activation(gate_out) * up_out
 *   out      = mid @ W_down          [d_expert_ff] → [d_model]
 *
 * Final output = weighted sum of expert outputs.
 *
 * In hardware, W_gate/W_up/W_down are streamed from Zone B BRAM cache,
 * prefetched by the streaming controller using router hints.
 */
static void moe_ffn(
    const model_config_t *cfg,
    const model_weights_t *w,
    int layer,
    const float *hidden,           /* [d_model] input */
    const int   *expert_indices,   /* [top_k] selected experts */
    const float *expert_weights,   /* [top_k] routing weights */
    float *output                  /* [d_model] output (zeroed by caller) */
)
{
    int d_model    = cfg->d_model;
    int d_ff       = cfg->d_expert_ff;
    int top_k      = cfg->top_k;
    int act_fn     = cfg->activation_fn;

    float *gate_out = alloc_f32(d_ff);
    float *up_out   = alloc_f32(d_ff);
    float *mid      = alloc_f32(d_ff);
    float *expert_out = alloc_f32(d_model);

    double t0 = now_sec();

    for (int k = 0; k < top_k; k++) {
        int eidx = expert_indices[k];
        float ew = expert_weights[k];

        if (eidx < 0) continue;  /* safety */

        size_t gate_off = weight_offset_expert_gate(cfg, layer, eidx);
        size_t up_off   = gate_off;  /* same layout for up — offset by expert_up base */
        size_t down_off = weight_offset_expert_down(cfg, layer, eidx);

        /* gate = hidden @ W_gate */
        matmul(hidden, &w->expert_gate[gate_off], gate_out, 1, d_model, d_ff);

        /* up = hidden @ W_up */
        matmul(hidden, &w->expert_up[up_off], up_out, 1, d_model, d_ff);

        /* mid = activation(gate) * up */
        for (int i = 0; i < d_ff; i++) {
            float g = (act_fn == 0) ? silu(gate_out[i]) : gelu(gate_out[i]);
            mid[i] = g * up_out[i];
        }

        /* expert_out = mid @ W_down */
        matmul(mid, &w->expert_down[down_off], expert_out, 1, d_ff, d_model);

        /* Accumulate weighted expert output */
        for (int i = 0; i < d_model; i++)
            output[i] += ew * expert_out[i];
    }

    g_profile.expert_ffn_sec += now_sec() - t0;

    free(gate_out);
    free(up_out);
    free(mid);
    free(expert_out);
}

/* ========================================================================== */
/*  Full Forward Pass  (single token, autoregressive decode)                  */
/* ========================================================================== */

/*
 * Mirrors Zone A top-level pipeline (rtl/zone_a/zone_a_top.v):
 *   Token embedding → for each layer:
 *     RMSNorm → Attention → residual add →
 *     RMSNorm → Expert Router → MoE FFN → residual add
 *   → Final RMSNorm → LM head → logits
 */
static void forward(
    const model_config_t *cfg,
    const model_weights_t *w,
    kv_cache_t *kv,
    int token_id,
    int pos,
    float *logits    /* [vocab_size] output */
)
{
    int d_model = cfg->d_model;
    int n_layers = cfg->n_layers;

    /* --- Token embedding lookup --- */
    float *hidden = alloc_f32(d_model);
    memcpy(hidden, &w->tok_embed[(size_t)token_id * d_model],
           d_model * sizeof(float));

    float *norm_out = alloc_f32(d_model);
    float *attn_out = alloc_f32(d_model);
    float *ffn_out  = alloc_f32(d_model);

    /* Scratch buffers for router */
    int   *expert_idx = (int *)calloc(cfg->top_k, sizeof(int));
    float *expert_wt  = alloc_f32(cfg->top_k);
    float *logit_buf  = alloc_f32(cfg->n_experts);

    /* --- Layer loop --- */
    for (int L = 0; L < n_layers; L++) {
        double t0;

        /* -- Pre-attention RMSNorm -- */
        t0 = now_sec();
        rmsnorm(norm_out, hidden, &w->ln1_gamma[(size_t)L * d_model],
                d_model, 1e-6f);
        g_profile.rmsnorm_sec += now_sec() - t0;

        /* -- Attention -- */
        memset(attn_out, 0, d_model * sizeof(float));
        attention_layer(cfg, w, kv, L, pos, norm_out, attn_out);

        /* Residual connection */
        vec_add(hidden, attn_out, d_model);

        /* -- Post-attention RMSNorm -- */
        t0 = now_sec();
        rmsnorm(norm_out, hidden, &w->ln2_gamma[(size_t)L * d_model],
                d_model, 1e-6f);
        g_profile.rmsnorm_sec += now_sec() - t0;

        /* -- Expert Router → top-K selection -- */
        size_t router_off = (size_t)L * cfg->d_model * cfg->n_experts;
        expert_route(cfg, norm_out, &w->router_w[router_off],
                     expert_idx, expert_wt, logit_buf);

        /* -- MoE FFN (or standard FFN if n_experts == 1) -- */
        memset(ffn_out, 0, d_model * sizeof(float));
        moe_ffn(cfg, w, L, norm_out, expert_idx, expert_wt, ffn_out);

        /* Residual connection */
        vec_add(hidden, ffn_out, d_model);
    }

    /* --- Final RMSNorm --- */
    {
        double t0 = now_sec();
        rmsnorm(norm_out, hidden, w->ln_final_gamma, d_model, 1e-6f);
        g_profile.rmsnorm_sec += now_sec() - t0;
    }

    /* --- LM head: norm_out @ lm_head → logits --- */
    matmul(norm_out, w->lm_head, logits, 1, d_model, cfg->vocab_size);

    free(hidden);
    free(norm_out);
    free(attn_out);
    free(ffn_out);
    free(expert_idx);
    free(expert_wt);
    free(logit_buf);
}

/* ========================================================================== */
/*  Weight allocation and random initialisation                               */
/* ========================================================================== */

static void alloc_weights(const model_config_t *cfg, model_weights_t *w)
{
    int d  = cfg->d_model;
    int nl = cfg->n_layers;
    int nh = cfg->n_heads;
    int nk = cfg->n_kv_heads;
    int dh = cfg->d_head;
    int ne = cfg->n_experts;
    int df = cfg->d_expert_ff;
    int V  = cfg->vocab_size;

    w->ln1_gamma    = alloc_f32((size_t)nl * d);
    w->ln2_gamma    = alloc_f32((size_t)nl * d);

    w->wq           = alloc_f32((size_t)nl * d * nh * dh);
    w->wk           = alloc_f32((size_t)nl * d * nk * dh);
    w->wv           = alloc_f32((size_t)nl * d * nk * dh);
    w->wo           = alloc_f32((size_t)nl * nh * dh * d);

    w->router_w     = alloc_f32((size_t)nl * d * ne);

    w->expert_gate  = alloc_f32((size_t)nl * ne * d * df);
    w->expert_up    = alloc_f32((size_t)nl * ne * d * df);
    w->expert_down  = alloc_f32((size_t)nl * ne * df * d);

    w->tok_embed    = alloc_f32((size_t)V * d);
    w->ln_final_gamma = alloc_f32(d);
    w->lm_head      = alloc_f32((size_t)d * V);
}

static void init_weights_random(const model_config_t *cfg, model_weights_t *w)
{
    int d  = cfg->d_model;
    int nl = cfg->n_layers;
    int nh = cfg->n_heads;
    int nk = cfg->n_kv_heads;
    int dh = cfg->d_head;
    int ne = cfg->n_experts;
    int df = cfg->d_expert_ff;
    int V  = cfg->vocab_size;
    float s = 0.02f;   /* Xavier-ish init scale */

    /* Layer norms: init gamma to 1.0 */
    for (int i = 0; i < nl * d; i++) w->ln1_gamma[i] = 1.0f;
    for (int i = 0; i < nl * d; i++) w->ln2_gamma[i] = 1.0f;
    for (int i = 0; i < d; i++) w->ln_final_gamma[i] = 1.0f;

    rand_init(w->wq,   (size_t)nl * d * nh * dh, s);
    rand_init(w->wk,   (size_t)nl * d * nk * dh, s);
    rand_init(w->wv,   (size_t)nl * d * nk * dh, s);
    rand_init(w->wo,   (size_t)nl * nh * dh * d, s);

    rand_init(w->router_w, (size_t)nl * d * ne, s);

    /* Expert weights: init at smaller scale to prevent blowup */
    float es = s / sqrtf((float)ne);
    rand_init(w->expert_gate, (size_t)nl * ne * d * df, es);
    rand_init(w->expert_up,   (size_t)nl * ne * d * df, es);
    rand_init(w->expert_down, (size_t)nl * ne * df * d, es);

    rand_init(w->tok_embed, (size_t)V * d, s);
    rand_init(w->lm_head,   (size_t)d * V, s);
}

static void free_weights(model_weights_t *w)
{
    free(w->ln1_gamma);
    free(w->ln2_gamma);
    free(w->wq);
    free(w->wk);
    free(w->wv);
    free(w->wo);
    free(w->router_w);
    free(w->expert_gate);
    free(w->expert_up);
    free(w->expert_down);
    free(w->tok_embed);
    free(w->ln_final_gamma);
    free(w->lm_head);
}

/* ========================================================================== */
/*  KV Cache allocation                                                       */
/* ========================================================================== */

static void alloc_kv_cache(const model_config_t *cfg, kv_cache_t *kv)
{
    size_t n = (size_t)cfg->n_layers * cfg->n_kv_heads
             * cfg->max_seq_len * cfg->d_head;
    kv->k_cache = alloc_f32(n);
    kv->v_cache = alloc_f32(n);
}

static void free_kv_cache(kv_cache_t *kv)
{
    free(kv->k_cache);
    free(kv->v_cache);
}

/* ========================================================================== */
/*  Parameter & memory traffic counting                                       */
/* ========================================================================== */

static void count_params(const model_config_t *cfg, profile_t *p)
{
    int64_t d  = cfg->d_model;
    int64_t nl = cfg->n_layers;
    int64_t nh = cfg->n_heads;
    int64_t nk = cfg->n_kv_heads;
    int64_t dh = cfg->d_head;
    int64_t ne = cfg->n_experts;
    int64_t df = cfg->d_expert_ff;
    int64_t V  = cfg->vocab_size;
    int64_t tk = cfg->top_k;

    /* Per-layer attention params */
    int64_t attn_per_layer = d * nh * dh    /* Wq */
                           + d * nk * dh    /* Wk */
                           + d * nk * dh    /* Wv */
                           + nh * dh * d    /* Wo */
                           + 2 * d;         /* 2x RMSNorm gamma */

    /* Per-layer router params */
    int64_t router_per_layer = d * ne;

    /* Per-expert FFN params (gate + up + down) */
    int64_t ffn_per_expert = d * df         /* gate */
                           + d * df         /* up */
                           + df * d;        /* down */

    /* Total per layer */
    int64_t total_per_layer = attn_per_layer + router_per_layer
                            + ne * ffn_per_expert;

    /* Active per layer (only top_k experts) */
    int64_t active_per_layer = attn_per_layer + router_per_layer
                             + tk * ffn_per_expert;

    /* Global params */
    int64_t embed_params = V * d + d + d * V;   /* tok_embed + ln_final + lm_head */

    p->total_param_count  = nl * total_per_layer + embed_params;
    p->active_param_count = nl * active_per_layer + embed_params;

    /* Memory traffic per token (bytes streamed at inference quantisation) */
    float bpp = cfg->quant_bytes_frac;
    p->attn_weight_bytes   = (int64_t)(nl * attn_per_layer * bpp);
    p->router_weight_bytes = (int64_t)(nl * router_per_layer * bpp);
    p->expert_weight_bytes = (int64_t)(nl * tk * ffn_per_expert * bpp);
    p->total_weight_bytes  = p->attn_weight_bytes
                           + p->router_weight_bytes
                           + p->expert_weight_bytes;
}

/* ========================================================================== */
/*  argmax over logits                                                        */
/* ========================================================================== */

static int argmax(const float *v, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[best]) best = i;
    return best;
}

/* ========================================================================== */
/*  Print helpers                                                             */
/* ========================================================================== */

static void print_config(const model_config_t *cfg, const char *name)
{
    printf("============================================================\n");
    printf("  Model: %s\n", name);
    printf("============================================================\n");
    printf("  d_model       = %d\n",  cfg->d_model);
    printf("  n_heads       = %d\n",  cfg->n_heads);
    printf("  n_kv_heads    = %d\n",  cfg->n_kv_heads);
    printf("  d_head        = %d\n",  cfg->d_head);
    printf("  n_layers      = %d\n",  cfg->n_layers);
    printf("  max_seq_len   = %d\n",  cfg->max_seq_len);
    printf("  vocab_size    = %d\n",  cfg->vocab_size);
    printf("  n_experts     = %d\n",  cfg->n_experts);
    printf("  top_k         = %d\n",  cfg->top_k);
    printf("  d_expert_ff   = %d\n",  cfg->d_expert_ff);
    printf("  attn_variant  = %s\n",
           cfg->attn_variant == 0 ? "MHA" :
           cfg->attn_variant == 1 ? "GQA" : "MQA");
    printf("  activation    = %s\n",
           cfg->activation_fn == 0 ? "SiLU" : "GeLU");
    printf("  quant         = %.1f bytes/param\n", cfg->quant_bytes_frac);
    printf("============================================================\n\n");
}

static void print_profile(const model_config_t *cfg __attribute__((unused)),
                          const profile_t *p,
                          int n_tokens)
{
    printf("\n");
    printf("============================================================\n");
    printf("  Profile Summary  (%d tokens generated)\n", n_tokens);
    printf("============================================================\n");
    printf("  Total time:          %.4f s\n", p->total_sec);
    if (n_tokens > 0)
        printf("  Throughput:          %.2f tok/s\n",
               (double)n_tokens / p->total_sec);
    printf("\n");
    printf("  Time breakdown (cumulative over all tokens):\n");
    printf("    RMSNorm:           %.4f s  (%5.1f%%)\n",
           p->rmsnorm_sec,     100.0 * p->rmsnorm_sec / p->total_sec);
    printf("    Attn projection:   %.4f s  (%5.1f%%)\n",
           p->attn_proj_sec,   100.0 * p->attn_proj_sec / p->total_sec);
    printf("    Attn scoring:      %.4f s  (%5.1f%%)\n",
           p->attn_score_sec,  100.0 * p->attn_score_sec / p->total_sec);
    printf("    Attn softmax:      %.4f s  (%5.1f%%)\n",
           p->attn_softmax_sec,100.0 * p->attn_softmax_sec / p->total_sec);
    printf("    Attn output:       %.4f s  (%5.1f%%)\n",
           p->attn_output_sec, 100.0 * p->attn_output_sec / p->total_sec);
    printf("    Expert router:     %.4f s  (%5.1f%%)\n",
           p->router_sec,      100.0 * p->router_sec / p->total_sec);
    printf("    Expert FFN:        %.4f s  (%5.1f%%)\n",
           p->expert_ffn_sec,  100.0 * p->expert_ffn_sec / p->total_sec);
    printf("\n");
    printf("  Parameter counts:\n");
    printf("    Total params:      %lld  (%.2f B)\n",
           (long long)p->total_param_count,
           p->total_param_count / 1e9);
    printf("    Active params/tok: %lld  (%.2f B)\n",
           (long long)p->active_param_count,
           p->active_param_count / 1e9);
    printf("\n");
    printf("  Memory traffic per token (at quantised precision):\n");
    printf("    Attention weights: %lld bytes  (%.2f GB)\n",
           (long long)p->attn_weight_bytes,
           p->attn_weight_bytes / 1e9);
    printf("    Router weights:    %lld bytes  (%.2f GB)\n",
           (long long)p->router_weight_bytes,
           p->router_weight_bytes / 1e9);
    printf("    Expert weights:    %lld bytes  (%.2f GB)\n",
           (long long)p->expert_weight_bytes,
           p->expert_weight_bytes / 1e9);
    printf("    TOTAL per token:   %lld bytes  (%.2f GB)\n",
           (long long)p->total_weight_bytes,
           p->total_weight_bytes / 1e9);
    printf("\n");

    /* tok/s projections for FPGA boards (bandwidth-limited model from §3) */
    printf("  FPGA tok/s projections (bandwidth-limited):\n");
    double gb_per_tok = p->total_weight_bytes / 1e9;
    if (gb_per_tok > 0.0) {
        printf("    KV260  (~15 GB/s real):   %.1f tok/s\n", 15.0 / gb_per_tok);
        printf("    ZCU104 (~22 GB/s w/ MoE prefetch): %.1f tok/s\n",
               22.0 / gb_per_tok);
        printf("    ZCU104 (~25 GB/s optimistic):      %.1f tok/s\n",
               25.0 / gb_per_tok);
    }
    printf("============================================================\n");
}

/* ========================================================================== */
/*  Usage                                                                     */
/* ========================================================================== */

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s [OPTIONS]\n"
        "\n"
        "  --gpt2          Use GPT-2 Small config  (117M params, default)\n"
        "  --gpt-oss-20b   Use gpt-oss-20b config  (21B MoE)\n"
        "  --seq-len N     Generate N tokens        (default: 8)\n"
        "  --seed S        Random seed              (default: 42)\n"
        "  --profile-only  Print param counts and memory traffic, then exit\n"
        "  -h, --help      Show this help\n"
        "\n"
        "Examples:\n"
        "  %s --gpt2 --seq-len 16\n"
        "  %s --gpt-oss-20b --profile-only\n",
        prog, prog, prog);
}

/* ========================================================================== */
/*  Main                                                                      */
/* ========================================================================== */

int main(int argc, char **argv)
{
    model_config_t cfg = CONFIG_GPT2_SMALL;
    const char *model_name = "GPT-2 Small";
    int gen_len = 8;
    int seed = 42;
    int profile_only = 0;

    /* --- Parse args --- */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gpt2") == 0) {
            cfg = CONFIG_GPT2_SMALL;
            model_name = "GPT-2 Small";
        } else if (strcmp(argv[i], "--gpt-oss-20b") == 0) {
            cfg = CONFIG_GPT_OSS_20B;
            model_name = "gpt-oss-20b (MoE)";
        } else if (strcmp(argv[i], "--seq-len") == 0 && i + 1 < argc) {
            gen_len = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--profile-only") == 0) {
            profile_only = 1;
        } else if (strcmp(argv[i], "-h") == 0 ||
                   strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    srand(seed);

    /* --- Print config and param analysis --- */
    print_config(&cfg, model_name);
    memset(&g_profile, 0, sizeof(g_profile));
    count_params(&cfg, &g_profile);

    if (profile_only) {
        printf("  [profile-only mode — no inference, just parameter analysis]\n\n");
        g_profile.total_sec = 1.0;  /* avoid div-by-zero in print */
        print_profile(&cfg, &g_profile, 0);
        return 0;
    }

    /* --- Allocate and initialise --- */
    printf("Allocating weights...\n");
    model_weights_t weights;
    memset(&weights, 0, sizeof(weights));

    /*
     * For gpt-oss-20b, full weight allocation requires ~40+ GB.
     * In profile-only mode we skip this.  For actual inference testing,
     * use GPT-2 Small or reduce n_layers/n_experts.
     */
    int64_t weight_bytes_needed = g_profile.total_param_count * (int64_t)sizeof(float);
    printf("  Weight memory needed: %.2f GB (%.2f B params × %zu bytes)\n",
           weight_bytes_needed / 1e9,
           g_profile.total_param_count / 1e9,
           sizeof(float));

    if (weight_bytes_needed > (int64_t)32 * 1024 * 1024 * 1024LL) {
        printf("\n  WARNING: Full weight allocation would exceed 32 GB.\n");
        printf("  Running with reduced config for reference validation.\n");
        printf("  Use --profile-only for full gpt-oss-20b parameter analysis.\n\n");

        /* Fall back to 2-layer version for actual computation */
        cfg.n_layers = 2;
        printf("  Reduced to n_layers=%d for memory-constrained execution.\n\n", cfg.n_layers);
        memset(&g_profile, 0, sizeof(g_profile));
        count_params(&cfg, &g_profile);
    }

    alloc_weights(&cfg, &weights);
    printf("Initialising weights (random, seed=%d)...\n", seed);
    init_weights_random(&cfg, &weights);

    kv_cache_t kv;
    alloc_kv_cache(&cfg, &kv);

    float *logits = alloc_f32(cfg.vocab_size);

    /* --- Autoregressive generation loop --- */
    printf("\nGenerating %d tokens...\n\n", gen_len);

    /* Start with a random token as prompt */
    int token = rand() % cfg.vocab_size;
    printf("  [prompt token: %d]\n", token);

    double t_start = now_sec();

    for (int t = 0; t < gen_len; t++) {
        cfg.seq_len = t + 1;   /* current sequence length */
        forward(&cfg, &weights, &kv, token, t, logits);

        /* Greedy decode: argmax */
        int next_token = argmax(logits, cfg.vocab_size);
        printf("  pos=%3d  token=%6d → next=%6d\n", t, token, next_token);
        token = next_token;
    }

    double t_end = now_sec();
    g_profile.total_sec = t_end - t_start;

    /* --- Report --- */
    print_profile(&cfg, &g_profile, gen_len);

    /* --- Cleanup --- */
    free(logits);
    free_kv_cache(&kv);
    free_weights(&weights);

    printf("\nDone.\n");
    return 0;
}
