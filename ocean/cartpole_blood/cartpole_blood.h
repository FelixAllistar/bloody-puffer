#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "raylib.h"
typedef float obs_t;
#include "pufferenv.h"
#include "blood_cartpole_ffi.h"

#define ACT_SIZES {2}
#define OBS_SIZE 4
#define NUM_ATNS 1

#define WIDTH 600
#define HEIGHT 200
#define SCALE 100

typedef struct Log Log;
struct Log {
    float perf;
    float episode_length;
    float x_threshold_termination;
    float pole_angle_termination;
    float max_steps_termination;
    float n;
    float score;
};

typedef struct Client Client;
struct Client {
};

struct Env {
    Log log;
    Agent agents[1];
    int tag;
    int boundary_reached;
    int num_agents;
    Client* client;
    unsigned int rng;
    State state;
};
typedef Env CartpoleBlood;

static inline void ensure_blood_thread(void) {
    static __thread int entered = 0;
    if (__builtin_expect(!entered, 0)) {
        blood_thread_enter();
        entered = 1;
    }
}

static inline void sync_blood_log(CartpoleBlood* env) {
    if (env->state.log_n > 0.0f) {
        env->log.perf += env->state.log_perf;
        env->log.episode_length += env->state.log_episode_length;
        env->log.score += env->state.log_score;
        env->log.x_threshold_termination += env->state.log_x_term;
        env->log.pole_angle_termination += env->state.log_pole_term;
        env->log.max_steps_termination += env->state.log_max_term;
        env->log.n += env->state.log_n;
        env->state.log_perf = 0.0f;
        env->state.log_episode_length = 0.0f;
        env->state.log_score = 0.0f;
        env->state.log_x_term = 0.0f;
        env->state.log_pole_term = 0.0f;
        env->state.log_max_term = 0.0f;
        env->state.log_n = 0.0f;
    }
}

void init(CartpoleBlood* env) {
    memset(&env->log, 0, sizeof(Log));
    env->state.tick = 0;
    env->state.episode_return = 0.0f;
    env->state.rng = env->rng ? env->rng : 1u;
    env->state.log_perf = 0.0f;
    env->state.log_episode_length = 0.0f;
    env->state.log_x_term = 0.0f;
    env->state.log_pole_term = 0.0f;
    env->state.log_max_term = 0.0f;
    env->state.log_n = 0.0f;
    env->state.log_score = 0.0f;
}

void puf_close(CartpoleBlood* env) {
    (void)env;
}

const Color BLOOD_BG       = (Color){13, 14, 16, 255};     // #0d0e10
const Color BLOOD_CARD     = (Color){20, 21, 24, 255};     // #141518
const Color BLOOD_BORDER   = (Color){42, 45, 52, 255};     // #2a2d34
const Color BLOOD_CRIMSON  = (Color){220, 31, 58, 255};    // #dc1f3a (blood.svg)
const Color BLOOD_GLOW     = (Color){220, 31, 58, 70};
const Color BLOOD_DARK_RED = (Color){138, 22, 38, 255};
const Color BLOOD_WHITE    = (Color){245, 245, 247, 255};
const Color BLOOD_MUTED    = (Color){156, 163, 175, 255};

Client* make_client(CartpoleBlood* env) {
    (void)env;
    Client* client = (Client*)calloc(1, sizeof(Client));
    InitWindow(WIDTH, HEIGHT, "puffer Cartpole (Blood)");
    SetTargetFPS(60);
    return client;
}

void close_client(Client* client) {
    CloseWindow();
    free(client);
}

static void cartpole_human_controls(CartpoleBlood* env) {
    if (!IsWindowReady() || !IsKeyDown(KEY_LEFT_SHIFT)) {
        return;
    }
    if (IsKeyDown(KEY_RIGHT) || IsKeyDown(KEY_D)) {
        env->agents[0].actions[0] = 1.0f;
    } else {
        env->agents[0].actions[0] = -1.0f;
    }
}

void puf_render(CartpoleBlood* env) {
    if (IsKeyDown(KEY_ESCAPE)) exit(0);
    if (IsKeyPressed(KEY_TAB)) ToggleFullscreen();
    if (env->client == NULL) env->client = make_client(env);
    cartpole_human_controls(env);

    BeginDrawing();
    ClearBackground(BLOOD_BG);
    // Card backdrop + top crimson progress bar (Blood UI style)
    DrawRectangleRounded((Rectangle){12, 12, WIDTH - 24, HEIGHT - 24}, 0.08f, 8, BLOOD_CARD);
    DrawRectangleRoundedLines((Rectangle){12, 12, WIDTH - 24, HEIGHT - 24}, 0.08f, 8, BLOOD_BORDER);
    float prog = (float)env->state.tick / 200.0f;
    if (prog > 1.0f) prog = 1.0f;
    DrawRectangle(24, 42, WIDTH - 48, 5, BLOOD_BORDER);
    DrawRectangle(24, 42, (int)((WIDTH - 48) * prog), 5, BLOOD_CRIMSON);

    float track_y = HEIGHT * 0.78f;
    DrawLineEx((Vector2){36, track_y}, (Vector2){WIDTH - 36, track_y}, 2, BLOOD_BORDER);

    float cart_x = WIDTH / 2.0f + env->state.x * SCALE;
    float cart_y = track_y - 10.0f;
    DrawRectangleRounded((Rectangle){cart_x - 22, cart_y - 10, 44, 20}, 0.35f, 6, BLOOD_DARK_RED);
    DrawRectangleRoundedLines((Rectangle){cart_x - 22, cart_y - 10, 44, 20}, 0.35f, 6, BLOOD_CRIMSON);

    float pole_length = 2.0f * 0.5f * SCALE;
    float pole_x2 = cart_x + sinf(env->state.theta) * pole_length;
    float pole_y2 = cart_y - cosf(env->state.theta) * pole_length;
    DrawLineEx((Vector2){cart_x, cart_y}, (Vector2){pole_x2, pole_y2}, 11, BLOOD_GLOW);
    DrawLineEx((Vector2){cart_x, cart_y}, (Vector2){pole_x2, pole_y2}, 5, BLOOD_CRIMSON);
    DrawCircle((int)cart_x, (int)cart_y, 5, BLOOD_WHITE);
    DrawCircle((int)pole_x2, (int)pole_y2, 5, BLOOD_CRIMSON);

    DrawText("BLOOD 0.0.19 // CARTPOLE", 24, 20, 16, BLOOD_WHITE);
    DrawText(TextFormat("%i / 200", env->state.tick), WIDTH - 96, 20, 16, BLOOD_MUTED);
    DrawText(TextFormat("x: %+.2f   theta: %+.1f deg", env->state.x, env->state.theta * 180.0f / M_PI), 24, 54, 14, BLOOD_MUTED);
    EndDrawing();
    puf_web_vsync();
}

void puf_reset(CartpoleBlood* env) {
    ensure_blood_thread();
    if (env->state.rng == 0) {
        env->state.rng = env->rng ? env->rng : 1u;
    }
    bp_cartpole_reset(&env->state, 1, env->agents[0].observations, OBS_SIZE);
}

void puf_step(CartpoleBlood* env) {
    ensure_blood_thread();
    cartpole_human_controls(env);
    bp_cartpole_step(
        &env->state, 1,
        env->agents[0].observations, OBS_SIZE,
        env->agents[0].actions, NUM_ATNS,
        env->agents[0].rewards, 1,
        env->agents[0].terminals, 1
    );
    sync_blood_log(env);
    static FILE* trace_fp = NULL;
    static int trace_checked = 0;
    if (!trace_checked) {
        trace_checked = 1;
        const char* p = getenv("CARTPOLE_BLOOD_TRACE");
        if (p && p[0]) trace_fp = fopen(p, "w");
    }
    if (trace_fp) {
        fprintf(trace_fp, "%.6f,%.6f,%.6f,%.6f,%.3f,%d,%.1f,%.0f\n",
            env->state.x, env->state.x_dot, env->state.theta, env->state.theta_dot,
            env->agents[0].actions[0], env->state.tick, env->state.episode_return, env->log.n);
        fflush(trace_fp);
    }
}

// Contiguous SoA arrays for SIMD8 Blood stepping (1 FFI call per OpenMP chunk, 0 bounds checks).
static float* g_b_xs = NULL;
static float* g_b_xds = NULL;
static float* g_b_ths = NULL;
static float* g_b_thds = NULL;
static int32_t* g_b_ticks = NULL;
static float* g_b_ep_rets = NULL;
static uint32_t* g_b_rngs = NULL;
static int g_b_cap = 0;

static inline uint32_t b_xorshift32(uint32_t seed) {
    uint32_t x = seed ? seed : 2463534242u;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return x;
}

static inline float b_rand_init(uint32_t* rng) {
    *rng = b_xorshift32(*rng);
    return (float)(*rng >> 8) * (1.0f / 16777216.0f) * 0.08f - 0.04f;
}

static inline void ensure_blood_soa_reset(Env* envs, obs_t* observations, int n) {
    if (g_b_cap < n) {
        free(g_b_xs); free(g_b_xds); free(g_b_ths); free(g_b_thds);
        free(g_b_ticks); free(g_b_ep_rets); free(g_b_rngs);
        g_b_xs = (float*)calloc((size_t)n, sizeof(float));
        g_b_xds = (float*)calloc((size_t)n, sizeof(float));
        g_b_ths = (float*)calloc((size_t)n, sizeof(float));
        g_b_thds = (float*)calloc((size_t)n, sizeof(float));
        g_b_ticks = (int32_t*)calloc((size_t)n, sizeof(int32_t));
        g_b_ep_rets = (float*)calloc((size_t)n, sizeof(float));
        g_b_rngs = (uint32_t*)calloc((size_t)n, sizeof(uint32_t));
        g_b_cap = n;
    }
    for (int i = 0; i < n; i++) {
        uint32_t r = envs[i].rng ? envs[i].rng : (uint32_t)(i + 1) * 2654435761u;
        g_b_xs[i] = b_rand_init(&r);
        g_b_xds[i] = b_rand_init(&r);
        g_b_ths[i] = b_rand_init(&r);
        g_b_thds[i] = b_rand_init(&r);
        g_b_ticks[i] = 0;
        g_b_ep_rets[i] = 0.0f;
        g_b_rngs[i] = r;
        observations[i * OBS_SIZE + 0] = g_b_xs[i];
        observations[i * OBS_SIZE + 1] = g_b_xds[i];
        observations[i * OBS_SIZE + 2] = g_b_ths[i];
        observations[i * OBS_SIZE + 3] = g_b_thds[i];
    }
}

#define PUF_CPU_RESET_BATCH(vec) do { \
    ensure_blood_soa_reset((vec)->envs, (vec)->observations, (vec)->size); \
} while (0)

static inline void cartpole_blood_step_batch_omp(
    Env* envs,
    obs_t* observations,
    float* actions,
    float* rewards,
    float* terminals,
    int env_start,
    int env_count,
    int num_workers,
    bool main_thread
) {
    #ifdef _OPENMP
    #pragma omp parallel num_threads(num_workers) if(!main_thread)
    #endif
    {
        ensure_blood_thread();
        #ifdef _OPENMP
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        #else
        (void)num_workers; (void)main_thread;
        int tid = 0;
        int nth = 1;
        #endif
        int lo = env_start + (((env_count * tid) / nth) & ~7);
        int hi = (tid + 1 == nth) ? (env_start + env_count) : (env_start + (((env_count * (tid + 1)) / nth) & ~7));
        size_t chunk = (hi > lo) ? (size_t)(hi - lo) : 0;
        if (chunk > 0) {
            float log_agg[7] = {0};
            bp_cartpole_step_simd8(
                &g_b_xs[lo], chunk,
                &g_b_xds[lo], chunk,
                &g_b_ths[lo], chunk,
                &g_b_thds[lo], chunk,
                &g_b_ticks[lo], chunk,
                &g_b_ep_rets[lo], chunk,
                &g_b_rngs[lo], chunk,
                log_agg, 7,
                &observations[lo * OBS_SIZE], chunk * OBS_SIZE,
                &actions[lo * NUM_ATNS], chunk * NUM_ATNS,
                &rewards[lo], chunk,
                &terminals[lo], chunk
            );
            if (log_agg[6] > 0.0f) {
                Env* e = &envs[lo];
                e->log.perf += log_agg[0];
                e->log.episode_length += log_agg[1];
                e->log.score += log_agg[2];
                e->log.x_threshold_termination += log_agg[3];
                e->log.pole_angle_termination += log_agg[4];
                e->log.max_steps_termination += log_agg[5];
                e->log.n += log_agg[6];
            }
        }
    }
}

#define PUF_CPU_STEP_BATCH(vec, env_start, env_count, agent_start, apb) do { \
    (void)(agent_start); (void)(apb); \
    cartpole_blood_step_batch_omp( \
        (vec)->envs, (vec)->observations, (vec)->actions, (vec)->rewards, (vec)->terminals, \
        (env_start), (env_count), (vec)->num_workers, false \
    ); \
} while (0)

void puf_log(Log* log, Dict* out) {
    dict_set(out, "score", log->score);
    dict_set(out, "perf", log->perf);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "x_threshold_termination", log->x_threshold_termination);
    dict_set(out, "pole_angle_termination", log->pole_angle_termination);
    dict_set(out, "max_steps_termination", log->max_steps_termination);
    dict_set(out, "n", log->n);
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
    env->state.cart_mass = dict_get(kwargs, "cart_mass");
    env->state.pole_mass = dict_get(kwargs, "pole_mass");
    env->state.pole_length = dict_get(kwargs, "pole_length");
    env->state.gravity = dict_get(kwargs, "gravity");
    env->state.force_mag = dict_get(kwargs, "force_mag");
    env->state.tau = dict_get(kwargs, "dt");
    env->state.continuous = dict_get(kwargs, "continuous");
    env->agents[0].action_mask = NULL;
    env->agents[0].policy = 0;
    init(env);
}
