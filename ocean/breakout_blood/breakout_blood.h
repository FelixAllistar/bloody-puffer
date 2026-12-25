#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <unistd.h>
#include <limits.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "raylib.h"
#if defined(from_float) && !defined(PRECISION_FLOAT)
typedef precision_t obs_t;
#define BREAKOUT_BLOOD_BF16 1
#else
typedef float obs_t;
#define BREAKOUT_BLOOD_BF16 0
#endif
#include "pufferenv.h"
#include "blood_breakout_ffi.h"
typedef breakout_blood_BreakoutState BreakoutState;

#ifdef PUFFER_TUI_CAPTURE
#include "puffer_tui.h"
#endif

#define ACT_SIZES {3}
typedef Env BreakoutBlood;

#define NOOP 0
#define LEFT 1
#define RIGHT 2
#define HALF_PADDLE_WIDTH 31
#define Y_OFFSET 50
#define TICK_RATE 1.0f/60.0f
#define OBS_SIZE 118
#define NUM_ATNS 1

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float n;
};

typedef struct Client {
    float width;
    float height;
    Texture2D ball;
    bool has_ball;
} Client;

struct Env {
    Client* client;
    Log log;
    Agent agents[1];
    int num_agents;
    int tag;
    int boundary_reached;
    unsigned int rng;
    BreakoutState state;
};

static inline void ensure_breakout_blood_thread(void) {
    static __thread int entered = 0;
    if (__builtin_expect(!entered, 0)) {
        blood_thread_enter();
        entered = 1;
    }
}

static inline void breakout_blood_init_state(BreakoutState* s, Dict* kwargs) {
    memset(s, 0, sizeof(BreakoutState));
    s->frameskip = (int32_t)dict_get(kwargs, "frameskip");
    s->width = (int32_t)dict_get(kwargs, "width");
    s->height = (int32_t)dict_get(kwargs, "height");
    s->initial_paddle_width = dict_get(kwargs, "paddle_width");
    s->paddle_height = dict_get(kwargs, "paddle_height");
    s->ball_width = (int32_t)dict_get(kwargs, "ball_width");
    s->ball_height = (int32_t)dict_get(kwargs, "ball_height");
    s->brick_width = (int32_t)dict_get(kwargs, "brick_width");
    s->brick_height = (int32_t)dict_get(kwargs, "brick_height");
    s->brick_rows = (int32_t)dict_get(kwargs, "brick_rows");
    s->brick_cols = (int32_t)dict_get(kwargs, "brick_cols");
    s->initial_ball_speed = dict_get(kwargs, "initial_ball_speed");
    s->max_ball_speed = dict_get(kwargs, "max_ball_speed");
    s->paddle_speed = dict_get(kwargs, "paddle_speed");
    s->continuous = (int32_t)dict_get(kwargs, "continuous");
    s->num_bricks = s->brick_rows * s->brick_cols;
    int32_t half = 0;
    for (int32_t r = 0; r < s->brick_rows; r++) {
        for (int32_t c = 0; c < s->brick_cols; c++) {
            half += 7 - 3 * (r / 2);
        }
    }
    s->half_max_score = half;
    s->max_score = 2 * half;
    s->num_balls = -1;
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
    env->agents[0].policy = 0;
    env->agents[0].action_mask = NULL;
    memset(&env->log, 0, sizeof(Log));
    breakout_blood_init_state(&env->state, kwargs);
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "n", log->n);
}

void puf_close(BreakoutBlood* env) {
    (void)env;
}

void puf_reset(BreakoutBlood* env) {
    ensure_breakout_blood_thread();
    if (env->state.rng == 0) {
        env->state.rng = env->rng ? env->rng : 1u;
    }
#if BREAKOUT_BLOOD_BF16
    bp_breakout_reset_bf16(&env->state, 1, (uint16_t*)env->agents[0].observations, OBS_SIZE);
#else
    bp_breakout_reset_f32(&env->state, 1, env->agents[0].observations, OBS_SIZE);
#endif
}

static void breakout_blood_human_controls(BreakoutBlood* env) {
    if (!IsWindowReady() || !IsKeyDown(KEY_LEFT_SHIFT)) return;
    env->agents[0].actions[0] = 0.0f;
    if (IsKeyDown(KEY_LEFT) || IsKeyDown(KEY_A)) env->agents[0].actions[0] = 1.0f;
    if (IsKeyDown(KEY_RIGHT) || IsKeyDown(KEY_D)) env->agents[0].actions[0] = 2.0f;
}

void puf_step(BreakoutBlood* env) {
    ensure_breakout_blood_thread();
    breakout_blood_human_controls(env);
    float log_agg[5] = {0};
#if BREAKOUT_BLOOD_BF16
    bp_breakout_step_bf16(
        &env->state, 1,
        (uint16_t*)env->agents[0].observations, OBS_SIZE,
        env->agents[0].actions, 1,
        env->agents[0].rewards, 1,
        env->agents[0].terminals, 1,
        log_agg, 5
    );
#else
    bp_breakout_step_f32(
        &env->state, 1,
        env->agents[0].observations, OBS_SIZE,
        env->agents[0].actions, 1,
        env->agents[0].rewards, 1,
        env->agents[0].terminals, 1,
        log_agg, 5
    );
#endif
    if (log_agg[4] > 0.0f) {
        env->log.perf += log_agg[0];
        env->log.score += log_agg[1];
        env->log.episode_return += log_agg[2];
        env->log.episode_length += log_agg[3];
        env->log.n += log_agg[4];
    }
    static FILE* brk_trace_fp = NULL;
    static int brk_trace_checked = 0;
    if (!brk_trace_checked) {
        brk_trace_checked = 1;
        const char* tp = getenv("BREAKOUT_BLOOD_TRACE");
        if (tp && tp[0]) brk_trace_fp = fopen(tp, "w");
    }
    if (brk_trace_fp) {
        char bstr[109];
        for (int bi = 0; bi < 108; bi++) bstr[bi] = env->state.bricks[bi] ? '1' : '0';
        bstr[108] = '\0';
        fprintf(brk_trace_fp, "%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d,%d,%.0f,%s\n",
            env->state.paddle_x, env->state.paddle_y, env->state.paddle_width,
            env->state.ball_x, env->state.ball_y, env->state.ball_vx, env->state.ball_vy,
            env->state.score, env->state.num_balls, env->state.tick, env->log.n, bstr);
        fflush(brk_trace_fp);
    }
}

// Contiguous BreakoutState array for batched Blood stepping (1 FFI call per OpenMP chunk).
static BreakoutState* g_brk_states = NULL;
static int g_brk_cap = 0;

static inline void breakout_blood_reset_batch(Env* envs, obs_t* observations, int n) {
    ensure_breakout_blood_thread();
    if (g_brk_cap < n) {
        free(g_brk_states);
        g_brk_states = (BreakoutState*)calloc((size_t)n, sizeof(BreakoutState));
        g_brk_cap = n;
    }
    for (int i = 0; i < n; i++) {
        g_brk_states[i] = envs[i].state;
        g_brk_states[i].rng = envs[i].rng ? envs[i].rng : (uint32_t)(i + 1) * 2654435761u;
    }
#if BREAKOUT_BLOOD_BF16
    bp_breakout_reset_bf16(g_brk_states, (size_t)n, (uint16_t*)observations, (size_t)n * OBS_SIZE);
#else
    bp_breakout_reset_f32(g_brk_states, (size_t)n, observations, (size_t)n * OBS_SIZE);
#endif
}

static inline void breakout_blood_step_batch_omp(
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
        ensure_breakout_blood_thread();
        #ifdef _OPENMP
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        #else
        (void)num_workers; (void)main_thread;
        int tid = 0;
        int nth = 1;
        #endif
        int lo = env_start + (env_count * tid) / nth;
        int hi = env_start + (env_count * (tid + 1)) / nth;
        size_t chunk = (hi > lo) ? (size_t)(hi - lo) : 0;
        if (chunk > 0) {
            float log_agg[5] = {0};
#if BREAKOUT_BLOOD_BF16
            bp_breakout_step_bf16(
                &g_brk_states[lo], chunk,
                (uint16_t*)&observations[lo * OBS_SIZE], chunk * OBS_SIZE,
                &actions[lo * NUM_ATNS], chunk * NUM_ATNS,
                &rewards[lo], chunk,
                &terminals[lo], chunk,
                log_agg, 5
            );
#else
            bp_breakout_step_f32(
                &g_brk_states[lo], chunk,
                &observations[lo * OBS_SIZE], chunk * OBS_SIZE,
                &actions[lo * NUM_ATNS], chunk * NUM_ATNS,
                &rewards[lo], chunk,
                &terminals[lo], chunk,
                log_agg, 5
            );
#endif
            if (log_agg[4] > 0.0f) {
                Env* e = &envs[lo];
                e->log.perf += log_agg[0];
                e->log.score += log_agg[1];
                e->log.episode_return += log_agg[2];
                e->log.episode_length += log_agg[3];
                e->log.n += log_agg[4];
            }
        }
    }
}

#define PUF_CPU_RESET_BATCH(vec) \
    breakout_blood_reset_batch((vec)->envs, (vec)->observations, (vec)->size)

#define PUF_CPU_STEP_BATCH(vec, env_start, env_count, agent_start, apb) do { \
    (void)(agent_start); (void)(apb); \
    breakout_blood_step_batch_omp( \
        (vec)->envs, (vec)->observations, (vec)->actions, (vec)->rewards, (vec)->terminals, \
        (env_start), (env_count), (vec)->num_workers, false \
    ); \
} while (0)

Client* make_client(BreakoutBlood* env) {
    Client* client = (Client*)calloc(1, sizeof(Client));
    client->width = (float)env->state.width;
    client->height = (float)env->state.height;
    InitWindow(env->state.width, env->state.height, "Blood Breakout");
    SetTargetFPS(60 / env->state.frameskip);
    if (FileExists("ocean/breakout_blood/dax_ball.png")) {
        client->ball = LoadTexture("ocean/breakout_blood/dax_ball.png");
        client->has_ball = true;
    }
    return client;
}

void close_client(Client* client) {
    if (client->has_ball) UnloadTexture(client->ball);
    CloseWindow();
    free(client);
}

void puf_render(BreakoutBlood* env) {
    if (env->client == NULL) env->client = make_client(env);
    if (IsKeyDown(KEY_ESCAPE)) exit(0);
    if (IsKeyPressed(KEY_TAB)) ToggleFullscreen();
    breakout_blood_human_controls(env);

    static const Color BLOOD_ROWS[6] = {
        {220, 31, 58, 255},
        {200, 36, 62, 255},
        {176, 32, 56, 255},
        {148, 28, 48, 255},
        {120, 24, 42, 255},
        {96, 22, 38, 255},
    };
    BeginDrawing();
    ClearBackground((Color){13, 14, 16, 255});
    DrawRectangle((int)env->state.paddle_x, (int)env->state.paddle_y,
        (int)env->state.paddle_width, (int)env->state.paddle_height, (Color){220, 31, 58, 255});
    if (env->client->has_ball) {
        DrawTexturePro(
            env->client->ball,
            (Rectangle){0, 0, (float)env->client->ball.width, (float)env->client->ball.height},
            (Rectangle){env->state.ball_x, env->state.ball_y, (float)env->state.ball_width, (float)env->state.ball_height},
            (Vector2){0, 0}, 0.0f, WHITE
        );
    } else {
        DrawRectangle((int)env->state.ball_x, (int)env->state.ball_y,
            env->state.ball_width, env->state.ball_height, (Color){245, 245, 247, 255});
    }
    for (int r = 0; r < env->state.brick_rows; r++) {
        for (int c = 0; c < env->state.brick_cols; c++) {
            int idx = r * env->state.brick_cols + c;
            if (env->state.bricks[idx]) continue;
            DrawRectangle(c * env->state.brick_width, r * env->state.brick_height + Y_OFFSET,
                env->state.brick_width - 1, env->state.brick_height - 1, BLOOD_ROWS[r % 6]);
        }
    }
    DrawText(TextFormat("Score: %i", env->state.score), 10, 10, 20, WHITE);
    DrawText(TextFormat("Balls: %i", env->state.num_balls), env->state.width - 90, 10, 20, WHITE);
    EndDrawing();
    puf_web_vsync();
}
