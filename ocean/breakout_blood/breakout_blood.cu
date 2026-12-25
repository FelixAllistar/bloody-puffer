// Blood GPU Breakout — loads PTX compiled from pure Blood (gpu_pkg/main.blood)
// and launches it directly onto PufferLib 5.0's CUDA stream (CUDA Graph compatible!).
#ifndef PUFFER_BREAKOUT_BLOOD_GPU_CU
#define PUFFER_BREAKOUT_BLOOD_GPU_CU

#define PUF_BACKEND PUF_GPU

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef __nv_bfloat16 obs_t;
#include "pufferenv.h"
#include "breakout_blood_ptx.h"

#define ACT_SIZES {3}
#define NUM_ATNS 1
#define OBS_SIZE 118
#define Y_OFFSET 50

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float n;
};

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "n", log->n);
}

// Byte-for-byte identical to Blood's @repr(C) GpuEnv (152 bytes, align 8)
typedef struct Env {
    Log log;
    int num_agents;
    Agent agents[1];
    int tag;
    int boundary_reached;
    float paddle_x;
    float paddle_y;
    float ball_x;
    float ball_y;
    float ball_vx;
    float ball_vy;
    float paddle_width;
    float ball_speed;
    int score;
    int balls_fired;
    int hits;
    int num_balls;
    int tick;
    unsigned int rng;
    unsigned int brick_mask[4];
} Env;

static_assert(sizeof(Env) == 152, "Env layout must match Blood GpuEnv (152 bytes)");
static_assert(offsetof(Env, paddle_x) == 80, "Env.paddle_x offset must match Blood GpuEnv (80)");

static struct {
    Env* envs;
    int n;
    int frameskip;
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    cudaStream_t stream;
    CUmodule mod;
    CUfunction fn_reset;
    CUfunction fn_step;
} g_blood_gpu;

#define CU_CHECK(call) do { \
    CUresult _err = (call); \
    if (_err != CUDA_SUCCESS) { \
        const char* _s = NULL; \
        cuGetErrorString(_err, &_s); \
        fprintf(stderr, "Blood GPU PTX error at %s:%d: %s (%d)\n", __FILE__, __LINE__, _s ? _s : "?", (int)_err); \
        exit(1); \
    } \
} while (0)

Env* puf_vec_create(int n, Dict* env_kwargs,
        obs_t* observations, float* actions, float* rewards, float* terminals) {
    // Ensure CUDA runtime context is initialized before driver API module load
    cudaFree(0);
    CU_CHECK(cuModuleLoadData(&g_blood_gpu.mod, BREAKOUT_BLOOD_PTX));
    CU_CHECK(cuModuleGetFunction(&g_blood_gpu.fn_reset, g_blood_gpu.mod, "gpu_breakout_reset"));
    CU_CHECK(cuModuleGetFunction(&g_blood_gpu.fn_step, g_blood_gpu.mod, "gpu_breakout_step"));

    Env* host_envs = (Env*)calloc((size_t)n, sizeof(Env));
    for (int i = 0; i < n; i++) {
        host_envs[i].num_agents = 1;
        host_envs[i].rng = (unsigned int)(i + 1) * 2654435761u;
        host_envs[i].num_balls = -1;
    }
    Env* envs = NULL;
    cudaMalloc((void**)&envs, (size_t)n * sizeof(Env));
    cudaMemcpy(envs, host_envs, (size_t)n * sizeof(Env), cudaMemcpyHostToDevice);
    free(host_envs);

    g_blood_gpu.envs = envs;
    g_blood_gpu.n = n;
    g_blood_gpu.frameskip = (int)dict_get(env_kwargs, "frameskip");
    if (g_blood_gpu.frameskip < 1) g_blood_gpu.frameskip = 3;
    g_blood_gpu.observations = observations;
    g_blood_gpu.actions = actions;
    g_blood_gpu.rewards = rewards;
    g_blood_gpu.terminals = terminals;
    g_blood_gpu.stream = 0;
    return envs;
}

void puf_bind_stream(cudaStream_t stream) {
    g_blood_gpu.stream = stream;
}

void puf_init(Env* env, Dict*) {
    env->num_agents = 1;
}

void puf_reset(Env* env) {
    (void)env;
    uint64_t n = (uint64_t)g_blood_gpu.n;
    uint64_t obs_n = n * OBS_SIZE;
    void* params[] = {
        &g_blood_gpu.envs, &n,
        &g_blood_gpu.observations, &obs_n,
        &g_blood_gpu.rewards, &n,
        &g_blood_gpu.terminals, &n,
    };
    unsigned int block = 256;
    unsigned int grid = (unsigned int)((n + block - 1) / block);
    CU_CHECK(cuLaunchKernel(
        g_blood_gpu.fn_reset,
        grid, 1, 1, block, 1, 1, 0,
        (CUstream)g_blood_gpu.stream, params, NULL
    ));
}

void puf_step(Env* env) {
    (void)env;
    uint64_t n = (uint64_t)g_blood_gpu.n;
    uint64_t obs_n = n * OBS_SIZE;
    int32_t fs = (int32_t)g_blood_gpu.frameskip;
    void* params[] = {
        &g_blood_gpu.envs, &n,
        &g_blood_gpu.observations, &obs_n,
        &g_blood_gpu.actions, &n,
        &g_blood_gpu.rewards, &n,
        &g_blood_gpu.terminals, &n,
        &fs,
    };
    unsigned int block = 256;
    unsigned int grid = (unsigned int)((n + block - 1) / block);
    CU_CHECK(cuLaunchKernel(
        g_blood_gpu.fn_step,
        grid, 1, 1, block, 1, 1, 0,
        (CUstream)g_blood_gpu.stream, params, NULL
    ));
}

void puf_close(Env* env) {
    (void)env;
    if (g_blood_gpu.mod) {
        cuModuleUnload(g_blood_gpu.mod);
        g_blood_gpu.mod = NULL;
    }
    cudaFree(g_blood_gpu.envs);
    g_blood_gpu.envs = NULL;
}

void puf_render(Env* env) {
    (void)env;
}

#endif
