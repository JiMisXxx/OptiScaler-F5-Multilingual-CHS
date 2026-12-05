#pragma once
// Stand-in for OptiScaler's State.h, only for tests/model_tap_glue_gpu.cpp
#include <atomic>
struct State
{
    static State& Instance()
    {
        static State s;
        return s;
    }
    std::atomic_bool isShuttingDown { false };
};
