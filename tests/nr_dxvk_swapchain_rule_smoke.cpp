// Host check of native/DxvkSwapchainRule.h: which swap chains the dxvk branch of Present is for. No GPU, no game.
// cl /std:c++20 /EHsc /W4 tests/nr_dxvk_swapchain_rule_smoke.cpp
#include "../OptiScaler/native/DxvkSwapchainRule.h"

#include <cstdio>

using namespace native;

static int fails = 0;
#define CHECK(c)                                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(c))                                                                                                      \
        {                                                                                                              \
            printf("FAIL line %d: %s\n", __LINE__, #c);                                                                \
            ++fails;                                                                                                   \
        }                                                                                                              \
    } while (0)

int main()
{
    // A D3D11 game on dxvk (no D3D12 queue behind the swap chain): its present stands aside for the D3D11 drivers.
    CHECK(DxvkSwapchainStandsAside(true, false, true));

    // The same game with frame generation through the D3D11-on-D3D12 bridge: the bridge's own D3D12 chain has the interop
    // set, so it keeps the old path.
    CHECK(DxvkSwapchainStandsAside(true, true, false));
    CHECK(DxvkSwapchainStandsAside(true, false, false));

    // A D3D12 game under Proton (issue #417, VKD3D-Proton on dxvk's DXGI): usesDxvk is true, the swap chain is the game's
    // own D3D12 one and no interop is up, so the present goes on to Optical F5Low and Finished Picture.
    CHECK(!DxvkSwapchainStandsAside(true, true, true));

    // Not on dxvk: never this branch.
    CHECK(!DxvkSwapchainStandsAside(false, false, true));
    CHECK(!DxvkSwapchainStandsAside(false, true, true));
    CHECK(!DxvkSwapchainStandsAside(false, true, false));
    CHECK(!DxvkSwapchainStandsAside(false, false, false));

    if (fails == 0)
        printf("nr_dxvk_swapchain_rule_smoke: PASS\n");

    return fails == 0 ? 0 : 1;
}
