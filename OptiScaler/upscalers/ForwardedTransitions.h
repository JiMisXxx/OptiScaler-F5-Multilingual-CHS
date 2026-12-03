#pragma once

#include <d3d12.h>

#include <algorithm>
#include <ranges>
#include <tuple>
#include <vector>

// The resource transitions an upscaler backend forwarded for its inputs (the game's state to the backend's read state,
// IFeature_Dx12::ForwardBarrier). Evaluate undoes them when it ends. Sharpening that is deferred to after Neural
// Rendering ([Sharpness] AfterNeuralRendering) reads the motion and depth then, so it puts the ones for those two
// resources in again around its dispatch (Apply) and takes them out after it (Undo): the game's resources are back in the
// state it gave them when the deferred run ends.
namespace ForwardedTransitions
{
// resource, the game's state, the state it was forwarded to
using Transition = std::tuple<ID3D12Resource*, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES>;

// The transitions of `first` and `second` (either may be null) out of what the backend forwarded, in order
inline std::vector<Transition> Pick(const std::vector<Transition>& forwarded, ID3D12Resource* first,
                                    ID3D12Resource* second)
{
    std::vector<Transition> picked;

    for (const auto& transition : forwarded)
    {
        ID3D12Resource* resource = std::get<0>(transition);

        if (resource != nullptr && (resource == first || resource == second))
            picked.push_back(transition);
    }

    return picked;
}

// barrier(resource, before, after) records one transition
template <typename Barrier> void Apply(const std::vector<Transition>& transitions, Barrier&& barrier)
{
    for (const auto& [resource, game, forwarded] : transitions)
        barrier(resource, game, forwarded);
}

template <typename Barrier> void Undo(const std::vector<Transition>& transitions, Barrier&& barrier)
{
    for (const auto& [resource, game, forwarded] : transitions | std::views::reverse)
        barrier(resource, forwarded, game);
}
} // namespace ForwardedTransitions
