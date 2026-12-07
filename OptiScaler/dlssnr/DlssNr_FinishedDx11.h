#pragma once

// Finished Picture on a Direct3D 11 game that calls its own upscaler (rules: dlssnr/DlssNr_FinishedDx11Rules.h).

#include <d3d11.h>

#include <nvsdk_ngx.h>

class IFeature_Dx11;

namespace DlssNr::FinishedDx11
{

// From NVSDK_NGX_D3D11_EvaluateFeature, after the game's upscaler ran (`ran`), for every D3D11 upscaler (a native D3D11
// backend or one w/Dx12): with Finished Picture on, the call's depth and motion go to the paired D3D12 device (the
// w/Dx12 bridge has shared them already) and are copied there for the game's present. Does nothing with Finished
// Picture off.
void OnEvaluate(ID3D11Device* device, ID3D11DeviceContext* context, NVSDK_NGX_Parameter* params, IFeature_Dx11* feature,
                bool ran);

} // namespace DlssNr::FinishedDx11
