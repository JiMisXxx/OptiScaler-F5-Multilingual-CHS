#pragma once
#include <upscalers/IFeature_Dx11.h>
#include "DLSSFeature.h"
#include <string>

class DLSSFeatureDx11 : public DLSSFeature, public IFeature_Dx11
{
  private:
    // Custom NGX runtime, nullptr for NVIDIA's
    CustomNgxModule* _custom = nullptr;

    // Functions of the NGX runtime this runs on
    PFN_D3D11_CreateFeature CreateFeature() const;
    PFN_D3D11_EvaluateFeature EvaluateFeature() const;
    PFN_D3D11_ReleaseFeature ReleaseFeature() const;

  protected:
  public:
    bool InitInternal(ID3D11DeviceContext* InContext, NVSDK_NGX_Parameter* InParameters) override;
    bool EvaluateInternal(ID3D11DeviceContext* InDeviceContext, NVSDK_NGX_Parameter* InParameters) override;

    // Shuts down the custom NGX runtimes that were inited (NVIDIA's is shut down by the exports)
    static void Shutdown(ID3D11Device* InDevice);

    feature_version Version() override { return DLSSFeature::Version(); }
    Upscaler GetUpscalerType() const final { return DLSSFeature::GetUpscalerType(); }
    API Api() const override { return IFeature_Dx11::Api(); }
    bool CallsUpscalerEndByItself() override { return IFeature_Dx11::CallsUpscalerEndByItself(); }

    bool IsWithDx12() override { return false; }

    DLSSFeatureDx11(unsigned int InHandleId, NVSDK_NGX_Parameter* InParameters, const std::string& customUpscaler = "");
    ~DLSSFeatureDx11();
};
