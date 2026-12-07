#pragma once

#include "FakeHdr_Common.h"

#include <shaders/Shader_Dx11.h>

class FakeHdr_Dx11 : public Shader_Dx11
{
  private:
    uint32_t InNumThreadsX = 16;
    uint32_t InNumThreadsY = 16;

    bool InitializeViews(ID3D11Texture2D* InResource, ID3D11Texture2D* OutResource);

  public:
    bool CreateBufferResource(ID3D11Device* InDevice, ID3D11Resource* InSource);
    bool Dispatch(ID3D11DeviceContext* InContext, ID3D11Texture2D* InResource, ID3D11Texture2D* OutResource,
                  FakeHdrSettings settings, const FakeHdrRegion& region = {});

    FakeHdr_Dx11(std::string InName, ID3D11Device* InDevice);

    ~FakeHdr_Dx11();
};
