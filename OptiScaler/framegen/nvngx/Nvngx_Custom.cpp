#include "pch.h"
#include "Nvngx_Custom.h"

#include <NVNGX_Parameter.h>

void Nvngx_Custom::LoadLibraries()
{
    if (_name.empty())
    {
        LOG_WARN("Custom Nvngx FG provider selected without a name");
        return;
    }

    _exports = CustomProviders::Load(_name, CustomProviders::Kind::Dlssg);
    if (!_exports)
        return;

    ngx.dll = _exports.dll;
    ngx.filePath = _exports.path.wstring();
    ngx.getProc = _exports.getProc;
    ngx.getProcUserData = _exports.userData;
    ngx.LoadExports();

    if (!_exports.path.empty())
    {
        version_t fileVersion {};
        if (Util::GetFileVersion(_exports.path.wstring(), &fileVersion))
            _version = fileVersion;
    }

    QueryReportedParameters();

    // A provider that reports FrameGeneration.Available 0 cannot run here: fall back instead of creating features that
    // fail (upstream 91ab9fe3). The dll stays loaded; without its init exports isDx12Available/isVulkanAvailable are
    // false.
    if (reportedAvailable == 0)
    {
        LOG_WARN("Custom Nvngx FG provider {} reports no frame generation (max fake frames {}), not using it", _name,
                 reportedMaxFakeFrames);
        ngx.D3D12_Init = nullptr;
        ngx.D3D12_Init_Ext = nullptr;
        ngx.VULKAN_Init = nullptr;
        ngx.VULKAN_Init_Ext = nullptr;
        ngx.VULKAN_Init_Ext2 = nullptr;
        return;
    }

    LOG_INFO("Custom Nvngx FG provider {} ready (D3D12 {}, Vulkan {}, max fake frames {}, antighosting {}.{})", _name,
             ngx.D3D12_Init != nullptr, ngx.VULKAN_Init != nullptr, getMaxFakeFramesCount(), antighostingVersion.major,
             antighostingVersion.minor);
}
