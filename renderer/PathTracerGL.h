#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pt
{
    enum class Denoiser : int
    {
        None = 0,
        AtrousGL = 1,
    };

    enum class DebugView : int
    {
        Denoised = 0,
        Accumulated = 1,
        Sample = 2,
        Albedo = 3,
        Normal = 4,
        Depth = 5,
        RoughMetal = 6,
    };

    struct Settings
    {
        bool enabled = false;
        bool resetAccumulation = false;

        int sppPerFrame = 1;
        int maxBounces = 1;
        int rrMinBounces = 3;

        bool useNEE = true;
        bool useMIS = true;

        bool uniformEnv = false;
        float envConst = 0.5f;
        float renderScale = 1.0f;
        float exposureEV = 0.0f;

        Denoiser denoiser = Denoiser::AtrousGL;
        DebugView view = DebugView::Denoised;
    };

    struct Stats
    {
        int internalW = 0;
        int internalH = 0;

        std::uint64_t sppAccumulated = 0;

        float msPathTrace = 0.0f;
        float msAccumulate = 0.0f;
        float msDenoise = 0.0f;
        float msTonemap = 0.0f;

        bool usingMeshScene = false;
        std::uint32_t triCount = 0;
        std::uint32_t nodeCount = 0;
        std::uint32_t materialCount = 0;
    };

    struct TriInput
    {
        float v0[3], v1[3], v2[3];
        float n0[3], n1[3], n2[3];

        float uv0[2] = { 0.0f, 0.0f };
        float uv1[2] = { 0.0f, 0.0f };
        float uv2[2] = { 0.0f, 0.0f };

        std::uint32_t material = 0;
    };

    struct MaterialInput
    {
        float baseColor[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        float emissive[3] = { 0.0f, 0.0f, 0.0f };
        float roughness = 0.5f;
        float metallic = 0.0f;

        std::uint32_t baseColorTexGL = 0;
    };

    Settings& GetSettings();
    const Stats& GetStats();

    std::uint32_t GetOutputTextureGL();

    bool Initialize();
    void Shutdown();
    void RequestReset();
    void SetCameraBasis(const float pos[3],
        const float dir[3],
        const float right[3],
        const float up[3],
        float tanHalfFovY);

    void ClearScene();
    bool HasScene();
    void UploadScene(const TriInput* tris, std::size_t triCount,
        const MaterialInput* mats, std::size_t matCount);

    void LoadCornellBoxScene();
    void LoadFurnaceTestScene();

    void LoadAtriumScene();

    void Render(int viewportW, int viewportH);

    void DrawImGuiPanel();

    bool ReadAccumHDR(std::vector<float>& outRGBA32F, int& outW, int& outH);
    bool ReadAOVs(std::vector<std::uint16_t>& outAlbedoRGBA16F,
                  std::vector<std::uint16_t>& outNormalRG16F,
                  std::vector<float>& outDepthR32F,
                  std::vector<std::uint16_t>& outRoughMetalRG16F,
                  int& outW, int& outH);
    bool ReadOutputLDR(std::vector<std::uint8_t>& outRGBA8, int& outW, int& outH);

    bool LoadAccumFromCPU(const float* rgba32f, int internalW, int internalH,
                          int viewportW, int viewportH);
    bool LoadAOVsFromCPU(const std::uint16_t* normalRG16F,
                         const float* depthR32F,
                         const std::uint16_t* albedoRGBA16F,
                         const std::uint16_t* roughMetalRG16F,
                         int internalW, int internalH);

    bool RunGradeOnly();

    bool SetKnob(const char* id, float value);
    bool GetKnob(const char* id, float& outValue);

    void SetSeed(std::uint32_t seed);
    std::uint32_t GetSeed();

    enum class KnobValueType : int { Scalar = 0, Enum = 1, Color = 2 };
    enum class KnobInfoStage : int { PostAccum = 0, InTrace = 1 };
    struct KnobInfo
    {
        float minVal = 0.0f;
        float maxVal = 0.0f;
        float defaultVal = 0.0f;
        bool  periodic = false;
        KnobValueType type = KnobValueType::Scalar;
        KnobInfoStage stage = KnobInfoStage::PostAccum;
        int   enumOptionCount = 0;
    };
    bool GetKnobInfo(const char* id, KnobInfo& outInfo);
}
