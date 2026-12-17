// Headless entry point: single render, manifest run, manifest generation and offline EXR analysis.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <glad/glad.h>

#include "Window.h"
#include "RenderDeviceGL.h"
#include "PathTracerGL.h"

#include "harness_io.h"
#include "manifest_run.h"
#include "genmanifest.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb/stb_image_write.h>

namespace
{
    const float kCornellCamPos[3]   = { 0.0f, 0.0f, -3.3659293f };
    const float kCornellCamDir[3]   = { 0.0f, 0.0f,  1.0f };
    const float kCornellCamRight[3] = { -1.0f, 0.0f, 0.0f };
    const float kCornellCamUp[3]    = { 0.0f, 1.0f,  0.0f };
    const float kCornellTanHalfFovY = 0.41421356f;

    const float kAtriumCamATanHalfFovY = 0.41421356f;
    const float kAtriumCamAPos[3]   = { 0.0f, 0.9f, 0.16f };
    const float kAtriumCamADir[3]   = { 0.0f, 0.0f, 1.0f };
    const float kAtriumCamARight[3] = { 1.0f, 0.0f, 0.0f };
    const float kAtriumCamAUp[3]    = { 0.0f, 1.0f, 0.0f };
    const float kAtriumCamBPos[3]   = { 1.35f, 1.0f, 0.3f };
    const float kAtriumCamBDir[3]   = { -0.20594221f, 0.025742777f, 0.97822547f };
    const float kAtriumCamBRight[3] = { 0.9785498f, -0.0f, 0.20601048f };
    const float kAtriumCamBUp[3]    = { 0.005303282f, 0.9996686f, -0.025190588f };
    const float kAtriumCamCPos[3]   = { 0.3f, 0.35f, 4.15f };
    const float kAtriumCamCDir[3]   = { 0.27071926f, 0.07383253f, -0.95982283f };
    const float kAtriumCamCRight[3] = { -0.96244967f, 0.0f, -0.27146018f };
    const float kAtriumCamCUp[3]    = { -0.020042589f, 0.99727064f, 0.07106009f };
    const float kAtriumCamDPos[3]   = { -1.35f, 1.6f, 4.1f };
    const float kAtriumCamDDir[3]   = { 0.34486276f, -0.6897255f, -0.63666975f };
    const float kAtriumCamDRight[3] = { -0.87929195f, 0.0f, -0.47628316f };
    const float kAtriumCamDUp[3]    = { 0.32850465f, 0.7240709f, -0.6064701f };

    bool InitGL(Window& window, RenderDeviceGL& device)
    {
        if (!window.isInitialized())
        {
            std::fprintf(stderr, "[Harness] Window/GL init failed\n");
            return false;
        }
        if (!device.initialize(window))
        {
            std::fprintf(stderr, "[Harness] RenderDeviceGL init failed\n");
            return false;
        }
        const auto& caps = device.caps();
        std::printf("[Harness] GL %d.%d | %s | %s\n",
            caps.major, caps.minor, caps.renderer.c_str(), caps.version.c_str());
        if (caps.major < 4 || (caps.major == 4 && caps.minor < 4))
        {
            std::fprintf(stderr, "[Harness] OpenGL 4.4+ required, got %d.%d\n",
                caps.major, caps.minor);
            return false;
        }
        if (!pt::Initialize())
        {
            std::fprintf(stderr, "[Harness] pt::Initialize failed\n");
            return false;
        }
        return true;
    }

    void ConfigureCornellPinned()
    {
        pt::LoadCornellBoxScene();

        pt::Settings& s = pt::GetSettings();
        s.enabled = true;
        s.sppPerFrame = 1;
        s.maxBounces = 1;
        s.rrMinBounces = 3;
        s.useNEE = true;
        s.useMIS = true;
        s.renderScale = 1.0f;
        s.exposureEV = 0.0f;
        s.denoiser = pt::Denoiser::None;
        s.view = pt::DebugView::Accumulated;

        pt::SetCameraBasis(kCornellCamPos, kCornellCamDir, kCornellCamRight,
            kCornellCamUp, kCornellTanHalfFovY);
    }

    bool LoadExrRGB(const char* path, std::vector<float>& vals, int& w, int& h)
    {
        std::vector<std::vector<float>> ch;
        if (!ReadExrChannels(path, w, h, { "R", "G", "B" }, ch)) return false;
        vals.clear();
        vals.reserve(ch[0].size() * 3);
        for (int c = 0; c < 3; ++c)
            vals.insert(vals.end(), ch[c].begin(), ch[c].end());
        return true;
    }

    int RunExrStat(const char* path, double expected)
    {
        std::vector<float> v;
        int w = 0, h = 0;
        if (!LoadExrRGB(path, v, w, h)) return 5;
        double maxDev = 0.0, sumDev = 0.0;
        for (float x : v)
        {
            const double d = std::abs((double)x - expected);
            maxDev = std::max(maxDev, d);
            sumDev += d;
        }
        std::printf("[ExrStat] %s %dx%d expected=%g maxAbsDev=%.8g meanAbsDev=%.8g\n",
            path, w, h, expected, maxDev, sumDev / (double)v.size());
        return 0;
    }

    int RunExrDiff(const char* pathA, const char* pathB)
    {
        std::vector<float> a, b;
        int aw = 0, ah = 0, bw = 0, bh = 0;
        if (!LoadExrRGB(pathA, a, aw, ah) || !LoadExrRGB(pathB, b, bw, bh)) return 5;
        if (aw != bw || ah != bh || a.size() != b.size())
        {
            std::fprintf(stderr, "[ExrDiff] dimension mismatch %dx%d vs %dx%d\n",
                aw, ah, bw, bh);
            return 5;
        }
        std::vector<double> d(a.size());
        double sum = 0.0, maxD = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            d[i] = std::abs((double)a[i] - (double)b[i]);
            sum += d[i];
            maxD = std::max(maxD, d[i]);
        }
        const std::size_t p999 = std::min(d.size() - 1,
            (std::size_t)((double)d.size() * 0.999));
        std::nth_element(d.begin(), d.begin() + p999, d.end());
        std::printf("[ExrDiff] %s vs %s %dx%d meanAbsDiff=%.8g p999AbsDiff=%.8g maxAbsDiff=%.8g\n",
            pathA, pathB, aw, ah, sum / (double)d.size(), d[p999], maxD);
        return 0;
    }

    int RunHashAccum(int W, int H, int frames, unsigned seed)
    {
        pt::SetSeed(seed);
        for (int f = 0; f < frames; ++f) pt::Render(W, H);
        glFinish();

        std::vector<float> accum;
        int iw = 0, ih = 0;
        if (!pt::ReadAccumHDR(accum, iw, ih))
        {
            std::fprintf(stderr, "[Hash] ReadAccumHDR failed\n");
            return 5;
        }
        const std::uint64_t h = Fnv1a64(accum.data(), accum.size() * sizeof(float));
        std::printf("[Hash] accum fnv1a64=%016llx res=%dx%d frames=%d seed=%u spp=%llu\n",
            (unsigned long long)h, iw, ih, frames, seed,
            (unsigned long long)pt::GetStats().sppAccumulated);
        return 0;
    }

    int RunM2Test(int W, int H)
    {
        int fails = 0;
        auto check = [&](bool ok, const char* name)
        {
            std::printf("[M2] %-52s %s\n", name, ok ? "PASS" : "FAIL");
            if (!ok) ++fails;
        };
        auto spp = []() -> unsigned long long
        {
            return (unsigned long long)pt::GetStats().sppAccumulated;
        };

        float v = -1.0f;
        check(pt::GetKnob("warmth", v) && v == 0.0f, "GetKnob(warmth) default 0");
        check(!pt::SetKnob("bogus_knob", 1.0f), "SetKnob(unknown id) hard-errors");
        check(!pt::SetKnob("edge_policy", 5.0f), "SetKnob(enum out of range) hard-errors");
        check(pt::SetKnob("shadow_crush", 99.0f) && pt::GetKnob("shadow_crush", v)
            && v == 0.9f, "SetKnob scalar clamps to registry max");
        pt::SetKnob("shadow_crush", 0.0f);
        check(pt::SetKnob("split_hue_axis", 1.25f) && pt::GetKnob("split_hue_axis", v)
            && std::abs(v - 0.25f) < 1e-6f, "SetKnob periodic wraps");
        pt::SetKnob("split_hue_axis", 0.083f);

        for (int i = 0; i < 50; ++i) pt::Render(W, H);
        check(spp() == 50, "50 frames accumulate to spp 50");

        pt::SetKnob("warmth", 0.35f);
        pt::Render(W, H);
        check(spp() == 51, "PostAccum SetKnob does NOT reset (spp 51)");

        pt::SetKnob("shading_bands", 3.0f);
        pt::Render(W, H);
        check(spp() == 1, "InTrace SetKnob DOES reset (spp 1)");

        pt::SetKnob("shading_bands", 0.0f);
        pt::SetKnob("warmth", 0.0f);
        for (int i = 0; i < 100; ++i) pt::Render(W, H);
        check(spp() == 100, "defaults restored, 100 frames accumulated");

        std::vector<std::uint8_t> ldrA, ldrB;
        std::vector<float> accum, depth;
        std::vector<std::uint16_t> alb, nrm, rm;
        int iw = 0, ih = 0, ow = 0, oh = 0;

        check(pt::ReadOutputLDR(ldrA, ow, oh) && ow == W && oh == H, "ReadOutputLDR");
        check(pt::ReadAccumHDR(accum, iw, ih) && iw == W && ih == H, "ReadAccumHDR");
        check(pt::ReadAOVs(alb, nrm, depth, rm, iw, ih), "ReadAOVs");

        check(pt::LoadAccumFromCPU(accum.data(), iw, ih, W, H), "LoadAccumFromCPU");
        check(pt::RunGradeOnly(), "RunGradeOnly (denoiser off)");
        check(pt::ReadOutputLDR(ldrB, ow, oh), "ReadOutputLDR (grade)");
        check(ldrA.size() == ldrB.size()
            && std::memcmp(ldrA.data(), ldrB.data(), ldrA.size()) == 0,
            "SEAM: grade replay bit-identical (denoiser off)");

        pt::GetSettings().denoiser = pt::Denoiser::AtrousGL;
        pt::GetSettings().view = pt::DebugView::Denoised;
        pt::Render(W, H);
        std::vector<std::uint8_t> ldrC, ldrD;
        check(pt::ReadOutputLDR(ldrC, ow, oh), "ReadOutputLDR (denoised pipeline)");
        check(pt::ReadAccumHDR(accum, iw, ih), "ReadAccumHDR (post-denoise frame)");
        check(pt::ReadAOVs(alb, nrm, depth, rm, iw, ih), "ReadAOVs (post-denoise frame)");

        check(pt::LoadAccumFromCPU(accum.data(), iw, ih, W, H), "LoadAccumFromCPU (2)");
        check(pt::LoadAOVsFromCPU(nrm.data(), depth.data(), alb.data(), rm.data(), iw, ih),
            "LoadAOVsFromCPU");
        check(pt::RunGradeOnly(), "RunGradeOnly (denoiser on)");
        check(pt::ReadOutputLDR(ldrD, ow, oh), "ReadOutputLDR (grade, denoised)");
        check(ldrC.size() == ldrD.size()
            && std::memcmp(ldrC.data(), ldrD.data(), ldrC.size()) == 0,
            "SEAM: grade replay bit-identical (denoiser on)");

        check(!pt::LoadAccumFromCPU(accum.data(), iw, ih, W + 8, H + 8),
            "LoadAccumFromCPU dim mismatch hard-errors");

        std::printf("[M2] %s (%d failure%s)\n",
            fails == 0 ? "ALL PASS" : "FAILURES PRESENT", fails, fails == 1 ? "" : "s");
        return fails == 0 ? 0 : 4;
    }
}

int main(int argc, char** argv)
{
    const bool m2test = (argc > 1 && std::strcmp(argv[1], "--m2test") == 0);
    const bool hashMode = (argc > 1 && std::strcmp(argv[1], "--hashaccum") == 0);
    const std::string arg1 = (argc > 1) ? argv[1] : "";
    const bool manifestMode = arg1.size() > 5
        && arg1.compare(arg1.size() - 5, 5, ".json") == 0;
    const bool genMode = (arg1 == "--genmanifest");
    const bool special = m2test || hashMode || manifestMode || genMode;

    if (arg1 == "--exrstat")
    {
        if (argc < 4) { std::fprintf(stderr, "usage: --exrstat <exr> <expected>\n"); return 2; }
        return RunExrStat(argv[2], std::atof(argv[3]));
    }
    if (arg1 == "--exrdiff")
    {
        if (argc < 4) { std::fprintf(stderr, "usage: --exrdiff <a.exr> <b.exr>\n"); return 2; }
        return RunExrDiff(argv[2], argv[3]);
    }

    const char* outPath = (!special && argc > 1) ? argv[1] : "harness_out.png";
    const int frames = hashMode ? ((argc > 2) ? std::atoi(argv[2]) : 256)
                                : ((!special && argc > 2) ? std::atoi(argv[2]) : 2000);
    const unsigned hashSeed = (hashMode && argc > 3) ? (unsigned)std::strtoul(argv[3], nullptr, 10) : 0u;
    const int size = special ? 400 : ((argc > 3) ? std::atoi(argv[3]) : 800);

    if (frames < 1 || size < 8)
    {
        std::fprintf(stderr, "[Harness] invalid args: frames=%d size=%d\n", frames, size);
        return 2;
    }
    const int W = size, H = size;

    Window window("HarnessApp", W, H, true);
    RenderDeviceGL device;
    if (!InitGL(window, device))
        return 2;

    if (manifestMode)
    {
        const auto& caps = device.caps();
        const int rc = RunManifest(arg1, caps.vendor, caps.renderer, caps.version);
        pt::Shutdown();
        device.shutdown();
        return rc;
    }
    if (genMode)
    {
        int rc = 2;
        if (argc < 3)
            std::fprintf(stderr, "usage: --genmanifest <spec.json>\n");
        else
            rc = RunGenManifest(argv[2]);
        pt::Shutdown();
        device.shutdown();
        return rc;
    }

    ConfigureCornellPinned();

    if (m2test)
    {
        const int rc = RunM2Test(W, H);
        pt::Shutdown();
        device.shutdown();
        return rc;
    }
    if (hashMode)
    {
        const int rc = RunHashAccum(W, H, frames, hashSeed);
        pt::Shutdown();
        device.shutdown();
        return rc;
    }

    std::printf("[Harness] out=%s frames=%d res=%dx%d\n", outPath, frames, W, H);
    const pt::Settings& s = pt::GetSettings();
    std::printf("[Harness] config: maxBounces=%d NEE=%d MIS=%d rr=%d spp/frame=%d "
        "renderScale=%.2f exposureEV=%.2f denoiser=None view=Accumulated "
        "uniformEnv=%d envConst=%.3f\n",
        s.maxBounces, (int)s.useNEE, (int)s.useMIS, s.rrMinBounces, s.sppPerFrame,
        s.renderScale, s.exposureEV, (int)s.uniformEnv, s.envConst);

    const auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < frames; ++f)
    {
        pt::Render(W, H);
        if ((f + 1) % 200 == 0 || f + 1 == frames)
        {
            const double el = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            std::printf("[Harness] frame %d/%d (spp=%llu, %.1fs)\n",
                f + 1, frames, (unsigned long long)pt::GetStats().sppAccumulated, el);
        }
    }
    glFinish();
    const double renderSec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();

    std::vector<std::uint8_t> pixels;
    int ow = 0, oh = 0;
    if (!pt::ReadOutputLDR(pixels, ow, oh))
    {
        std::fprintf(stderr, "[Harness] readback failed\n");
        return 3;
    }

    unsigned char maxC = 0;
    unsigned long long sum = 0;
    for (size_t i = 0; i < pixels.size(); i += 4)
    {
        maxC = std::max({ maxC, pixels[i], pixels[i + 1], pixels[i + 2] });
        sum += pixels[i] + pixels[i + 1] + pixels[i + 2];
    }
    const double meanC = (double)sum / ((double)ow * oh * 3);
    std::printf("[Harness] readback: mean channel %.2f, max %d\n", meanC, (int)maxC);
    if (maxC == 0)
    {
        std::fprintf(stderr, "[Harness] output is entirely black; refusing to write\n");
        return 3;
    }

    if (!stbi_write_png(outPath, ow, oh, 4, pixels.data(), ow * 4))
    {
        std::fprintf(stderr, "[Harness] PNG write failed: %s\n", outPath);
        return 3;
    }
    std::printf("[Harness] wrote %s (%d frames in %.1fs, %.1f ms/frame)\n",
        outPath, frames, renderSec, 1000.0 * renderSec / frames);

    pt::Shutdown();
    device.shutdown();
    return 0;
}
