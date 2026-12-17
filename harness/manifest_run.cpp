// Runs a JSON manifest of trace and grade jobs; every output file gets a sidecar with its resolved configuration.

#include "manifest_run.h"
#include "harness_io.h"

#include <cstdio>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

#include <glad/glad.h>
#include <json/json.h>
#include <stb/stb_image_write.h>

#include "PathTracerGL.h"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace
{
    struct ManifestError : std::runtime_error
    {
        explicit ManifestError(const std::string& m) : std::runtime_error(m) {}
    };

    const char* kAllKnobIds[12] = {
        "value_remap", "indirect_suppression", "shadow_crush",
        "saturation_vs_luminance", "transport_fidelity", "edge_policy",
        "warmth", "split_hue_axis", "split_shadow_strength",
        "split_highlight_strength", "shading_bands", "ambient_fill"
    };
    const char* kPostAccumKnobIds[8] = {
        "value_remap", "shadow_crush", "saturation_vs_luminance", "warmth",
        "split_hue_axis", "split_shadow_strength", "split_highlight_strength",
        "edge_policy"
    };

    const json& Req(const json& j, const char* key, const std::string& ctx)
    {
        if (!j.is_object() || !j.contains(key))
            throw ManifestError(ctx + ": missing required field '" + key + "'");
        return j.at(key);
    }
    double ReqNum(const json& j, const char* key, const std::string& ctx)
    {
        const json& v = Req(j, key, ctx);
        if (!v.is_number())
            throw ManifestError(ctx + ": field '" + key + "' must be a number");
        return v.get<double>();
    }
    int ReqInt(const json& j, const char* key, const std::string& ctx)
    {
        const json& v = Req(j, key, ctx);
        if (!v.is_number_integer())
            throw ManifestError(ctx + ": field '" + key + "' must be an integer");
        return v.get<int>();
    }
    bool ReqBool(const json& j, const char* key, const std::string& ctx)
    {
        const json& v = Req(j, key, ctx);
        if (!v.is_boolean())
            throw ManifestError(ctx + ": field '" + key + "' must be a boolean");
        return v.get<bool>();
    }
    std::string ReqStr(const json& j, const char* key, const std::string& ctx)
    {
        const json& v = Req(j, key, ctx);
        if (!v.is_string())
            throw ManifestError(ctx + ": field '" + key + "' must be a string");
        return v.get<std::string>();
    }
    void ReqVec3(const json& j, const char* key, const std::string& ctx, float out[3])
    {
        const json& v = Req(j, key, ctx);
        if (!v.is_array() || v.size() != 3 || !v[0].is_number())
            throw ManifestError(ctx + ": field '" + key + "' must be [x, y, z]");
        for (int i = 0; i < 3; ++i) out[i] = v[i].get<float>();
    }

    template <std::size_t N>
    std::map<std::string, double> ReqKnobSet(const json& j, const std::string& ctx,
        const char* (&ids)[N])
    {
        const json& k = Req(j, "knobs", ctx);
        if (!k.is_object())
            throw ManifestError(ctx + ": 'knobs' must be an object");
        std::map<std::string, double> out;
        for (const char* id : ids)
        {
            if (!k.contains(id))
                throw ManifestError(ctx + ": knobs missing required id '" + id + "'");
            if (!k.at(id).is_number())
                throw ManifestError(ctx + ": knob '" + std::string(id) + "' must be a number");
            out[id] = k.at(id).get<double>();
        }
        for (auto it = k.begin(); it != k.end(); ++it)
        {
            if (!out.count(it.key()))
                throw ManifestError(ctx + ": unknown knob id '" + it.key() +
                    "' (typo? this job type takes exactly " + std::to_string(N) + " knobs)");
        }
        return out;
    }

    struct TraceJob
    {
        json spec;
        std::string id, scene, denoiser;
        int resW = 0, resH = 0, sppPerFrame = 0, dispatchCount = 0;
        int maxBounces = 0, rrMin = 0;
        bool nee = false, mis = false, envUniform = false;
        float renderScale = 1, exposureEV = 0, envConst = 0, tanHalfFovY = 1;
        float camPos[3]{}, camDir[3]{}, camRight[3]{}, camUp[3]{};
        std::uint32_t seed = 0;
        std::map<std::string, double> knobs;
        std::set<std::string> outputs;
        std::string accumPath, albedoPath, normalPath, depthPath, rmPath, pngPath;
    };

    struct GradeJob
    {
        json spec;
        std::string id, parentId, denoiser;
        std::string accumIn, normalIn, depthIn;
        int resW = 0, resH = 0;
        float renderScale = 1, exposureEV = 0;
        std::map<std::string, double> knobs;
        std::string pngPath;
    };

    pt::Denoiser ParseDenoiser(const std::string& s, const std::string& ctx)
    {
        if (s == "none") return pt::Denoiser::None;
        if (s == "atrous") return pt::Denoiser::AtrousGL;
        throw ManifestError(ctx + ": denoiser must be \"none\" or \"atrous\", got \"" + s + "\"");
    }

    void Deinterleave(const float* src, int comps, std::size_t n, int comp, std::vector<float>& out)
    {
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) out[i] = src[i * comps + comp];
    }
    void DeinterleaveHalf(const std::uint16_t* src, int comps, std::size_t n, int comp, std::vector<float>& out)
    {
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) out[i] = HalfBitsToFloat(src[i * comps + comp]);
    }

    json EnvBlock(const HarnessEnv& env)
    {
        json e;
        e["harness_version"] = env.harnessVersion;
        e["timestamp_utc"] = env.timestampUtc;
        e["gl_vendor"] = env.glVendor;
        e["gl_renderer"] = env.glRenderer;
        e["gl_version"] = env.glVersion;
        e["lib_dir"] = env.libDir;
        e["git_commit"] = env.gitCommit;
        e["git_dirty"] = (env.gitDirty < 0) ? json(nullptr) : json(env.gitDirty != 0);
        e["pathtracer_source_fnv1a64"] = env.ptSourceFnv;
        e["row_order"] = "top-down";
        return e;
    }

    void WriteSidecar(const std::string& outFile, const json& jobSpec,
        const json& resolved, const HarnessEnv& env)
    {
        json sc;
        sc["output_file"] = fs::path(outFile).filename().string();
        sc["job"] = jobSpec;
        sc["resolved_config"] = resolved;
        sc["environment"] = EnvBlock(env);
        std::ofstream f(outFile + ".json", std::ios::binary);
        f << sc.dump(2) << "\n";
        if (!f)
            throw ManifestError("failed to write sidecar for " + outFile);
    }

    json KnobsJson(const std::map<std::string, double>& wanted)
    {
        json k;
        for (const auto& [id, _] : wanted)
        {
            float v = 0.0f;
            if (!pt::GetKnob(id.c_str(), v))
                throw ManifestError("GetKnob failed for '" + id + "'");
            k[id] = v;
        }
        return k;
    }

    void WriteVerifiedExr(const std::string& path, int w, int h,
        const std::vector<ExrChannel>& channels)
    {
        if (!WriteExrPlanar(path, w, h, channels))
            throw ManifestError("EXR write failed: " + path);

        std::vector<std::string> names;
        for (const auto& c : channels) names.push_back(c.name);
        int rw = 0, rh = 0;
        std::vector<std::vector<float>> back;
        if (!ReadExrChannels(path, rw, rh, names, back) || rw != w || rh != h)
            throw ManifestError("EXR verify-read failed: " + path);

        const std::size_t n = (std::size_t)w * h;
        for (std::size_t c = 0; c < channels.size(); ++c)
        {
            if (channels[c].storeHalf)
            {
                for (std::size_t i = 0; i < n; ++i)
                    if (FloatToHalfBits(back[c][i]) != FloatToHalfBits(channels[c].data[i]))
                        throw ManifestError("EXR HALF round-trip mismatch: " + path +
                            " channel " + channels[c].name);
            }
            else if (std::memcmp(back[c].data(), channels[c].data, n * sizeof(float)) != 0)
            {
                throw ManifestError("EXR FLOAT round-trip mismatch: " + path +
                    " channel " + channels[c].name);
            }
        }
    }

    void WritePng(const std::string& path, const std::vector<std::uint8_t>& rgba, int w, int h)
    {
        if (!stbi_write_png(path.c_str(), w, h, 4, rgba.data(), w * 4))
            throw ManifestError("PNG write failed: " + path);
    }

    void ExecuteTrace(const TraceJob& t, const HarnessEnv& env)
    {
        const auto t0 = std::chrono::steady_clock::now();

        if (t.scene == "cornell")      pt::LoadCornellBoxScene();
        else if (t.scene == "atrium")  pt::LoadAtriumScene();
        else                           pt::LoadFurnaceTestScene();

        pt::Settings& s = pt::GetSettings();
        s.enabled = true;
        s.sppPerFrame = t.sppPerFrame;
        s.maxBounces = t.maxBounces;
        s.rrMinBounces = t.rrMin;
        s.useNEE = t.nee;
        s.useMIS = t.mis;
        s.uniformEnv = t.envUniform;
        s.envConst = t.envConst;
        s.renderScale = t.renderScale;
        s.exposureEV = t.exposureEV;
        s.denoiser = ParseDenoiser(t.denoiser, t.id);
        s.view = pt::DebugView::Accumulated;

        pt::SetSeed(t.seed);
        pt::SetCameraBasis(t.camPos, t.camDir, t.camRight, t.camUp, t.tanHalfFovY);
        for (const auto& [id, v] : t.knobs)
            if (!pt::SetKnob(id.c_str(), (float)v))
                throw ManifestError(t.id + ": SetKnob('" + id + "') failed");
        pt::RequestReset();

        for (int f = 0; f < t.dispatchCount; ++f)
            pt::Render(t.resW, t.resH);
        glFinish();

        const auto spp = pt::GetStats().sppAccumulated;
        const auto expected = (std::uint64_t)t.dispatchCount * (std::uint64_t)t.sppPerFrame;
        if (spp != expected)
            throw ManifestError(t.id + ": accumulated spp " + std::to_string(spp) +
                " != expected " + std::to_string(expected) + " (unexpected mid-run reset?)");

        std::vector<float> accum, depth;
        std::vector<std::uint16_t> alb, nrm, rm;
        int iw = 0, ih = 0;
        if (!pt::ReadAccumHDR(accum, iw, ih)) throw ManifestError(t.id + ": ReadAccumHDR failed");
        if (!pt::ReadAOVs(alb, nrm, depth, rm, iw, ih)) throw ManifestError(t.id + ": ReadAOVs failed");

        const std::size_t n = (std::size_t)iw * ih;

        json rc;
        rc["type"] = "trace";
        rc["scene"] = t.scene;
        rc["resolution"] = { t.resW, t.resH };
        rc["internal_resolution"] = { iw, ih };
        rc["render_scale"] = s.renderScale;
        rc["spp_per_frame"] = s.sppPerFrame;
        rc["dispatch_count"] = t.dispatchCount;
        rc["spp_accumulated"] = spp;
        rc["seed"] = pt::GetSeed();
        rc["max_bounces"] = s.maxBounces;
        rc["rr_min_bounces"] = s.rrMinBounces;
        rc["use_nee"] = s.useNEE;
        rc["use_mis"] = s.useMIS;
        rc["env_effective"] = { {"uniform", s.uniformEnv}, {"const", s.envConst} };
        rc["exposure_ev"] = s.exposureEV;
        rc["denoiser"] = t.denoiser;
        rc["view"] = "accumulated";
        rc["camera"] = {
            {"pos", {t.camPos[0], t.camPos[1], t.camPos[2]}},
            {"dir", {t.camDir[0], t.camDir[1], t.camDir[2]}},
            {"right", {t.camRight[0], t.camRight[1], t.camRight[2]}},
            {"up", {t.camUp[0], t.camUp[1], t.camUp[2]}},
            {"tan_half_fovy", t.tanHalfFovY} };
        rc["knobs"] = KnobsJson(t.knobs);
        rc["accum_payload_fnv1a64"] =
            Fnv1a64Hex(Fnv1a64(accum.data(), accum.size() * sizeof(float)));

        if (t.outputs.count("accum_exr"))
        {
            std::vector<float> r, g, b, a;
            Deinterleave(accum.data(), 4, n, 0, r);
            Deinterleave(accum.data(), 4, n, 1, g);
            Deinterleave(accum.data(), 4, n, 2, b);
            Deinterleave(accum.data(), 4, n, 3, a);
            WriteVerifiedExr(t.accumPath, iw, ih, {
                {"A", a.data(), false}, {"B", b.data(), false},
                {"G", g.data(), false}, {"R", r.data(), false} });
            WriteSidecar(t.accumPath, t.spec, rc, env);
        }
        if (t.outputs.count("aovs"))
        {
            std::vector<float> c0, c1, c2, c3;
            DeinterleaveHalf(alb.data(), 4, n, 0, c0);
            DeinterleaveHalf(alb.data(), 4, n, 1, c1);
            DeinterleaveHalf(alb.data(), 4, n, 2, c2);
            DeinterleaveHalf(alb.data(), 4, n, 3, c3);
            WriteVerifiedExr(t.albedoPath, iw, ih, {
                {"A", c3.data(), true}, {"B", c2.data(), true},
                {"G", c1.data(), true}, {"R", c0.data(), true} });
            WriteSidecar(t.albedoPath, t.spec, rc, env);

            DeinterleaveHalf(nrm.data(), 2, n, 0, c0);
            DeinterleaveHalf(nrm.data(), 2, n, 1, c1);
            WriteVerifiedExr(t.normalPath, iw, ih, {
                {"G", c1.data(), true}, {"R", c0.data(), true} });
            WriteSidecar(t.normalPath, t.spec, rc, env);

            WriteVerifiedExr(t.depthPath, iw, ih, { {"Z", depth.data(), false} });
            WriteSidecar(t.depthPath, t.spec, rc, env);

            DeinterleaveHalf(rm.data(), 2, n, 0, c0);
            DeinterleaveHalf(rm.data(), 2, n, 1, c1);
            WriteVerifiedExr(t.rmPath, iw, ih, {
                {"G", c1.data(), true}, {"R", c0.data(), true} });
            WriteSidecar(t.rmPath, t.spec, rc, env);
        }
        if (t.outputs.count("ldr_png"))
        {
            std::vector<std::uint8_t> ldr;
            int ow = 0, oh = 0;
            if (!pt::ReadOutputLDR(ldr, ow, oh))
                throw ManifestError(t.id + ": ReadOutputLDR failed");
            WritePng(t.pngPath, ldr, ow, oh);
            WriteSidecar(t.pngPath, t.spec, rc, env);
        }

        const double sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        std::printf("[Manifest] trace '%s': %d dispatches @ %dx%d in %.1fs (%.2f ms/frame)\n",
            t.id.c_str(), t.dispatchCount, t.resW, t.resH, sec,
            1000.0 * sec / std::max(1, t.dispatchCount));
    }

    void ExecuteGrade(const GradeJob& gj, const HarnessEnv& env)
    {
        const auto t0 = std::chrono::steady_clock::now();

        pt::Settings& s = pt::GetSettings();
        s.enabled = true;
        s.renderScale = gj.renderScale;
        s.exposureEV = gj.exposureEV;
        s.denoiser = ParseDenoiser(gj.denoiser, gj.id);

        for (const auto& [id, v] : gj.knobs)
            if (!pt::SetKnob(id.c_str(), (float)v))
                throw ManifestError(gj.id + ": SetKnob('" + id + "') failed");

        int iw = 0, ih = 0;
        std::vector<std::vector<float>> ch;
        if (!ReadExrChannels(gj.accumIn, iw, ih, { "R", "G", "B", "A" }, ch))
            throw ManifestError(gj.id + ": failed to read accum EXR " + gj.accumIn);
        const std::size_t n = (std::size_t)iw * ih;
        std::vector<float> accum(n * 4);
        for (std::size_t i = 0; i < n; ++i)
        {
            accum[i * 4 + 0] = ch[0][i];
            accum[i * 4 + 1] = ch[1][i];
            accum[i * 4 + 2] = ch[2][i];
            accum[i * 4 + 3] = ch[3][i];
        }
        if (!pt::LoadAccumFromCPU(accum.data(), iw, ih, gj.resW, gj.resH))
            throw ManifestError(gj.id + ": LoadAccumFromCPU failed (resolution/render_scale "
                "must match the parent trace job)");

        if (s.denoiser == pt::Denoiser::AtrousGL)
        {
            std::vector<std::vector<float>> nc, dc;
            int nw = 0, nh = 0, dw = 0, dh = 0;
            if (!ReadExrChannels(gj.normalIn, nw, nh, { "R", "G" }, nc) || nw != iw || nh != ih)
                throw ManifestError(gj.id + ": failed to read normal EXR " + gj.normalIn);
            if (!ReadExrChannels(gj.depthIn, dw, dh, { "Z" }, dc) || dw != iw || dh != ih)
                throw ManifestError(gj.id + ": failed to read depth EXR " + gj.depthIn);
            std::vector<std::uint16_t> nrm(n * 2);
            for (std::size_t i = 0; i < n; ++i)
            {
                nrm[i * 2 + 0] = FloatToHalfBits(nc[0][i]);
                nrm[i * 2 + 1] = FloatToHalfBits(nc[1][i]);
            }
            if (!pt::LoadAOVsFromCPU(nrm.data(), dc[0].data(), nullptr, nullptr, iw, ih))
                throw ManifestError(gj.id + ": LoadAOVsFromCPU failed");
        }

        if (!pt::RunGradeOnly())
            throw ManifestError(gj.id + ": RunGradeOnly failed");

        std::vector<std::uint8_t> ldr;
        int ow = 0, oh = 0;
        if (!pt::ReadOutputLDR(ldr, ow, oh))
            throw ManifestError(gj.id + ": ReadOutputLDR failed");
        WritePng(gj.pngPath, ldr, ow, oh);

        json rc;
        rc["type"] = "grade";
        rc["parent_trace_id"] = gj.parentId.empty() ? json(nullptr) : json(gj.parentId);
        rc["inputs"] = {
            {"accum_exr", fs::path(gj.accumIn).filename().string()},
            {"normal_exr", gj.normalIn.empty() ? json(nullptr)
                : json(fs::path(gj.normalIn).filename().string())},
            {"depth_exr", gj.depthIn.empty() ? json(nullptr)
                : json(fs::path(gj.depthIn).filename().string())} };
        rc["resolution"] = { gj.resW, gj.resH };
        rc["internal_resolution"] = { iw, ih };
        rc["render_scale"] = s.renderScale;
        rc["exposure_ev"] = s.exposureEV;
        rc["denoiser"] = gj.denoiser;
        rc["knobs"] = KnobsJson(gj.knobs);
        WriteSidecar(gj.pngPath, gj.spec, rc, env);

        const double sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        std::printf("[Manifest] grade '%s': %dx%d in %.2fs\n",
            gj.id.c_str(), gj.resW, gj.resH, sec);
    }
}

int RunManifest(const std::string& manifestPath,
    const std::string& glVendor, const std::string& glRenderer,
    const std::string& glVersion)
{
    try
    {
        std::ifstream f(manifestPath, std::ios::binary);
        if (!f) throw ManifestError("cannot open manifest: " + manifestPath);
        json m;
        try { m = json::parse(f); }
        catch (const std::exception& e)
        {
            throw ManifestError(std::string("manifest JSON parse error: ") + e.what());
        }

        const fs::path baseDir = fs::absolute(fs::path(manifestPath)).parent_path();
        const fs::path outDir = baseDir / ReqStr(m, "output_dir", "manifest");
        fs::create_directories(outDir);

        const json& jobs = Req(m, "jobs", "manifest");
        if (!jobs.is_array() || jobs.empty())
            throw ManifestError("manifest: 'jobs' must be a non-empty array");

        std::vector<TraceJob> traces;
        std::vector<GradeJob> grades;
        std::vector<std::pair<char, std::size_t>> order;
        std::map<std::string, std::size_t> traceById;
        std::set<std::string> ids;

        for (const json& j : jobs)
        {
            const std::string id = ReqStr(j, "id", "job");
            const std::string ctx = "job '" + id + "'";
            if (!ids.insert(id).second)
                throw ManifestError(ctx + ": duplicate id");
            const std::string type = ReqStr(j, "type", ctx);

            if (type == "trace")
            {
                TraceJob t;
                t.spec = j;
                t.id = id;
                t.scene = ReqStr(j, "scene", ctx);
                if (t.scene != "cornell" && t.scene != "furnace" && t.scene != "atrium")
                    throw ManifestError(ctx + ": scene must be \"cornell\", \"furnace\" or \"atrium\"");

                const json& res = Req(j, "resolution", ctx);
                if (!res.is_array() || res.size() != 2 || !res[0].is_number_integer())
                    throw ManifestError(ctx + ": resolution must be [w, h] integers");
                t.resW = res[0].get<int>();
                t.resH = res[1].get<int>();
                if (t.resW < 8 || t.resH < 8)
                    throw ManifestError(ctx + ": resolution too small");

                t.renderScale = (float)ReqNum(j, "render_scale", ctx);
                t.sppPerFrame = ReqInt(j, "spp_per_frame", ctx);
                t.dispatchCount = ReqInt(j, "dispatch_count", ctx);
                if (t.sppPerFrame < 1 || t.dispatchCount < 1)
                    throw ManifestError(ctx + ": spp_per_frame and dispatch_count must be >= 1");

                const long long seed = (long long)ReqNum(j, "seed", ctx);
                if (seed < 0 || seed > 0xFFFFFFFFll)
                    throw ManifestError(ctx + ": seed must be a uint32 (explicit 0 = unseeded)");
                t.seed = (std::uint32_t)seed;

                t.maxBounces = ReqInt(j, "max_bounces", ctx);
                t.rrMin = ReqInt(j, "rr_min_bounces", ctx);
                t.nee = ReqBool(j, "use_nee", ctx);
                t.mis = ReqBool(j, "use_mis", ctx);
                t.exposureEV = (float)ReqNum(j, "exposure_ev", ctx);

                const json& envj = Req(j, "env", ctx);
                t.envUniform = ReqBool(envj, "uniform", ctx + ".env");
                t.envConst = (float)ReqNum(envj, "const", ctx + ".env");

                t.denoiser = ReqStr(j, "denoiser", ctx);
                ParseDenoiser(t.denoiser, ctx);

                if (ReqStr(j, "view", ctx) != "accumulated")
                    throw ManifestError(ctx + ": view is pinned — must be \"accumulated\"");

                const json& cam = Req(j, "camera", ctx);
                ReqVec3(cam, "pos", ctx + ".camera", t.camPos);
                ReqVec3(cam, "dir", ctx + ".camera", t.camDir);
                ReqVec3(cam, "right", ctx + ".camera", t.camRight);
                ReqVec3(cam, "up", ctx + ".camera", t.camUp);
                t.tanHalfFovY = (float)ReqNum(cam, "tan_half_fovy", ctx + ".camera");

                t.knobs = ReqKnobSet(j, ctx, kAllKnobIds);

                const json& outs = Req(j, "outputs", ctx);
                if (!outs.is_array() || outs.empty())
                    throw ManifestError(ctx + ": outputs must be a non-empty array");
                for (const json& o : outs)
                {
                    const std::string kind = o.get<std::string>();
                    if (kind != "accum_exr" && kind != "aovs" && kind != "ldr_png")
                        throw ManifestError(ctx + ": unknown output kind '" + kind + "'");
                    t.outputs.insert(kind);
                }

                t.accumPath = (outDir / (id + "_accum.exr")).string();
                t.albedoPath = (outDir / (id + "_albedo.exr")).string();
                t.normalPath = (outDir / (id + "_normal.exr")).string();
                t.depthPath = (outDir / (id + "_depth.exr")).string();
                t.rmPath = (outDir / (id + "_roughmetal.exr")).string();
                t.pngPath = (outDir / (id + ".png")).string();

                traceById[id] = traces.size();
                order.emplace_back('t', traces.size());
                traces.push_back(std::move(t));
            }
            else if (type == "grade")
            {
                GradeJob g;
                g.spec = j;
                g.id = id;
                g.denoiser = ReqStr(j, "denoiser", ctx);
                ParseDenoiser(g.denoiser, ctx);
                g.exposureEV = (float)ReqNum(j, "exposure_ev", ctx);
                g.knobs = ReqKnobSet(j, ctx, kPostAccumKnobIds);

                const json& outs = Req(j, "outputs", ctx);
                if (!outs.is_array() || outs.size() != 1 || outs[0] != "ldr_png")
                    throw ManifestError(ctx + ": grade outputs must be exactly [\"ldr_png\"]");
                g.pngPath = (outDir / (id + ".png")).string();

                if (j.contains("parent_trace_id"))
                {
                    g.parentId = ReqStr(j, "parent_trace_id", ctx);
                    auto it = traceById.find(g.parentId);
                    if (it == traceById.end())
                        throw ManifestError(ctx + ": parent_trace_id '" + g.parentId +
                            "' does not name an EARLIER trace job in this manifest");
                    const TraceJob& p = traces[it->second];
                    if (!p.outputs.count("accum_exr"))
                        throw ManifestError(ctx + ": parent '" + g.parentId +
                            "' does not output accum_exr");
                    if (g.denoiser == "atrous" && !p.outputs.count("aovs"))
                        throw ManifestError(ctx + ": denoiser atrous needs parent aovs output");
                    g.accumIn = p.accumPath;
                    g.normalIn = p.normalPath;
                    g.depthIn = p.depthPath;
                    g.resW = p.resW;
                    g.resH = p.resH;
                    g.renderScale = p.renderScale;
                }
                else
                {
                    const json& in = Req(j, "inputs", ctx);
                    g.accumIn = (baseDir / ReqStr(in, "accum_exr", ctx + ".inputs")).string();
                    if (g.denoiser == "atrous")
                    {
                        g.normalIn = (baseDir / ReqStr(in, "normal_exr", ctx + ".inputs")).string();
                        g.depthIn = (baseDir / ReqStr(in, "depth_exr", ctx + ".inputs")).string();
                    }
                    const json& res = Req(j, "resolution", ctx);
                    if (!res.is_array() || res.size() != 2 || !res[0].is_number_integer())
                        throw ManifestError(ctx + ": resolution must be [w, h] integers");
                    g.resW = res[0].get<int>();
                    g.resH = res[1].get<int>();
                    g.renderScale = (float)ReqNum(j, "render_scale", ctx);
                }

                order.emplace_back('g', grades.size());
                grades.push_back(std::move(g));
            }
            else
            {
                throw ManifestError(ctx + ": type must be \"trace\" or \"grade\"");
            }
        }

        std::printf("[Manifest] %s: %zu job(s) validated, output dir %s\n",
            manifestPath.c_str(), order.size(), outDir.string().c_str());

        const HarnessEnv env = CaptureHarnessEnv(glVendor, glRenderer, glVersion);
        for (const auto& [kind, idx] : order)
        {
            if (kind == 't') ExecuteTrace(traces[idx], env);
            else             ExecuteGrade(grades[idx], env);
        }
        std::printf("[Manifest] done: %zu job(s)\n", order.size());
        return 0;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "[Manifest] HARD ERROR: %s\n", e.what());
        return 6;
    }
}
