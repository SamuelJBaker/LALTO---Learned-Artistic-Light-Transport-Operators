// Generates the corpus manifest: stratified transport parents and low-discrepancy grade children.

#include "genmanifest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <json/json.h>

#include "PathTracerGL.h"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace
{
    struct GenError : std::runtime_error
    {
        explicit GenError(const std::string& m) : std::runtime_error(m) {}
    };

    const char* kLivePostAccum[7] = {
        "value_remap", "shadow_crush", "saturation_vs_luminance", "warmth",
        "split_hue_axis", "split_shadow_strength", "split_highlight_strength"
    };
    const char* kLiveInTrace[2] = { "shading_bands", "ambient_fill" };
    const char* kPinned[3] = { "indirect_suppression", "transport_fidelity", "edge_policy" };
    const char* kHueId = "split_hue_axis";
    const char* kBandsId = "shading_bands";
    const char* kFillId = "ambient_fill";

    const double kCamPos[3] = { 0.0, 0.0, -3.3659293 };
    const double kCamDir[3] = { 0.0, 0.0, 1.0 };
    const double kCamRight[3] = { -1.0, 0.0, 0.0 };
    const double kCamUp[3] = { 0.0, 1.0, 0.0 };
    const double kTanHalfFovY = 0.41421356;

    struct CamLiteral { const char* name; double pos[3], dir[3], right[3], up[3]; };
    const CamLiteral kAtriumCams[4] = {
        { "camA", { 0.0, 0.9, 0.16 }, { 0.0, 0.0, 1.0 }, { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 } },
        { "camB", { 1.35, 1.0, 0.3 }, { -0.20594221, 0.025742777, 0.97822547 }, { 0.9785498, -0.0, 0.20601048 }, { 0.005303282, 0.9996686, -0.025190588 } },
        { "camC", { 0.3, 0.35, 4.15 }, { 0.27071926, 0.07383253, -0.95982283 }, { -0.96244967, 0.0, -0.27146018 }, { -0.020042589, 0.99727064, 0.07106009 } },
        { "camD", { -1.35, 1.6, 4.1 }, { 0.34486276, -0.6897255, -0.63666975 }, { -0.87929195, 0.0, -0.47628316 }, { 0.32850465, 0.7240709, -0.6064701 } },
    };

    std::uint64_t SplitMix64(std::uint64_t& s)
    {
        s += 0x9E3779B97F4A7C15ull;
        std::uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double U01(std::uint64_t bits)
    {
        return double(bits >> 11) * (1.0 / 9007199254740992.0);
    }
    std::uint64_t StreamState(std::uint64_t master, const char* tag,
        std::uint64_t a, std::uint64_t b)
    {
        std::uint64_t h = 1469598103934665603ull;
        auto mixByte = [&h](std::uint8_t v) { h ^= v; h *= 1099511628211ull; };
        for (const char* p = tag; *p; ++p) mixByte((std::uint8_t)*p);
        for (int i = 0; i < 8; ++i) mixByte((std::uint8_t)((master >> (8 * i)) & 0xFF));
        for (int i = 0; i < 8; ++i) mixByte((std::uint8_t)((a >> (8 * i)) & 0xFF));
        for (int i = 0; i < 8; ++i) mixByte((std::uint8_t)((b >> (8 * i)) & 0xFF));
        return h;
    }
    double Draw01(std::uint64_t master, const char* tag, std::uint64_t a, std::uint64_t b)
    {
        std::uint64_t s = StreamState(master, tag, a, b);
        return U01(SplitMix64(s));
    }

    double RadicalInverse(std::uint64_t i, std::uint32_t base)
    {
        double f = 1.0, r = 0.0;
        while (i)
        {
            f /= (double)base;
            r += f * (double)(i % base);
            i /= base;
        }
        return r;
    }
    const std::uint32_t kHaltonBases[7] = { 2, 3, 5, 7, 11, 13, 17 };

    double Q(double v) { return (double)(float)v; }

    double WrapUnit(double v)
    {
        double t = std::fmod(v, 1.0);
        if (t < 0.0) t += 1.0;
        return t;
    }

    struct Meta
    {
        pt::KnobInfo info{};
    };
    std::map<std::string, Meta> g_meta;

    const pt::KnobInfo& Info(const std::string& id)
    {
        auto it = g_meta.find(id);
        if (it == g_meta.end())
            throw GenError("internal: no cached KnobInfo for '" + id + "'");
        return it->second.info;
    }

    void LoadAndCrossCheckRegistry()
    {
        auto fetch = [](const char* id, pt::KnobInfoStage wantStage)
        {
            pt::KnobInfo ki{};
            if (!pt::GetKnobInfo(id, ki))
                throw GenError(std::string("registry cross-check: GetKnobInfo failed for '")
                    + id + "' (id contract vs live registry mismatch)");
            if (ki.stage != wantStage)
                throw GenError(std::string("registry cross-check: '") + id +
                    "' stage does not match the frozen trace/grade split");
            g_meta[id].info = ki;
        };
        for (const char* id : kLivePostAccum) fetch(id, pt::KnobInfoStage::PostAccum);
        for (const char* id : kLiveInTrace)   fetch(id, pt::KnobInfoStage::InTrace);
        fetch("indirect_suppression", pt::KnobInfoStage::InTrace);
        fetch("transport_fidelity", pt::KnobInfoStage::InTrace);
        fetch("edge_policy", pt::KnobInfoStage::PostAccum);

        const pt::KnobInfo& hue = Info(kHueId);
        if (!hue.periodic)
            throw GenError("registry cross-check: split_hue_axis is not periodic");
        const pt::KnobInfo& ep = Info("edge_policy");
        if (ep.type != pt::KnobValueType::Enum || ep.enumOptionCount < 1)
            throw GenError("registry cross-check: edge_policy is not an Enum knob");
        const pt::KnobInfo& bands = Info(kBandsId);
        if (bands.maxVal < 2.0f)
            throw GenError("registry cross-check: shading_bands max below the first class");
    }

    std::vector<int> DerivedBandsClasses()
    {
        std::vector<int> c{ 0 };
        const int maxClass = (int)std::lround((double)Info(kBandsId).maxVal);
        for (int k = 2; k <= maxClass; ++k) c.push_back(k);
        return c;
    }

    struct Spec
    {
        json raw;
        std::string mode;
        std::string scene = "cornell";
        std::string camera;
        std::uint64_t masterSeed = 0;
        std::string outputDir;
        std::string manifestOut;
        int resW = 0, resH = 0;
        int sppPerFrame = 0, dispatchCount = 0;
        double hueEpsilon = 0.0;

        int fillStrata = 0, childrenPerParent = 0;
        bool includeControls = false;
        std::string indexOut;
        std::vector<int> bandsClasses;
        std::vector<std::pair<std::string, std::map<std::string, double>>> controls;

        std::string keyOut;
        std::vector<double> deltas;
        int traceBases = 0, bandsAdjacentPairs = 0;

        std::vector<std::pair<std::string, std::map<std::string, double>>> bases;
        bool bandsLadder = false;
    };

    const json& Req(const json& j, const char* key, const std::string& ctx)
    {
        if (!j.is_object() || !j.contains(key))
            throw GenError(ctx + ": missing required field '" + key + "'");
        return j.at(key);
    }
    double ReqNum(const json& j, const char* key, const std::string& ctx)
    {
        const json& v = Req(j, key, ctx);
        if (!v.is_number()) throw GenError(ctx + ": '" + key + "' must be a number");
        return v.get<double>();
    }
    int ReqInt(const json& j, const char* key, const std::string& ctx)
    {
        const json& v = Req(j, key, ctx);
        if (!v.is_number_integer()) throw GenError(ctx + ": '" + key + "' must be an integer");
        return v.get<int>();
    }
    bool ReqBool(const json& j, const char* key, const std::string& ctx)
    {
        const json& v = Req(j, key, ctx);
        if (!v.is_boolean()) throw GenError(ctx + ": '" + key + "' must be a boolean");
        return v.get<bool>();
    }
    std::string ReqStr(const json& j, const char* key, const std::string& ctx)
    {
        const json& v = Req(j, key, ctx);
        if (!v.is_string()) throw GenError(ctx + ": '" + key + "' must be a string");
        return v.get<std::string>();
    }

    std::vector<std::pair<std::string, std::map<std::string, double>>>
    ParseNamedThetas(const json& arr, const std::string& what)
    {
        std::vector<std::pair<std::string, std::map<std::string, double>>> out;
        for (const json& c : arr)
        {
            const std::string name = ReqStr(c, "name", what + "[]");
            const json& th = Req(c, "theta", what + " '" + name + "'");
            std::map<std::string, double> theta;
            auto take = [&](const char* id)
            {
                if (!th.contains(id) || !th.at(id).is_number())
                    throw GenError(what + " '" + name + "' theta missing live knob '" + id + "'");
                theta[id] = th.at(id).get<double>();
            };
            for (const char* id : kLivePostAccum) take(id);
            for (const char* id : kLiveInTrace) take(id);
            if (th.size() != 9)
                throw GenError(what + " '" + name + "' theta must contain exactly the 9 live knob ids");
            for (auto& [id, v] : theta)
            {
                const pt::KnobInfo& ki = Info(id);
                if (ki.periodic) { v = WrapUnit(v); continue; }
                if (v < (double)ki.minVal || v > (double)ki.maxVal)
                    throw GenError(what + " '" + name + "' knob '" + id + "' outside the registry range");
            }
            const double b = theta[kBandsId];
            if (b != std::floor(b))
                throw GenError(what + " '" + name + "' shading_bands must be an integer class value (A1)");
            out.emplace_back(name, std::move(theta));
        }
        return out;
    }

    Spec ParseSpec(const json& j)
    {
        Spec sp;
        sp.raw = j;
        const std::string ctx = "spec";
        sp.mode = ReqStr(j, "mode", ctx);
        if (sp.mode != "corpus" && sp.mode != "pilot" && sp.mode != "pilot2")
            throw GenError("spec: mode must be \"corpus\", \"pilot\" or \"pilot2\"");

        const double ms = ReqNum(j, "master_seed", ctx);
        if (ms < 0 || ms != std::floor(ms))
            throw GenError("spec: master_seed must be a non-negative integer");
        sp.masterSeed = (std::uint64_t)ms;

        sp.outputDir = ReqStr(j, "output_dir", ctx);
        sp.manifestOut = ReqStr(j, "manifest_out", ctx);

        const json& res = Req(j, "resolution", ctx);
        if (!res.is_array() || res.size() != 2 || !res[0].is_number_integer())
            throw GenError("spec: resolution must be [w, h] integers");
        sp.resW = res[0].get<int>();
        sp.resH = res[1].get<int>();
        sp.sppPerFrame = ReqInt(j, "spp_per_frame", ctx);
        sp.dispatchCount = ReqInt(j, "dispatch_count", ctx);
        if (sp.resW < 8 || sp.resH < 8 || sp.sppPerFrame < 1 || sp.dispatchCount < 1)
            throw GenError("spec: resolution/spp_per_frame/dispatch_count out of range");
        sp.hueEpsilon = ReqNum(j, "hue_epsilon", ctx);

        std::set<std::string> known = { "mode", "master_seed", "output_dir", "manifest_out",
            "resolution", "spp_per_frame", "dispatch_count", "hue_epsilon" };
        known.insert({ "scene", "camera" });
        if (j.contains("scene"))
        {
            sp.scene = ReqStr(j, "scene", ctx);
            if (sp.scene != "cornell" && sp.scene != "atrium")
                throw GenError("spec: scene must be \"cornell\" or \"atrium\"");
        }
        if (sp.scene == "atrium")
        {
            sp.camera = ReqStr(j, "camera", ctx);
            bool found = false;
            for (const auto& c : kAtriumCams) found = found || (sp.camera == c.name);
            if (!found) throw GenError("spec: atrium camera must be one of camA..camD");
        }
        else if (j.contains("camera"))
            throw GenError("spec: 'camera' is only valid with scene \"atrium\"");

        if (sp.mode == "corpus")
        {
            known.insert({ "fill_strata", "children_per_parent", "include_controls",
                           "index_out", "bands_classes", "controls" });
            sp.fillStrata = ReqInt(j, "fill_strata", ctx);
            sp.childrenPerParent = ReqInt(j, "children_per_parent", ctx);
            if (sp.fillStrata < 1 || sp.childrenPerParent < 1)
                throw GenError("spec: fill_strata and children_per_parent must be >= 1");
            sp.includeControls = ReqBool(j, "include_controls", ctx);
            sp.indexOut = ReqStr(j, "index_out", ctx);

            sp.bandsClasses = DerivedBandsClasses();
            if (j.contains("bands_classes"))
            {
                const std::set<int> derived(sp.bandsClasses.begin(), sp.bandsClasses.end());
                std::vector<int> ov;
                for (const json& c : j.at("bands_classes"))
                {
                    if (!c.is_number_integer() || !derived.count(c.get<int>()))
                        throw GenError("spec: bands_classes override contains a value "
                            "outside the registry-derived class set");
                    ov.push_back(c.get<int>());
                }
                if (ov.empty()) throw GenError("spec: bands_classes override is empty");
                sp.bandsClasses = ov;
            }

            if (j.contains("controls"))
            {
                if (!sp.includeControls)
                    throw GenError("spec: 'controls' present but include_controls is false");
                sp.controls = ParseNamedThetas(j.at("controls"), "spec.control");
            }
        }
        else if (sp.mode == "pilot2")
        {
            known.insert({ "key_out", "deltas", "bases", "bands_ladder" });
            sp.keyOut = ReqStr(j, "key_out", ctx);
            const json& dl = Req(j, "deltas", ctx);
            if (!dl.is_array() || dl.empty())
                throw GenError("spec: deltas must be a non-empty array");
            for (const json& d : dl)
            {
                if (!d.is_number() || d.get<double>() <= 0.0 || d.get<double>() >= 0.5)
                    throw GenError("spec: each delta must be a fraction in (0, 0.5)");
                sp.deltas.push_back(d.get<double>());
            }
            sp.bases = ParseNamedThetas(Req(j, "bases", ctx), "spec.base");
            if (sp.bases.size() != 2)
                throw GenError("spec: pilot2 requires exactly 2 bases (A3: base D, base S)");
            sp.bandsLadder = ReqBool(j, "bands_ladder", ctx);
        }
        else
        {
            known.insert({ "key_out", "deltas", "trace_bases", "bands_adjacent_pairs" });
            sp.keyOut = ReqStr(j, "key_out", ctx);
            const json& dl = Req(j, "deltas", ctx);
            if (!dl.is_array() || dl.empty())
                throw GenError("spec: deltas must be a non-empty array");
            for (const json& d : dl)
            {
                if (!d.is_number() || d.get<double>() <= 0.0 || d.get<double>() >= 0.5)
                    throw GenError("spec: each delta must be a fraction in (0, 0.5)");
                sp.deltas.push_back(d.get<double>());
            }
            sp.traceBases = ReqInt(j, "trace_bases", ctx);
            sp.bandsAdjacentPairs = ReqInt(j, "bands_adjacent_pairs", ctx);
            if (sp.traceBases < 1 || sp.bandsAdjacentPairs < 0)
                throw GenError("spec: trace_bases must be >= 1, bands_adjacent_pairs >= 0");
        }

        for (auto it = j.begin(); it != j.end(); ++it)
            if (!known.count(it.key()))
                throw GenError("spec: unknown field '" + it.key() + "' (typo?)");
        return sp;
    }

    json CameraJson(const Spec& sp)
    {
        if (sp.scene == "atrium")
        {
            for (const auto& c : kAtriumCams)
                if (sp.camera == c.name)
                    return json{
                        { "pos",   { c.pos[0], c.pos[1], c.pos[2] } },
                        { "dir",   { c.dir[0], c.dir[1], c.dir[2] } },
                        { "right", { c.right[0], c.right[1], c.right[2] } },
                        { "up",    { c.up[0], c.up[1], c.up[2] } },
                        { "tan_half_fovy", kTanHalfFovY } };
            throw GenError("CameraJson: unknown atrium camera");
        }
        return json{
            { "pos",   { kCamPos[0], kCamPos[1], kCamPos[2] } },
            { "dir",   { kCamDir[0], kCamDir[1], kCamDir[2] } },
            { "right", { kCamRight[0], kCamRight[1], kCamRight[2] } },
            { "up",    { kCamUp[0], kCamUp[1], kCamUp[2] } },
            { "tan_half_fovy", kTanHalfFovY } };
    }

    json TraceJob(const Spec& sp, const std::string& id, std::uint32_t seed,
        double bands, double fill, const std::map<std::string, double>& postAccum,
        const std::vector<const char*>& outputs)
    {
        json knobs;
        for (const char* pid : kPinned) knobs[pid] = Q((double)Info(pid).defaultVal);
        for (const char* pid : kLivePostAccum) knobs[pid] = Q(postAccum.at(pid));
        knobs[kBandsId] = Q(bands);
        knobs[kFillId] = Q(fill);

        json t;
        t["id"] = id;
        t["type"] = "trace";
        t["scene"] = sp.scene;
        t["resolution"] = { sp.resW, sp.resH };
        t["render_scale"] = 1.0;
        t["spp_per_frame"] = sp.sppPerFrame;
        t["dispatch_count"] = sp.dispatchCount;
        t["seed"] = seed;
        t["max_bounces"] = 1;
        t["rr_min_bounces"] = 3;
        t["use_nee"] = true;
        t["use_mis"] = true;
        t["exposure_ev"] = 0.0;
        t["env"] = { { "uniform", true }, { "const", 0.0 } };
        t["denoiser"] = "none";
        t["view"] = "accumulated";
        t["camera"] = CameraJson(sp);
        t["knobs"] = knobs;
        t["outputs"] = outputs;
        return t;
    }

    json GradeJob(const std::string& id, const std::string& parentId,
        const std::map<std::string, double>& postAccum)
    {
        json knobs;
        for (const char* pid : kLivePostAccum) knobs[pid] = Q(postAccum.at(pid));
        knobs["edge_policy"] = Q((double)Info("edge_policy").defaultVal);

        json g;
        g["id"] = id;
        g["type"] = "grade";
        g["parent_trace_id"] = parentId;
        g["denoiser"] = "none";
        g["exposure_ev"] = 0.0;
        g["knobs"] = knobs;
        g["outputs"] = { "ldr_png" };
        return g;
    }

    std::map<std::string, double> DefaultPostAccum()
    {
        std::map<std::string, double> pa;
        for (const char* pid : kLivePostAccum) pa[pid] = Q((double)Info(pid).defaultVal);
        return pa;
    }

    std::uint32_t DrawUniqueSeed(const Spec& sp, std::uint64_t idx,
        std::set<std::uint32_t>& used)
    {
        std::uint64_t s = StreamState(sp.masterSeed, "parent_seed", idx, 0);
        for (int tries = 0; tries < 1000; ++tries)
        {
            const std::uint32_t cand = (std::uint32_t)SplitMix64(s);
            if (cand != 0 && used.insert(cand).second) return cand;
        }
        throw GenError("seed derivation: could not find a unique nonzero seed");
    }

    json ThetaJson(double bands, double fill, const std::map<std::string, double>& pa)
    {
        json th;
        for (const char* pid : kLivePostAccum) th[pid] = Q(pa.at(pid));
        th[kBandsId] = Q(bands);
        th[kFillId] = Q(fill);
        return th;
    }

    json IndexRecord(const Spec& sp, const std::string& jobId, const std::string& parentId,
        std::uint32_t seed, double bands, double fill,
        const std::map<std::string, double>& pa, const char* role, const char* controlName)
    {
        const double hue = Q(pa.at(kHueId));
        const double ang = hue * 6.283185307179586476925286766559;
        const int cls = (int)std::lround(bands);

        json r;
        r["png"] = sp.outputDir + "/" + jobId + ".png";
        r["job_id"] = jobId;
        r["parent_trace_id"] = parentId;
        r["seed"] = seed;
        r["role"] = role;
        if (controlName) r["control_name"] = controlName;
        r["theta"] = ThetaJson(bands, fill, pa);
        r["split_hue_axis_sincos"] = { std::sin(ang), std::cos(ang) };
        r["shading_bands_class"] = (cls < 2) ? 0 : cls;
        r["hue_identifiable"] =
            (Q(pa.at("split_shadow_strength")) >= sp.hueEpsilon) ||
            (Q(pa.at("split_highlight_strength")) >= sp.hueEpsilon);
        return r;
    }

    void WriteJsonFile(const fs::path& path, const json& j, const char* what)
    {
        std::ofstream f(path, std::ios::binary);
        f << j.dump(2) << "\n";
        if (!f) throw GenError(std::string("failed to write ") + what + ": " + path.string());
        std::printf("[GenManifest] wrote %s: %s\n", what, path.string().c_str());
    }

    void GenerateCorpus(const Spec& sp, const fs::path& specDir)
    {
        json jobs = json::array();
        json records = json::array();
        std::set<std::uint32_t> usedSeeds;
        int traceCount = 0, gradeCount = 0;

        if (sp.includeControls)
        {
            std::vector<std::pair<std::string, std::map<std::string, double>>> ctrls;
            {
                std::map<std::string, double> th = DefaultPostAccum();
                th[kBandsId] = Q((double)Info(kBandsId).defaultVal);
                th[kFillId] = Q((double)Info(kFillId).defaultVal);
                ctrls.emplace_back("defaults", std::move(th));
            }
            for (const auto& c : sp.controls) ctrls.push_back(c);

            std::map<std::pair<float, float>, std::string> parentByPair;
            for (const auto& [name, th] : ctrls)
            {
                const double bands = Q(th.at(kBandsId));
                const double fill = Q(th.at(kFillId));
                const std::pair<float, float> key((float)bands, (float)fill);
                auto it = parentByPair.find(key);
                if (it == parentByPair.end())
                {
                    const std::string pid = "ctrl_P" + std::to_string(parentByPair.size() + 1);
                    std::map<std::string, double> pa = DefaultPostAccum();
                    jobs.push_back(TraceJob(sp, pid, 0, bands, fill, pa,
                        { "accum_exr", "aovs", "ldr_png" }));
                    ++traceCount;
                    it = parentByPair.emplace(key, pid).first;
                }
                std::map<std::string, double> pa;
                for (const char* pid2 : kLivePostAccum) pa[pid2] = th.at(pid2);
                const std::string gid = "ctrl_" + name;
                jobs.push_back(GradeJob(gid, it->second, pa));
                ++gradeCount;
                records.push_back(IndexRecord(sp, gid, it->second, 0, bands, fill, pa,
                    "control", name.c_str()));
            }
        }

        std::uint64_t parentIdx = 0;
        for (std::size_t a = 0; a < sp.bandsClasses.size(); ++a)
        {
            for (int s = 0; s < sp.fillStrata; ++s, ++parentIdx)
            {
                const double bands = (double)sp.bandsClasses[a];
                const pt::KnobInfo& fi = Info(kFillId);
                const double u = Draw01(sp.masterSeed, "fill_jitter", parentIdx, 0);
                const double fill01 = ((double)s + u) / (double)sp.fillStrata;
                const double fill = Q((double)fi.minVal
                    + fill01 * ((double)fi.maxVal - (double)fi.minVal));
                const std::uint32_t seed = DrawUniqueSeed(sp, parentIdx, usedSeeds);

                char pidBuf[64];
                std::snprintf(pidBuf, sizeof(pidBuf), "p_b%d_f%02d", sp.bandsClasses[a], s);
                const std::string pid = pidBuf;

                std::map<std::string, double> paDef = DefaultPostAccum();
                jobs.push_back(TraceJob(sp, pid, seed, bands, fill, paDef,
                    { "accum_exr", "aovs", "ldr_png" }));
                ++traceCount;
                records.push_back(IndexRecord(sp, pid, pid, seed, bands, fill, paDef,
                    "parent", nullptr));

                for (int c = 0; c < sp.childrenPerParent; ++c)
                {
                    std::map<std::string, double> pa;
                    for (int d = 0; d < 7; ++d)
                    {
                        const pt::KnobInfo& ki = Info(kLivePostAccum[d]);
                        const double rot = Draw01(sp.masterSeed, "cp_rot", parentIdx, d);
                        double x = RadicalInverse((std::uint64_t)c + 1, kHaltonBases[d]) + rot;
                        x -= std::floor(x);
                        pa[kLivePostAccum[d]] = Q((double)ki.minVal
                            + x * ((double)ki.maxVal - (double)ki.minVal));
                    }
                    char cidBuf[80];
                    std::snprintf(cidBuf, sizeof(cidBuf), "%s_c%03d", pid.c_str(), c);
                    jobs.push_back(GradeJob(cidBuf, pid, pa));
                    ++gradeCount;
                    records.push_back(IndexRecord(sp, cidBuf, pid, seed, bands, fill, pa,
                        "child", nullptr));
                }
            }
        }

        json manifest;
        manifest["output_dir"] = sp.outputDir;
        manifest["jobs"] = jobs;
        WriteJsonFile(specDir / sp.manifestOut, manifest, "manifest");

        json index;
        index["generator"] = "HarnessApp --genmanifest (M5.1)";
        index["mode"] = "corpus";
        index["spec"] = sp.raw;
        index["records"] = records;
        WriteJsonFile(specDir / sp.indexOut, index, "dataset index");

        const double px = (double)sp.resW * (double)sp.resH;
        std::printf("[GenManifest] corpus: %d trace / %d grade jobs, %zu index records\n",
            traceCount, gradeCount, records.size());
        std::printf("[GenManifest] rough wall-clock at Iris-Xe throughput: %.0f s trace + %.0f s grade\n",
            traceCount * sp.dispatchCount * 0.0115 * (px / 640000.0),
            gradeCount * 0.20 * (px / 640000.0));
    }

    struct PilotBase
    {
        double bands = 0, fill = 0;
        std::uint32_t seed = 0;
        std::map<std::string, double> pa;
        std::string parentId;
    };

    void GeneratePilot(const Spec& sp, const fs::path& specDir)
    {
        json jobs = json::array();
        json pairsKey = json::array();
        std::set<std::uint32_t> usedSeeds;
        const std::vector<int> classes = DerivedBandsClasses();
        int traceCount = 0, gradeCount = 0, pairNo = 0;

        std::vector<PilotBase> bases((std::size_t)sp.traceBases);
        for (int b = 0; b < sp.traceBases; ++b)
        {
            PilotBase& pb = bases[(std::size_t)b];
            const std::size_t ci = (std::size_t)(Draw01(sp.masterSeed, "base_class", b, 0)
                * (double)classes.size());
            pb.bands = (double)classes[std::min(ci, classes.size() - 1)];
            const pt::KnobInfo& fi = Info(kFillId);
            pb.fill = Q((double)fi.minVal + Draw01(sp.masterSeed, "base_fill", b, 0)
                * ((double)fi.maxVal - (double)fi.minVal));
            for (int d = 0; d < 7; ++d)
            {
                const pt::KnobInfo& ki = Info(kLivePostAccum[d]);
                pb.pa[kLivePostAccum[d]] = Q((double)ki.minVal
                    + Draw01(sp.masterSeed, "base_pa", b, d)
                    * ((double)ki.maxVal - (double)ki.minVal));
            }
            pb.seed = DrawUniqueSeed(sp, 0x8000u + (std::uint64_t)b, usedSeeds);
            pb.parentId = "pilot_base" + std::to_string(b);
            jobs.push_back(TraceJob(sp, pb.parentId, pb.seed, pb.bands, pb.fill, pb.pa,
                { "accum_exr" }));
            ++traceCount;
        }

        auto pairName = [&pairNo]() {
            char b[32];
            std::snprintf(b, sizeof(b), "pair%02d", pairNo);
            return std::string(b);
        };

        for (int d = 0; d < 7; ++d)
        {
            const char* id = kLivePostAccum[d];
            const pt::KnobInfo& ki = Info(id);
            for (std::size_t di = 0; di < sp.deltas.size(); ++di, ++pairNo)
            {
                const PilotBase& pb = bases[(std::size_t)(pairNo % sp.traceBases)];
                const double base = pb.pa.at(id);
                const double range = (double)ki.maxVal - (double)ki.minVal;
                double sign = (Draw01(sp.masterSeed, "pa_sign", d, di) < 0.5) ? -1.0 : 1.0;
                double pert;
                if (ki.periodic)
                {
                    pert = Q(WrapUnit(base + sign * sp.deltas[di]));
                }
                else
                {
                    pert = base + sign * sp.deltas[di] * range;
                    if (pert > (double)ki.maxVal || pert < (double)ki.minVal)
                    {
                        sign = -sign;
                        pert = base + sign * sp.deltas[di] * range;
                    }
                    pert = Q(std::clamp(pert, (double)ki.minVal, (double)ki.maxVal));
                }
                std::map<std::string, double> paB = pb.pa;
                paB[id] = pert;

                const bool perturbIsB =
                    Draw01(sp.masterSeed, "side", (std::uint64_t)pairNo, 0) < 0.5;
                const std::string pn = pairName();
                const auto& paSideA = perturbIsB ? pb.pa : paB;
                const auto& paSideB = perturbIsB ? paB : pb.pa;
                jobs.push_back(GradeJob(pn + "_A", pb.parentId, paSideA));
                jobs.push_back(GradeJob(pn + "_B", pb.parentId, paSideB));
                gradeCount += 2;

                json k;
                k["pair"] = pn;
                k["knob"] = id;
                k["delta_frac"] = sp.deltas[di];
                k["perturbed_side"] = perturbIsB ? "B" : "A";
                k["kind"] = "grade";
                k["parent_trace_id"] = pb.parentId;
                k["seed"] = pb.seed;
                k["theta_A"] = ThetaJson(pb.bands, pb.fill, paSideA);
                k["theta_B"] = ThetaJson(pb.bands, pb.fill, paSideB);
                pairsKey.push_back(k);
            }
        }

        auto emitTracePair = [&](const char* knob, double deltaFrac,
            double bandsA, double fillA, double bandsB, double fillB,
            const PilotBase& pb)
        {
            const std::uint32_t seed = DrawUniqueSeed(sp,
                0xC000u + (std::uint64_t)pairNo, usedSeeds);
            const bool perturbIsB =
                Draw01(sp.masterSeed, "side", (std::uint64_t)pairNo, 1) < 0.5;
            const std::string pn = pairName();
            const double bA = perturbIsB ? bandsA : bandsB;
            const double fA = perturbIsB ? fillA : fillB;
            const double bB = perturbIsB ? bandsB : bandsA;
            const double fB = perturbIsB ? fillB : fillA;
            jobs.push_back(TraceJob(sp, pn + "_A", seed, bA, fA, pb.pa, { "ldr_png" }));
            jobs.push_back(TraceJob(sp, pn + "_B", seed, bB, fB, pb.pa, { "ldr_png" }));
            traceCount += 2;

            json k;
            k["pair"] = pn;
            k["knob"] = knob;
            k["delta_frac"] = deltaFrac;
            k["perturbed_side"] = perturbIsB ? "B" : "A";
            k["kind"] = "trace";
            k["parent_trace_id"] = nullptr;
            k["seed"] = seed;
            k["theta_A"] = ThetaJson(bA, fA, pb.pa);
            k["theta_B"] = ThetaJson(bB, fB, pb.pa);
            pairsKey.push_back(k);
            ++pairNo;
        };

        {
            const pt::KnobInfo& fi = Info(kFillId);
            const double range = (double)fi.maxVal - (double)fi.minVal;
            for (std::size_t di = 0; di < sp.deltas.size(); ++di)
            {
                const PilotBase& pb = bases[(std::size_t)((int)di % sp.traceBases)];
                double sign = (Draw01(sp.masterSeed, "fill_sign", di, 0) < 0.5) ? -1.0 : 1.0;
                double pert = pb.fill + sign * sp.deltas[di] * range;
                if (pert > (double)fi.maxVal || pert < (double)fi.minVal)
                {
                    sign = -sign;
                    pert = pb.fill + sign * sp.deltas[di] * range;
                }
                pert = Q(std::clamp(pert, (double)fi.minVal, (double)fi.maxVal));
                emitTracePair(kFillId, sp.deltas[di],
                    pb.bands, pb.fill, pb.bands, pert, pb);
            }
        }
        for (int bp = 0; bp < sp.bandsAdjacentPairs; ++bp)
        {
            const PilotBase& pb = bases[(std::size_t)(bp % sp.traceBases)];
            const std::size_t i = (std::size_t)(Draw01(sp.masterSeed, "bands_pair", bp, 0)
                * (double)(classes.size() - 1));
            const std::size_t lo = std::min(i, classes.size() - 2);
            emitTracePair(kBandsId, 0.0,
                (double)classes[lo], pb.fill, (double)classes[lo + 1], pb.fill, pb);
        }

        json manifest;
        manifest["output_dir"] = sp.outputDir;
        manifest["jobs"] = jobs;
        WriteJsonFile(specDir / sp.manifestOut, manifest, "manifest");

        json key;
        key["generator"] = "HarnessApp --genmanifest (M5.1)";
        key["mode"] = "pilot";
        key["note"] = "UNBLINDING KEY - do not open while rating. Rate from the PNGs only; "
            "sidecar JSONs in the output dir also unblind.";
        key["spec"] = sp.raw;
        key["pairs"] = pairsKey;
        WriteJsonFile(specDir / sp.keyOut, key, "blind-rating key");

        std::printf("[GenManifest] pilot: %d pairs (%d trace / %d grade jobs)\n",
            pairNo, traceCount, gradeCount);
    }
    void GeneratePilot2(const Spec& sp, const fs::path& specDir)
    {
        json jobs = json::array();
        json pairsKey = json::array();
        std::set<std::uint32_t> usedSeeds;
        int traceCount = 0, gradeCount = 0, pairNo = 0;

        struct Base
        {
            std::string name;
            double bands = 0, fill = 0;
            std::map<std::string, double> pa;
            std::uint32_t seed = 0;
            std::string parentId;
        };
        std::vector<Base> bs;
        for (std::size_t i = 0; i < sp.bases.size(); ++i)
        {
            const auto& [name, th] = sp.bases[i];
            Base b;
            b.name = name;
            b.bands = Q(th.at(kBandsId));
            b.fill = Q(th.at(kFillId));
            for (const char* id : kLivePostAccum) b.pa[id] = Q(th.at(id));
            b.seed = DrawUniqueSeed(sp, 0xA000u + i, usedSeeds);
            b.parentId = "p2_base_" + name;
            jobs.push_back(TraceJob(sp, b.parentId, b.seed, b.bands, b.fill, b.pa,
                { "accum_exr" }));
            ++traceCount;
            bs.push_back(std::move(b));
        }

        auto pairName = [&pairNo]() {
            char b[32];
            std::snprintf(b, sizeof(b), "pair%02d", pairNo);
            return std::string(b);
        };
        auto perturb = [](const pt::KnobInfo& ki, double base, double dfrac, const char*& dirOut)
        {
            if (ki.periodic) { dirOut = "+"; return Q(WrapUnit(base + dfrac)); }
            const double mn = (double)ki.minVal, mx = (double)ki.maxVal;
            const double sign = ((mn + mx) * 0.5 - base >= 0.0) ? 1.0 : -1.0;
            dirOut = (sign > 0.0) ? "+" : "-";
            return Q(std::clamp(base + sign * dfrac * (mx - mn), mn, mx));
        };
        auto keyEntry = [&](const std::string& pn, const char* knob, double dfrac,
            const Base& b, bool perturbIsB, const char* kind, const char* dir,
            std::uint32_t seed, const json& thA, const json& thB)
        {
            json k;
            k["pair"] = pn;
            k["knob"] = knob;
            k["delta_frac"] = dfrac;
            k["base"] = b.name;
            k["direction"] = dir;
            k["perturbed_side"] = perturbIsB ? "B" : "A";
            k["kind"] = kind;
            k["parent_trace_id"] = (std::strcmp(kind, "grade") == 0) ? json(b.parentId) : json(nullptr);
            k["seed"] = seed;
            k["theta_A"] = thA;
            k["theta_B"] = thB;
            pairsKey.push_back(k);
        };

        for (int d = 0; d < 7; ++d)
        {
            const char* id = kLivePostAccum[d];
            const pt::KnobInfo& ki = Info(id);
            for (std::size_t bi = 0; bi < bs.size(); ++bi)
            {
                for (std::size_t di = 0; di < sp.deltas.size(); ++di, ++pairNo)
                {
                    const Base& b = bs[bi];
                    const char* dir = "+";
                    const double pert = perturb(ki, b.pa.at(id), sp.deltas[di], dir);
                    std::map<std::string, double> paB = b.pa;
                    paB[id] = pert;

                    const bool perturbIsB =
                        Draw01(sp.masterSeed, "p2_side", (std::uint64_t)pairNo, 0) < 0.5;
                    const std::string pn = pairName();
                    const auto& sideA = perturbIsB ? b.pa : paB;
                    const auto& sideB = perturbIsB ? paB : b.pa;
                    jobs.push_back(GradeJob(pn + "_A", b.parentId, sideA));
                    jobs.push_back(GradeJob(pn + "_B", b.parentId, sideB));
                    gradeCount += 2;
                    keyEntry(pn, id, sp.deltas[di], b, perturbIsB, "grade", dir, b.seed,
                        ThetaJson(b.bands, b.fill, sideA), ThetaJson(b.bands, b.fill, sideB));
                }
            }
        }

        auto emitTracePair = [&](const char* knob, double dfrac, const Base& b,
            double bandsP, double fillP, const char* dir)
        {
            const std::uint32_t seed = DrawUniqueSeed(sp,
                0xB000u + (std::uint64_t)pairNo, usedSeeds);
            const bool perturbIsB =
                Draw01(sp.masterSeed, "p2_side", (std::uint64_t)pairNo, 1) < 0.5;
            const std::string pn = pairName();
            const double bA = perturbIsB ? b.bands : bandsP;
            const double fA = perturbIsB ? b.fill : fillP;
            const double bB = perturbIsB ? bandsP : b.bands;
            const double fB = perturbIsB ? fillP : b.fill;
            jobs.push_back(TraceJob(sp, pn + "_A", seed, bA, fA, b.pa, { "ldr_png" }));
            jobs.push_back(TraceJob(sp, pn + "_B", seed, bB, fB, b.pa, { "ldr_png" }));
            traceCount += 2;
            keyEntry(pn, knob, dfrac, b, perturbIsB, "trace", dir, seed,
                ThetaJson(bA, fA, b.pa), ThetaJson(bB, fB, b.pa));
            ++pairNo;
        };

        {
            const pt::KnobInfo& fi = Info(kFillId);
            for (std::size_t bi = 0; bi < bs.size(); ++bi)
                for (std::size_t di = 0; di < sp.deltas.size(); ++di)
                {
                    const char* dir = "+";
                    const double pert = perturb(fi, bs[bi].fill, sp.deltas[di], dir);
                    emitTracePair(kFillId, sp.deltas[di], bs[bi], bs[bi].bands, pert, dir);
                }
        }
        if (sp.bandsLadder)
        {
            const std::vector<int> classes = DerivedBandsClasses();
            const Base& b = bs[1];
            for (std::size_t i = 0; i + 1 < classes.size(); ++i)
            {
                Base stepBase = b;
                stepBase.bands = (double)classes[i];
                emitTracePair(kBandsId, 0.0, stepBase,
                    (double)classes[i + 1], b.fill, "+");
            }
        }

        json manifest;
        manifest["output_dir"] = sp.outputDir;
        manifest["jobs"] = jobs;
        WriteJsonFile(specDir / sp.manifestOut, manifest, "manifest");

        json key;
        key["generator"] = "HarnessApp --genmanifest (M5.1 + A3 pilot2)";
        key["mode"] = "pilot2";
        key["note"] = "UNBLINDING KEY - do not open while rating. Rate from the PNGs only; "
            "sidecar JSONs in the output dir also unblind.";
        key["spec"] = sp.raw;
        key["pairs"] = pairsKey;
        WriteJsonFile(specDir / sp.keyOut, key, "blind-rating key");

        std::printf("[GenManifest] pilot2: %d pairs (%d trace / %d grade jobs)\n",
            pairNo, traceCount, gradeCount);
    }
}

int RunGenManifest(const std::string& specPath)
{
    try
    {
        std::ifstream f(specPath, std::ios::binary);
        if (!f) throw GenError("cannot open spec: " + specPath);
        json j;
        try { j = json::parse(f); }
        catch (const std::exception& e)
        {
            throw GenError(std::string("spec JSON parse error: ") + e.what());
        }

        LoadAndCrossCheckRegistry();
        const Spec sp = ParseSpec(j);
        const fs::path specDir = fs::absolute(fs::path(specPath)).parent_path();

        if (sp.mode == "corpus")      GenerateCorpus(sp, specDir);
        else if (sp.mode == "pilot2") GeneratePilot2(sp, specDir);
        else                          GeneratePilot(sp, specDir);
        return 0;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "[GenManifest] HARD ERROR: %s\n", e.what());
        return 7;
    }
}
