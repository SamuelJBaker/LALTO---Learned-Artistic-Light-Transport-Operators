// Compute-shader path tracer: integrator, operator registry and the post-accumulation grade. The shaders are the embedded strings.

#include "PathTracerGL.h"

#include <glad/glad.h>
#include <imgui/imgui.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include <cmath>
#include <map>
#include <utility>

namespace
{
    struct GLProgram
    {
        GLuint id = 0;
        void destroy() { if (id) glDeleteProgram(id); id = 0; }
    };

    static GLuint CompileCompute(const char* src, const char* label)
    {
        GLuint sh = glCreateShader(GL_COMPUTE_SHADER);
        glShaderSource(sh, 1, &src, nullptr);
        glCompileShader(sh);

        GLint ok = 0;
        glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        if (!ok)
        {
            GLint len = 0;
            glGetShaderiv(sh, GL_INFO_LOG_LENGTH, &len);
            std::vector<char> log(len > 1 ? len : 1);
            glGetShaderInfoLog(sh, (GLsizei)log.size(), nullptr, log.data());
            std::fprintf(stderr, "[PathTracerGL] Compute compile failed (%s):\n%s\n", label, log.data());
        }
        return sh;
    }

    static GLuint LinkProgram(GLuint cs, const char* label)
    {
        GLuint prog = glCreateProgram();
        glAttachShader(prog, cs);
        glLinkProgram(prog);

        GLint ok = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok)
        {
            GLint len = 0;
            glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
            std::vector<char> log(len > 1 ? len : 1);
            glGetProgramInfoLog(prog, (GLsizei)log.size(), nullptr, log.data());
            std::fprintf(stderr, "[PathTracerGL] Program link failed (%s):\n%s\n", label, log.data());
        }

        glDetachShader(prog, cs);
        return prog;
    }

    static GLProgram MakeComputeProgram(const char* src, const char* label)
    {
        GLProgram p{};
        GLuint cs = CompileCompute(src, label);
        p.id = LinkProgram(cs, label);
        glDeleteShader(cs);
        return p;
    }

    static const char* GLErrorName(GLenum e)
    {
        switch (e)
        {
        case GL_NO_ERROR: return "GL_NO_ERROR";
        case GL_INVALID_ENUM: return "GL_INVALID_ENUM";
        case GL_INVALID_VALUE: return "GL_INVALID_VALUE";
        case GL_INVALID_OPERATION: return "GL_INVALID_OPERATION";
        case GL_INVALID_FRAMEBUFFER_OPERATION: return "GL_INVALID_FRAMEBUFFER_OPERATION";
        case GL_OUT_OF_MEMORY: return "GL_OUT_OF_MEMORY";
        default: return "GL_UNKNOWN_ERROR";
        }
    }

    static bool DrainGLErrors(const char* where)
    {
        bool had = false;
        for (int i = 0; i < 16; ++i)
        {
            GLenum e = glGetError();
            if (e == GL_NO_ERROR) break;
            had = true;
            std::fprintf(stderr, "[PT][GL] %s: %s (0x%04X)\n", where, GLErrorName(e), (unsigned)e);
        }
        return had;
    }

    static bool IsTexValid(GLuint tex)
    {
        return tex != 0 && glIsTexture(tex) == GL_TRUE;
    }

    static bool IsTexLevelDefined2D(GLuint tex)
    {
        if (!IsTexValid(tex)) return false;

        GLint w = 0, h = 0;
        if (GLAD_GL_VERSION_4_5)
        {
            glGetTextureLevelParameteriv(tex, 0, GL_TEXTURE_WIDTH, &w);
            glGetTextureLevelParameteriv(tex, 0, GL_TEXTURE_HEIGHT, &h);
        }
        else
        {
            glBindTexture(GL_TEXTURE_2D, tex);
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &w);
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &h);
            glBindTexture(GL_TEXTURE_2D, 0);
        }

        return (w > 0) && (h > 0);
    }

    static GLuint CreateTex2D(int w, int h, GLenum internalFmt, GLenum fmt, GLenum type, bool linearFilter, const char* debugName)
    {
        if (w < 1 || h < 1)
        {
            std::fprintf(stderr, "[PT][Res] CreateTex2D(%s) invalid size %dx%d (refusing)\n",
                debugName ? debugName : "unnamed", w, h);
            return 0;
        }
        DrainGLErrors("CreateTex2D(pre)");

        GLuint tex = 0;

        if (GLAD_GL_VERSION_4_5)
        {
            glCreateTextures(GL_TEXTURE_2D, 1, &tex);
            if (!IsTexValid(tex))
            {
                std::fprintf(stderr, "[PT][Res] glCreateTextures failed for %s\n", debugName ? debugName : "unnamed");
                DrainGLErrors("glCreateTextures");
                return 0;
            }

            glTextureStorage2D(tex, 1, internalFmt, w, h);
            glTextureParameteri(tex, GL_TEXTURE_BASE_LEVEL, 0);
            glTextureParameteri(tex, GL_TEXTURE_MAX_LEVEL, 0);
            glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER, linearFilter ? GL_LINEAR : GL_NEAREST);
            glTextureParameteri(tex, GL_TEXTURE_MAG_FILTER, linearFilter ? GL_LINEAR : GL_NEAREST);
            glTextureParameteri(tex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTextureParameteri(tex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glClearTexImage(tex, 0, fmt, type, nullptr);
        }
        else
        {
            glGenTextures(1, &tex);
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
            glTexStorage2D(GL_TEXTURE_2D, 1, internalFmt, w, h);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, linearFilter ? GL_LINEAR : GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, linearFilter ? GL_LINEAR : GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glClearTexImage(tex, 0, fmt, type, nullptr);
            glBindTexture(GL_TEXTURE_2D, 0);
        }

        if (DrainGLErrors(debugName ? debugName : "CreateTex2D(post)") || !IsTexLevelDefined2D(tex))
        {
            std::fprintf(stderr, "[PT][Res] Allocation failed for %s; deleting tex=%u\n",
                debugName ? debugName : "unnamed", (unsigned)tex);
            if (tex) glDeleteTextures(1, &tex);
            return 0;
        }

        std::fprintf(stderr, "[PT][Res] %s: tex=%u %dx%d internalFmt=0x%X\n",
            debugName ? debugName : "Tex2D", (unsigned)tex, w, h, (unsigned)internalFmt);

        return tex;
    }

    static void DestroyTex(GLuint& tex)
    {
        if (tex) glDeleteTextures(1, &tex);
        tex = 0;
    }

    static GLuint CreateSSBO(const void* data, std::size_t bytes, GLenum usage)
    {
        GLuint buf = 0;
        glGenBuffers(1, &buf);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, data, usage);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        return buf;
    }

    static void DestroySSBO(GLuint& buf)
    {
        if (buf) glDeleteBuffers(1, &buf);
        buf = 0;
    }

    static GLuint CreateUBO(std::size_t bytes, GLenum usage)
    {
        GLuint buf = 0;
        glGenBuffers(1, &buf);
        glBindBuffer(GL_UNIFORM_BUFFER, buf);
        glBufferData(GL_UNIFORM_BUFFER, (GLsizeiptr)bytes, nullptr, usage);
        glBindBuffer(GL_UNIFORM_BUFFER, 0);
        return buf;
    }

    static void UpdateUBO(GLuint buf, const void* data, std::size_t bytes)
    {
        glBindBuffer(GL_UNIFORM_BUFFER, buf);
        glBufferSubData(GL_UNIFORM_BUFFER, 0, (GLsizeiptr)bytes, data);
        glBindBuffer(GL_UNIFORM_BUFFER, 0);
    }

    struct GpuPassTimer
    {
        static constexpr int kFrames = 4;

        std::array<GLuint, kFrames> qBegin{};
        std::array<GLuint, kFrames> qEnd{};

        float lastMs = 0.0f;

        bool valid = false;
        bool warned = false;

        void init()
        {
            shutdown();
            if (GLAD_GL_VERSION_4_5)
            {
                glCreateQueries(GL_TIMESTAMP, kFrames, qBegin.data());
                glCreateQueries(GL_TIMESTAMP, kFrames, qEnd.data());
            }
            else
            {
                glGenQueries(kFrames, qBegin.data());
                glGenQueries(kFrames, qEnd.data());
            }

            valid = true;
            for (int i = 0; i < kFrames; ++i)
            {
                if (qBegin[i] == 0 || qEnd[i] == 0 ||
                    glIsQuery(qBegin[i]) == GL_FALSE ||
                    glIsQuery(qEnd[i]) == GL_FALSE)
                {
                    valid = false;
                    break;
                }
            }

            if (!valid && !warned)
            {
                std::fprintf(stderr, "[PathTracerGL] GPU timer queries invalid; disabling PT per-pass timings.\n");
                warned = true;
            }
        }

        void shutdown()
        {
            if (qBegin[0] || qEnd[0])
            {
                glDeleteQueries(kFrames, qBegin.data());
                glDeleteQueries(kFrames, qEnd.data());
            }
            qBegin.fill(0);
            qEnd.fill(0);
            valid = false;
        }

        void begin(int frameIndex)
        {
            if (!valid) return;

            const GLuint q = qBegin[frameIndex % kFrames];
            if (q == 0 || glIsQuery(q) == GL_FALSE)
            {
                valid = false;
                if (!warned)
                {
                    std::fprintf(stderr, "[PathTracerGL] Timer query became invalid; disabling PT per-pass timings.\n");
                    warned = true;
                }
                return;
            }

            glQueryCounter(q, GL_TIMESTAMP);
        }

        void end(int frameIndex)
        {
            if (!valid) return;

            const GLuint q = qEnd[frameIndex % kFrames];
            if (q == 0 || glIsQuery(q) == GL_FALSE)
            {
                valid = false;
                if (!warned)
                {
                    std::fprintf(stderr, "[PathTracerGL] Timer query became invalid; disabling PT per-pass timings.\n");
                    warned = true;
                }
                return;
            }

            glQueryCounter(q, GL_TIMESTAMP);
        }

        void resolve(int frameIndex)
        {
            if (!valid) return;

            const int idx = (frameIndex - 2 + kFrames * 1000) % kFrames;

            if (qBegin[idx] == 0 || qEnd[idx] == 0) return;

            GLuint available = 0;
            glGetQueryObjectuiv(qEnd[idx], GL_QUERY_RESULT_AVAILABLE, &available);
            if (!available) return;

            GLuint64 t0 = 0, t1 = 0;
            glGetQueryObjectui64v(qBegin[idx], GL_QUERY_RESULT, &t0);
            glGetQueryObjectui64v(qEnd[idx], GL_QUERY_RESULT, &t1);

            if (t1 > t0)
            {
                const double ns = double(t1 - t0);
                lastMs = float(ns / 1.0e6);
            }
        }
    };

    enum class DebugView : int
    {
        FinalTonemapped = 0,
        AccumHDR = 1,
        SampleHDR = 2,
        Albedo = 3,
        Normal = 4,
        Depth = 5,
        DenoisedHDR = 6
    };

    struct TriIsectGPU
    {
        float v0[4];
        float e1[4];
        float e2[4];
    };

    struct TriShadeGPU
    {
        float n0[4];
        float n1[4];
        float n2[4];

        float uv01[4];

        float uv2[4];
    };

    struct MaterialGPU
    {
        float baseColor[4];
        float emissiveRough[4];
        float metallicPad[4];

        int tex[4];
    };

    struct NodeGPU
    {
        float bmin[4];
        float bmax[4];
        std::uint32_t meta[4];
    };

    struct EmitterGPU
    {
        float v0[4];
        float v1[4];
        float v2[4];
        float emission[4];
        float normal[4];
    };

    struct AABB
    {
        float mn[3];
        float mx[3];
    };

    static AABB aabbEmpty()
    {
        AABB b{};
        b.mn[0] = b.mn[1] = b.mn[2] = std::numeric_limits<float>::infinity();
        b.mx[0] = b.mx[1] = b.mx[2] = -std::numeric_limits<float>::infinity();
        return b;
    }

    static void aabbGrow(AABB& b, const float p[3])
    {
        b.mn[0] = std::min(b.mn[0], p[0]); b.mn[1] = std::min(b.mn[1], p[1]); b.mn[2] = std::min(b.mn[2], p[2]);
        b.mx[0] = std::max(b.mx[0], p[0]); b.mx[1] = std::max(b.mx[1], p[1]); b.mx[2] = std::max(b.mx[2], p[2]);
    }

    static void aabbGrow(AABB& b, const AABB& o)
    {
        b.mn[0] = std::min(b.mn[0], o.mn[0]); b.mn[1] = std::min(b.mn[1], o.mn[1]); b.mn[2] = std::min(b.mn[2], o.mn[2]);
        b.mx[0] = std::max(b.mx[0], o.mx[0]); b.mx[1] = std::max(b.mx[1], o.mx[1]); b.mx[2] = std::max(b.mx[2], o.mx[2]);
    }

    static float aabbExtent(const AABB& b, int axis) { return b.mx[axis] - b.mn[axis]; }

    struct TriBounds
    {
        AABB bounds;
        float centroid[3];
    };

    struct BuildContext
    {
        std::vector<std::uint32_t>* triIndices = nullptr;
        std::vector<TriBounds> triInfo;
        std::vector<NodeGPU> nodes;

        static constexpr std::uint32_t kLeafMax = 8;
        static constexpr int kNumBins = 16;

        static float aabbArea(const AABB& b)
        {
            const float dx = b.mx[0] - b.mn[0];
            const float dy = b.mx[1] - b.mn[1];
            const float dz = b.mx[2] - b.mn[2];
            if (dx < 0.0f || dy < 0.0f || dz < 0.0f) return 0.0f;
            return 2.0f * (dx * dy + dy * dz + dz * dx);
        }

        AABB boundsForRange(std::uint32_t first, std::uint32_t count)
        {
            AABB b = aabbEmpty();
            for (std::uint32_t i = 0; i < count; ++i)
            {
                const std::uint32_t ti = (*triIndices)[first + i];
                aabbGrow(b, triInfo[ti].bounds);
            }
            return b;
        }

        AABB centroidBoundsForRange(std::uint32_t first, std::uint32_t count)
        {
            AABB b = aabbEmpty();
            for (std::uint32_t i = 0; i < count; ++i)
            {
                const std::uint32_t ti = (*triIndices)[first + i];
                aabbGrow(b, triInfo[ti].centroid);
            }
            return b;
        }

        void makeLeaf(std::uint32_t nodeIdx, std::uint32_t first, std::uint32_t count)
        {
            nodes[nodeIdx].meta[0] = 0;
            nodes[nodeIdx].meta[1] = 0;
            nodes[nodeIdx].meta[2] = first;
            nodes[nodeIdx].meta[3] = count;
        }

        std::uint32_t buildNode(std::uint32_t first, std::uint32_t count)
        {
            const std::uint32_t nodeIdx = (std::uint32_t)nodes.size();
            nodes.push_back(NodeGPU{});

            AABB b = boundsForRange(first, count);

            nodes[nodeIdx].bmin[0] = b.mn[0];
            nodes[nodeIdx].bmin[1] = b.mn[1];
            nodes[nodeIdx].bmin[2] = b.mn[2];
            nodes[nodeIdx].bmin[3] = 0.0f;

            nodes[nodeIdx].bmax[0] = b.mx[0];
            nodes[nodeIdx].bmax[1] = b.mx[1];
            nodes[nodeIdx].bmax[2] = b.mx[2];
            nodes[nodeIdx].bmax[3] = 0.0f;

            if (count <= 2)
            {
                makeLeaf(nodeIdx, first, count);
                return nodeIdx;
            }

            AABB cb = centroidBoundsForRange(first, count);
            auto& idx = *triIndices;

            int   bestAxis = -1;
            int   bestSplit = -1;
            float bestCost = std::numeric_limits<float>::infinity();
            float bestScale = 0.0f, bestMin = 0.0f;

            for (int axis = 0; axis < 3; ++axis)
            {
                const float ext = aabbExtent(cb, axis);
                if (ext <= 1e-8f) continue;
                const float scale = (float)kNumBins / ext;
                const float cmin = cb.mn[axis];

                AABB binB[kNumBins];
                std::uint32_t binC[kNumBins] = {};
                for (int i = 0; i < kNumBins; ++i) binB[i] = aabbEmpty();

                for (std::uint32_t i = 0; i < count; ++i)
                {
                    const TriBounds& tb = triInfo[idx[first + i]];
                    int bi = (int)((tb.centroid[axis] - cmin) * scale);
                    bi = std::clamp(bi, 0, kNumBins - 1);
                    aabbGrow(binB[bi], tb.bounds);
                    ++binC[bi];
                }

                float rArea[kNumBins];
                std::uint32_t rCount[kNumBins];
                AABB acc = aabbEmpty();
                std::uint32_t cnt = 0;
                for (int s = kNumBins - 1; s >= 1; --s)
                {
                    aabbGrow(acc, binB[s]);
                    cnt += binC[s];
                    rArea[s] = aabbArea(acc);
                    rCount[s] = cnt;
                }

                acc = aabbEmpty();
                cnt = 0;
                for (int s = 1; s < kNumBins; ++s)
                {
                    aabbGrow(acc, binB[s - 1]);
                    cnt += binC[s - 1];
                    if (cnt == 0 || rCount[s] == 0) continue;
                    const float cost = aabbArea(acc) * (float)cnt + rArea[s] * (float)rCount[s];
                    if (cost < bestCost)
                    {
                        bestCost = cost; bestAxis = axis; bestSplit = s;
                        bestScale = scale; bestMin = cmin;
                    }
                }
            }

            const float parentArea = aabbArea(b);
            const bool splitWins = (bestAxis >= 0) && (parentArea > 1e-12f) &&
                                   (1.0f + bestCost / parentArea < (float)count);
            if (count <= kLeafMax && !splitWins)
            {
                makeLeaf(nodeIdx, first, count);
                return nodeIdx;
            }

            std::uint32_t mid = first;
            if (bestAxis >= 0)
            {
                auto it = std::partition(idx.begin() + first, idx.begin() + first + count,
                    [&](std::uint32_t t)
                    {
                        int bi = (int)((triInfo[t].centroid[bestAxis] - bestMin) * bestScale);
                        bi = std::clamp(bi, 0, kNumBins - 1);
                        return bi < bestSplit;
                    });
                mid = (std::uint32_t)(it - idx.begin());
            }

            if (mid == first || mid == first + count)
            {
                int axis = 0;
                const float ex = aabbExtent(cb, 0), ey = aabbExtent(cb, 1), ez = aabbExtent(cb, 2);
                if (ey > ex && ey >= ez) axis = 1;
                else if (ez > ex && ez >= ey) axis = 2;

                mid = first + count / 2;
                std::nth_element(idx.begin() + first, idx.begin() + mid, idx.begin() + first + count,
                    [&](std::uint32_t a, std::uint32_t c)
                    {
                        return triInfo[a].centroid[axis] < triInfo[c].centroid[axis];
                    });
            }

            const std::uint32_t left = buildNode(first, mid - first);
            const std::uint32_t right = buildNode(mid, first + count - mid);

            nodes[nodeIdx].meta[0] = left;
            nodes[nodeIdx].meta[1] = right;
            nodes[nodeIdx].meta[2] = 0;
            nodes[nodeIdx].meta[3] = 0;
            return nodeIdx;
        }
    };

    static constexpr int kBaseColorSamplerBinding = 0;
    static constexpr int kMaxBaseColorLayers = 256;
    static constexpr int kMaxBaseColorDim = 2048;

    struct ClearLocs   { GLint uRes = -1; };
    struct TraceLocs
    {
        GLint uRes = -1, uSampleBase = -1, uSpp = -1, uMaxBounces = -1, uRRMinBounces = -1;
        GLint uUniformEnv = -1, uEnvConst = -1;
        GLint uUseNEE = -1, uUseMIS = -1, uEmitterCount = -1, uTotalEmitArea = -1;
        GLint uCamPos = -1, uCamDir = -1, uCamRight = -1, uCamUp = -1;
        GLint uTanHalfFovY = -1, uAspect = -1;
        GLint uUseMeshScene = -1, uFrameCount = -1;
    };
    struct AtrousLocs  { GLint uRes = -1, uStep = -1, uSigmaZ = -1, uSigmaN = -1; };
    struct TonemapLocs { GLint uOutRes = -1, uInRes = -1, uViewMode = -1, uExposureEV = -1, uForceTestPattern = -1; };
    struct CopyTexLocs { GLint uDstSize = -1, uLayer = -1, uEncodeSRGB = -1; };

    struct State
    {
        bool inited = false;
        bool paused = false;
        bool stepOnce = false;

        pt::Settings settings{};
        pt::Stats stats{};

        int viewportW = 0;
        int viewportH = 0;
        int internalW = 0;
        int internalH = 0;

        int maxCombinedTextureUnits = 0;
        int maxBaseColorLayers = kMaxBaseColorLayers;
        std::vector<GLuint> baseColorSamplers;

        GLuint texBaseColorArray = 0;
        GLuint texBaseColorArrayView = 0;
        int baseColorLayers = 0;

        std::uint64_t sppAccum = 0;
        std::uint32_t frameIndex = 0;
        std::uint32_t framesAccum = 0;

        bool forceTestPattern = false;
        int debugGLFrames = 0;

        bool internalResValid = false;
        bool outputResValid = false;

        GLuint texSampleHDR = 0;
        GLuint texAccumHDR = 0;

        GLuint texAlbedo = 0;
        GLuint texNormal = 0;
        GLuint texDepth = 0;
        GLuint texRoughMetal = 0;

        GLuint texDenoiseA = 0;
        GLuint texDenoiseB = 0;
        GLuint texOutputLDR = 0;

        GLuint ssboNodes = 0;
        GLuint ssboTrisIsect = 0;
        GLuint ssboTrisShade = 0;
        GLuint ssboMats = 0;
        GLuint ssboEmitters = 0;
        bool hasScene = false;
        std::uint32_t sceneTriCount = 0;
        std::uint32_t sceneNodeCount = 0;
        std::uint32_t sceneMatCount = 0;
        std::uint32_t emitterCount = 0;
        float totalEmitArea = 0.0f;

        bool camOverride = false;
        float camPos[3]{};
        float camDir[3]{};
        float camRight[3]{};
        float camUp[3]{};
        float camTanHalfFovY = 1.0f;

        GLProgram progClear{};
        GLProgram progTrace{};
        GLProgram progAtrous{};
        GLProgram progTonemap{};
        GLProgram progCopyTex{};

        ClearLocs   locClear{};
        TraceLocs   locTrace{};
        AtrousLocs  locAtrous{};
        TonemapLocs locTonemap{};
        CopyTexLocs locCopyTex{};

        GpuPassTimer tTrace{};
        GpuPassTimer tDenoise{};
        GpuPassTimer tTonemap{};
    };

    static State g;

    enum class KnobType    { Scalar, Color, Enum };
    enum class KnobStage   { PostAccum, InTrace };
    enum class ColorSpace  { sRGB, Linear, HSV };
    enum class KnobProgram { Trace, Tonemap, Atrous };
    enum class KnobCategory { Artistic, Quality };

    struct Knob
    {
        std::string id;
        std::string label;
        KnobType    type = KnobType::Scalar;
        KnobStage   stage = KnobStage::PostAccum;
        KnobProgram program = KnobProgram::Tonemap;
        std::string uniformName;
        std::string tooltip;
        KnobCategory category = KnobCategory::Artistic;
        bool periodic = false;

        float minVal = 0.0f, maxVal = 1.0f, defaultVal = 0.0f;
        std::vector<std::string> enumOptions;
        ColorSpace colorSpace = ColorSpace::sRGB;

        float scalar = 0.0f;
        int   enumIndex = 0;
        float color[4] = { 1.0f, 1.0f, 1.0f, 1.0f };

        GLint loc = -1;
    };

    static std::vector<Knob> g_knobs;

    static const char* ProgramName(KnobProgram p)
    {
        switch (p)
        {
        case KnobProgram::Trace:   return "Trace";
        case KnobProgram::Tonemap: return "Tonemap";
        case KnobProgram::Atrous:  return "Atrous";
        }
        return "?";
    }

    static GLuint ProgramFor(KnobProgram p)
    {
        switch (p)
        {
        case KnobProgram::Trace:   return g.progTrace.id;
        case KnobProgram::Tonemap: return g.progTonemap.id;
        case KnobProgram::Atrous:  return g.progAtrous.id;
        }
        return 0;
    }

    static Knob KScalar(const char* id, const char* label, KnobStage stage, KnobProgram prog,
        const char* uniform, float mn, float mx, float def,
        const char* tooltip = "", KnobCategory cat = KnobCategory::Artistic, bool periodic = false)
    {
        Knob k; k.id = id; k.label = label; k.type = KnobType::Scalar; k.stage = stage;
        k.program = prog; k.uniformName = uniform; k.minVal = mn; k.maxVal = mx;
        k.defaultVal = def; k.scalar = def;
        k.tooltip = tooltip; k.category = cat; k.periodic = periodic; return k;
    }
    static Knob KEnum(const char* id, const char* label, KnobStage stage, KnobProgram prog,
        const char* uniform, std::vector<std::string> opts, int def)
    {
        Knob k; k.id = id; k.label = label; k.type = KnobType::Enum; k.stage = stage;
        k.program = prog; k.uniformName = uniform; k.enumOptions = std::move(opts);
        k.enumIndex = def; k.defaultVal = (float)def; return k;
    }
    static Knob KColor(const char* id, const char* label, KnobStage stage, KnobProgram prog,
        const char* uniform, ColorSpace cs, float r, float gg, float b)
    {
        Knob k; k.id = id; k.label = label; k.type = KnobType::Color; k.stage = stage;
        k.program = prog; k.uniformName = uniform; k.colorSpace = cs;
        k.color[0] = r; k.color[1] = gg; k.color[2] = b; k.color[3] = 1.0f; return k;
    }

    static void BuildKnobRegistry()
    {
        g_knobs.clear();
        g_knobs.push_back(KScalar("value_remap",             "Value Remap",             KnobStage::PostAccum, KnobProgram::Tonemap, "uValueRemap",          0.20f, 3.0f, 1.0f));
        g_knobs.push_back(KScalar("indirect_suppression",    "Indirect Suppression",    KnobStage::InTrace,   KnobProgram::Trace,   "uIndirectSuppression", 0.00f, 1.0f, 0.0f));
        g_knobs.push_back(KScalar("shadow_crush",            "Shadow Crush <-> Lift",   KnobStage::PostAccum, KnobProgram::Tonemap, "uShadowCrush",        -0.50f, 0.9f, 0.0f,
            "Positive crushes blacks toward 0; negative lifts them (chroma-preserving up to a capped ratio, neutral at the black limit). 0 = off."));
        g_knobs.push_back(KScalar("saturation_vs_luminance", "Saturation vs Luminance", KnobStage::PostAccum, KnobProgram::Tonemap, "uSaturation",          0.00f, 2.0f, 1.0f));
        g_knobs.push_back(KScalar("transport_fidelity",      "Transport Fidelity",      KnobStage::InTrace,   KnobProgram::Trace,   "uTransportFidelity",   0.00f, 1.0f, 1.0f, "", KnobCategory::Quality));
        g_knobs.push_back(KEnum  ("edge_policy",             "Edge Policy",             KnobStage::PostAccum, KnobProgram::Atrous,  "uEdgePolicy",          { "None", "Normal", "Normal+Depth" }, 2));
        g_knobs.push_back(KScalar("warmth",                   "Warmth",                   KnobStage::PostAccum, KnobProgram::Tonemap, "uWarmth",                -1.0f, 1.0f, 0.0f,
            "Warm(+) / cool(-) tint toward fixed endpoints; luminance-preserving. 0 = off."));
        g_knobs.push_back(KScalar("split_hue_axis",           "Split Hue Axis",           KnobStage::PostAccum, KnobProgram::Tonemap, "uSplitHueAxis",           0.0f, 1.0f, 0.060f,
            "Hue wheel angle [0,1), wraps: highlights tint toward it, shadows toward its complement (+0.5). Default 0.060 = orange highlights / teal shadows (T3 slate finding). Does nothing while both strengths are 0.", KnobCategory::Artistic, true));
        g_knobs.push_back(KScalar("split_shadow_strength",    "Split Shadow Strength",    KnobStage::PostAccum, KnobProgram::Tonemap, "uSplitShadowStrength",    0.0f, 1.0f, 0.0f,
            "Shadow tint strength toward the split hue's complement; luminance-preserving. 0 = off."));
        g_knobs.push_back(KScalar("split_highlight_strength", "Split Highlight Strength", KnobStage::PostAccum, KnobProgram::Tonemap, "uSplitHighlightStrength", 0.0f, 1.0f, 0.0f,
            "Highlight tint strength toward the split hue; luminance-preserving. 0 = off."));
        g_knobs.push_back(KScalar("shading_bands",            "Shading Bands",            KnobStage::InTrace,   KnobProgram::Trace,   "uShadingBands",           0.0f, 8.0f, 0.0f,
            "Quantizes the diffuse cosine response into round(n) bands. Active only when round(n) >= 2; 0/1 = off (note the discontinuity in parameter space at 1.5). Emission, albedo and ambient fill are never banded."));
        g_knobs.push_back(KScalar("ambient_fill",             "Ambient Fill",             KnobStage::InTrace,   KnobProgram::Trace,   "uAmbientFill",            0.0f, 1.0f, 0.0f,
            "Analytic unoccluded uniform ambient gathered at each diffuse hit (albedo * fill): lifts surfaces, never the background. 0 = off."));
    }

    static void ValidateKnobRegistry()
    {
        bool allOk = true;
        for (auto& k : g_knobs)
        {
            const GLuint prog = ProgramFor(k.program);
            k.loc = (prog != 0) ? glGetUniformLocation(prog, k.uniformName.c_str()) : -1;
            if (k.loc < 0)
            {
                allOk = false;
                std::fprintf(stderr,
                    "[PT][Knob] FATAL: knob '%s' binds uniform '%s' in program %s, but it did not "
                    "resolve to an active location (loc=%d). A knob must not silently no-op — fix "
                    "the binding or ensure the uniform is used in the shader.\n",
                    k.id.c_str(), k.uniformName.c_str(), ProgramName(k.program), (int)k.loc);
            }
            else
            {
                std::fprintf(stderr, "[PT][Knob] '%s' -> %s.%s (loc=%d, %s)\n",
                    k.id.c_str(), ProgramName(k.program), k.uniformName.c_str(), (int)k.loc,
                    (k.stage == KnobStage::InTrace) ? "InTrace/reset" : "PostAccum/no-reset");
            }
        }
        assert(allOk && "PathTracer knob registry: one or more uniform bindings unresolved (see stderr).");
        (void)allOk;
    }

    static float sRGBToLinearC(float c)
    {
        return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }

    static void ResolveKnobColorLinear(const Knob& k, float out[3])
    {
        float rgb[3] = { k.color[0], k.color[1], k.color[2] };
        if (k.colorSpace == ColorSpace::HSV)
            ImGui::ColorConvertHSVtoRGB(k.color[0], k.color[1], k.color[2], rgb[0], rgb[1], rgb[2]);

        if (k.colorSpace == ColorSpace::Linear)
        {
            out[0] = rgb[0]; out[1] = rgb[1]; out[2] = rgb[2];
        }
        else
        {
            out[0] = sRGBToLinearC(rgb[0]); out[1] = sRGBToLinearC(rgb[1]); out[2] = sRGBToLinearC(rgb[2]);
        }
    }

    static void UploadOneKnob(const Knob& k)
    {
        if (k.loc < 0) return;
        switch (k.type)
        {
        case KnobType::Scalar: glUniform1f(k.loc, k.scalar); break;
        case KnobType::Enum:   glUniform1i(k.loc, k.enumIndex); break;
        case KnobType::Color:
        {
            float c[3]; ResolveKnobColorLinear(k, c);
            glUniform3f(k.loc, c[0], c[1], c[2]);
            break;
        }
        }
    }

    static void UploadKnobUniforms(KnobProgram which)
    {
        for (const auto& k : g_knobs)
            if (k.program == which) UploadOneKnob(k);
    }

    static void OnKnobChanged(const Knob& k)
    {
        const GLuint prog = ProgramFor(k.program);
        if (prog != 0 && k.loc >= 0)
        {
            glUseProgram(prog);
            UploadOneKnob(k);
            glUseProgram(0);
        }
        if (k.stage == KnobStage::InTrace)
            pt::RequestReset();
    }

    static void DrawKnobWidget(Knob& k)
    {
        ImGui::PushID(k.id.c_str());
        bool changed = false;

        switch (k.type)
        {
        case KnobType::Scalar:
        {
            ImGui::SetNextItemWidth(160.0f);
            changed |= ImGui::SliderFloat("##slider", &k.scalar, k.minVal, k.maxVal, "%.3f");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(90.0f);
            changed |= ImGui::InputFloat("##exact", &k.scalar, 0.0f, 0.0f, "%.3f");
            if (k.periodic)
            {
                const float range = k.maxVal - k.minVal;
                if (range > 0.0f)
                {
                    float t = std::fmod(k.scalar - k.minVal, range);
                    if (t < 0.0f) t += range;
                    k.scalar = k.minVal + t;
                }
            }
            else
            {
                if (k.scalar < k.minVal) k.scalar = k.minVal;
                if (k.scalar > k.maxVal) k.scalar = k.maxVal;
            }
            ImGui::SameLine(); ImGui::TextUnformatted(k.label.c_str());
            if (!k.tooltip.empty() && ImGui::IsItemHovered())
                ImGui::SetTooltip("%s", k.tooltip.c_str());
            break;
        }
        case KnobType::Enum:
        {
            std::vector<const char*> opts; opts.reserve(k.enumOptions.size());
            for (const auto& s : k.enumOptions) opts.push_back(s.c_str());
            ImGui::SetNextItemWidth(160.0f);
            changed |= ImGui::Combo("##enum", &k.enumIndex, opts.data(), (int)opts.size());
            ImGui::SameLine(); ImGui::TextUnformatted(k.label.c_str());
            break;
        }
        case KnobType::Color:
        {
            ImGuiColorEditFlags flags = ImGuiColorEditFlags_Float;
            if (k.colorSpace == ColorSpace::HSV)
                flags |= ImGuiColorEditFlags_InputHSV | ImGuiColorEditFlags_DisplayHSV;
            changed |= ImGui::ColorEdit3(k.label.c_str(), k.color, flags);
            break;
        }
        }

        ImGui::SameLine();
        ImGui::TextDisabled("[%s]", (k.stage == KnobStage::InTrace) ? "InTrace" : "PostAccum");

        ImGui::PopID();

        if (changed) OnKnobChanged(k);
    }

    static void DrawKnobRegistryPanel()
    {
        if (!ImGui::CollapsingHeader("Artistic Knobs (registry)", ImGuiTreeNodeFlags_DefaultOpen))
            return;
        ImGui::TextDisabled("%d knobs, every widget generated from the registry by KnobType.",
            (int)g_knobs.size());
        ImGui::TextDisabled("-- Artistic --");
        for (auto& k : g_knobs)
            if (k.category == KnobCategory::Artistic) DrawKnobWidget(k);
        ImGui::TextDisabled("-- Quality --");
        for (auto& k : g_knobs)
            if (k.category == KnobCategory::Quality) DrawKnobWidget(k);
    }

    static const char* kClearCS = R"GLSL(
#version 460
layout(local_size_x=8, local_size_y=8) in;

layout(rgba32f, binding=0) uniform image2D gAccum;
layout(rgba32f, binding=1) uniform image2D gSample;
layout(rgba32f, binding=3) uniform image2D gDenoiseA;
layout(rgba32f, binding=4) uniform image2D gDenoiseB;

uniform ivec2 uRes;

void main()
{
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= uRes.x || p.y >= uRes.y) return;

    imageStore(gAccum, p, vec4(0));
    imageStore(gSample, p, vec4(0));
    imageStore(gDenoiseA, p, vec4(0));
    imageStore(gDenoiseB, p, vec4(0));
}
)GLSL";
    static const char* kTraceCS = R"GLSL(
#version 460
layout(local_size_x=8, local_size_y=8) in;

layout(rgba32f, binding=0) uniform image2D gSample;
layout(rgba16f, binding=1) uniform image2D gAlbedo;
layout(rg16f,  binding=2) uniform image2D gNormalOct;
layout(r32f,   binding=3) uniform image2D gDepth;
layout(rg16f,  binding=4) uniform image2D gRoughMetal;

uniform ivec2 uRes;
uniform uint  uSampleBase;
uniform int   uSpp;
uniform uint  uMaxBounces;
uniform uint  uRRMinBounces;
uniform int   uUniformEnv;
uniform float uEnvConst;

uniform float uIndirectSuppression;
uniform float uTransportFidelity;

uniform float uShadingBands;
uniform float uAmbientFill;

uniform uint uSeed;

uniform vec3  uCamPos;
uniform vec3  uCamDir;
uniform vec3  uCamRight;
uniform vec3  uCamUp;
uniform float uTanHalfFovY;
uniform float uAspect;

uniform int   uUseMeshScene;

struct NodeGPU { vec4 bmin; vec4 bmax; uvec4 meta; };
layout(std430, binding=10) readonly buffer Nodes     { NodeGPU nodes[]; };

struct TriIsectGPU { vec4 v0; vec4 e1; vec4 e2; };
layout(std430, binding=11) readonly buffer TrisI     { TriIsectGPU trisI[]; };

struct TriShadeGPU { vec4 n0; vec4 n1; vec4 n2; vec4 uv01; vec4 uv2; };
layout(std430, binding=12) readonly buffer TrisS     { TriShadeGPU trisS[]; };

struct MaterialGPU { vec4 baseColor; vec4 emissiveRough; vec4 metallicPad; ivec4 tex; };
layout(std430, binding=13) readonly buffer Mats      { MaterialGPU mats[]; };

struct EmitterGPU { vec4 v0; vec4 v1; vec4 v2; vec4 emission; vec4 normal; };
layout(std430, binding=14) readonly buffer Emitters  { EmitterGPU emitters[]; };

uniform int   uUseNEE;
uniform int   uUseMIS;
uniform int   uEmitterCount;
uniform float uTotalEmitArea;

layout(binding = 0) uniform sampler2DArray uBaseColorTex;

uint hash_u32(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

uint hash3(uvec3 v)
{
    return hash_u32(v.x ^ hash_u32(v.y ^ hash_u32(v.z)));
}

float rnd(inout uint state)
{
    state = 1664525U * state + 1013904223U;
    uint x = (state >> 8) | 0x3f800000U;
    return uintBitsToFloat(x) - 1.0;
}

vec2 octEncode(vec3 n)
{
    n /= (abs(n.x) + abs(n.y) + abs(n.z) + 1e-8);
    vec2 p = n.xy;
    if (n.z < 0.0) p = (1.0 - abs(p.yx)) * sign(p.xy);
    return p;
}

bool intersectAABB(vec3 ro, vec3 invDir, vec3 bmin, vec3 bmax, out float tminOut, out float tmaxOut)
{
    vec3 t0 = (bmin - ro) * invDir;
    vec3 t1 = (bmax - ro) * invDir;
    vec3 tmin = min(t0, t1);
    vec3 tmax = max(t0, t1);
    float tminV = max(max(tmin.x, tmin.y), tmin.z);
    float tmaxV = min(min(tmax.x, tmax.y), tmax.z);
    tminOut = tminV;
    tmaxOut = tmaxV;
    return tmaxV >= max(tminV, 0.0);
}

bool intersectTri(vec3 ro, vec3 rd, TriIsectGPU tri, out float t, out float u, out float v)
{
    vec3 v0 = tri.v0.xyz;
    vec3 e1 = tri.e1.xyz;
    vec3 e2 = tri.e2.xyz;

    vec3 pvec = cross(rd, e2);
    float det = dot(e1, pvec);
    if (abs(det) < 1e-8) return false;

    float invDet = 1.0 / det;

    vec3 tvec = ro - v0;
    u = dot(tvec, pvec) * invDet;
    if (u < 0.0 || u > 1.0) return false;

    vec3 qvec = cross(tvec, e1);
    v = dot(rd, qvec) * invDet;
    if (v < 0.0 || u + v > 1.0) return false;

    t = dot(e2, qvec) * invDet;
    return t > 0.001;
}

bool traceMesh(vec3 ro, vec3 rd, out float tBest, out uint triBest, out float bu, out float bv)
{
    tBest = 1e30;
    triBest = 0u;
    bu = 0.0;
    bv = 0.0;

    vec3 invDir = 1.0 / rd;

    NodeGPU root = nodes[0];
    float rt0, rt1;
    if (!intersectAABB(ro, invDir, root.bmin.xyz, root.bmax.xyz, rt0, rt1)) return false;

    uint stack[64];
    int sp = 0;
    uint ni = 0u;

    while (true)
    {
        NodeGPU n = nodes[ni];

        if (n.meta.w > 0u)
        {
            uint first = n.meta.z;
            uint count = n.meta.w;
            for (uint i = 0u; i < count; ++i)
            {
                TriIsectGPU tri = trisI[first + i];
                float t,u,v;
                if (intersectTri(ro, rd, tri, t, u, v) && t < tBest)
                {
                    tBest = t;
                    triBest = first + i;
                    bu = u;
                    bv = v;
                }
            }
            if (sp == 0) break;
            ni = stack[--sp];
            continue;
        }

        NodeGPU ln = nodes[n.meta.x];
        NodeGPU rn = nodes[n.meta.y];
        float lt0, lt1, rt0c, rt1c;
        bool hitL = intersectAABB(ro, invDir, ln.bmin.xyz, ln.bmax.xyz, lt0, lt1) && (lt0 <= tBest);
        bool hitR = intersectAABB(ro, invDir, rn.bmin.xyz, rn.bmax.xyz, rt0c, rt1c) && (rt0c <= tBest);

        if (hitL && hitR)
        {
            uint nearI = n.meta.x, farI = n.meta.y;
            if (rt0c < lt0) { nearI = n.meta.y; farI = n.meta.x; }
            if (sp < 64) stack[sp++] = farI;
            ni = nearI;
        }
        else if (hitL) ni = n.meta.x;
        else if (hitR) ni = n.meta.y;
        else
        {
            if (sp == 0) break;
            ni = stack[--sp];
        }
    }

    return tBest < 1e20;
}

bool occludedMesh(vec3 ro, vec3 rd, float tMax)
{
    vec3 invDir = 1.0 / rd;

    uint stack[64];
    int sp = 0;
    stack[sp++] = 0u;

    while (sp > 0)
    {
        uint ni = stack[--sp];
        NodeGPU n = nodes[ni];

        float tmin, tmax;
        if (!intersectAABB(ro, invDir, n.bmin.xyz, n.bmax.xyz, tmin, tmax)) continue;
        if (tmin > tMax) continue;

        if (n.meta.w > 0u)
        {
            uint first = n.meta.z;
            uint count = n.meta.w;
            for (uint i = 0u; i < count; ++i)
            {
                TriIsectGPU tri = trisI[first + i];
                float t,u,v;
                if (intersectTri(ro, rd, tri, t, u, v) && t < tMax)
                    return true;
            }
        }
        else
        {
            uint left = n.meta.x;
            uint right = n.meta.y;
            if (sp < 62) { stack[sp++] = left; stack[sp++] = right; }
        }
    }

    return false;
}

vec3 environmentSky(vec3 rd)
{
    if (uUniformEnv != 0) return vec3(uEnvConst);
    float t = 0.5 * (rd.y + 1.0);
    return mix(vec3(0.70, 0.80, 1.00), vec3(0.08, 0.08, 0.10), 1.0 - t);
}

const float PI = 3.14159265358979;

struct MaterialSample
{
    vec3  albedo;
    vec3  emission;
    float roughness;
    float metallic;
};

void buildONB(vec3 n, out vec3 t, out vec3 b)
{
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = vec3(c, s + n.y * n.y * a, -n.y);
}

vec3 cosineSampleHemisphere(vec3 n, float u1, float u2, out float pdf)
{
    float r   = sqrt(u1);
    float phi = 2.0 * PI * u2;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u1));

    vec3 t, b;
    buildONB(n, t, b);
    vec3 dir = normalize(x * t + y * b + z * n);
    pdf = z / PI;
    return dir;
}

vec3 bsdfSample(vec3 wo, vec3 n, MaterialSample m, vec2 u,
                out vec3 bsdfVal, out float pdf)
{
    vec3 wi = cosineSampleHemisphere(n, u.x, u.y, pdf);
    bsdfVal = m.albedo / PI;
    return wi;
}

vec3 bsdfEval(vec3 wo, vec3 wi, vec3 n, MaterialSample m)
{
    return (dot(wi, n) > 0.0) ? (m.albedo / PI) : vec3(0.0);
}

float bsdfPdf(vec3 wo, vec3 wi, vec3 n, MaterialSample m)
{
    float c = dot(wi, n);
    return (c > 0.0) ? (c / PI) : 0.0;
}

// The bottom band is zero so that q(c)/c stays bounded by n/(n-1) on the BSDF path; a
// quantizer with q(0+) > 0 would send that ratio to infinity at grazing angles.
float bandCos(float c, float n)
{
    return clamp(floor(c * n) / (n - 1.0), 0.0, 1.0);
}

// Power heuristic, beta = 2. Both pdfs must be in the same measure (solid angle here).
float powerHeuristic(float a, float b)
{
    float a2 = a * a;
    float b2 = b * b;
    float d  = a2 + b2;
    return (d > 0.0) ? (a2 / d) : 0.0;
}

bool sampleEmitter(vec3 shadePoint, float uPick, float u0, float u1,
                   out vec3 lightPoint, out vec3 emission, out vec3 lightNormal, out float pdfSA)
{
    lightPoint  = vec3(0.0);
    emission    = vec3(0.0);
    lightNormal = vec3(0.0, 1.0, 0.0);
    pdfSA       = 0.0;

    if (uEmitterCount <= 0 || uTotalEmitArea <= 0.0) return false;

    float scaledPick = uPick * float(uEmitterCount);
    int   pickIdx    = min(int(scaledPick), uEmitterCount - 1);
    float pickFrac   = scaledPick - float(pickIdx);

    EmitterGPU e = emitters[pickIdx];
    if (pickFrac >= e.v1.w) e = emitters[int(floatBitsToUint(e.v2.w))];

    vec3 a = e.v0.xyz;
    vec3 b = e.v1.xyz;
    vec3 c = e.v2.xyz;

    float su = sqrt(u0);
    float w0 = 1.0 - su;
    float w1 = u1 * su;
    lightPoint  = a * w0 + b * w1 + c * (1.0 - w0 - w1);
    lightNormal = e.normal.xyz;
    emission    = e.emission.xyz;

    vec3  d     = lightPoint - shadePoint;
    float dist2 = dot(d, d);
    if (dist2 <= 1e-12) return false;
    float dist  = sqrt(dist2);
    vec3  wi    = d / dist;
    float cosL  = abs(dot(lightNormal, -wi));
    if (cosL < 1e-6) return false;

    pdfSA = dist2 / (uTotalEmitArea * cosL);
    return true;
}
)GLSL"
R"GLSL(
uint lkPermute(uint x, uint seed)
{
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

uint nestedUniformScramble(uint x, uint seed)
{
    x = bitfieldReverse(x);
    x = lkPermute(x, seed);
    x = bitfieldReverse(x);
    return x;
}

uint sobolDim1(uint index)
{
    uint v = 1u << 31;
    uint r = 0u;
    while (index != 0u)
    {
        if ((index & 1u) != 0u) r ^= v;
        index >>= 1u;
        v ^= v >> 1u;
    }
    return r;
}

vec2 ld2(uint sampleIdx, uvec2 pixel, uint pairId)
{
    uint seed = hash3(uvec3(pixel.x, pixel.y, 0xA511E9B3u ^ (pairId * 0x9E3779B9u)));
    if (uSeed != 0u) seed = hash_u32(seed ^ hash_u32(uSeed));
    uint idx  = nestedUniformScramble(sampleIdx, seed);
    uint x    = nestedUniformScramble(bitfieldReverse(idx), hash_u32(seed ^ 0x68bc21ebu));
    uint y    = nestedUniformScramble(sobolDim1(idx),       hash_u32(seed ^ 0x02e5be93u));
    return vec2(float(x >> 8), float(y >> 8)) * (1.0 / 16777216.0);
}

vec3 octDecodeTr(vec2 e)
{
    vec3 v = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) v.xy = (1.0 - abs(v.yx)) * sign(v.xy);
    return normalize(v);
}
)GLSL"
R"GLSL(
layout(rgba32f, binding=5) uniform image2D gAccum;
uniform uint uFrameCount;
)GLSL"
R"GLSL(
void main()
{
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= uRes.x || p.y >= uRes.y) return;

    vec3 sumL = vec3(0);
    vec3 outAlb = vec3(0);
    vec3 outNvs = vec3(0);
    float outDepth = 0.0;
    vec2 outRM = vec2(0.7, 0.0);

    for (int s = 0; s < max(uSpp,1); ++s)
    {
        uint sampleIdx = uSampleBase + uint(s);
        uint rng = hash3(uvec3(uint(p.x), uint(p.y), sampleIdx));
        if (uSeed != 0u) rng = hash_u32(rng ^ hash_u32(uSeed));

        vec2 jxy = ld2(sampleIdx, uvec2(p), 0u);
        float jx = jxy.x;
        float jy = jxy.y;

        float fx = ((float(p.x) + jx) / float(uRes.x)) * 2.0 - 1.0;
        float fy = ((float(p.y) + jy) / float(uRes.y)) * 2.0 - 1.0;

        float px = fx * uAspect * uTanHalfFovY;
        float py = -fy * uTanHalfFovY;

        vec3 rd = normalize(uCamDir + px * uCamRight + py * uCamUp);
        vec3 ro = uCamPos;

        vec3 Lpath = vec3(0.0);
        vec3 throughput = vec3(1.0);

        bool  specular = true;
        float prevBsdfPdf = 0.0;

        uint maxB = max(uMaxBounces, 1u);
        for (uint bounce = 0u; bounce < maxB; ++bounce)
        {
            float tBest;
            uint  triId;
            float bu, bv;
            bool hit = (uUseMeshScene != 0) && traceMesh(ro, rd, tBest, triId, bu, bv);

            if (!hit)
            {
                Lpath += throughput * environmentSky(rd);

                if (bounce == 0u)
                {
                    outAlb += vec3(0.0);
                    outNvs += vec3(0.0, 1.0, 0.0);
                    outDepth += 1.0e10;
                }
                break;
            }

            TriIsectGPU tri = trisI[triId];
            TriShadeGPU tsh = trisS[triId];
            float bw = 1.0 - bu - bv;
            vec3 hp = ro + rd * tBest;

            vec3 nInterp = tsh.n0.xyz * bw + tsh.n1.xyz * bu + tsh.n2.xyz * bv;
            float n2 = dot(nInterp, nInterp);
            vec3 Ng = cross(tri.e1.xyz, tri.e2.xyz);
            float g2 = dot(Ng, Ng);
            vec3 Nshade = (n2 > 1e-12) ? (nInterp * inversesqrt(n2)) :
                          ((g2 > 1e-12) ? (Ng * inversesqrt(g2)) : vec3(0.0, 1.0, 0.0));

            vec3 wo = -rd;
            vec3 N = (dot(Nshade, wo) < 0.0) ? -Nshade : Nshade;

            uint matId = floatBitsToUint(tri.v0.w);
            MaterialGPU mg = mats[matId];

            vec2 uv0 = tsh.uv01.xy;
            vec2 uv1 = tsh.uv01.zw;
            vec2 uv2 = tsh.uv2.xy;
            vec2 uv  = uv0 * bw + uv1 * bu + uv2 * bv;

            vec3 alb = mg.baseColor.rgb;
            if (mg.tex.x >= 0)
            {
                alb *= texture(uBaseColorTex, vec3(uv, float(mg.tex.x))).rgb;
            }

            MaterialSample m;
            m.albedo    = alb;
            m.emission  = mg.emissiveRough.rgb;
            m.roughness = mg.emissiveRough.a;
            m.metallic  = mg.metallicPad.x;

            // Unoccluded uniform gather in closed form, albedo * E. Additive and linear in E, so an
            // accumulation at any fill is an affine blend of two traces. Its cosine is integrated out,
            // which is why it sits outside the band quantizer.
            if (uAmbientFill > 0.0)
                Lpath += throughput * m.albedo * uAmbientFill;

            if (any(greaterThan(m.emission, vec3(0.0))))
            {
                if (uUseNEE == 0)
                {
                    Lpath += throughput * m.emission;
                }
                else if (specular)
                {
                    Lpath += throughput * m.emission;
                }
                else if (uUseMIS != 0)
                {
                    vec3  NgL  = cross(tri.e1.xyz, tri.e2.xyz);
                    float gl2  = dot(NgL, NgL);
                    float cosL = (gl2 > 1e-12) ? abs(dot(NgL * inversesqrt(gl2), -rd)) : 0.0;
                    float pdfLightSA = (uTotalEmitArea > 0.0 && cosL > 1e-6)
                                       ? (tBest * tBest) / (uTotalEmitArea * cosL)
                                       : 0.0;
                    float wB = powerHeuristic(prevBsdfPdf, pdfLightSA);
                    Lpath += throughput * m.emission * wB;
                }
            }

            if (bounce == 0u)
            {
                outAlb += m.albedo;
                outNvs += N;
                outDepth += dot((hp - uCamPos), uCamDir);
                outRM = vec2(m.roughness, m.metallic);
            }

            if (uUseNEE != 0 && uEmitterCount > 0)
            {
                vec3 so = hp + N * 0.001;
                float uPick, uL0, uL1;
                if (bounce == 0u)
                {
                    uPick = ld2(sampleIdx, uvec2(p), 3u).x;
                    vec2 uLp = ld2(sampleIdx, uvec2(p), 2u);
                    uL0 = uLp.x;
                    uL1 = uLp.y;
                }
                else
                {
                    uPick = rnd(rng);
                    uL0 = rnd(rng);
                    uL1 = rnd(rng);
                }
                vec3 Lp, Le, Ln;
                float pdfLightSA;
                if (sampleEmitter(so, uPick, uL0, uL1, Lp, Le, Ln, pdfLightSA) && pdfLightSA > 0.0)
                {
                    vec3  toL  = Lp - so;
                    float dL   = length(toL);
                    vec3  wiL  = toL / dL;
                    float cosS = dot(wiL, N);
                    if (cosS > 0.0 && !occludedMesh(so, wiL, dL - 0.001))
                    {
                        vec3  f    = bsdfEval(wo, wiL, N, m);
                        float pdfB = bsdfPdf(wo, wiL, N, m);
                        float wL = (uUseMIS != 0) ? powerHeuristic(pdfLightSA, pdfB) : 1.0;
                        // Band quantizer, explicit-cosine site: light sampling keeps the cosine in the integrand.
                        float cosResp = (round(uShadingBands) >= 2.0)
                                        ? bandCos(cosS, round(uShadingBands)) : cosS;
                        Lpath += throughput * f * cosResp * Le * wL / pdfLightSA;
                    }
                }
            }

            if (bounce + 1u >= maxB) break;

            if (bounce >= uRRMinBounces)
            {
                float pSurvive = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.95);
                if (rnd(rng) > pSurvive) break;
                throughput /= pSurvive;
            }

            vec2 uB = (bounce == 0u) ? ld2(sampleIdx, uvec2(p), 1u)
                                     : vec2(rnd(rng), rnd(rng));
            vec3  bsdfVal;
            float pdf;
            vec3  wi = bsdfSample(wo, N, m, uB, bsdfVal, pdf);
            if (pdf <= 0.0) break;

            float cosTheta = dot(wi, N);
            if (cosTheta <= 0.0) break;

            throughput *= bsdfVal * cosTheta / pdf;

            // Band quantizer, cancelled-cosine site: the cosine was divided out against the sampling
            // pdf, so the banded integrand needs q(c)/c. Sampling and MIS weights are untouched.
            if (round(uShadingBands) >= 2.0)
                throughput *= bandCos(cosTheta, round(uShadingBands)) / max(cosTheta, 1e-4);

            throughput *= uTransportFidelity;
            if (bounce == 0u) throughput *= (1.0 - uIndirectSuppression);

            prevBsdfPdf = pdf;
            specular = false;

            ro = hp + N * 0.001;
            rd = wi;
        }

        sumL += Lpath;
    }

    float inv = 1.0 / float(max(uSpp,1));
    vec3 L = sumL * inv;
    vec3 A = outAlb * inv;

    vec3 nTmp = outNvs * inv;
    float nn = dot(nTmp, nTmp);
    vec3 N = (nn > 1e-12) ? (nTmp * inversesqrt(nn)) : vec3(0.0, 1.0, 0.0);

    float D = outDepth * inv;

    imageStore(gSample, p, vec4(L, 1.0));

    vec4 prevA = imageLoad(gAccum, p);
    // Running mean in 32-bit float. This buffer is what a grade job reads back, so the
    // result depends on summation order and the dispatch count is part of the forward model.
    float accN = float(uFrameCount);
    imageStore(gAccum, p, vec4((prevA.rgb * accN + L) / (accN + 1.0), 1.0));

    vec3 prevAlb = imageLoad(gAlbedo, p).rgb;
    imageStore(gAlbedo, p, vec4((prevAlb * accN + A) / (accN + 1.0), 1.0));

    vec3 prevN = octDecodeTr(imageLoad(gNormalOct, p).xy);
    vec3 nSum = prevN * accN + N;
    float nl = dot(nSum, nSum);
    vec3 nOut = (nl > 1e-12) ? nSum * inversesqrt(nl) : vec3(0.0, 1.0, 0.0);
    imageStore(gNormalOct, p, vec4(octEncode(nOut), 0.0, 0.0));

    float prevD = imageLoad(gDepth, p).x;
    imageStore(gDepth, p, vec4((prevD * accN + D) / (accN + 1.0), 0, 0, 0));

    vec2 prevRM = imageLoad(gRoughMetal, p).xy;
    imageStore(gRoughMetal, p, vec4((prevRM * accN + outRM) / (accN + 1.0), 0.0, 0.0));
}
)GLSL";

    static const char* kCopyTexCS = R"GLSL(
#version 460
layout(local_size_x=8, local_size_y=8) in;

layout(rgba8, binding=0) writeonly uniform image2DArray gDst;
layout(binding=0) uniform sampler2D uSrc;

uniform ivec2 uDstSize;
uniform int   uLayer;
uniform int   uEncodeSRGB;

vec3 linToSRGB(vec3 c)
{
    c = max(c, vec3(0.0));
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(hi, lo, lessThanEqual(c, vec3(0.0031308)));
}

void main()
{
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= uDstSize.x || p.y >= uDstSize.y) return;

    vec2 uv = (vec2(p) + 0.5) / vec2(uDstSize);
    vec4 c = textureLod(uSrc, uv, 0.0);
    if (uEncodeSRGB != 0) c.rgb = linToSRGB(c.rgb);
    imageStore(gDst, ivec3(p, uLayer), c);
}
)GLSL";

    static const char* kAtrousCS = R"GLSL(
#version 460
layout(local_size_x=8, local_size_y=8) in;

layout(rgba32f, binding=0) uniform readonly image2D gIn;
layout(rgba32f, binding=1) uniform writeonly image2D gOut;
layout(rg16f,  binding=2) uniform readonly image2D gNormalOct;
layout(r32f,   binding=3) uniform readonly image2D gDepth;

uniform ivec2 uRes;
uniform int   uStep;
uniform float uSigmaZ;
uniform float uSigmaN;

uniform int   uEdgePolicy;

vec3 octDecode(vec2 e)
{
    vec3 v = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) v.xy = (1.0 - abs(v.yx)) * sign(v.xy);
    return normalize(v);
}

float wNormal(vec3 n0, vec3 n1) { return pow(max(dot(n0,n1), 0.0), uSigmaN); }
float wDepth(float z0, float z1) { float dz = abs(z0 - z1); return exp(-dz * uSigmaZ); }

void main()
{
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= uRes.x || p.y >= uRes.y) return;

    vec4 c0 = imageLoad(gIn, p);
    vec2 o0 = imageLoad(gNormalOct, p).xy;
    float z0 = imageLoad(gDepth, p).x;

    vec3 n0 = octDecode(o0);

    const int step = uStep;
    const int k[5] = int[5](-2,-1,0,1,2);
    const float w[5] = float[5](0.06136, 0.24477, 0.38774, 0.24477, 0.06136);

    vec4 sum = vec4(0);
    float wsum = 0.0;

    for (int yy=0; yy<5; ++yy)
    for (int xx=0; xx<5; ++xx)
    {
        ivec2 q = p + ivec2(k[xx]*step, k[yy]*step);
        if (q.x < 0 || q.y < 0 || q.x >= uRes.x || q.y >= uRes.y) continue;

        vec4 ci = imageLoad(gIn, q);
        vec2 oi = imageLoad(gNormalOct, q).xy;
        float zi = imageLoad(gDepth, q).x;

        vec3 ni = octDecode(oi);

        float ww = w[xx] * w[yy];
        if (uEdgePolicy >= 1) ww *= wNormal(n0, ni);
        if (uEdgePolicy >= 2) ww *= wDepth(z0, zi);

        sum += ci * ww;
        wsum += ww;
    }

    vec4 outv = (wsum > 0.0) ? (sum / wsum) : c0;
    imageStore(gOut, p, outv);
}
)GLSL";
    static const char* kTonemapCS = R"GLSL(
#version 460
layout(local_size_x=8, local_size_y=8) in;

layout(rgba32f, binding=0) uniform readonly image2D gHDR;
layout(rgba16f, binding=1) uniform readonly image2D gAlbedo;
layout(rg16f,  binding=2) uniform readonly image2D gNormalOct;
layout(r32f,   binding=3) uniform readonly image2D gDepth;
layout(rg16f,  binding=4) uniform readonly image2D gRoughMetal;

layout(rgba8,  binding=5) uniform writeonly image2D gOutLDR;

uniform ivec2 uOutRes;
uniform ivec2 uInRes;
uniform int   uViewMode;
uniform float uExposureEV;
uniform int   uForceTestPattern;

uniform float uValueRemap;
uniform float uShadowCrush;
uniform float uSaturation;

uniform float uWarmth;
uniform float uSplitHueAxis;
uniform float uSplitShadowStrength;
uniform float uSplitHighlightStrength;

vec3 octDecode(vec2 e)
{
    vec3 v = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) v.xy = (1.0 - abs(v.yx)) * sign(v.xy);
    return normalize(v);
}

vec3 tonemapACES(vec3 x)
{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x*(a*x+b)) / (x*(c*x+d)+e), 0.0, 1.0);
}

vec3 tonemapHuePreserving(vec3 c)
{
    float L = dot(c, vec3(0.2126, 0.7152, 0.0722));
    if (L <= 1e-6) return vec3(0.0);
    float Lt = tonemapACES(vec3(L)).x;
    return c * (Lt / L);
}

vec3 toSRGB(vec3 c)
{
    return pow(max(c, vec3(0.0)), vec3(1.0/2.2));
}

vec3 scaleToLuma(vec3 c, float L, float Lp)
{
    if (L <= 1e-6) return vec3(0.0);
    return c * (Lp / L);
}

// Every chroma operator ends here, so warmth and split toning move hue and saturation
// but never luminance.
vec3 restoreLuma(vec3 tinted, float L)
{
    float Lt = dot(tinted, vec3(0.2126, 0.7152, 0.0722));
    if (Lt <= 1e-6) return vec3(L);
    return tinted * (L / Lt);
}

vec3 hueToRGB(float h)
{
    h = fract(h);
    float r = abs(h * 6.0 - 3.0) - 1.0;
    float g = 2.0 - abs(h * 6.0 - 2.0);
    float b = 2.0 - abs(h * 6.0 - 4.0);
    return clamp(vec3(r, g, b), 0.0, 1.0);
}

const vec3 kWarmTint = vec3(1.0, 0.45, 0.13);
const vec3 kCoolTint = vec3(0.13, 0.45, 1.0);

// Lift is the one tonal operator whose ratio Lp/L diverges as L -> 0; the cap bounds the
// gain applied to near-black chroma noise.
const float kLiftRatioMax = 4.0;

void main()
{
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= uOutRes.x || p.y >= uOutRes.y) return;

    if (uForceTestPattern != 0)
    {
        vec2 uv = vec2(p) / vec2(max(uOutRes, ivec2(1)));
        vec3 col = vec3(uv.x, uv.y, 1.0);
        imageStore(gOutLDR, p, vec4(col, 1.0));
        return;
    }

    ivec2 q = ivec2( int(float(p.x) * float(uInRes.x) / float(uOutRes.x)),
                     int(float(p.y) * float(uInRes.y) / float(uOutRes.y)) );
    q = clamp(q, ivec2(0), uInRes - ivec2(1));

    vec3 outc = imageLoad(gHDR, q).rgb;

    {
        outc = max(outc, vec3(0.0));

        {
            float L  = dot(outc, vec3(0.2126, 0.7152, 0.0722));
            float Lp = pow(L, uValueRemap);
            outc = scaleToLuma(outc, L, Lp);
        }

        if (uShadowCrush < 0.0)
        {
            float L  = dot(outc, vec3(0.2126, 0.7152, 0.0722));
            float k  = -uShadowCrush;
            float Lp = (L + k) / (1.0 + k);
            // Capped scale plus a neutral top-up. The Rec.709 weights sum to 1, so adding the gray
            // value (Lp - r*L) lands the luminance exactly on Lp, including at true black.
            float r  = min(Lp / max(L, 1e-6), kLiftRatioMax);
            outc = outc * r + vec3(Lp - r * L);
        }
        else
        {
            float L  = dot(outc, vec3(0.2126, 0.7152, 0.0722));
            float Lp = max(L - uShadowCrush, 0.0) / max(1.0 - uShadowCrush, 1e-3);
            outc = scaleToLuma(outc, L, Lp);
        }

        if (uWarmth != 0.0)
        {
            float L = dot(outc, vec3(0.2126, 0.7152, 0.0722));
            vec3 gains  = mix(vec3(1.0), (uWarmth > 0.0) ? kWarmTint : kCoolTint, abs(uWarmth));
            vec3 tinted = outc * gains;
            outc = restoreLuma(tinted, L);
        }

        if (uSplitShadowStrength > 0.0 || uSplitHighlightStrength > 0.0)
        {
            float L = dot(outc, vec3(0.2126, 0.7152, 0.0722));
            float wS = (1.0 - smoothstep(0.0, 0.25, L)) * uSplitShadowStrength;
            float wH = smoothstep(0.25, 2.0, L) * uSplitHighlightStrength;
            vec3 tinted = mix(outc,   L * hueToRGB(uSplitHueAxis + 0.5), wS);
            tinted      = mix(tinted, L * hueToRGB(uSplitHueAxis),       wH);
            outc = restoreLuma(tinted, L);
        }

        float lum = dot(outc, vec3(0.2126, 0.7152, 0.0722));
        outc = mix(vec3(lum), outc, uSaturation);
    }

    if (uViewMode == 3)
        outc = imageLoad(gAlbedo, q).rgb;
    else if (uViewMode == 4)
    {
        vec3 n = octDecode(imageLoad(gNormalOct, q).xy);
        outc = n * 0.5 + 0.5;
    }
    else if (uViewMode == 5)
    {
        float d = imageLoad(gDepth, q).x;
        outc = vec3(d * 0.02);
    }
    else if (uViewMode == 6)
    {
        vec2 rm = imageLoad(gRoughMetal, q).xy;
        outc = vec3(rm.x, rm.y, 0.0);
    }

    if (any(isnan(outc)) || any(isinf(outc))) outc = vec3(0.0);

    float exposure = exp2(uExposureEV);
    outc *= exposure;

    if (any(isnan(outc)) || any(isinf(outc))) outc = vec3(0.0);

    outc = tonemapHuePreserving(outc);
    outc = toSRGB(outc);

    imageStore(gOutLDR, p, vec4(outc, 1.0));
}
)GLSL";

    static void Dispatch2D(int w, int h)
    {
        if (w < 1 || h < 1) return;

        const GLuint gx = (GLuint)((w + 7) / 8);
        const GLuint gy = (GLuint)((h + 7) / 8);
        if (gx == 0 || gy == 0) return;

        glDispatchCompute(gx, gy, 1);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
    }

    static void DestroyAllTextures()
    {
        DestroyTex(g.texSampleHDR);
        DestroyTex(g.texAccumHDR);

        DestroyTex(g.texAlbedo);
        DestroyTex(g.texNormal);
        DestroyTex(g.texDepth);
        DestroyTex(g.texRoughMetal);

        DestroyTex(g.texDenoiseA);
        DestroyTex(g.texDenoiseB);

        DestroyTex(g.texOutputLDR);

        g.internalResValid = false;
        g.outputResValid = false;

        g.viewportW = g.viewportH = 0;
        g.internalW = g.internalH = 0;
    }

    static void DestroyBaseColorArray()
    {
        DestroyTex(g.texBaseColorArrayView);
        DestroyTex(g.texBaseColorArray);
        g.baseColorLayers = 0;
    }

    static bool EnsureResources(int viewportW, int viewportH)
    {
        const int newVW = std::max(1, viewportW);
        const int newVH = std::max(1, viewportH);

        const int prevVW = g.viewportW;
        const int prevVH = g.viewportH;

        g.viewportW = newVW;
        g.viewportH = newVH;

        const float rs = std::clamp(g.settings.renderScale, 0.05f, 1.0f);
        const int iw = std::max(1, (int)std::floor(float(newVW) * rs));
        const int ih = std::max(1, (int)std::floor(float(newVH) * rs));

        const bool needInternalRecreate = (iw != g.internalW) || (ih != g.internalH) || !g.internalResValid;
        const bool needOutputRecreate = (newVW != prevVW) || (newVH != prevVH) || !g.outputResValid;

        if (!needInternalRecreate && !needOutputRecreate)
            return true;

        if (needInternalRecreate)
        {
            DestroyAllTextures();

            g.viewportW = newVW;
            g.viewportH = newVH;
            g.internalW = iw;
            g.internalH = ih;

            g.texSampleHDR = CreateTex2D(iw, ih, GL_RGBA32F, GL_RGBA, GL_FLOAT, false, "PT_SampleHDR");
            g.texAccumHDR = CreateTex2D(iw, ih, GL_RGBA32F, GL_RGBA, GL_FLOAT, false, "PT_AccumHDR");

            g.texAlbedo = CreateTex2D(iw, ih, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, false, "PT_Albedo");
            g.texNormal = CreateTex2D(iw, ih, GL_RG16F, GL_RG, GL_HALF_FLOAT, false, "PT_NormalOct");
            g.texDepth = CreateTex2D(iw, ih, GL_R32F, GL_RED, GL_FLOAT, false, "PT_Depth");
            g.texRoughMetal = CreateTex2D(iw, ih, GL_RG16F, GL_RG, GL_HALF_FLOAT, false, "PT_RoughMetal");

            g.texDenoiseA = CreateTex2D(iw, ih, GL_RGBA32F, GL_RGBA, GL_FLOAT, false, "PT_DenoiseA");
            g.texDenoiseB = CreateTex2D(iw, ih, GL_RGBA32F, GL_RGBA, GL_FLOAT, false, "PT_DenoiseB");

            g.texOutputLDR = CreateTex2D(newVW, newVH, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, true, "PT_OutputLDR");

            if (!g.texSampleHDR || !g.texAccumHDR ||
                !g.texAlbedo || !g.texNormal || !g.texDepth || !g.texRoughMetal ||
                !g.texDenoiseA || !g.texDenoiseB || !g.texOutputLDR)
            {
                std::fprintf(stderr, "[PT][Res] Resource allocation failed; destroying PT textures to avoid GL error cascade.\n");
                DestroyAllTextures();
                return false;
            }

            g.internalResValid = true;
            g.outputResValid = true;

            g.settings.resetAccumulation = true;
            g.debugGLFrames = 4;
            return true;
        }

        if (needOutputRecreate)
        {
            DestroyTex(g.texOutputLDR);
            g.outputResValid = false;
            g.texOutputLDR = CreateTex2D(newVW, newVH, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, true, "PT_OutputLDR");

            if (!g.texOutputLDR)
            {
                std::fprintf(stderr, "[PT][Res] Failed to allocate PT_OutputLDR %dx%d; skipping PT this frame.\n", newVW, newVH);
                return false;
            }

            g.outputResValid = true;
            g.debugGLFrames = 4;
        }

        return true;
    }

    static void BindSceneSSBOs()
    {
        if (!g.hasScene) return;
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, g.ssboNodes);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 11, g.ssboTrisIsect);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 12, g.ssboTrisShade);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 13, g.ssboMats);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 14, g.ssboEmitters);
    }

    static std::uint32_t g_harnessSeed = 0;
    static GLint HarnessSeedLoc()
    {
        static GLuint sProg = 0;
        static GLint sLoc = -1;
        if (sProg != g.progTrace.id)
        {
            sProg = g.progTrace.id;
            sLoc = glGetUniformLocation(sProg, "uSeed");
        }
        return sLoc;
    }

    static void RunClear()
    {
        glUseProgram(g.progClear.id);

        glUniform2i(g.locClear.uRes, g.internalW, g.internalH);

        glBindImageTexture(0, g.texAccumHDR, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunAccumClear(bind)");
        glBindImageTexture(1, g.texSampleHDR, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunSample(bind)");
        glBindImageTexture(3, g.texDenoiseA, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunDenoiseA(bind)");
        glBindImageTexture(4, g.texDenoiseB, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunDenoiseB(bind)");

        Dispatch2D(g.internalW, g.internalH);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

        glUseProgram(0);
    }

    static void RunTrace()
    {
        glUseProgram(g.progTrace.id);

        const TraceLocs& L = g.locTrace;

        glUniform2i(L.uRes, g.internalW, g.internalH);
        glUniform1ui(L.uSampleBase, (GLuint)g.sppAccum);
        glUniform1i(L.uSpp, g.settings.sppPerFrame);
        glUniform1ui(L.uMaxBounces, (GLuint)std::max(1, g.settings.maxBounces));
        glUniform1ui(L.uRRMinBounces, (GLuint)std::max(0, g.settings.rrMinBounces));
        glUniform1i(L.uUniformEnv, g.settings.uniformEnv ? 1 : 0);
        glUniform1f(L.uEnvConst, g.settings.envConst);
        glUniform1ui(L.uFrameCount, (GLuint)g.framesAccum);
        glUniform1ui(HarnessSeedLoc(), (GLuint)g_harnessSeed);

        glUniform1i(L.uUseNEE, g.settings.useNEE ? 1 : 0);
        glUniform1i(L.uUseMIS, g.settings.useMIS ? 1 : 0);
        glUniform1i(L.uEmitterCount, (GLint)g.emitterCount);
        glUniform1f(L.uTotalEmitArea, g.totalEmitArea);

        UploadKnobUniforms(KnobProgram::Trace);

        const float aspect = float(g.internalW) / float(g.internalH);

        if (g.camOverride)
        {
            glUniform3f(L.uCamPos, g.camPos[0], g.camPos[1], g.camPos[2]);
            glUniform3f(L.uCamDir, g.camDir[0], g.camDir[1], g.camDir[2]);
            glUniform3f(L.uCamRight, g.camRight[0], g.camRight[1], g.camRight[2]);
            glUniform3f(L.uCamUp, g.camUp[0], g.camUp[1], g.camUp[2]);
            glUniform1f(L.uTanHalfFovY, g.camTanHalfFovY);
            glUniform1f(L.uAspect, aspect);
        }
        else
        {
            const float fovY = 45.0f * 3.14159265f / 180.0f;
            const float tanHalf = std::tan(0.5f * fovY);
            const float camPos[3] = { 2.8f, 1.6f, 3.2f };
            const float camDir[3] = { -0.65f, -0.25f, -0.72f };
            const float camRight[3] = { 0.74f, 0.0f, -0.67f };
            const float camUp[3] = { -0.17f, 0.97f, -0.19f };

            glUniform3f(L.uCamPos, camPos[0], camPos[1], camPos[2]);
            glUniform3f(L.uCamDir, camDir[0], camDir[1], camDir[2]);
            glUniform3f(L.uCamRight, camRight[0], camRight[1], camRight[2]);
            glUniform3f(L.uCamUp, camUp[0], camUp[1], camUp[2]);
            glUniform1f(L.uTanHalfFovY, tanHalf);
            glUniform1f(L.uAspect, aspect);
        }

        glUniform1i(L.uUseMeshScene, g.hasScene ? 1 : 0);
        if (g.hasScene) BindSceneSSBOs();

        glBindImageTexture(0, g.texSampleHDR, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunSample(bind)");
        glBindImageTexture(1, g.texAlbedo, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA16F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunAlbedo(bind)");
        glBindImageTexture(2, g.texNormal, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RG16F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunNormal(bind)");
        glBindImageTexture(3, g.texDepth, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunDepth(bind)");
        glBindImageTexture(4, g.texRoughMetal, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RG16F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunMetal(bind)");
        glBindImageTexture(5, g.texAccumHDR, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA32F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunAccum(bind)");

        glActiveTexture(GL_TEXTURE0 + kBaseColorSamplerBinding);
        const GLuint bcTex = g.texBaseColorArrayView ? g.texBaseColorArrayView : g.texBaseColorArray;
        glBindTexture(GL_TEXTURE_2D_ARRAY, bcTex);
        glActiveTexture(GL_TEXTURE0);

        Dispatch2D(g.internalW, g.internalH);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

        glUseProgram(0);
    }

    static GLuint RunAtrous(GLuint inputTex)
    {
        GLuint inTex = inputTex;
        GLuint outTex = g.texDenoiseA;

        for (int i = 0; i < 3; ++i)
        {
            const int step = 1 << i;

            glUseProgram(g.progAtrous.id);
            glUniform2i(g.locAtrous.uRes, g.internalW, g.internalH);
            glUniform1i(g.locAtrous.uStep, step);
            glUniform1f(g.locAtrous.uSigmaZ, 2.0f);
            glUniform1f(g.locAtrous.uSigmaN, 48.0f);

            UploadKnobUniforms(KnobProgram::Atrous);

            glBindImageTexture(0, inTex, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA32F);
            if (g.debugGLFrames > 0) DrainGLErrors("RunInTex(bind)");
            glBindImageTexture(1, outTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
            if (g.debugGLFrames > 0) DrainGLErrors("RunOutTex(bind)");
            glBindImageTexture(2, g.texNormal, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RG16F);
            if (g.debugGLFrames > 0) DrainGLErrors("RunNormal(bind)");
            glBindImageTexture(3, g.texDepth, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32F);
            if (g.debugGLFrames > 0) DrainGLErrors("RunDepth(bind)");

            Dispatch2D(g.internalW, g.internalH);
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

            glUseProgram(0);

            inTex = outTex;
            outTex = (outTex == g.texDenoiseA) ? g.texDenoiseB : g.texDenoiseA;
        }

        return inTex;
    }

    static void RunTonemap(GLuint hdrSource, int viewMode)
    {
        glUseProgram(g.progTonemap.id);

        glUniform2i(g.locTonemap.uOutRes, g.viewportW, g.viewportH);
        glUniform2i(g.locTonemap.uInRes, g.internalW, g.internalH);
        glUniform1i(g.locTonemap.uViewMode, viewMode);
        glUniform1f(g.locTonemap.uExposureEV, g.settings.exposureEV);
        glUniform1i(g.locTonemap.uForceTestPattern, g.forceTestPattern ? 1 : 0);

        UploadKnobUniforms(KnobProgram::Tonemap);

        glBindImageTexture(0, hdrSource, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA32F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunSource(bind)");
        glBindImageTexture(1, g.texAlbedo, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA16F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunAlbedo(bind)");
        glBindImageTexture(2, g.texNormal, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RG16F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunNormal(bind)");
        glBindImageTexture(3, g.texDepth, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunDepth(bind)");
        glBindImageTexture(4, g.texRoughMetal, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RG16F);
        if (g.debugGLFrames > 0) DrainGLErrors("RunMetal(bind)");
        glBindImageTexture(5, g.texOutputLDR, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
        if (g.debugGLFrames > 0) DrainGLErrors("RunTonemap(bind)");


        Dispatch2D(g.viewportW, g.viewportH);

        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

        glUseProgram(0);
    }

    static void BuildBaseColorArray()
    {
        DestroyBaseColorArray();

        const int count = (int)g.baseColorSamplers.size();
        if (count == 0) return;

        DrainGLErrors("BaseColorArray(pre)");

        std::vector<GLint> srcW(count), srcH(count), srcFmt(count);
        bool anySRGB = false;
        int maxW = 1, maxH = 1;
        for (int i = 0; i < count; ++i)
        {
            glBindTexture(GL_TEXTURE_2D, g.baseColorSamplers[i]);
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &srcW[i]);
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &srcH[i]);
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &srcFmt[i]);
            anySRGB |= (srcFmt[i] == GL_SRGB8 || srcFmt[i] == GL_SRGB8_ALPHA8);
            maxW = std::max(maxW, (int)srcW[i]);
            maxH = std::max(maxH, (int)srcH[i]);
        }
        glBindTexture(GL_TEXTURE_2D, 0);

        maxW = std::min(maxW, kMaxBaseColorDim);
        maxH = std::min(maxH, kMaxBaseColorDim);

        GLuint arr = 0;
        glGenTextures(1, &arr);
        glBindTexture(GL_TEXTURE_2D_ARRAY, arr);
        glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, maxW, maxH, count);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT);
        glBindTexture(GL_TEXTURE_2D_ARRAY, 0);

        if (DrainGLErrors("BaseColorArray(alloc)"))
        {
            std::fprintf(stderr, "[PT][Res] Base-color array %dx%dx%d allocation failed; PT renders untextured.\n",
                maxW, maxH, count);
            glDeleteTextures(1, &arr);
            return;
        }

        bool usedCompute = false;
        for (int i = 0; i < count; ++i)
        {
            const bool byteCopyOK =
                (srcW[i] == maxW && srcH[i] == maxH) &&
                (( anySRGB && srcFmt[i] == GL_SRGB8_ALPHA8) ||
                 (!anySRGB && srcFmt[i] == GL_RGBA8));

            if (byteCopyOK)
            {
                glCopyImageSubData(g.baseColorSamplers[i], GL_TEXTURE_2D, 0, 0, 0, 0,
                    arr, GL_TEXTURE_2D_ARRAY, 0, 0, 0, i, maxW, maxH, 1);
            }
            else
            {
                glUseProgram(g.progCopyTex.id);
                glUniform2i(g.locCopyTex.uDstSize, maxW, maxH);
                glUniform1i(g.locCopyTex.uLayer, i);
                glUniform1i(g.locCopyTex.uEncodeSRGB, anySRGB ? 1 : 0);
                glActiveTexture(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, g.baseColorSamplers[i]);
                glBindImageTexture(0, arr, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA8);
                Dispatch2D(maxW, maxH);
                usedCompute = true;
            }
        }

        if (usedCompute)
        {
            glUseProgram(0);
            glBindTexture(GL_TEXTURE_2D, 0);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
        }

        g.texBaseColorArray = arr;
        g.baseColorLayers = count;

        if (anySRGB)
        {
            GLuint view = 0;
            glGenTextures(1, &view);
            glTextureView(view, GL_TEXTURE_2D_ARRAY, arr, GL_SRGB8_ALPHA8, 0, 1, 0, (GLuint)count);
            glBindTexture(GL_TEXTURE_2D_ARRAY, view);
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT);
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT);
            glBindTexture(GL_TEXTURE_2D_ARRAY, 0);

            if (DrainGLErrors("BaseColorArray(view)"))
            {
                std::fprintf(stderr, "[PT][Res] sRGB view creation failed; sampling array linearly.\n");
                DestroyTex(view);
            }
            else
            {
                g.texBaseColorArrayView = view;
            }
        }

        std::fprintf(stderr, "[PT][Res] Base-color array: %dx%d, %d layer(s)%s\n",
            maxW, maxH, count, anySRGB ? " (sRGB view)" : "");
    }

    static void UploadSceneInternal(const pt::TriInput* tris, std::size_t triCount,
        const pt::MaterialInput* mats, std::size_t matCount)
    {
        std::fprintf(stderr, "[PT] UploadScene tris=%zu mats=%zu\n", triCount, matCount);
        if (!g.inited) return;

        if (!tris || triCount == 0 || !mats || matCount == 0)
        {
            g.hasScene = false;
            g.sceneTriCount = 0;
            g.sceneNodeCount = 0;
            g.sceneMatCount = 0;
            g.baseColorSamplers.clear();
            DestroyBaseColorArray();
            return;
        }

        g.baseColorSamplers.clear();

        std::vector<MaterialGPU> mg(matCount);
        for (std::size_t i = 0; i < matCount; ++i)
        {
            MaterialGPU m{};
            m.baseColor[0] = mats[i].baseColor[0];
            m.baseColor[1] = mats[i].baseColor[1];
            m.baseColor[2] = mats[i].baseColor[2];
            m.baseColor[3] = mats[i].baseColor[3];

            m.emissiveRough[0] = mats[i].emissive[0];
            m.emissiveRough[1] = mats[i].emissive[1];
            m.emissiveRough[2] = mats[i].emissive[2];
            m.emissiveRough[3] = mats[i].roughness;

            m.metallicPad[0] = mats[i].metallic;
            m.metallicPad[1] = 0.0f;
            m.metallicPad[2] = 0.0f;
            m.metallicPad[3] = 0.0f;

            m.tex[0] = -1; m.tex[1] = -1; m.tex[2] = -1; m.tex[3] = -1;

            if (mats[i].baseColorTexGL != 0 && g.maxBaseColorLayers > 0)
            {
                const GLuint texId = (GLuint)mats[i].baseColorTexGL;

                int found = -1;
                for (int t = 0; t < (int)g.baseColorSamplers.size(); ++t)
                {
                    if (g.baseColorSamplers[t] == texId) { found = t; break; }
                }

                if (found < 0)
                {
                    if ((int)g.baseColorSamplers.size() < g.maxBaseColorLayers)
                    {
                        found = (int)g.baseColorSamplers.size();
                        g.baseColorSamplers.push_back(texId);
                    }
                }

                m.tex[0] = found;
            }

            mg[i] = m;
        }

        BuildBaseColorArray();

        auto packU32ToF = [](std::uint32_t u) -> float
            {
                union { std::uint32_t u; float f; } v{ u };
                return v.f;
            };

        std::vector<TriBounds> info(triCount);
        for (std::size_t i = 0; i < triCount; ++i)
        {
            const pt::TriInput& t = tris[i];

            TriBounds tb{};
            tb.bounds = aabbEmpty();
            aabbGrow(tb.bounds, t.v0);
            aabbGrow(tb.bounds, t.v1);
            aabbGrow(tb.bounds, t.v2);
            tb.centroid[0] = (t.v0[0] + t.v1[0] + t.v2[0]) / 3.0f;
            tb.centroid[1] = (t.v0[1] + t.v1[1] + t.v2[1]) / 3.0f;
            tb.centroid[2] = (t.v0[2] + t.v1[2] + t.v2[2]) / 3.0f;
            info[i] = tb;
        }

        std::vector<std::uint32_t> triIndices(triCount);
        for (std::uint32_t i = 0; i < (std::uint32_t)triCount; ++i) triIndices[i] = i;

        BuildContext bc{};
        bc.triIndices = &triIndices;
        bc.triInfo = std::move(info);
        bc.nodes.reserve(std::max<std::size_t>(1, triCount * 2));
        (void)bc.buildNode(0, (std::uint32_t)triCount);

        std::vector<TriIsectGPU> ti(triCount);
        std::vector<TriShadeGPU> ts(triCount);
        for (std::size_t k = 0; k < triCount; ++k)
        {
            const pt::TriInput& t = tris[triIndices[k]];

            TriIsectGPU oi{};
            oi.v0[0] = t.v0[0]; oi.v0[1] = t.v0[1]; oi.v0[2] = t.v0[2]; oi.v0[3] = packU32ToF(t.material);
            oi.e1[0] = t.v1[0] - t.v0[0]; oi.e1[1] = t.v1[1] - t.v0[1]; oi.e1[2] = t.v1[2] - t.v0[2]; oi.e1[3] = 0.0f;
            oi.e2[0] = t.v2[0] - t.v0[0]; oi.e2[1] = t.v2[1] - t.v0[1]; oi.e2[2] = t.v2[2] - t.v0[2]; oi.e2[3] = 0.0f;
            ti[k] = oi;

            TriShadeGPU os{};
            os.n0[0] = t.n0[0]; os.n0[1] = t.n0[1]; os.n0[2] = t.n0[2]; os.n0[3] = 0.0f;
            os.n1[0] = t.n1[0]; os.n1[1] = t.n1[1]; os.n1[2] = t.n1[2]; os.n1[3] = 0.0f;
            os.n2[0] = t.n2[0]; os.n2[1] = t.n2[1]; os.n2[2] = t.n2[2]; os.n2[3] = 0.0f;

            os.uv01[0] = t.uv0[0]; os.uv01[1] = t.uv0[1];
            os.uv01[2] = t.uv1[0]; os.uv01[3] = t.uv1[1];

            os.uv2[0] = t.uv2[0]; os.uv2[1] = t.uv2[1];
            os.uv2[2] = 0.0f;     os.uv2[3] = 0.0f;
            ts[k] = os;
        }

        std::vector<EmitterGPU> emitters;
        double totalEmitArea = 0.0;
        for (std::size_t i = 0; i < triCount; ++i)
        {
            const pt::TriInput& t = tris[i];
            const std::uint32_t matId = t.material;
            if (matId >= matCount) continue;

            const float* em = mats[matId].emissive;
            if (em[0] <= 0.0f && em[1] <= 0.0f && em[2] <= 0.0f) continue;

            const float e1[3]{ t.v1[0] - t.v0[0], t.v1[1] - t.v0[1], t.v1[2] - t.v0[2] };
            const float e2[3]{ t.v2[0] - t.v0[0], t.v2[1] - t.v0[1], t.v2[2] - t.v0[2] };
            const float cx = e1[1] * e2[2] - e1[2] * e2[1];
            const float cy = e1[2] * e2[0] - e1[0] * e2[2];
            const float cz = e1[0] * e2[1] - e1[1] * e2[0];
            const float crossLen = std::sqrt(cx * cx + cy * cy + cz * cz);
            const float area = 0.5f * crossLen;
            if (area <= 1e-12f) continue;

            const float invLen = 1.0f / crossLen;

            EmitterGPU e{};
            e.v0[0] = t.v0[0]; e.v0[1] = t.v0[1]; e.v0[2] = t.v0[2]; e.v0[3] = area;
            e.v1[0] = t.v1[0]; e.v1[1] = t.v1[1]; e.v1[2] = t.v1[2]; e.v1[3] = 0.0f;
            e.v2[0] = t.v2[0]; e.v2[1] = t.v2[1]; e.v2[2] = t.v2[2]; e.v2[3] = 0.0f;
            e.emission[0] = em[0]; e.emission[1] = em[1]; e.emission[2] = em[2]; e.emission[3] = 0.0f;
            e.normal[0] = cx * invLen; e.normal[1] = cy * invLen; e.normal[2] = cz * invLen; e.normal[3] = 0.0f;

            emitters.push_back(e);
            totalEmitArea += (double)area;
        }

        g.emitterCount = (std::uint32_t)emitters.size();
        g.totalEmitArea = (float)totalEmitArea;

        if (!emitters.empty() && totalEmitArea > 0.0)
        {
            const std::size_t n = emitters.size();
            std::vector<double> scaled(n);
            for (std::size_t i = 0; i < n; ++i)
                scaled[i] = (double)emitters[i].v0[3] / totalEmitArea * (double)n;

            std::vector<float> prob(n, 1.0f);
            std::vector<std::uint32_t> alias(n);
            for (std::size_t i = 0; i < n; ++i) alias[i] = (std::uint32_t)i;

            std::vector<std::uint32_t> small, large;
            small.reserve(n); large.reserve(n);
            for (std::size_t i = 0; i < n; ++i)
                (scaled[i] < 1.0 ? small : large).push_back((std::uint32_t)i);

            while (!small.empty() && !large.empty())
            {
                const std::uint32_t s = small.back(); small.pop_back();
                const std::uint32_t l = large.back();

                prob[s] = (float)scaled[s];
                alias[s] = l;
                scaled[l] -= 1.0 - scaled[s];
                if (scaled[l] < 1.0) { large.pop_back(); small.push_back(l); }
            }

            for (std::size_t i = 0; i < n; ++i)
            {
                emitters[i].v1[3] = prob[i];
                emitters[i].v2[3] = packU32ToF(alias[i]);
            }
        }

        if (emitters.empty())
            emitters.push_back(EmitterGPU{});

        if (!g.ssboNodes) glGenBuffers(1, &g.ssboNodes);
        if (!g.ssboTrisIsect) glGenBuffers(1, &g.ssboTrisIsect);
        if (!g.ssboTrisShade) glGenBuffers(1, &g.ssboTrisShade);
        if (!g.ssboMats) glGenBuffers(1, &g.ssboMats);
        if (!g.ssboEmitters) glGenBuffers(1, &g.ssboEmitters);

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, g.ssboNodes);
        glBufferData(GL_SHADER_STORAGE_BUFFER, bc.nodes.size() * sizeof(NodeGPU), bc.nodes.data(), GL_STATIC_COPY);

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, g.ssboTrisIsect);
        glBufferData(GL_SHADER_STORAGE_BUFFER, ti.size() * sizeof(TriIsectGPU), ti.data(), GL_STATIC_COPY);

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, g.ssboTrisShade);
        glBufferData(GL_SHADER_STORAGE_BUFFER, ts.size() * sizeof(TriShadeGPU), ts.data(), GL_STATIC_COPY);

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, g.ssboMats);
        glBufferData(GL_SHADER_STORAGE_BUFFER, mg.size() * sizeof(MaterialGPU), mg.data(), GL_STATIC_COPY);

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, g.ssboEmitters);
        glBufferData(GL_SHADER_STORAGE_BUFFER, emitters.size() * sizeof(EmitterGPU), emitters.data(), GL_STATIC_COPY);

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        g.hasScene = (triCount > 0 && bc.nodes.size() > 0 && matCount > 0);
        g.sceneTriCount = (std::uint32_t)triCount;
        g.sceneNodeCount = (std::uint32_t)bc.nodes.size();
        g.sceneMatCount = (std::uint32_t)matCount;

        g.settings.resetAccumulation = true;
        printf("[PT] baseColorSamplers=%d\n", (int)g.baseColorSamplers.size());
        std::fprintf(stderr, "[PT] emitters=%u totalEmitArea=%.5f (NEE %s)\n",
            g.emitterCount, g.totalEmitArea, (g.emitterCount > 0) ? "active" : "no-op");
    }
}

namespace pt
{
    Settings& GetSettings() { return g.settings; }
    const Stats& GetStats() { return g.stats; }
    std::uint32_t GetOutputTextureGL() { return (std::uint32_t)g.texOutputLDR; }

    bool Initialize()
    {
        if (g.inited) return true;

        if (!GLAD_GL_VERSION_4_3)
        {
            std::fprintf(stderr, "[PathTracerGL] Requires OpenGL 4.3+.\n");
            return false;
        }

        GLint maxLayers = 0;
        glGetIntegerv(GL_MAX_ARRAY_TEXTURE_LAYERS, &maxLayers);
        g.maxBaseColorLayers = std::max(0, std::min<int>(kMaxBaseColorLayers, maxLayers));

        printf("[PT] GL_MAX_ARRAY_TEXTURE_LAYERS=%d, baseColor layer cap=%d (binding=%d)\n",
            (int)maxLayers, g.maxBaseColorLayers, kBaseColorSamplerBinding);

        g.progClear = MakeComputeProgram(kClearCS, "PT_Clear");
        g.progTrace = MakeComputeProgram(kTraceCS, "PT_Trace");
        g.progAtrous = MakeComputeProgram(kAtrousCS, "PT_Atrous");
        g.progTonemap = MakeComputeProgram(kTonemapCS, "PT_Tonemap");
        g.progCopyTex = MakeComputeProgram(kCopyTexCS, "PT_CopyTex");

        {
            const GLuint pc = g.progClear.id;
            g.locClear.uRes = glGetUniformLocation(pc, "uRes");

            const GLuint ptr = g.progTrace.id;
            g.locTrace.uRes           = glGetUniformLocation(ptr, "uRes");
            g.locTrace.uSampleBase    = glGetUniformLocation(ptr, "uSampleBase");
            g.locTrace.uSpp           = glGetUniformLocation(ptr, "uSpp");
            g.locTrace.uMaxBounces    = glGetUniformLocation(ptr, "uMaxBounces");
            g.locTrace.uRRMinBounces  = glGetUniformLocation(ptr, "uRRMinBounces");
            g.locTrace.uUniformEnv    = glGetUniformLocation(ptr, "uUniformEnv");
            g.locTrace.uEnvConst      = glGetUniformLocation(ptr, "uEnvConst");
            g.locTrace.uUseNEE        = glGetUniformLocation(ptr, "uUseNEE");
            g.locTrace.uUseMIS        = glGetUniformLocation(ptr, "uUseMIS");
            g.locTrace.uEmitterCount  = glGetUniformLocation(ptr, "uEmitterCount");
            g.locTrace.uTotalEmitArea = glGetUniformLocation(ptr, "uTotalEmitArea");
            g.locTrace.uCamPos        = glGetUniformLocation(ptr, "uCamPos");
            g.locTrace.uCamDir        = glGetUniformLocation(ptr, "uCamDir");
            g.locTrace.uCamRight      = glGetUniformLocation(ptr, "uCamRight");
            g.locTrace.uCamUp         = glGetUniformLocation(ptr, "uCamUp");
            g.locTrace.uTanHalfFovY   = glGetUniformLocation(ptr, "uTanHalfFovY");
            g.locTrace.uAspect        = glGetUniformLocation(ptr, "uAspect");
            g.locTrace.uUseMeshScene  = glGetUniformLocation(ptr, "uUseMeshScene");
            g.locTrace.uFrameCount    = glGetUniformLocation(ptr, "uFrameCount");

            const GLuint pa = g.progAtrous.id;
            g.locAtrous.uRes    = glGetUniformLocation(pa, "uRes");
            g.locAtrous.uStep   = glGetUniformLocation(pa, "uStep");
            g.locAtrous.uSigmaZ = glGetUniformLocation(pa, "uSigmaZ");
            g.locAtrous.uSigmaN = glGetUniformLocation(pa, "uSigmaN");

            const GLuint pm = g.progTonemap.id;
            g.locTonemap.uOutRes           = glGetUniformLocation(pm, "uOutRes");
            g.locTonemap.uInRes            = glGetUniformLocation(pm, "uInRes");
            g.locTonemap.uViewMode         = glGetUniformLocation(pm, "uViewMode");
            g.locTonemap.uExposureEV       = glGetUniformLocation(pm, "uExposureEV");
            g.locTonemap.uForceTestPattern = glGetUniformLocation(pm, "uForceTestPattern");

            const GLuint px = g.progCopyTex.id;
            g.locCopyTex.uDstSize    = glGetUniformLocation(px, "uDstSize");
            g.locCopyTex.uLayer      = glGetUniformLocation(px, "uLayer");
            g.locCopyTex.uEncodeSRGB = glGetUniformLocation(px, "uEncodeSRGB");
        }

        BuildKnobRegistry();
        ValidateKnobRegistry();

        g.tTrace.init();
        g.tDenoise.init();
        g.tTonemap.init();

        g.inited = true;
        return true;
    }

    void Shutdown()
    {
        if (!g.inited) return;

        ClearScene();
        DestroyAllTextures();

        g.progClear.destroy();
        g.progTrace.destroy();
        g.progAtrous.destroy();
        g.progTonemap.destroy();
        g.progCopyTex.destroy();

        g.tTrace.shutdown();
        g.tDenoise.shutdown();
        g.tTonemap.shutdown();

        g.inited = false;
    }

    void RequestReset()
    {
        g.settings.resetAccumulation = true;
    }

    void SetCameraBasis(const float pos[3], const float dir[3], const float right[3], const float up[3], float tanHalfFovY)
    {
        bool changed = !g.camOverride;

        if (g.camOverride)
        {
            auto dist2 = [](const float a[3], const float b[3]) -> float
                {
                    const float dx = a[0] - b[0];
                    const float dy = a[1] - b[1];
                    const float dz = a[2] - b[2];
                    return dx * dx + dy * dy + dz * dz;
                };

            auto dot3 = [](const float a[3], const float b[3]) -> float
                {
                    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                };

            changed |= (dist2(g.camPos, pos) > 1e-8f);

            changed |= ((1.0f - dot3(g.camDir, dir)) > 1e-6f);
            changed |= ((1.0f - dot3(g.camRight, right)) > 1e-6f);
            changed |= ((1.0f - dot3(g.camUp, up)) > 1e-6f);

            changed |= (std::fabs(g.camTanHalfFovY - tanHalfFovY) > 1e-5f);
        }

        g.camOverride = true;
        g.camPos[0] = pos[0];   g.camPos[1] = pos[1];   g.camPos[2] = pos[2];
        g.camDir[0] = dir[0];   g.camDir[1] = dir[1];   g.camDir[2] = dir[2];
        g.camRight[0] = right[0]; g.camRight[1] = right[1]; g.camRight[2] = right[2];
        g.camUp[0] = up[0];     g.camUp[1] = up[1];     g.camUp[2] = up[2];
        g.camTanHalfFovY = tanHalfFovY;

        if (changed)
            pt::RequestReset();
    }


    void ClearScene()
    {
        DestroySSBO(g.ssboNodes);
        DestroySSBO(g.ssboTrisIsect);
        DestroySSBO(g.ssboTrisShade);
        DestroySSBO(g.ssboMats);
        DestroySSBO(g.ssboEmitters);

        g.baseColorSamplers.clear();
        DestroyBaseColorArray();

        g.hasScene = false;
        g.sceneTriCount = 0;
        g.sceneNodeCount = 0;
        g.sceneMatCount = 0;
        g.emitterCount = 0;
        g.totalEmitArea = 0.0f;

        RequestReset();
    }

    bool HasScene() { return g.hasScene; }

    void UploadScene(const TriInput* tris, std::size_t triCount,
        const MaterialInput* mats, std::size_t matCount)
    {
        if (!g.inited) return;
        UploadSceneInternal(tris, triCount, mats, matCount);
        RequestReset();
    }

    namespace
    {
        struct PTV3 { float x, y, z; };

        void scAddTri(std::vector<TriInput>& tris, PTV3 p0, PTV3 p1, PTV3 p2, PTV3 n, std::uint32_t mat)
        {
            TriInput t{};
            t.v0[0]=p0.x; t.v0[1]=p0.y; t.v0[2]=p0.z;
            t.v1[0]=p1.x; t.v1[1]=p1.y; t.v1[2]=p1.z;
            t.v2[0]=p2.x; t.v2[1]=p2.y; t.v2[2]=p2.z;
            t.n0[0]=n.x; t.n0[1]=n.y; t.n0[2]=n.z;
            t.n1[0]=n.x; t.n1[1]=n.y; t.n1[2]=n.z;
            t.n2[0]=n.x; t.n2[1]=n.y; t.n2[2]=n.z;
            t.material = mat;
            tris.push_back(t);
        }
        void scAddQuad(std::vector<TriInput>& tris, PTV3 a, PTV3 b, PTV3 c, PTV3 d, PTV3 n, std::uint32_t mat)
        {
            scAddTri(tris, a, b, c, n, mat);
            scAddTri(tris, a, c, d, n, mat);
        }
        void scAddBox(std::vector<TriInput>& tris, PTV3 mn, PTV3 mx, std::uint32_t mat)
        {
            scAddQuad(tris, {mn.x,mn.y,mx.z},{mx.x,mn.y,mx.z},{mx.x,mx.y,mx.z},{mn.x,mx.y,mx.z}, {0,0,1},  mat);
            scAddQuad(tris, {mx.x,mn.y,mn.z},{mn.x,mn.y,mn.z},{mn.x,mx.y,mn.z},{mx.x,mx.y,mn.z}, {0,0,-1}, mat);
            scAddQuad(tris, {mx.x,mn.y,mx.z},{mx.x,mn.y,mn.z},{mx.x,mx.y,mn.z},{mx.x,mx.y,mx.z}, {1,0,0},  mat);
            scAddQuad(tris, {mn.x,mn.y,mn.z},{mn.x,mn.y,mx.z},{mn.x,mx.y,mx.z},{mn.x,mx.y,mn.z}, {-1,0,0}, mat);
            scAddQuad(tris, {mn.x,mx.y,mx.z},{mx.x,mx.y,mx.z},{mx.x,mx.y,mn.z},{mn.x,mx.y,mn.z}, {0,1,0},  mat);
            scAddQuad(tris, {mn.x,mn.y,mn.z},{mx.x,mn.y,mn.z},{mx.x,mn.y,mx.z},{mn.x,mn.y,mx.z}, {0,-1,0}, mat);
        }
        std::uint32_t scAddMat(std::vector<MaterialInput>& mats,
                               float r, float g_, float b, float er, float eg, float eb)
        {
            MaterialInput m{};
            m.baseColor[0]=r; m.baseColor[1]=g_; m.baseColor[2]=b; m.baseColor[3]=1.0f;
            m.emissive[0]=er; m.emissive[1]=eg; m.emissive[2]=eb;
            m.roughness=1.0f; m.metallic=0.0f; m.baseColorTexGL=0;
            mats.push_back(m);
            return (std::uint32_t)(mats.size() - 1);
        }
    }

    void LoadCornellBoxScene()
    {
        if (!g.inited) return;
        g.settings.uniformEnv = true;
        g.settings.envConst = 0.0f;

        std::vector<TriInput> tris;
        std::vector<MaterialInput> mats;

        const std::uint32_t mWhite = scAddMat(mats, 0.73f, 0.73f, 0.73f, 0,0,0);
        const std::uint32_t mRed   = scAddMat(mats, 0.63f, 0.065f, 0.05f, 0,0,0);
        const std::uint32_t mGreen = scAddMat(mats, 0.14f, 0.45f, 0.091f, 0,0,0);
        const std::uint32_t mLight = scAddMat(mats, 0,0,0, 18.0f, 18.0f, 18.0f);

        const float L=-1, R=1, B=-1, T=1, BK=1, FR=-1;
        scAddQuad(tris, {L,B,FR},{R,B,FR},{R,B,BK},{L,B,BK}, {0,1,0},  mWhite);
        scAddQuad(tris, {L,T,BK},{R,T,BK},{R,T,FR},{L,T,FR}, {0,-1,0}, mWhite);
        scAddQuad(tris, {L,B,BK},{R,B,BK},{R,T,BK},{L,T,BK}, {0,0,-1}, mWhite);
        scAddQuad(tris, {L,B,FR},{L,B,BK},{L,T,BK},{L,T,FR}, {1,0,0},  mRed);
        scAddQuad(tris, {R,B,BK},{R,B,FR},{R,T,FR},{R,T,BK}, {-1,0,0}, mGreen);

        const float ly = T - 0.002f;
        scAddQuad(tris, {-0.3f,ly,0.3f},{0.3f,ly,0.3f},{0.3f,ly,-0.3f},{-0.3f,ly,-0.3f}, {0,-1,0}, mLight);

        scAddBox(tris, {-0.55f,-1.0f,0.0f}, {-0.05f,-0.3f,0.5f}, mWhite);

        UploadScene(tris.data(), tris.size(), mats.data(), mats.size());
        std::fprintf(stderr, "[PT] Cornell box loaded: %zu tris, %zu mats. Frame from ~(0,0,-4) looking +Z.\n",
            tris.size(), mats.size());
    }

    void LoadFurnaceTestScene()
    {
        if (!g.inited) return;
        g.settings.uniformEnv = true;
        g.settings.envConst = 0.5f;

        std::vector<TriInput> tris;
        std::vector<MaterialInput> mats;

        const std::uint32_t mWhite = scAddMat(mats, 1.0f, 1.0f, 1.0f, 0,0,0);
        scAddBox(tris, {-0.5f,-0.5f,-0.5f}, {0.5f,0.5f,0.5f}, mWhite);

        UploadScene(tris.data(), tris.size(), mats.data(), mats.size());
        std::fprintf(stderr, "[PT] Furnace test loaded: white box in uniform env=%.3f. Box should be invisible.\n",
            g.settings.envConst);
    }

    namespace
    {
        void scAddIcosphere(std::vector<TriInput>& tris, PTV3 c, float r, int subdiv, std::uint32_t mat)
        {
            struct V3 { double x, y, z; };
            const double t = (1.0 + std::sqrt(5.0)) / 2.0;
            std::vector<V3> v = {
                {-1,  t, 0}, { 1,  t, 0}, {-1, -t, 0}, { 1, -t, 0},
                { 0, -1,  t}, { 0,  1,  t}, { 0, -1, -t}, { 0,  1, -t},
                { t, 0, -1}, { t, 0,  1}, {-t, 0, -1}, {-t, 0,  1} };
            auto normalize = [](V3 a) { const double l = std::sqrt(a.x*a.x + a.y*a.y + a.z*a.z); return V3{ a.x/l, a.y/l, a.z/l }; };
            for (auto& p : v) p = normalize(p);
            std::vector<std::array<std::uint32_t, 3>> f = {
                {0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},
                {1,5,9},{5,11,4},{11,10,2},{10,7,6},{7,1,8},
                {3,9,4},{3,4,2},{3,2,6},{3,6,8},{3,8,9},
                {4,9,5},{2,4,11},{6,2,10},{8,6,7},{9,8,1} };
            for (int s = 0; s < subdiv; ++s)
            {
                std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> mid;
                auto midpoint = [&](std::uint32_t a, std::uint32_t b) -> std::uint32_t
                {
                    const auto key = std::make_pair(std::min(a, b), std::max(a, b));
                    auto it = mid.find(key);
                    if (it != mid.end()) return it->second;
                    const V3 m = normalize({ (v[a].x + v[b].x) * 0.5, (v[a].y + v[b].y) * 0.5, (v[a].z + v[b].z) * 0.5 });
                    v.push_back(m);
                    const std::uint32_t idx = (std::uint32_t)(v.size() - 1);
                    mid.emplace(key, idx);
                    return idx;
                };
                std::vector<std::array<std::uint32_t, 3>> nf;
                nf.reserve(f.size() * 4);
                for (const auto& tri : f)
                {
                    const std::uint32_t a = midpoint(tri[0], tri[1]);
                    const std::uint32_t b = midpoint(tri[1], tri[2]);
                    const std::uint32_t cc = midpoint(tri[2], tri[0]);
                    nf.push_back({ tri[0], a, cc });
                    nf.push_back({ tri[1], b, a });
                    nf.push_back({ tri[2], cc, b });
                    nf.push_back({ a, b, cc });
                }
                f.swap(nf);
            }
            for (const auto& tri : f)
            {
                PTV3 p[3];
                for (int k = 0; k < 3; ++k)
                    p[k] = { (float)(c.x + r * v[tri[k]].x), (float)(c.y + r * v[tri[k]].y), (float)(c.z + r * v[tri[k]].z) };
                const float e1[3]{ p[1].x - p[0].x, p[1].y - p[0].y, p[1].z - p[0].z };
                const float e2[3]{ p[2].x - p[0].x, p[2].y - p[0].y, p[2].z - p[0].z };
                PTV3 n{ e1[1]*e2[2] - e1[2]*e2[1], e1[2]*e2[0] - e1[0]*e2[2], e1[0]*e2[1] - e1[1]*e2[0] };
                const float nl = std::sqrt(n.x*n.x + n.y*n.y + n.z*n.z);
                n = { n.x / nl, n.y / nl, n.z / nl };
                const PTV3 cen{ (p[0].x + p[1].x + p[2].x) / 3.0f - c.x, (p[0].y + p[1].y + p[2].y) / 3.0f - c.y, (p[0].z + p[1].z + p[2].z) / 3.0f - c.z };
                if (n.x*cen.x + n.y*cen.y + n.z*cen.z < 0.0f) n = { -n.x, -n.y, -n.z };
                scAddTri(tris, p[0], p[1], p[2], n, mat);
            }
        }

        constexpr float kAtriumEmission = 180.0f;

        void buildAtrium(std::vector<TriInput>& tris, std::vector<MaterialInput>& mats)
        {
            const float L = 2.0f;
            const float XL = -0.8f * L, XR = 0.8f * L, YB = 0.0f, YT = 0.9f * L, ZF = 0.0f, ZB = 2.2f * L;

            const std::uint32_t mFloor    = scAddMat(mats, 0.55f, 0.55f, 0.55f, 0,0,0);
            const std::uint32_t mCeiling  = scAddMat(mats, 0.80f, 0.80f, 0.80f, 0,0,0);
            const std::uint32_t mEntrance = scAddMat(mats, 0.45f, 0.45f, 0.45f, 0,0,0);
            const std::uint32_t mBack     = scAddMat(mats, 0.12f, 0.35f, 0.65f, 0,0,0);
            const std::uint32_t mLeft     = scAddMat(mats, 0.60f, 0.45f, 0.15f, 0,0,0);
            const std::uint32_t mRight    = scAddMat(mats, 0.15f, 0.45f, 0.50f, 0,0,0);
            const std::uint32_t mPillar   = scAddMat(mats, 0.10f, 0.10f, 0.12f, 0,0,0);
            const std::uint32_t mSphere   = scAddMat(mats, 0.85f, 0.85f, 0.80f, 0,0,0);
            const std::uint32_t mSlab     = scAddMat(mats, 0.30f, 0.50f, 0.25f, 0,0,0);
            const std::uint32_t mPartition= scAddMat(mats, 0.40f, 0.30f, 0.45f, 0,0,0);
            const std::uint32_t mLight    = scAddMat(mats, 0,0,0, kAtriumEmission, kAtriumEmission, kAtriumEmission);

            scAddQuad(tris, {XL,YB,ZF},{XR,YB,ZF},{XR,YB,ZB},{XL,YB,ZB}, {0,1,0},  mFloor);
            scAddQuad(tris, {XL,YT,ZB},{XR,YT,ZB},{XR,YT,ZF},{XL,YT,ZF}, {0,-1,0}, mCeiling);
            scAddQuad(tris, {XL,YB,ZF},{XL,YT,ZF},{XR,YT,ZF},{XR,YB,ZF}, {0,0,1},  mEntrance);
            scAddQuad(tris, {XL,YB,ZB},{XR,YB,ZB},{XR,YT,ZB},{XL,YT,ZB}, {0,0,-1}, mBack);
            scAddQuad(tris, {XL,YB,ZF},{XL,YB,ZB},{XL,YT,ZB},{XL,YT,ZF}, {1,0,0},  mLeft);
            scAddQuad(tris, {XR,YB,ZB},{XR,YB,ZF},{XR,YT,ZF},{XR,YT,ZB}, {-1,0,0}, mRight);

            scAddBox(tris, {0.55f*L, YB, 1.025f*L}, {0.70f*L, YT, 1.175f*L}, mPillar);
            scAddIcosphere(tris, {0.25f*L, 0.22f*L, 1.10f*L}, 0.22f*L, 3, mSphere);
            scAddBox(tris, {-0.35f*L, YB, 1.575f*L}, {0.35f*L, 0.12f*L, 1.925f*L}, mSlab);
            scAddBox(tris, {-0.8f*L, YB, 1.43f*L}, {-0.25f*L, 0.45f*L, 1.47f*L}, mPartition);
            const float ex = XR - 0.002f;
            scAddQuad(tris, {ex, 0.67f*L, 0.70f*L}, {ex, 0.67f*L, 1.50f*L}, {ex, 0.73f*L, 1.50f*L}, {ex, 0.73f*L, 0.70f*L}, {-1,0,0}, mLight);
        }
    }

    void LoadAtriumScene()
    {
        if (!g.inited) return;
        g.settings.uniformEnv = true;
        g.settings.envConst = 0.0f;

        std::vector<TriInput> tris;
        std::vector<MaterialInput> mats;
        buildAtrium(tris, mats);
        {
            std::uint64_t h = 14695981039346656037ull;
            auto mix = [&](const void* data, std::size_t n)
            {
                const unsigned char* p = static_cast<const unsigned char*>(data);
                for (std::size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
            };
            mix(tris.data(), tris.size() * sizeof(TriInput));
            mix(mats.data(), mats.size() * sizeof(MaterialInput));
            std::fprintf(stderr, "[PT] Atrium geometry fnv1a64(std)=%016llx tris=%zu mats=%zu\n",
                (unsigned long long)h, tris.size(), mats.size());
        }
        UploadScene(tris.data(), tris.size(), mats.data(), mats.size());
        std::fprintf(stderr, "[PT] Atrium (scene B) loaded: %zu tris, %zu mats, emission %.3f.\n",
            tris.size(), mats.size(), (double)kAtriumEmission);
    }

    void DrawImGuiPanel()
    {
        if (!g.inited) return;

        static int s_lastFrame = -1;
        const int f = ImGui::GetFrameCount();
        if (s_lastFrame == f) return;
        s_lastFrame = f;

        ImGui::PushID("PathTracerGL");

        if (ImGui::Begin("Path Tracer"))
        {
            bool enabled = g.settings.enabled;
            if (ImGui::Checkbox("Enabled", &enabled))
                g.settings.enabled = enabled;

            ImGui::SameLine();
            if (ImGui::Checkbox("Pause rendering", &g.paused))
            {
                if (!g.paused) RequestReset();
            }

            ImGui::SameLine();
            if (ImGui::Button("Step"))
            {
                g.paused = true;
                g.stepOnce = true;
            }

            int spp = g.settings.sppPerFrame;
            if (ImGui::SliderInt("SPP / frame", &spp, 1, 8))
            {
                g.settings.sppPerFrame = spp;
                RequestReset();
            }

            int maxBounces = g.settings.maxBounces;
            if (ImGui::SliderInt("Max bounces", &maxBounces, 1, 16))
            {
                g.settings.maxBounces = maxBounces;
                RequestReset();
            }

            int rrMin = g.settings.rrMinBounces;
            if (ImGui::SliderInt("RR min bounces", &rrMin, 0, 8))
            {
                g.settings.rrMinBounces = rrMin;
                RequestReset();
            }

            if (ImGui::Checkbox("Next-event estimation (NEE)", &g.settings.useNEE))
                RequestReset();
            ImGui::SameLine();
            ImGui::BeginDisabled(!g.settings.useNEE);
            if (ImGui::Checkbox("MIS", &g.settings.useMIS))
                RequestReset();
            ImGui::EndDisabled();
            ImGui::TextDisabled("NEE+MIS off = Stage-2 brute force (bias reference)");

            float rs = g.settings.renderScale;
            if (ImGui::SliderFloat("Render scale", &rs, 0.25f, 1.0f, "%.2f"))
            {
                g.settings.renderScale = rs;
                RequestReset();
            }

            float ev = g.settings.exposureEV;
            if (ImGui::SliderFloat("Exposure (EV)", &ev, -6.0f, 6.0f, "%.2f"))
                g.settings.exposureEV = ev;

            int den = (int)g.settings.denoiser;
            const char* denItems[] = { "None", "Atrous (GL)" };
            if (ImGui::Combo("Denoiser", &den, denItems, 2))
                g.settings.denoiser = (Denoiser)den;

            int view = (int)g.settings.view;
            const char* viewItems[] = { "Denoised", "Accumulated", "Sample", "Albedo", "Normal", "Depth", "Rough/Metal" };
            if (ImGui::Combo("View", &view, viewItems, 7))
                g.settings.view = (DebugView)view;

            ImGui::Checkbox("Force test pattern", &g.forceTestPattern);

            if (ImGui::Button("Reset accumulation"))
                RequestReset();

            ImGui::Separator();
            ImGui::TextUnformatted("Stage 2 reference scenes:");
            if (ImGui::Button("Load Cornell Box")) LoadCornellBoxScene();
            ImGui::SameLine();
            if (ImGui::Button("Load Furnace Test")) LoadFurnaceTestScene();
            if (ImGui::Checkbox("Uniform const env", &g.settings.uniformEnv))
                RequestReset();
            if (g.settings.uniformEnv)
            {
                float ec = g.settings.envConst;
                if (ImGui::SliderFloat("Env radiance", &ec, 0.0f, 2.0f, "%.2f"))
                {
                    g.settings.envConst = ec;
                    RequestReset();
                }
            }

            ImGui::Separator();

            DrawKnobRegistryPanel();

            ImGui::Separator();

            ImGui::Text("Internal: %dx%d", g.stats.internalW, g.stats.internalH);
            ImGui::Text("OutTex(GL): %u", (unsigned)g.texOutputLDR);
            ImGui::Text("SPP accumulated: %llu", (unsigned long long)g.stats.sppAccumulated);

            ImGui::Text("Mesh scene: %s", g.hasScene ? "YES" : "NO");
            if (g.hasScene)
            {
                ImGui::Text("Triangles: %u", g.sceneTriCount);
                ImGui::Text("BVH nodes:  %u", g.sceneNodeCount);
                ImGui::Text("Materials:  %u", g.sceneMatCount);
                ImGui::Text("Emitters:   %u  (area %.4f)", g.emitterCount, g.totalEmitArea);
            }

            ImGui::Separator();
            ImGui::Text("Trace:      %.3f ms  (accumulate fused)", g.stats.msPathTrace);
            ImGui::Text("Denoise:    %.3f ms", g.stats.msDenoise);
            ImGui::Text("Tonemap:    %.3f ms", g.stats.msTonemap);
        }
        ImGui::End();

        ImGui::PopID();
    }

    void Render(int viewportW, int viewportH)
    {
        if (!g.inited) return;
        if (!g.settings.enabled) return;

        if (!EnsureResources(viewportW, viewportH))
            return;

        if (g.internalW < 1 || g.internalH < 1 || g.viewportW < 1 || g.viewportH < 1 ||
            !g.internalResValid || !g.outputResValid)
            return;

        if (g.forceTestPattern)
        {
            const unsigned char magenta[4] = { 255, 0, 255, 255 };

            glClearTexImage(g.texOutputLDR, 0, GL_RGBA, GL_UNSIGNED_BYTE, magenta);

            if (g.debugGLFrames > 0) DrainGLErrors("TestPattern(clear)");
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT);

            if (g.debugGLFrames > 0) --g.debugGLFrames;
            return;
        }

        g.tTrace.resolve((int)g.frameIndex);
        g.tDenoise.resolve((int)g.frameIndex);
        g.tTonemap.resolve((int)g.frameIndex);

        if (g.settings.resetAccumulation)
        {
            RunClear();
            g.sppAccum = 0;
            g.framesAccum = 0;
            g.settings.resetAccumulation = false;
        }
        const bool doTraceWork = (!g.paused) || g.stepOnce;
        if (!doTraceWork)
        {
            return;
        }
        g.stepOnce = false;

        g.tTrace.begin((int)g.frameIndex);
        RunTrace();
        g.tTrace.end((int)g.frameIndex);

        ++g.framesAccum;
        g.sppAccum += (std::uint64_t)std::max(1, g.settings.sppPerFrame);

        GLuint hdrForTonemap = g.texAccumHDR;
        if (g.settings.denoiser == Denoiser::AtrousGL)
        {
            g.tDenoise.begin((int)g.frameIndex);
            hdrForTonemap = RunAtrous(g.texAccumHDR);
            g.tDenoise.end((int)g.frameIndex);
        }

        g.tTonemap.begin((int)g.frameIndex);

        GLuint selectedHDR = hdrForTonemap;
        const int viewMode = (int)g.settings.view;
        if (g.settings.view == DebugView::Accumulated) selectedHDR = g.texAccumHDR;
        if (g.settings.view == DebugView::Sample)      selectedHDR = g.texSampleHDR;

        RunTonemap(selectedHDR, viewMode);
        g.tTonemap.end((int)g.frameIndex);

        g.stats.internalW = g.internalW;
        g.stats.internalH = g.internalH;
        g.stats.sppAccumulated = g.sppAccum;

        g.stats.msPathTrace = g.tTrace.lastMs;
        g.stats.msAccumulate = 0.0f;
        g.stats.msDenoise = (g.settings.denoiser == Denoiser::AtrousGL) ? g.tDenoise.lastMs : 0.0f;
        g.stats.msTonemap = g.tTonemap.lastMs;

        g.stats.usingMeshScene = g.hasScene;
        g.stats.triCount = g.sceneTriCount;
        g.stats.nodeCount = g.sceneNodeCount;
        g.stats.materialCount = g.sceneMatCount;

        if (g.debugGLFrames > 0) --g.debugGLFrames;
        ++g.frameIndex;
    }

    static bool ReadTex2D(GLuint tex, GLenum fmt, GLenum type, void* dst, const char* what)
    {
        if (tex == 0)
        {
            std::fprintf(stderr, "[PT][Harness] %s: texture not allocated\n", what);
            return false;
        }
        glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
        GLint prevPack = 4;
        glGetIntegerv(GL_PACK_ALIGNMENT, &prevPack);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glBindTexture(GL_TEXTURE_2D, tex);
        glGetTexImage(GL_TEXTURE_2D, 0, fmt, type, dst);
        glBindTexture(GL_TEXTURE_2D, 0);
        glPixelStorei(GL_PACK_ALIGNMENT, prevPack);
        return !DrainGLErrors(what);
    }

    static bool UploadTex2D(GLuint tex, int w, int h, GLenum fmt, GLenum type,
        const void* src, const char* what)
    {
        if (tex == 0)
        {
            std::fprintf(stderr, "[PT][Harness] %s: texture not allocated\n", what);
            return false;
        }
        GLint prevUnpack = 4;
        glGetIntegerv(GL_UNPACK_ALIGNMENT, &prevUnpack);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, fmt, type, src);
        glBindTexture(GL_TEXTURE_2D, 0);
        glPixelStorei(GL_UNPACK_ALIGNMENT, prevUnpack);
        return !DrainGLErrors(what);
    }

    bool ReadAccumHDR(std::vector<float>& outRGBA32F, int& outW, int& outH)
    {
        if (!g.inited || !g.internalResValid)
        {
            std::fprintf(stderr, "[PT][Harness] ReadAccumHDR: no internal resources\n");
            return false;
        }
        outW = g.internalW;
        outH = g.internalH;
        outRGBA32F.resize((std::size_t)outW * outH * 4);
        return ReadTex2D(g.texAccumHDR, GL_RGBA, GL_FLOAT, outRGBA32F.data(),
            "ReadAccumHDR");
    }

    bool ReadAOVs(std::vector<std::uint16_t>& outAlbedoRGBA16F,
        std::vector<std::uint16_t>& outNormalRG16F,
        std::vector<float>& outDepthR32F,
        std::vector<std::uint16_t>& outRoughMetalRG16F,
        int& outW, int& outH)
    {
        if (!g.inited || !g.internalResValid)
        {
            std::fprintf(stderr, "[PT][Harness] ReadAOVs: no internal resources\n");
            return false;
        }
        outW = g.internalW;
        outH = g.internalH;
        const std::size_t n = (std::size_t)outW * outH;
        outAlbedoRGBA16F.resize(n * 4);
        outNormalRG16F.resize(n * 2);
        outDepthR32F.resize(n);
        outRoughMetalRG16F.resize(n * 2);
        return ReadTex2D(g.texAlbedo, GL_RGBA, GL_HALF_FLOAT, outAlbedoRGBA16F.data(), "ReadAOVs(albedo)")
            && ReadTex2D(g.texNormal, GL_RG, GL_HALF_FLOAT, outNormalRG16F.data(), "ReadAOVs(normal)")
            && ReadTex2D(g.texDepth, GL_RED, GL_FLOAT, outDepthR32F.data(), "ReadAOVs(depth)")
            && ReadTex2D(g.texRoughMetal, GL_RG, GL_HALF_FLOAT, outRoughMetalRG16F.data(), "ReadAOVs(roughMetal)");
    }

    bool ReadOutputLDR(std::vector<std::uint8_t>& outRGBA8, int& outW, int& outH)
    {
        if (!g.inited || !g.outputResValid)
        {
            std::fprintf(stderr, "[PT][Harness] ReadOutputLDR: no output texture\n");
            return false;
        }
        outW = g.viewportW;
        outH = g.viewportH;
        outRGBA8.resize((std::size_t)outW * outH * 4);
        return ReadTex2D(g.texOutputLDR, GL_RGBA, GL_UNSIGNED_BYTE, outRGBA8.data(),
            "ReadOutputLDR");
    }

    bool LoadAccumFromCPU(const float* rgba32f, int internalW, int internalH,
        int viewportW, int viewportH)
    {
        if (!g.inited || !rgba32f || internalW < 1 || internalH < 1)
        {
            std::fprintf(stderr, "[PT][Harness] LoadAccumFromCPU: bad args/uninited\n");
            return false;
        }
        if (!EnsureResources(viewportW, viewportH))
        {
            std::fprintf(stderr, "[PT][Harness] LoadAccumFromCPU: allocation failed\n");
            return false;
        }
        if (g.internalW != internalW || g.internalH != internalH)
        {
            std::fprintf(stderr,
                "[PT][Harness] LoadAccumFromCPU: dim mismatch — data %dx%d vs internal "
                "%dx%d (viewport %dx%d @ renderScale %.3f). Grade jobs must carry the "
                "parent trace job's resolution AND render scale.\n",
                internalW, internalH, g.internalW, g.internalH,
                viewportW, viewportH, g.settings.renderScale);
            return false;
        }
        return UploadTex2D(g.texAccumHDR, internalW, internalH, GL_RGBA, GL_FLOAT,
            rgba32f, "LoadAccumFromCPU");
    }

    bool LoadAOVsFromCPU(const std::uint16_t* normalRG16F,
        const float* depthR32F,
        const std::uint16_t* albedoRGBA16F,
        const std::uint16_t* roughMetalRG16F,
        int internalW, int internalH)
    {
        if (!g.inited || !g.internalResValid || !normalRG16F || !depthR32F)
        {
            std::fprintf(stderr,
                "[PT][Harness] LoadAOVsFromCPU: uninited/unallocated or missing "
                "normal/depth guides (call LoadAccumFromCPU first)\n");
            return false;
        }
        if (g.internalW != internalW || g.internalH != internalH)
        {
            std::fprintf(stderr, "[PT][Harness] LoadAOVsFromCPU: dim mismatch %dx%d vs %dx%d\n",
                internalW, internalH, g.internalW, g.internalH);
            return false;
        }
        bool ok = UploadTex2D(g.texNormal, internalW, internalH, GL_RG, GL_HALF_FLOAT,
                normalRG16F, "LoadAOVsFromCPU(normal)")
            && UploadTex2D(g.texDepth, internalW, internalH, GL_RED, GL_FLOAT,
                depthR32F, "LoadAOVsFromCPU(depth)");
        if (ok && albedoRGBA16F)
            ok = UploadTex2D(g.texAlbedo, internalW, internalH, GL_RGBA, GL_HALF_FLOAT,
                albedoRGBA16F, "LoadAOVsFromCPU(albedo)");
        if (ok && roughMetalRG16F)
            ok = UploadTex2D(g.texRoughMetal, internalW, internalH, GL_RG, GL_HALF_FLOAT,
                roughMetalRG16F, "LoadAOVsFromCPU(roughMetal)");
        return ok;
    }

    bool RunGradeOnly()
    {
        if (!g.inited || !g.internalResValid || !g.outputResValid)
        {
            std::fprintf(stderr, "[PT][Harness] RunGradeOnly: resources not ready "
                "(call LoadAccumFromCPU first)\n");
            return false;
        }
        GLuint hdr = g.texAccumHDR;
        if (g.settings.denoiser == Denoiser::AtrousGL)
            hdr = RunAtrous(g.texAccumHDR);
        RunTonemap(hdr, (int)DebugView::Accumulated);
        return !DrainGLErrors("RunGradeOnly");
    }

    bool SetKnob(const char* id, float value)
    {
        if (!g.inited || !id)
        {
            std::fprintf(stderr, "[PT][Harness] SetKnob: uninited or null id\n");
            return false;
        }
        for (auto& k : g_knobs)
        {
            if (k.id != id) continue;
            switch (k.type)
            {
            case KnobType::Scalar:
                if (k.periodic)
                {
                    const float range = k.maxVal - k.minVal;
                    float t = (range > 0.0f) ? std::fmod(value - k.minVal, range) : 0.0f;
                    if (t < 0.0f) t += range;
                    k.scalar = k.minVal + t;
                }
                else
                {
                    k.scalar = std::clamp(value, k.minVal, k.maxVal);
                }
                break;
            case KnobType::Enum:
            {
                const int idx = (int)std::lround(value);
                if (idx < 0 || idx >= (int)k.enumOptions.size())
                {
                    std::fprintf(stderr,
                        "[PT][Harness] SetKnob('%s'): enum index %d out of range [0,%d)\n",
                        id, idx, (int)k.enumOptions.size());
                    return false;
                }
                k.enumIndex = idx;
                break;
            }
            case KnobType::Color:
                std::fprintf(stderr,
                    "[PT][Harness] SetKnob('%s'): Color knobs are not settable through "
                    "the scalar API (none exist in the registry today)\n", id);
                return false;
            }
            OnKnobChanged(k);
            return true;
        }
        std::fprintf(stderr, "[PT][Harness] SetKnob: unknown knob id '%s'\n", id);
        return false;
    }

    bool GetKnob(const char* id, float& outValue)
    {
        if (!g.inited || !id) return false;
        for (const auto& k : g_knobs)
        {
            if (k.id != id) continue;
            outValue = (k.type == KnobType::Enum) ? (float)k.enumIndex : k.scalar;
            return true;
        }
        std::fprintf(stderr, "[PT][Harness] GetKnob: unknown knob id '%s'\n", id);
        return false;
    }

    bool GetKnobInfo(const char* id, KnobInfo& outInfo)
    {
        if (!g.inited || !id) return false;
        for (const auto& k : g_knobs)
        {
            if (k.id != id) continue;
            KnobInfo info{};
            info.periodic = k.periodic;
            info.stage = (k.stage == KnobStage::InTrace) ? KnobInfoStage::InTrace
                                                         : KnobInfoStage::PostAccum;
            switch (k.type)
            {
            case KnobType::Scalar:
                info.type = KnobValueType::Scalar;
                info.minVal = k.minVal;
                info.maxVal = k.maxVal;
                info.defaultVal = k.defaultVal;
                break;
            case KnobType::Enum:
                info.type = KnobValueType::Enum;
                info.enumOptionCount = (int)k.enumOptions.size();
                info.minVal = 0.0f;
                info.maxVal = (float)((int)k.enumOptions.size() - 1);
                info.defaultVal = k.defaultVal;
                break;
            case KnobType::Color:
                info.type = KnobValueType::Color;
                break;
            }
            outInfo = info;
            return true;
        }
        std::fprintf(stderr, "[PT][Harness] GetKnobInfo: unknown knob id '%s'\n", id);
        return false;
    }

    void SetSeed(std::uint32_t seed)
    {
        if (g_harnessSeed == seed) return;
        g_harnessSeed = seed;
        RequestReset();
    }

    std::uint32_t GetSeed()
    {
        return g_harnessSeed;
    }
}
