// EXR read and write, payload hashing and the environment record stamped into sidecars.

#include "harness_io.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  define NOMINMAX
#  include <windows.h>
#else
#  include <cstdlib>
#  include <unistd.h>
#  define _popen popen
#  define _pclose pclose
#endif

#define TINYEXR_IMPLEMENTATION
#define TINYEXR_USE_MINIZ 1
#include <tinyexr/tinyexr.h>

std::string Fnv1a64Hex(std::uint64_t h)
{
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h);
    return buf;
}

std::uint16_t FloatToHalfBits(float f)
{
    std::uint32_t x;
    std::memcpy(&x, &f, 4);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    std::uint32_t mant = x & 0x007FFFFFu;
    const std::uint32_t exp8 = (x >> 23) & 0xFFu;

    if (exp8 == 0xFFu)
        return (std::uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));

    int exp = (int)exp8 - 127 + 15;
    if (exp >= 31)
        return (std::uint16_t)(sign | 0x7C00u);

    if (exp <= 0)
    {
        if (exp < -10) return (std::uint16_t)sign;
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        std::uint32_t half = mant >> shift;
        const std::uint32_t rem = mant & ((1u << shift) - 1u);
        const std::uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return (std::uint16_t)(sign | half);
    }

    std::uint32_t half = ((std::uint32_t)exp << 10) | (mant >> 13);
    const std::uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return (std::uint16_t)(sign | half);
}

float HalfBitsToFloat(std::uint16_t h)
{
    const std::uint32_t sign = (std::uint32_t)(h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t mant = h & 0x03FFu;
    std::uint32_t x;

    if (exp == 0)
    {
        if (mant == 0)
        {
            x = sign;
        }
        else
        {
            int e = -1;
            do { ++e; mant <<= 1; } while ((mant & 0x0400u) == 0);
            mant &= 0x03FFu;
            x = sign | ((std::uint32_t)(127 - 15 - e) << 23) | (mant << 13);
        }
    }
    else if (exp == 31)
    {
        x = sign | 0x7F800000u | (mant << 13);
    }
    else
    {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }

    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

bool WriteExrPlanar(const std::string& path, int w, int h,
    const std::vector<ExrChannel>& channels)
{
    if (w < 1 || h < 1 || channels.empty())
    {
        std::fprintf(stderr, "[IO] WriteExrPlanar(%s): bad args\n", path.c_str());
        return false;
    }
    for (std::size_t i = 1; i < channels.size(); ++i)
    {
        if (channels[i - 1].name >= channels[i].name)
        {
            std::fprintf(stderr, "[IO] WriteExrPlanar(%s): channels not in strict "
                "alphabetical order ('%s' >= '%s')\n", path.c_str(),
                channels[i - 1].name.c_str(), channels[i].name.c_str());
            return false;
        }
    }

    const int nch = (int)channels.size();

    EXRHeader header;
    InitEXRHeader(&header);
    EXRImage image;
    InitEXRImage(&image);

    std::vector<unsigned char*> imgPtrs(nch);
    for (int c = 0; c < nch; ++c)
        imgPtrs[c] = (unsigned char*)channels[c].data;
    image.images = imgPtrs.data();
    image.num_channels = nch;
    image.width = w;
    image.height = h;

    std::vector<EXRChannelInfo> chInfo(nch);
    std::vector<int> inTypes(nch), fileTypes(nch);
    for (int c = 0; c < nch; ++c)
    {
        std::memset(chInfo[c].name, 0, sizeof(chInfo[c].name));
        std::strncpy(chInfo[c].name, channels[c].name.c_str(), 254);
        inTypes[c] = TINYEXR_PIXELTYPE_FLOAT;
        fileTypes[c] = channels[c].storeHalf ? TINYEXR_PIXELTYPE_HALF
                                             : TINYEXR_PIXELTYPE_FLOAT;
    }
    header.num_channels = nch;
    header.channels = chInfo.data();
    header.pixel_types = inTypes.data();
    header.requested_pixel_types = fileTypes.data();
    header.compression_type = TINYEXR_COMPRESSIONTYPE_ZIP;

    const char* err = nullptr;
    const int ret = SaveEXRImageToFile(&image, &header, path.c_str(), &err);
    if (ret != TINYEXR_SUCCESS)
    {
        std::fprintf(stderr, "[IO] WriteExrPlanar(%s): %s (code %d)\n",
            path.c_str(), err ? err : "unknown error", ret);
        FreeEXRErrorMessage(err);
        return false;
    }
    return true;
}

bool ReadExrChannels(const std::string& path, int& w, int& h,
    const std::vector<std::string>& names,
    std::vector<std::vector<float>>& out)
{
    EXRVersion version;
    if (ParseEXRVersionFromFile(&version, path.c_str()) != TINYEXR_SUCCESS)
    {
        std::fprintf(stderr, "[IO] ReadExrChannels(%s): not an EXR\n", path.c_str());
        return false;
    }

    const char* err = nullptr;
    EXRHeader header;
    InitEXRHeader(&header);
    if (ParseEXRHeaderFromFile(&header, &version, path.c_str(), &err) != TINYEXR_SUCCESS)
    {
        std::fprintf(stderr, "[IO] ReadExrChannels(%s): header: %s\n",
            path.c_str(), err ? err : "?");
        FreeEXRErrorMessage(err);
        return false;
    }
    for (int c = 0; c < header.num_channels; ++c)
        header.requested_pixel_types[c] = TINYEXR_PIXELTYPE_FLOAT;

    EXRImage image;
    InitEXRImage(&image);
    if (LoadEXRImageFromFile(&image, &header, path.c_str(), &err) != TINYEXR_SUCCESS)
    {
        std::fprintf(stderr, "[IO] ReadExrChannels(%s): load: %s\n",
            path.c_str(), err ? err : "?");
        FreeEXRErrorMessage(err);
        FreeEXRHeader(&header);
        return false;
    }

    w = image.width;
    h = image.height;
    const std::size_t n = (std::size_t)w * h;

    bool ok = true;
    out.assign(names.size(), {});
    for (std::size_t i = 0; i < names.size(); ++i)
    {
        int found = -1;
        for (int c = 0; c < header.num_channels; ++c)
        {
            if (names[i] == header.channels[c].name) { found = c; break; }
        }
        if (found < 0)
        {
            std::fprintf(stderr, "[IO] ReadExrChannels(%s): missing channel '%s'\n",
                path.c_str(), names[i].c_str());
            ok = false;
            break;
        }
        const float* src = (const float*)image.images[found];
        out[i].assign(src, src + n);
    }

    FreeEXRImage(&image);
    FreeEXRHeader(&header);
    return ok;
}

namespace
{
    std::string RunCommandCapture(const std::string& cmd)
    {
        std::string result;
        FILE* pipe = _popen(cmd.c_str(), "r");
        if (!pipe) return result;
        char buf[512];
        while (std::fgets(buf, sizeof(buf), pipe)) result += buf;
        _pclose(pipe);
        while (!result.empty() && (result.back() == '\n' || result.back() == '\r'))
            result.pop_back();
        return result;
    }

    std::filesystem::path ExeDir()
    {
#if defined(_WIN32)
        char buf[MAX_PATH] = {};
        GetModuleFileNameA(nullptr, buf, MAX_PATH);
        return std::filesystem::path(buf).parent_path();
#else
        char buf[4096] = {};
        const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
        if (n > 0) return std::filesystem::path(std::string(buf, (std::size_t)n)).parent_path();
        return std::filesystem::current_path();
#endif
    }
}

HarnessEnv CaptureHarnessEnv(const std::string& glVendor,
    const std::string& glRenderer, const std::string& glVersion)
{
    HarnessEnv env;
    env.harnessVersion = "0.3.0-M3";
    env.glVendor = glVendor;
    env.glRenderer = glRenderer;
    env.glVersion = glVersion;

    {
        std::time_t t = std::time(nullptr);
        std::tm tm{};
#if defined(_WIN32)
        gmtime_s(&tm, &t);
#else
        gmtime_r(&t, &tm);
#endif
        char buf[32];
        std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
        env.timestampUtc = buf;
    }

    env.libDir = "unavailable";
    env.gitCommit = "unavailable";
    env.ptSourceFnv = "unavailable";
    std::error_code ec;
    std::filesystem::path lib = ExeDir() / ".." / ".." / ".." / ".." / "AidsEngineLib";
    lib = std::filesystem::weakly_canonical(lib, ec);
#if !defined(_WIN32)
    {
        const char* envLib = std::getenv("AIDS_LIB_DIR");
        if (envLib && *envLib)
        {
            lib = std::filesystem::weakly_canonical(std::filesystem::path(envLib), ec);
        }
        else
        {
            std::filesystem::path probe = ExeDir();
            for (int up = 0; up < 8 && !probe.empty(); ++up)
            {
                std::error_code ec2;
                const std::filesystem::path cand = probe / "AidsEngineLib";
                if (std::filesystem::exists(cand / "src" / "render" / "pathtracer" / "PathTracerGL.cpp", ec2))
                {
                    lib = std::filesystem::weakly_canonical(cand, ec);
                    break;
                }
                probe = probe.parent_path();
            }
        }
    }
#endif
    const std::filesystem::path ptSrc = lib / "src" / "render" / "pathtracer" / "PathTracerGL.cpp";
    if (!ec && std::filesystem::exists(ptSrc, ec))
    {
        env.libDir = lib.string();

        std::ifstream f(ptSrc, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(f)),
            std::istreambuf_iterator<char>());
        if (!bytes.empty())
            env.ptSourceFnv = Fnv1a64Hex(Fnv1a64(bytes.data(), bytes.size()));

        const std::string q = "\"" + env.libDir + "\"";
#if defined(_WIN32)
        const std::string devnull = " 2>nul";
#else
        const std::string devnull = " 2>/dev/null";
#endif
        const std::string commit =
            RunCommandCapture("git -C " + q + " rev-parse HEAD" + devnull);
        if (commit.size() >= 7 && commit.find(' ') == std::string::npos)
        {
            env.gitCommit = commit;
            const std::string status =
                RunCommandCapture("git -C " + q + " status --porcelain -uno" + devnull);
            env.gitDirty = status.empty() ? 0 : 1;
        }
    }
    return env;
}
