#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

inline std::uint64_t Fnv1a64(const void* data, std::size_t n)
{
    const unsigned char* p = static_cast<const unsigned char*>(data);
    // Not the standard FNV-1a offset basis. Every recorded hash depends on this value.
    std::uint64_t h = 1469598103934665603ull;
    for (std::size_t i = 0; i < n; ++i)
    {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

std::string Fnv1a64Hex(std::uint64_t h);

std::uint16_t FloatToHalfBits(float f);
float HalfBitsToFloat(std::uint16_t h);

struct ExrChannel
{
    std::string name;
    const float* data;
    bool storeHalf;
};

bool WriteExrPlanar(const std::string& path, int w, int h,
    const std::vector<ExrChannel>& channels);

bool ReadExrChannels(const std::string& path, int& w, int& h,
    const std::vector<std::string>& names,
    std::vector<std::vector<float>>& out);

struct HarnessEnv
{
    std::string harnessVersion;
    std::string timestampUtc;
    std::string glVendor, glRenderer, glVersion;
    std::string libDir;
    std::string gitCommit;
    int gitDirty = -1;
    std::string ptSourceFnv;
};

HarnessEnv CaptureHarnessEnv(const std::string& glVendor,
    const std::string& glRenderer, const std::string& glVersion);
