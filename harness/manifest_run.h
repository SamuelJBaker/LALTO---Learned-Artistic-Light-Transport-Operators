#pragma once
#include <string>

int RunManifest(const std::string& manifestPath,
    const std::string& glVendor,
    const std::string& glRenderer,
    const std::string& glVersion);
