#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gn10_edf_matcher/types.hpp"

namespace gn10::edf_matcher {

struct EdfUint8Volume {
    EdfMetadata header{};
    std::vector<std::uint8_t> data;

    bool empty() const
    {
        return data.empty();
    }
};

bool isEdfUint8File(const std::string& path);
bool loadEdfUint8Binary(const std::string& path, EdfUint8Volume& out);
bool saveEdfUint8Binary(const std::string& path, const EdfUint8Volume& volume);

}  // namespace gn10::edf_matcher