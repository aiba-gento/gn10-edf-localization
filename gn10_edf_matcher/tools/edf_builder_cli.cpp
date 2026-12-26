#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "gn10_edf_matcher/edf_builder.hpp"

namespace {

// Minimal PCL-free PCD loader (ASCII and binary float XYZ) kept private to the CLI tool.
bool loadPcdXYZ(const std::string& path, std::vector<gn10::edf_matcher::Point3f>& out_points) {
    out_points.clear();
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;

    std::vector<std::string> fields;
    std::vector<int> sizes, counts;
    size_t n_pts = 0;
    std::string data_type;

    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream iss(line);
        std::string key;
        iss >> key;
        if (key == "FIELDS") {
            std::string f;
            while (iss >> f) fields.push_back(f);
        } else if (key == "SIZE") {
            int s;
            while (iss >> s) sizes.push_back(s);
        } else if (key == "COUNT") {
            int c;
            while (iss >> c) counts.push_back(c);
        } else if (key == "POINTS") {
            iss >> n_pts;
        } else if (key == "DATA") {
            iss >> data_type;
            break;
        }
    }
    if (n_pts == 0 || fields.empty() || sizes.size() != fields.size()) return false;
    if (counts.size() != fields.size()) counts.assign(fields.size(), 1);

    int off_x = -1, off_y = -1, off_z = -1;
    int ix = -1, iy = -1, iz = -1;
    int stride = 0;
    for (size_t i = 0; i < fields.size(); ++i) {
        if (fields[i] == "x") { off_x = stride; ix = static_cast<int>(i); }
        else if (fields[i] == "y") { off_y = stride; iy = static_cast<int>(i); }
        else if (fields[i] == "z") { off_z = stride; iz = static_cast<int>(i); }
        stride += sizes[i] * counts[i];
    }
    if (off_x < 0 || off_y < 0 || off_z < 0 || stride <= 0) return false;

    out_points.reserve(n_pts);
    if (data_type == "binary") {
        std::vector<uint8_t> raw(n_pts * static_cast<size_t>(stride));
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        const size_t got = static_cast<size_t>(ifs.gcount()) / static_cast<size_t>(stride);
        for (size_t i = 0; i < got; ++i) {
            const uint8_t* ptr = raw.data() + i * static_cast<size_t>(stride);
            float x = 0.0f, y = 0.0f, z = 0.0f;
            std::memcpy(&x, ptr + off_x, 4);
            std::memcpy(&y, ptr + off_y, 4);
            std::memcpy(&z, ptr + off_z, 4);
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                out_points.push_back({x, y, z});
            }
        }
        return !out_points.empty();
    }
    if (data_type == "ascii") {
        const int max_idx = std::max({ix, iy, iz});
        while (std::getline(ifs, line)) {
            std::istringstream iss(line);
            std::vector<float> vals;
            float v = 0.0f;
            while (iss >> v) vals.push_back(v);
            if (static_cast<int>(vals.size()) > max_idx) {
                const float x = vals[ix], y = vals[iy], z = vals[iz];
                if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                    out_points.push_back({x, y, z});
                }
            }
        }
        return !out_points.empty();
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: edf_builder_cli <input.pcd> <output.edf8> [res=0.10] [max_dist=1.0] [pad=2.0]\n";
        return 1;
    }
    const std::string in_pcd  = argv[1];
    const std::string out_edf = argv[2];
    gn10::edf_matcher::EdfBuildConfig cfg{};
    if (argc >= 4) cfg.resolution_m = std::stof(argv[3]);
    if (argc >= 5) cfg.max_dist_m   = std::stof(argv[4]);
    if (argc >= 6) cfg.padding_m    = std::stof(argv[5]);

    std::vector<gn10::edf_matcher::Point3f> pts;
    if (!loadPcdXYZ(in_pcd, pts)) {
        std::cerr << "[edf_builder_cli] Failed to load PCD: " << in_pcd << "\n";
        return 1;
    }

    const auto t0 = std::chrono::high_resolution_clock::now();
    if (!gn10::edf_matcher::buildEdf(pts.data(), pts.size(), cfg, out_edf)) {
        std::cerr << "[edf_builder_cli] Failed to build EDF\n";
        return 1;
    }
    const auto t1 = std::chrono::high_resolution_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "[edf_builder_cli] Built " << out_edf << " from " << pts.size()
              << " pts in " << ms << " ms\n";
    return 0;
}
