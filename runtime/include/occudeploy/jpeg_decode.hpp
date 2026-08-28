#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace occudeploy {

struct RgbImage {
  int width{0};
  int height{0};
  std::vector<unsigned char> pixels;
};

bool decode_jpeg(std::string const& path, RgbImage* image,
                 std::string* error = nullptr);

// Decode JPEG bytes in memory (e.g. sensor_msgs/CompressedImage.data).
bool decode_jpeg_buffer(unsigned char const* data, std::size_t size,
                        RgbImage* image, std::string* error = nullptr);

}  // namespace occudeploy
