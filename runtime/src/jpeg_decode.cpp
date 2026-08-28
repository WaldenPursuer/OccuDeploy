#include "occudeploy/jpeg_decode.hpp"

#include <jpeglib.h>

#include <cstdio>
#include <setjmp.h>

namespace occudeploy {
namespace {

struct ErrorManager {
  jpeg_error_mgr base;
  jmp_buf jump;
  char message[JMSG_LENGTH_MAX]{};
};

void on_error(j_common_ptr common) {
  auto* error = reinterpret_cast<ErrorManager*>(common->err);
  (*common->err->format_message)(common, error->message);
  longjmp(error->jump, 1);
}

bool decode_jpeg_from_source(
    jpeg_decompress_struct* decoder, RgbImage* image,
    std::string* error_message) {
  jpeg_read_header(decoder, TRUE);
  decoder->out_color_space = JCS_RGB;
  jpeg_start_decompress(decoder);
  image->width = static_cast<int>(decoder->output_width);
  image->height = static_cast<int>(decoder->output_height);
  image->pixels.resize(static_cast<std::size_t>(image->width) *
                       image->height * 3);
  while (decoder->output_scanline < decoder->output_height) {
    JSAMPROW row = image->pixels.data() +
                   static_cast<std::size_t>(decoder->output_scanline) *
                       image->width * 3;
    jpeg_read_scanlines(decoder, &row, 1);
  }
  jpeg_finish_decompress(decoder);
  return true;
}

}  // namespace

bool decode_jpeg(std::string const& path, RgbImage* image,
                 std::string* error_message) {
  if (!image) return false;
  FILE* file = std::fopen(path.c_str(), "rb");
  if (!file) {
    if (error_message) *error_message = "cannot open " + path;
    return false;
  }
  jpeg_decompress_struct decoder{};
  ErrorManager error{};
  decoder.err = jpeg_std_error(&error.base);
  error.base.error_exit = on_error;
  if (setjmp(error.jump)) {
    jpeg_destroy_decompress(&decoder);
    std::fclose(file);
    if (error_message) *error_message = error.message;
    return false;
  }
  jpeg_create_decompress(&decoder);
  jpeg_stdio_src(&decoder, file);
  bool const ok = decode_jpeg_from_source(&decoder, image, error_message);
  jpeg_destroy_decompress(&decoder);
  std::fclose(file);
  return ok;
}

bool decode_jpeg_buffer(unsigned char const* data, std::size_t size,
                        RgbImage* image, std::string* error_message) {
  if (!image || !data || size == 0) {
    if (error_message) *error_message = "empty JPEG buffer";
    return false;
  }
  jpeg_decompress_struct decoder{};
  ErrorManager error{};
  decoder.err = jpeg_std_error(&error.base);
  error.base.error_exit = on_error;
  if (setjmp(error.jump)) {
    jpeg_destroy_decompress(&decoder);
    if (error_message) *error_message = error.message;
    return false;
  }
  jpeg_create_decompress(&decoder);
  jpeg_mem_src(&decoder, data, static_cast<unsigned long>(size));
  bool const ok = decode_jpeg_from_source(&decoder, image, error_message);
  jpeg_destroy_decompress(&decoder);
  return ok;
}

}  // namespace occudeploy
