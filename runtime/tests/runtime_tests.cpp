#include "occudeploy/bounded_queue.hpp"
#include "occudeploy/camera_geometry.hpp"
#include "occudeploy/engine_runner.hpp"

#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

int main() {
  nvinfer1::Dims dims{};
  dims.nbDims = 3;
  dims.d[0] = 2;
  dims.d[1] = 3;
  dims.d[2] = 4;
  if (occudeploy::volume(dims) != 24) return 1;
  dims.d[1] = -1;
  if (occudeploy::volume(dims) != 0) return 2;

  occudeploy::BoundedQueue<int> queue(1);
  if (!queue.push(7, std::chrono::milliseconds(1))) return 3;
  if (queue.push(8, std::chrono::milliseconds(1))) return 4;
  auto value = queue.pop(std::chrono::milliseconds(1));
  if (!value || *value != 7) return 5;
  queue.stop();
  if (queue.push(9, std::chrono::milliseconds(1))) return 6;
  if (queue.pop(std::chrono::milliseconds(1))) return 7;
  queue.reset();
  if (!queue.push(10, std::chrono::milliseconds(1))) return 8;

  float identity[16]{
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  std::vector<float> sensor(2 * 16), ego(2 * 16), output(2 * 16);
  std::copy(identity, identity + 16, sensor.begin());
  std::copy(identity, identity + 16, sensor.begin() + 16);
  std::copy(identity, identity + 16, ego.begin());
  std::copy(identity, identity + 16, ego.begin() + 16);
  if (!occudeploy::compute_sensor_to_key_ego(
          sensor.data(), ego.data(), 2, 1, output.data()))
    return 9;
  for (std::size_t i = 0; i < output.size(); ++i)
    if (output[i] != identity[i % 16]) return 10;
  std::cout << "RUNTIME_TESTS_PASS\n";
  return 0;
}
