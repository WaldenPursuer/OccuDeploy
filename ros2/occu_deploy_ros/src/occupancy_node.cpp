// OccuDeploy ROS2 occupancy node (M7).
//
// Modes:
//   enable_inference=false → placeholder OccupancyGrid / empty cloud
//   enable_inference=true + input_mode=hybrid_io → OccPipeline on hybrid dumps
//     triggered by /occu_deploy/hybrid_frame_index (preferred) or sequential
//     synced 6-cam groups (fallback).
//
// Camera SoftSync + capacity-1 queue always run for QoS / overwrite stats.

#include "occu_deploy_ros/frame_group.hpp"
#include "occu_deploy_ros/voxel_msgs.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nav_msgs/msg/occupancy_grid.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/int32.hpp>

#if defined(OCCUDEPLOY_WITH_RUNTIME) && OCCUDEPLOY_WITH_RUNTIME
#include "occu_deploy_ros/hybrid_frame.hpp"
#include "occudeploy/pipeline.hpp"
#include <cuda_runtime.h>
#include <filesystem>
#endif

namespace occu_deploy_ros {
namespace {

template <typename T>
class CapacityOneQueue {
 public:
  void pushLatest(T value) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (!stopped_) {
        if (!slot_)
          ++accepted_;
        else
          ++overwritten_;
        slot_ = std::move(value);
      }
    }
    cv_.notify_one();
  }

  std::optional<T> popWait(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mu_);
    if (!cv_.wait_for(lock, timeout,
                      [&] { return stopped_ || slot_.has_value(); })) {
      return std::nullopt;
    }
    if (!slot_) return std::nullopt;
    T value = std::move(*slot_);
    slot_.reset();
    return value;
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopped_ = true;
      slot_.reset();
    }
    cv_.notify_all();
  }

  std::size_t accepted() const {
    std::lock_guard<std::mutex> lock(mu_);
    return accepted_;
  }
  std::size_t overwritten() const {
    std::lock_guard<std::mutex> lock(mu_);
    return overwritten_;
  }

 private:
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::optional<T> slot_;
  bool stopped_{false};
  std::size_t accepted_{0};
  std::size_t overwritten_{0};
};

struct WorkItem {
  enum class Kind { kCameraGroup, kHybridIndex, kRosJpeg };
  Kind kind{Kind::kCameraGroup};
  FrameGroup group{};
  std::array<FrameGroup, 3> temporal_packs{};
  int hybrid_index{-1};
  builtin_interfaces::msg::Time stamp{};
};

}  // namespace

class OccupancyNode : public rclcpp::Node {
 public:
  explicit OccupancyNode(const rclcpp::NodeOptions& options)
      : rclcpp::Node("occu_deploy", options) {
    declareRuntimeParams();
    declareIoParams();

    camera_topics_ = get_parameter("camera_topics").as_string_array();
    if (camera_topics_.size() != kNumCameras) {
      throw std::runtime_error(
          "camera_topics must contain exactly 6 entries (BEVDet order)");
    }
    sync_slop_ms_ = get_parameter("sync_slop_ms").as_double();
    enable_inference_ = get_parameter("enable_inference").as_bool();
    publish_cloud_ = get_parameter("publish_cloud").as_bool();
    z_slice_ = static_cast<int>(get_parameter("z_slice").as_int());
    frame_id_ = get_parameter("frame_id").as_string();
    grid_topic_ = get_parameter("occupancy_topic").as_string();
    cloud_topic_ = get_parameter("cloud_topic").as_string();
    input_mode_ = get_parameter("input_mode").as_string();
    hybrid_io_root_ = get_parameter("hybrid_io_root").as_string();
    workspace_root_ = get_parameter("workspace_root").as_string();
    hybrid_start_frame_ =
        static_cast<int>(get_parameter("hybrid_start_frame").as_int());
    frame_index_topic_ = get_parameter("frame_index_topic").as_string();
    hybrid_trigger_ = get_parameter("hybrid_trigger").as_string();
    if (hybrid_trigger_ != "frame_index" &&
        hybrid_trigger_ != "camera_sync") {
      throw std::runtime_error(
          "hybrid_trigger must be frame_index or camera_sync");
    }

    grid_spec_.free_class =
        static_cast<uint8_t>(get_parameter("free_class").as_int());
    grid_spec_.unknown_class =
        static_cast<uint8_t>(get_parameter("unknown_class").as_int());

    const auto qos = rclcpp::SensorDataQoS().keep_last(
        static_cast<size_t>(get_parameter("subscription_keep_last").as_int()));
    latest_.resize(kNumCameras);
    for (size_t i = 0; i < kNumCameras; ++i) {
      subs_.push_back(create_subscription<sensor_msgs::msg::CompressedImage>(
          camera_topics_[i], qos,
          [this, i](sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) {
            onImage(i, std::move(msg));
          }));
    }

    frame_index_sub_ = create_subscription<std_msgs::msg::Int32>(
        frame_index_topic_, qos,
        [this](std_msgs::msg::Int32::ConstSharedPtr msg) {
          onFrameIndex(msg);
        });

    grid_pub_ =
        create_publisher<nav_msgs::msg::OccupancyGrid>(grid_topic_, 10);
    if (publish_cloud_) {
      cloud_pub_ =
          create_publisher<sensor_msgs::msg::PointCloud2>(cloud_topic_, 10);
    }

#if defined(OCCUDEPLOY_WITH_RUNTIME) && OCCUDEPLOY_WITH_RUNTIME
    if (enable_inference_) {
      if (!loadPipeline()) {
        throw std::runtime_error(
            "OccPipeline load failed: " + pipeline_status_);
      }
      RCLCPP_INFO(get_logger(), "OccPipeline ready: %s",
                  pipeline_status_.c_str());
    }
#else
    if (enable_inference_) {
      RCLCPP_ERROR(
          get_logger(),
          "enable_inference=true but build lacks OCCUDEPLOY_WITH_RUNTIME");
      throw std::runtime_error(
          "rebuild with -DOCCUDEPLOY_WITH_RUNTIME=ON to enable inference");
    }
#endif

    worker_ = std::thread([this] { workerLoop(); });

    RCLCPP_INFO(
        get_logger(),
        "OccuDeploy M7 node up: cams=%zu slop=%.1f ms inference=%s "
        "input_mode=%s trigger=%s cloud=%s z_slice=%d frame=%s%s",
        camera_topics_.size(), sync_slop_ms_,
        enable_inference_ ? "on" : "off", input_mode_.c_str(),
        hybrid_trigger_.c_str(), publish_cloud_ ? "on" : "off", z_slice_,
        frame_id_.c_str(),
        enable_inference_ ? "" : " (no engine load)");
    logRuntimeParams();
  }

  ~OccupancyNode() override {
    stopping_ = true;
    queue_.stop();
    cam_queue_.stop();
    if (worker_.joinable()) worker_.join();
  }

 private:
  void declareRuntimeParams() {
    declare_parameter<std::string>(
        "engines_dir", "export/engines_rework/main_ref_depthnet");
    declare_parameter<std::string>(
        "plugin_library",
        "build/x86-release/plugins/voxel_pool_v3/"
        "libvoxel_pool_v3_plugin.so");
    declare_parameter<std::string>("quant_profile", "main_ref_depthnet");
    declare_parameter<std::string>("backbone_engine",
                                   "seg_img_encoder_stereo_main_fp32.engine");
    declare_parameter<std::string>("stereo_ref_engine",
                                   "seg_stereo_ref_fp32.engine");
    declare_parameter<std::string>("depthnet_engine",
                                   "seg_depthnet_stereo_deploy_fp32.engine");
    declare_parameter<std::string>("bev_engine",
                                   "seg_bev_encoder_occ_fp32.engine");
    declare_parameter<std::string>("voxel_pool_engine",
                                   "voxel_pool_dynamic_fp32.engine");
    declare_parameter<std::string>("preprocess_engine",
                                   "seg_pre_process_fp32.engine");
    declare_parameter<bool>("enable_inference", false);
    declare_parameter<bool>("require_full_pipeline", true);
    declare_parameter<std::string>("input_mode", "hybrid_io");
    declare_parameter<std::string>("hybrid_io_root", "export/hybrid_io");
    declare_parameter<std::string>("workspace_root", "");
    declare_parameter<int>("hybrid_start_frame", 1);
    declare_parameter<std::string>("frame_index_topic",
                                   "/occu_deploy/hybrid_frame_index");
    // frame_index: bag Int32 drives infer (cameras only for QoS stats)
    // camera_sync: each soft-synced 6-cam group advances hybrid frame seq
    declare_parameter<std::string>("hybrid_trigger", "frame_index");
  }

  void declareIoParams() {
    std::vector<std::string> defaults;
    defaults.reserve(kNumCameras);
    for (auto const* t : kDefaultCameraTopics) defaults.emplace_back(t);
    declare_parameter<std::vector<std::string>>("camera_topics", defaults);
    declare_parameter<double>("sync_slop_ms", 50.0);
    declare_parameter<int>("subscription_keep_last", 2);
    declare_parameter<std::string>("occupancy_topic", "/occu_deploy/grid");
    declare_parameter<std::string>("cloud_topic", "/occu_deploy/cloud");
    declare_parameter<std::string>("frame_id", "base_link");
    declare_parameter<bool>("publish_cloud", true);
    declare_parameter<int>("z_slice", -1);
    declare_parameter<int>("free_class", 17);
    declare_parameter<int>("unknown_class", 255);
    declare_parameter<double>("stats_log_period_sec", 10.0);
  }

  std::string resolvePath(std::string const& path) const {
    if (path.empty()) return path;
    if (path.front() == '/') return path;
    if (!workspace_root_.empty()) {
      return workspace_root_ + "/" + path;
    }
    return path;
  }

  void logRuntimeParams() const {
    RCLCPP_INFO(get_logger(),
                "runtime params: engines_dir=%s plugin=%s hybrid_io=%s "
                "workspace=%s mode=%s",
                resolvePath(get_parameter("engines_dir").as_string()).c_str(),
                resolvePath(get_parameter("plugin_library").as_string())
                    .c_str(),
                resolvePath(hybrid_io_root_).c_str(),
                workspace_root_.empty() ? "(cwd)" : workspace_root_.c_str(),
                input_mode_.c_str());
  }

#if defined(OCCUDEPLOY_WITH_RUNTIME) && OCCUDEPLOY_WITH_RUNTIME
  bool loadPipeline() {
    occudeploy::OccPipelineOptions opt;
    opt.engines_dir = resolvePath(get_parameter("engines_dir").as_string());
    opt.plugin_library =
        resolvePath(get_parameter("plugin_library").as_string());
    opt.backbone_engine = get_parameter("backbone_engine").as_string();
    opt.stereo_ref_engine = get_parameter("stereo_ref_engine").as_string();
    opt.depthnet_engine = get_parameter("depthnet_engine").as_string();
    opt.bev_engine = get_parameter("bev_engine").as_string();
    opt.voxel_pool_engine = get_parameter("voxel_pool_engine").as_string();
    opt.preprocess_engine = get_parameter("preprocess_engine").as_string();
    opt.allocate_buffers = true;
    opt.require_voxel_pool = true;
    opt.require_full_pipeline =
        get_parameter("require_full_pipeline").as_bool();

    pipeline_ = std::make_unique<occudeploy::OccPipeline>();
    if (!pipeline_->load(opt)) {
      pipeline_status_ = pipeline_->status_summary();
      pipeline_.reset();
      return false;
    }
    pipeline_status_ = pipeline_->status_summary();
    return pipeline_->full_pipeline_ready();
  }

  bool runHybridInfer(int frame_index,
                      builtin_interfaces::msg::Time const& stamp) {
    namespace fs = std::filesystem;
    fs::path root = resolvePath(hybrid_io_root_);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "frame_%04d", frame_index);
    fs::path frame = root / buf;
    fs::path shared = root / "shared";
    if (!fs::is_directory(frame)) {
      RCLCPP_ERROR(get_logger(), "missing hybrid frame %s", frame.c_str());
      ++infer_fail_;
      return false;
    }

    HybridFrameBundle bundle;
    std::string err;
    if (!loadHybridFrame(frame.string(), shared.string(), &bundle, &err)) {
      RCLCPP_ERROR(get_logger(), "loadHybridFrame(%s): %s", frame.c_str(),
                   err.c_str());
      ++infer_fail_;
      return false;
    }

    auto const t0 = std::chrono::steady_clock::now();
    occudeploy::OccOutput output;
    if (!pipeline_->infer(bundle.view, &output) ||
        cudaDeviceSynchronize() != cudaSuccess) {
      RCLCPP_ERROR(get_logger(), "OccPipeline::infer failed on %s",
                   frame.c_str());
      ++infer_fail_;
      return false;
    }
    auto const ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    last_infer_ms_ = ms;

    std::vector<uint8_t> classes;
    if (!argmaxLogitsDevice(output.logits, output.logits_elements, &classes,
                            &err)) {
      RCLCPP_ERROR(get_logger(), "argmax: %s", err.c_str());
      ++infer_fail_;
      return false;
    }

    auto grid =
        makeOccupancyGrid(classes.data(), grid_spec_, stamp, frame_id_,
                          z_slice_);
    grid_pub_->publish(grid);
    if (cloud_pub_) {
      cloud_pub_->publish(
          makeOccupancyCloud(classes.data(), grid_spec_, stamp, frame_id_));
    }

    std::size_t occupied = 0;
    for (auto c : classes) {
      if (c != grid_spec_.free_class && c != grid_spec_.unknown_class)
        ++occupied;
    }
    last_occupied_ = occupied;
    ++infer_ok_;
    RCLCPP_INFO(get_logger(),
                "infer ok frame_%04d latency=%.2f ms occupied_voxels=%zu",
                frame_index, ms, occupied);
    return true;
  }

  bool runRosJpegInfer(int frame_index,
                       builtin_interfaces::msg::Time const& stamp,
                       std::array<FrameGroup, 3> const& packs) {
    namespace fs = std::filesystem;
    fs::path root = resolvePath(hybrid_io_root_);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "frame_%04d", frame_index);
    fs::path frame = root / buf;
    fs::path shared = root / "shared";
    if (!fs::is_directory(frame)) {
      RCLCPP_ERROR(get_logger(), "missing hybrid frame %s", frame.c_str());
      ++infer_fail_;
      return false;
    }
    HybridFrameBundle bundle;
    std::string err;
    if (!loadHybridGeometry(frame.string(), shared.string(), &bundle, &err)) {
      RCLCPP_ERROR(get_logger(), "loadHybridGeometry(%s): %s", frame.c_str(),
                   err.c_str());
      ++infer_fail_;
      return false;
    }
    if (!fillImagesFromFrameGroups(packs, &bundle, &err)) {
      RCLCPP_ERROR(get_logger(), "fillImagesFromFrameGroups: %s", err.c_str());
      ++infer_fail_;
      return false;
    }
    auto const t0 = std::chrono::steady_clock::now();
    occudeploy::OccOutput output;
    if (!pipeline_->infer(bundle.view, &output) ||
        cudaDeviceSynchronize() != cudaSuccess) {
      RCLCPP_ERROR(get_logger(), "OccPipeline::infer failed on ros_jpeg %s",
                   frame.c_str());
      ++infer_fail_;
      return false;
    }
    auto const ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    last_infer_ms_ = ms;
    std::vector<uint8_t> classes;
    if (!argmaxLogitsDevice(output.logits, output.logits_elements, &classes,
                            &err)) {
      RCLCPP_ERROR(get_logger(), "argmax: %s", err.c_str());
      ++infer_fail_;
      return false;
    }
    grid_pub_->publish(makeOccupancyGrid(classes.data(), grid_spec_, stamp,
                                         frame_id_, z_slice_));
    if (cloud_pub_) {
      cloud_pub_->publish(
          makeOccupancyCloud(classes.data(), grid_spec_, stamp, frame_id_));
    }
    std::size_t occupied = 0;
    for (auto c : classes) {
      if (c != grid_spec_.free_class && c != grid_spec_.unknown_class)
        ++occupied;
    }
    last_occupied_ = occupied;
    ++infer_ok_;
    RCLCPP_INFO(get_logger(),
                "infer ok ros_jpeg frame_%04d latency=%.2f ms "
                "occupied_voxels=%zu",
                frame_index, ms, occupied);
    return true;
  }
#endif

  void onFrameIndex(std_msgs::msg::Int32::ConstSharedPtr msg) {
    if (!enable_inference_ || hybrid_trigger_ != "frame_index") return;
    if (input_mode_ == "hybrid_io") {
      WorkItem item;
      item.kind = WorkItem::Kind::kHybridIndex;
      item.hybrid_index = msg->data;
      item.stamp = now();
      queue_.pushLatest(std::move(item));
      return;
    }
    if (input_mode_ == "ros_jpeg") {
      WorkItem item;
      item.kind = WorkItem::Kind::kRosJpeg;
      item.hybrid_index = msg->data;
      item.stamp = now();
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (temporal_.size() < 3) {
          RCLCPP_WARN(get_logger(),
                      "ros_jpeg frame_index=%d but temporal buffer size=%zu",
                      msg->data, temporal_.size());
          ++infer_fail_;
          return;
        }
        // Bag writes fid0, fid1, fid2 then index → last three groups.
        auto const n = temporal_.size();
        item.temporal_packs[0] = temporal_[n - 3];
        item.temporal_packs[1] = temporal_[n - 2];
        item.temporal_packs[2] = temporal_[n - 1];
      }
      queue_.pushLatest(std::move(item));
    }
  }

  void onImage(size_t idx,
               sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) {
    std::lock_guard<std::mutex> lock(mu_);
    latest_[idx] = std::move(msg);
    tryAssembleLocked();
  }

  void tryAssembleLocked() {
    for (auto const& m : latest_) {
      if (!m) return;
    }
    rclcpp::Time lo(latest_[0]->header.stamp);
    rclcpp::Time hi = lo;
    for (auto const& m : latest_) {
      rclcpp::Time const t(m->header.stamp);
      lo = std::min(lo, t);
      hi = std::max(hi, t);
    }
    double const span_ms = (hi - lo).seconds() * 1e3;
    if (span_ms > sync_slop_ms_) {
      ++dropped_sync_;
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                           "frame group span %.1f ms > slop, dropped_sync=%zu",
                           span_ms, dropped_sync_.load());
      return;
    }

    FrameGroup group;
    group.stamp = hi;
    for (size_t i = 0; i < kNumCameras; ++i) {
      group.images[i] = latest_[i];
      latest_[i].reset();
    }
    ++cam_groups_seen_;

    if (enable_inference_ && input_mode_ == "ros_jpeg") {
      temporal_.push_back(group);
      while (temporal_.size() > 8) temporal_.pop_front();
      cam_queue_.pushLatest(FrameGroup{group.stamp, group.images});
      return;
    }

    // hybrid_io + frame_index: cameras only for QoS stats.
    bool const cameras_drive_infer =
        !enable_inference_ || input_mode_ != "hybrid_io" ||
        hybrid_trigger_ == "camera_sync";
    if (!cameras_drive_infer) {
      cam_queue_.pushLatest(std::move(group));
      return;
    }

    WorkItem item;
    item.kind = WorkItem::Kind::kCameraGroup;
    item.group = std::move(group);
    item.stamp = hi;
    queue_.pushLatest(std::move(item));
  }

  void workerLoop() {
    auto last_stats = std::chrono::steady_clock::now();
    double const stats_period =
        get_parameter("stats_log_period_sec").as_double();

    while (!stopping_) {
      while (auto cam = cam_queue_.popWait(std::chrono::milliseconds(0))) {
        (void)cam;
        ++cam_groups_drained_;
      }
      auto item = queue_.popWait(std::chrono::milliseconds(200));
      if (!item) {
        maybeLogStats(&last_stats, stats_period);
        continue;
      }
      handleItem(*item);
      ++published_;
      maybeLogStats(&last_stats, stats_period);
    }
  }

  void handleItem(WorkItem const& item) {
#if defined(OCCUDEPLOY_WITH_RUNTIME) && OCCUDEPLOY_WITH_RUNTIME
    if (enable_inference_ && input_mode_ == "hybrid_io") {
      if (item.kind == WorkItem::Kind::kHybridIndex) {
        runHybridInfer(item.hybrid_index, item.stamp);
        return;
      }
      if (item.kind == WorkItem::Kind::kCameraGroup) {
        int const idx = hybrid_start_frame_ + sequential_groups_;
        ++sequential_groups_;
        runHybridInfer(idx, item.stamp);
        return;
      }
    }
    if (enable_inference_ && input_mode_ == "ros_jpeg" &&
        item.kind == WorkItem::Kind::kRosJpeg) {
      runRosJpegInfer(item.hybrid_index, item.stamp, item.temporal_packs);
      return;
    }
#else
    (void)item;
#endif
    auto grid = makePlaceholderGrid(item.stamp, frame_id_, grid_spec_);
    grid_pub_->publish(grid);
    if (cloud_pub_) {
      cloud_pub_->publish(
          makeOccupancyCloud(nullptr, grid_spec_, item.stamp, frame_id_));
    }
  }

  void maybeLogStats(std::chrono::steady_clock::time_point* last,
                     double period_sec) {
    auto const now_tp = std::chrono::steady_clock::now();
    if (std::chrono::duration<double>(now_tp - *last).count() < period_sec) {
      return;
    }
    *last = now_tp;
    RCLCPP_INFO(
        get_logger(),
        "stats: published=%zu dropped_sync=%zu infer_q_accepted=%zu "
        "infer_q_overwritten=%zu cam_q_accepted=%zu cam_q_overwritten=%zu "
        "cam_groups_seen=%zu cam_groups_drained=%zu infer_ok=%zu "
        "infer_fail=%zu last_infer_ms=%.2f last_occupied=%zu",
        published_.load(), dropped_sync_.load(), queue_.accepted(),
        queue_.overwritten(), cam_queue_.accepted(), cam_queue_.overwritten(),
        cam_groups_seen_.load(), cam_groups_drained_.load(), infer_ok_.load(),
        infer_fail_.load(), last_infer_ms_.load(), last_occupied_.load());
  }

  std::vector<std::string> camera_topics_;
  double sync_slop_ms_{50.0};
  bool enable_inference_{false};
  bool publish_cloud_{true};
  int z_slice_{-1};
  std::string frame_id_;
  std::string grid_topic_;
  std::string cloud_topic_;
  std::string input_mode_;
  std::string hybrid_io_root_;
  std::string workspace_root_;
  std::string frame_index_topic_;
  std::string hybrid_trigger_;
  int hybrid_start_frame_{1};
  OccGridSpec grid_spec_{};

  std::vector<rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr>
      subs_;
  rclcpp::Subscription<std_msgs::msg::Int32>::SharedPtr frame_index_sub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr grid_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;

  std::mutex mu_;
  std::vector<sensor_msgs::msg::CompressedImage::ConstSharedPtr> latest_;
  std::deque<FrameGroup> temporal_;
  CapacityOneQueue<WorkItem> queue_;
  CapacityOneQueue<FrameGroup> cam_queue_;
  std::thread worker_;
  std::atomic<bool> stopping_{false};
  std::atomic<std::size_t> dropped_sync_{0};
  std::atomic<std::size_t> published_{0};
  std::atomic<std::size_t> cam_groups_seen_{0};
  std::atomic<std::size_t> cam_groups_drained_{0};
  std::atomic<std::size_t> infer_ok_{0};
  std::atomic<std::size_t> infer_fail_{0};
  std::atomic<double> last_infer_ms_{0.0};
  std::atomic<std::size_t> last_occupied_{0};
  int sequential_groups_{0};

#if defined(OCCUDEPLOY_WITH_RUNTIME) && OCCUDEPLOY_WITH_RUNTIME
  std::unique_ptr<occudeploy::OccPipeline> pipeline_;
  std::string pipeline_status_;
#endif
};

}  // namespace occu_deploy_ros

#include <rclcpp_components/register_node_macro.hpp>
RCLCPP_COMPONENTS_REGISTER_NODE(occu_deploy_ros::OccupancyNode)
