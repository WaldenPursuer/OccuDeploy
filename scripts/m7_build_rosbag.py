#!/usr/bin/env python3
"""Build a deterministic six-camera rosbag2 from OccuDeploy hybrid_io dumps.

No GPU / TensorRT. Reads JPEG paths from each frame's inputs/jpeg_paths.txt
and writes sensor_msgs/CompressedImage on BEVDet-ordered topics.

Example:
  source /opt/ros/humble/setup.bash
  python3 scripts/m7_build_rosbag.py \\
    --dump-dir export/hybrid_io \\
    --start-frame 1 --frames 8 \\
    --out evidence/M7/bags/hybrid_f1_8
"""

from __future__ import annotations

import argparse
import re
import sys
from array import array
from pathlib import Path

# Camera order must match occu_deploy_ros::kDefaultCameraTopics / BEVDet.
CAM_ORDER = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
]

TOPIC_BY_CAM = {
    "CAM_FRONT_LEFT": "/cam_front_left/compressed",
    "CAM_FRONT": "/cam_front/compressed",
    "CAM_FRONT_RIGHT": "/cam_front_right/compressed",
    "CAM_BACK_LEFT": "/cam_back_left/compressed",
    "CAM_BACK": "/cam_back/compressed",
    "CAM_BACK_RIGHT": "/cam_back_right/compressed",
}

# hybrid_io jpeg_paths.txt = 3 temporal packs × 6 cams.
# fid0=key (lines 0-5), fid1=adj (6-11), fid2=extra (12-17).
KEY_PACK_OFFSET = 0
ADJ_PACK_OFFSET = 6
EXTRA_PACK_OFFSET = 12

_TS_RE = re.compile(r"__(\d+)\.(?:jpg|jpeg|JPG|JPEG)$")
_CAM_RE = re.compile(r"(CAM_[A-Z]+(?:_[A-Z]+)*)")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dump-dir", type=Path, required=True)
    p.add_argument("--start-frame", type=int, default=1)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--storage-id",
        default="sqlite3",
        help="rosbag2 storage plugin (sqlite3)",
    )
    p.add_argument(
        "--pack",
        choices=("key", "adj0", "first", "all"),
        default="all",
        help="Which jpeg_paths packs to emit (all=3 temporal packs for ros_jpeg)",
    )
    return p.parse_args()


def _pack_offset(name: str) -> int:
    if name == "adj0" or name == "first":
        return ADJ_PACK_OFFSET
    return KEY_PACK_OFFSET


def _cam_from_path(path: Path) -> str:
    m = _CAM_RE.search(path.name) or _CAM_RE.search(str(path))
    if not m:
        raise ValueError(f"cannot parse camera name from {path}")
    return m.group(1)


def _stamp_ns_from_path(path: Path) -> int:
    m = _TS_RE.search(path.name)
    if not m:
        raise ValueError(f"cannot parse nuScenes timestamp from {path.name}")
    # Filenames store microseconds.
    return int(m.group(1)) * 1000


def _read_jpeg_group(frame_dir: Path, offset: int) -> list[Path]:
    list_path = frame_dir / "inputs" / "jpeg_paths.txt"
    lines = [
        ln.strip()
        for ln in list_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if len(lines) < offset + 6:
        raise RuntimeError(
            f"{list_path} has {len(lines)} lines; need >= {offset + 6}"
        )
    paths = [Path(p) for p in lines[offset : offset + 6]]
    by_cam = {_cam_from_path(p): p for p in paths}
    ordered = []
    for cam in CAM_ORDER:
        if cam not in by_cam:
            raise RuntimeError(f"{frame_dir}: missing {cam} in pack@{offset}")
        ordered.append(by_cam[cam])
    return ordered


def main() -> int:
    args = _parse_args()
    try:
        from rclpy.serialization import serialize_message
        from rosbag2_py import (
            ConverterOptions,
            SequentialWriter,
            StorageOptions,
            TopicMetadata,
        )
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import Header
        from builtin_interfaces.msg import Time
    except ImportError as exc:
        print(
            "ERROR: ROS2 Python deps missing. "
            "source /opt/ros/humble/setup.bash first.\n"
            f"detail: {exc}",
            file=sys.stderr,
        )
        return 2

    pack_offsets = (
        [KEY_PACK_OFFSET, ADJ_PACK_OFFSET, EXTRA_PACK_OFFSET]
        if args.pack == "all"
        else [_pack_offset(args.pack)]
    )
    out = args.out.resolve()
    if out.exists():
        print(f"ERROR: output already exists: {out}", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)

    writer = SequentialWriter()
    writer.open(
        StorageOptions(uri=str(out), storage_id=args.storage_id),
        ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    for cam in CAM_ORDER:
        writer.create_topic(
            TopicMetadata(
                name=TOPIC_BY_CAM[cam],
                type="sensor_msgs/msg/CompressedImage",
                serialization_format="cdr",
            )
        )
    writer.create_topic(
        TopicMetadata(
            name="/occu_deploy/hybrid_frame_index",
            type="std_msgs/msg/Int32",
            serialization_format="cdr",
        )
    )

    from std_msgs.msg import Int32

    written = 0
    for fi in range(args.start_frame, args.start_frame + args.frames):
        frame_dir = args.dump_dir / f"frame_{fi:04d}"
        if not frame_dir.is_dir():
            print(f"ERROR: missing {frame_dir}", file=sys.stderr)
            return 1
        key_stamp_ns = None
        for pack_i, offset in enumerate(pack_offsets):
            paths = _read_jpeg_group(frame_dir, offset)
            if key_stamp_ns is None:
                key_stamp_ns = _stamp_ns_from_path(paths[1])
            # Nudge packs apart by 20ms * pack_i so soft-sync forms 3 groups.
            pack_nudge_ns = pack_i * 20_000_000
            for path, cam in zip(paths, CAM_ORDER):
                if not path.is_file():
                    print(f"ERROR: missing JPEG {path}", file=sys.stderr)
                    return 1
                data = path.read_bytes()
                stamp_ns = _stamp_ns_from_path(path) + pack_nudge_ns
                msg = CompressedImage()
                msg.header = Header()
                msg.header.stamp = Time(
                    sec=stamp_ns // 1_000_000_000,
                    nanosec=stamp_ns % 1_000_000_000,
                )
                msg.header.frame_id = cam.lower()
                msg.format = "jpeg"
                msg.data = array("B", data)
                writer.write(
                    TOPIC_BY_CAM[cam],
                    serialize_message(msg),
                    stamp_ns,
                )
                written += 1
        idx = Int32()
        idx.data = int(fi)
        idx_stamp = key_stamp_ns + (len(pack_offsets) * 20_000_000)
        writer.write(
            "/occu_deploy/hybrid_frame_index",
            serialize_message(idx),
            idx_stamp,
        )
        written += 1
        print(
            f"frame_{fi:04d}: wrote {6 * len(pack_offsets)} images + "
            f"frame_index={fi} @ pack={args.pack}"
        )

    # SequentialWriter closes on destruction.
    del writer
    manifest = out / "occudeploy_bag_meta.txt"
    manifest.write_text(
        "\n".join(
            [
                f"dump_dir={args.dump_dir.resolve()}",
                f"start_frame={args.start_frame}",
                f"frames={args.frames}",
                f"pack={args.pack}",
                f"messages={written}",
                f"cameras={','.join(CAM_ORDER)}",
                "frame_index_topic=/occu_deploy/hybrid_frame_index",
                "inference=hybrid_io_or_ros_jpeg_via_frame_index",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"OK: {written} messages -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
