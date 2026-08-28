"""Playback launch: rosbag2 + occupancy node (+ optional RViz)."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory("occu_deploy_ros")
    default_rviz = os.path.join(pkg, "rviz", "occu_deploy.rviz")
    occupancy_launch = os.path.join(pkg, "launch", "occupancy.launch.py")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "bag",
                description="Path to rosbag2 directory (m7_build_rosbag.py output)",
            ),
            DeclareLaunchArgument(
                "rate", default_value="1.0", description="ros2 bag play rate"
            ),
            DeclareLaunchArgument(
                "use_rviz", default_value="true", description="Start RViz2"
            ),
            DeclareLaunchArgument(
                "rviz_config",
                default_value=default_rviz,
                description="RViz2 config path",
            ),
            DeclareLaunchArgument(
                "enable_inference",
                default_value="false",
                description="true for live hybrid_io OccPipeline smoke",
            ),
            DeclareLaunchArgument(
                "workspace_root",
                default_value="",
                description="Absolute OccuDeploy root",
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(occupancy_launch),
                launch_arguments={
                    "enable_inference": LaunchConfiguration("enable_inference"),
                    "workspace_root": LaunchConfiguration("workspace_root"),
                }.items(),
            ),
            ExecuteProcess(
                cmd=[
                    "ros2",
                    "bag",
                    "play",
                    LaunchConfiguration("bag"),
                    "--rate",
                    LaunchConfiguration("rate"),
                    "--clock",
                ],
                output="screen",
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=["-d", LaunchConfiguration("rviz_config")],
                condition=IfCondition(LaunchConfiguration("use_rviz")),
                output="screen",
            ),
        ]
    )
