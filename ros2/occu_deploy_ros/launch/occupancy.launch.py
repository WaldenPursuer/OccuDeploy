"""Launch OccuDeploy occupancy node with M6 production parameter defaults."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg = get_package_share_directory("occu_deploy_ros")
    default_params = os.path.join(
        pkg, "config", "params_main_ref_depthnet.yaml"
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="YAML with OccPipeline / IO parameters",
            ),
            DeclareLaunchArgument(
                "enable_inference",
                default_value="false",
                description="true loads OccPipeline (needs WITH_RUNTIME build)",
            ),
            DeclareLaunchArgument(
                "workspace_root",
                default_value="",
                description="Absolute OccuDeploy root for relative engine paths",
            ),
            Node(
                package="occu_deploy_ros",
                executable="occupancy_node",
                name="occu_deploy",
                output="screen",
                parameters=[
                    ParameterFile(
                        LaunchConfiguration("params_file"), allow_substs=True
                    ),
                    {
                        "enable_inference": LaunchConfiguration(
                            "enable_inference"
                        ),
                        "workspace_root": LaunchConfiguration(
                            "workspace_root"
                        ),
                    },
                ],
            ),
        ]
    )
