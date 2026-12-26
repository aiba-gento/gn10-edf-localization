from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params_arg = DeclareLaunchArgument(
        "params_file",
        default_value=PathJoinSubstitution(
            [FindPackageShare("gn10_edf_localization"), "config", "outdoor_6dof.yaml"]
        ),
        description="YAML parameter file for gn10_edf_localization",
    )

    node = Node(
        package="gn10_edf_localization",
        executable="localization_node",
        name="gn10_edf_localization",
        output="screen",
        parameters=[LaunchConfiguration("params_file")],
    )

    return LaunchDescription([params_arg, node])
