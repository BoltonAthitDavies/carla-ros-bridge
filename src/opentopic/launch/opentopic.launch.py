import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory("opentopic"),
        "config",
        "opentopic.yaml",
    )

    return LaunchDescription([
        # Global planner — Hybrid A* → publishes waypoints for visualisation
        Node(
            package="opentopic",
            executable="opentopic_node",
            name="opentopic",
            output="screen",
            parameters=[config],
        ),
        # DRL local planner — PPO policy → publishes CarlaEgoVehicleControl
        Node(
            package="opentopic",
            executable="drl_local_planner_node",
            name="drl_local_planner",
            output="screen",
            parameters=[config],
        ),
    ])
