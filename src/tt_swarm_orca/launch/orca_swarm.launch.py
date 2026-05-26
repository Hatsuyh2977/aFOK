"""Launch the central ORCA swarm controller alone.

Pair with the existing three_tb3_sim.launch.py (started without formation_controller
and without orca_local_controller). The orca_swarm_controller will subscribe to
each robot's /odom and publish each robot's /cmd_vel. Send a goal with RViz
2D Goal Pose -> /goal_pose.
"""

from launch import LaunchDescription
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params = PathJoinSubstitution(
        [FindPackageShare("tt_swarm_orca"), "config", "orca_swarm_controller.yaml"]
    )
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        Node(
            package="tt_swarm_orca",
            executable="orca_swarm_controller",
            name="orca_swarm_controller",
            output="screen",
            parameters=[
                params,
                {"use_sim_time": LaunchConfiguration("use_sim_time")},
            ],
        ),
    ])
