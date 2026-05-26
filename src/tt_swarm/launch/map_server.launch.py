"""Global map_server bringup. Publishes /map shared by all robots' Nav2 stacks."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    default_map = PathJoinSubstitution(
        [FindPackageShare("tt_swarm"), "maps", "three_tb3_blocks.yaml"]
    )
    map_yaml = LaunchConfiguration("map")

    map_server = Node(
        package="nav2_map_server",
        executable="map_server",
        name="map_server",
        output="screen",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "yaml_filename": map_yaml,
                "topic_name": "/map",
                "frame_id": "map",
            }
        ],
    )

    lifecycle_manager = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_map",
        output="screen",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "autostart": True,
                "node_names": ["map_server"],
                # bond_timeout: 0 disables the heartbeat. Stock FastRTPS in
                # Humble has a documented race where the manager's service
                # clients spin up faster than map_server is ready, the bond
                # never establishes, autostart silently stalls and the node
                # stays Inactive (had to be activated manually). 0.0 = skip.
                "bond_timeout": 0.0,
            }
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("map", default_value=default_map),
            map_server,
            lifecycle_manager,
        ]
    )
