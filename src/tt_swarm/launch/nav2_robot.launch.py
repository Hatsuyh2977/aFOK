"""Bring up a Nav2 stack for a single namespaced robot.

Reusable across leader and followers. Differences between leader and follower
are expressed via launch arguments only:

  - robot_name      : ROS namespace, e.g. tb3_0
  - initial_x/y/yaw : robot spawn pose in the map frame (used by the static
                      map -> odom transform; Gazebo odom starts at 0 regardless
                      of spawn position, so the offset must live in map->odom).
  - bt_xml          : behavior-tree XML for bt_navigator. Leader uses the
                      stock navigate_to_pose tree; followers use our
                      follow_point_tight.xml so they chase /goal_update.

map_server is NOT started here. It lives globally (publishes /map) and is
shared across all robots — see three_tb3_sim.launch.py.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile
from launch_ros.substitutions import FindPackageShare
from nav2_common.launch import RewrittenYaml


LIFECYCLE_NODES = [
    "planner_server",
    "controller_server",
    "behavior_server",
    "bt_navigator",
]


def _launch_setup(context, *args, **kwargs):
    robot_name = LaunchConfiguration("robot_name").perform(context)
    initial_x = LaunchConfiguration("initial_x").perform(context)
    initial_y = LaunchConfiguration("initial_y").perform(context)
    initial_yaw = LaunchConfiguration("initial_yaw").perform(context)
    bt_xml = LaunchConfiguration("bt_xml").perform(context)
    use_sim_time = LaunchConfiguration("use_sim_time")
    cmd_vel_topic = LaunchConfiguration("cmd_vel_topic")

    params_path = LaunchConfiguration("params_file")

    # RewrittenYaml wraps every top-level key in the yaml under root_key, so
    # the file can stay free of namespace prefixes. param_rewrites override
    # specific values (use_sim_time, BT path).
    rewrites = {
        "use_sim_time": use_sim_time,
    }
    if bt_xml:
        rewrites["default_nav_to_pose_bt_xml"] = bt_xml

    configured_params = ParameterFile(
        RewrittenYaml(
            source_file=params_path,
            root_key=robot_name,
            param_rewrites=rewrites,
            convert_types=True,
        ),
        allow_substs=True,
    )

    tf_remap = [("/tf", "tf"), ("/tf_static", "tf_static")]

    # map -> odom static transform.
    #
    # Subtle: Gazebo's libgazebo_ros_diff_drive plugin publishes odom whose
    # initial pose is the model's *world* spawn position, not (0, 0). So the
    # spawn offset is already in /tb3_X/odom (and therefore in odom_tf_broadcaster's
    # odom -> base_footprint TF). map -> odom must be identity for every robot,
    # otherwise the spawn offset is double-counted (e.g. tb3_1 ends up at -2,0
    # in the map frame instead of -1,0, and Nav2 reports "Failed to make
    # progress" because its computed position is 1 m off from reality).
    #
    # The initial_x/y/yaw launch args are kept (currently unused) in case
    # somebody swaps in a model whose odom plugin starts at (0, 0) from spawn —
    # in that case set use_spawn_offset_in_map_odom:=true.
    _ = (initial_x, initial_y, initial_yaw)  # silence unused warnings
    static_map_to_odom = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="map_to_odom",
        namespace=robot_name,
        output="screen",
        arguments=["0", "0", "0", "0", "0", "0", "map", "odom"],
        parameters=[{"use_sim_time": use_sim_time}],
        remappings=tf_remap,
    )

    def nav_node(pkg, exe, name):
        remappings = list(tf_remap)
        if name in ("controller_server", "behavior_server"):
            remappings.append(("cmd_vel", cmd_vel_topic))
        return Node(
            package=pkg,
            executable=exe,
            name=name,
            namespace=robot_name,
            output="screen",
            parameters=[configured_params],
            remappings=remappings,
        )

    planner_server = nav_node("nav2_planner", "planner_server", "planner_server")
    controller_server = nav_node("nav2_controller", "controller_server", "controller_server")
    behavior_server = nav_node("nav2_behaviors", "behavior_server", "behavior_server")
    bt_navigator = nav_node("nav2_bt_navigator", "bt_navigator", "bt_navigator")

    lifecycle_manager = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_nav",
        namespace=robot_name,
        output="screen",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "autostart": True,
                "node_names": LIFECYCLE_NODES,
                # See map_server.launch.py — disable bond to avoid the
                # FastRTPS race that leaves nodes Inactive.
                "bond_timeout": 0.0,
            }
        ],
    )

    return [
        static_map_to_odom,
        planner_server,
        controller_server,
        behavior_server,
        bt_navigator,
        lifecycle_manager,
    ]


def generate_launch_description():
    default_params = PathJoinSubstitution(
        [FindPackageShare("tt_swarm"), "config", "nav2_robot.yaml"]
    )
    # Humble's default_nav_to_pose_bt_xml="" tries to load an empty file and
    # fails bringup; default explicitly to the stock navigate_to_pose tree so
    # leader works without the parent launch having to know about it.
    default_bt_xml = PathJoinSubstitution(
        [
            FindPackageShare("nav2_bt_navigator"),
            "behavior_trees",
            "navigate_to_pose_w_replanning_and_recovery.xml",
        ]
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_name", default_value="tb3_0"),
            DeclareLaunchArgument("initial_x", default_value="0.0"),
            DeclareLaunchArgument("initial_y", default_value="0.0"),
            DeclareLaunchArgument("initial_yaw", default_value="0.0"),
            DeclareLaunchArgument(
                "bt_xml",
                default_value=default_bt_xml,
                description="Full path to BT XML loaded by bt_navigator.",
            ),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument(
                "cmd_vel_topic",
                default_value="cmd_vel",
                description="Controller-server output topic. Set to cmd_vel_raw when a local velocity filter owns cmd_vel.",
            ),
            # NOTE: parent launches should pass params_file explicitly. Passing
            # a substitution-derived default through OpaqueFunction has been
            # flaky (RewrittenYaml sees an empty string in some cases).
            DeclareLaunchArgument("params_file", default_value=default_params),
            OpaqueFunction(function=_launch_setup),
        ]
    )
