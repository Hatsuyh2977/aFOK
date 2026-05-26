from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch.conditions import IfCondition
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from pathlib import Path


SPAWN_LAYOUTS = {
    "column": [
        ("tb3_0", -0.5, 0.0, 0.0),
        ("tb3_1", -1.5, 0.0, 0.0),
        ("tb3_2", -2.5, 0.0, 0.0),
    ],
    "triangle": [
        ("tb3_0", -0.5, 0.0, 0.0),
        ("tb3_1", -1.5, 0.65, 0.0),
        ("tb3_2", -1.5, -0.65, 0.0),
    ],
}


def _world_path(context, enable_pedestrians):
    world_value = LaunchConfiguration("world").perform(context)
    if world_value in ("", "blocks"):
        world_file = (
            "three_tb3_blocks_pedestrians.world"
            if enable_pedestrians
            else "three_tb3_blocks.world"
        )
        return PathJoinSubstitution([FindPackageShare("tt_swarm"), "worlds", world_file])
    if world_value == "pedestrians":
        return PathJoinSubstitution(
            [FindPackageShare("tt_swarm"), "worlds", "three_tb3_blocks_pedestrians.world"]
        )
    return world_value


def _spawn_and_controller(context, *args, **kwargs):
    formation_value = LaunchConfiguration("formation").perform(context)
    layout = SPAWN_LAYOUTS.get(formation_value, SPAWN_LAYOUTS["column"])

    # nav2_mode: none | leader | all
    #   none   = no Nav2; formation_controller drives everyone (cmd_vel mode)
    #   leader = Nav2 on tb3_0 only; followers stay on leader-frame chase
    #   all    = Nav2 on every robot. Followers run nav2_goal mode and chase
    #            /tb3_X/goal_update, which formation_controller computes by
    #            looking up reference points on the leader's TRAVERSED path
    #            (Robot Conga-style trajectory tracking, arxiv 2509.16482).
    #            Since the leader's path was produced by Nav2 and is
    #            obstacle-free, follower goals inherit that safety property —
    #            no chase term ever drags a follower into a wall.
    # Back-compat: use_nav2:=true is an alias for nav2_mode:=leader.
    nav2_mode = LaunchConfiguration("nav2_mode").perform(context).lower()
    if LaunchConfiguration("use_nav2").perform(context).lower() in ("true", "1", "yes"):
        if nav2_mode == "none":
            nav2_mode = "leader"
    if nav2_mode not in ("none", "leader", "all"):
        raise RuntimeError(
            f"nav2_mode must be none|leader|all, got '{nav2_mode}'"
        )

    leader_uses_nav2 = nav2_mode in ("leader", "all")
    followers_use_nav2 = nav2_mode == "all"

    # When Nav2 drives tb3_0 we must not also let the formation controller send
    # leader cmd_vel, otherwise the two publishers fight on /tb3_0/cmd_vel.
    if leader_uses_nav2:
        drive_leader_value = "false"
    else:
        drive_leader_value = LaunchConfiguration("leader_auto_drive").perform(context)

    follower_mode_value = "nav2_goal" if followers_use_nav2 else "cmd_vel"
    use_local_controller = (
        LaunchConfiguration("use_local_controller").perform(context).lower()
        in ("true", "1", "yes")
    )
    enable_pedestrians = (
        LaunchConfiguration("enable_pedestrians").perform(context).lower()
        in ("true", "1", "yes")
    )
    # Central RVO2/ORCA swarm controller mode. When true, skip formation_controller
    # and orca_local_controller (and Nav2, unless explicitly requested) — let the
    # tt_swarm_orca node own /<robot>/cmd_vel for all robots. Phase 2 isolation:
    # no costmap, no path, no pedestrians; just verify formation-to-point.
    use_orca_swarm = (
        LaunchConfiguration("use_orca_swarm").perform(context).lower()
        in ("true", "1", "yes")
    )
    # Phase 5: use_orca_swarm + nav2_mode=leader is allowed. Nav2 still
    # runs planner+BT+controller_server (so /tb3_0/plan gets published), but
    # we remap controller_server's cmd_vel to a sink so it does not fight
    # orca_swarm_controller on /tb3_0/cmd_vel. nav2_mode=all (per-follower
    # Nav2) stays disallowed under ORCA — followers don't need their own
    # planner; they chase the formation slot.
    if use_orca_swarm and followers_use_nav2:
        raise RuntimeError(
            "use_orca_swarm:=true requires nav2_mode in {none, leader}; "
            "followers chase their formation slot, they don't need Nav2."
        )
    if use_orca_swarm and use_local_controller:
        raise RuntimeError(
            "use_orca_swarm:=true is exclusive with use_local_controller:=true."
        )

    model_sdf = PathJoinSubstitution(
        [
            FindPackageShare("turtlebot3_gazebo"),
            "models",
            "turtlebot3_burger",
            "model.sdf",
        ]
    )
    formation_config = PathJoinSubstitution(
        [FindPackageShare("tt_swarm"), "config", "formation.yaml"]
    )
    local_controller_config = PathJoinSubstitution(
        [FindPackageShare("tt_swarm"), "config", "orca_local_controller.yaml"]
    )
    burger_urdf_path = PathJoinSubstitution(
        [FindPackageShare("tt_swarm"), "urdf", "turtlebot3_burger.urdf"]
    )
    burger_urdf = Path(burger_urdf_path.perform(context)).read_text(encoding="utf-8")
    # Each robot gets its own /tb3_X/tf and /tb3_X/tf_static so the TF trees do
    # not collide. robot_state_publisher publishes the static link chain
    # (base_footprint->base_link->base_scan, ...), and odom_tf_broadcaster turns
    # each namespaced odom topic into odom->base_footprint on that robot's /tf.
    tf_remap = [("/tf", "tf"), ("/tf_static", "tf_static")]

    gazebo_launch = PathJoinSubstitution(
        [FindPackageShare("gazebo_ros"), "launch", "gazebo.launch.py"]
    )
    spawn_actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gazebo_launch),
            launch_arguments={
                "world": _world_path(context, enable_pedestrians),
                "gui": LaunchConfiguration("gui"),
            }.items(),
        )
    ]
    spawn_actions.append(
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            condition=IfCondition(LaunchConfiguration("rviz")),
            arguments=["-d", LaunchConfiguration("rviz_config")],
            parameters=[{"use_sim_time": LaunchConfiguration("use_sim_time")}],
            remappings=[("/tf", "/tb3_0/tf"), ("/tf_static", "/tb3_0/tf_static")],
        )
    )
    previous_spawn = None
    for name, x, y, yaw in layout:
        rsp_node = Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            namespace=name,
            name="robot_state_publisher",
            output="screen",
            parameters=[
                {
                    "use_sim_time": LaunchConfiguration("use_sim_time"),
                    "publish_frequency": 30.0,
                    "robot_description": burger_urdf,
                }
            ],
            remappings=tf_remap,
        )
        spawn_node = Node(
            package="gazebo_ros",
            executable="spawn_entity.py",
            name=f"spawn_{name}",
            output="screen",
            arguments=[
                "-entity", name,
                "-file", model_sdf,
                "-x", str(x),
                "-y", str(y),
                "-z", "0.01",
                "-Y", str(yaw),
                "-robot_namespace", name,
            ],
        )
        odom_tf_node = Node(
            package="tt_swarm",
            executable="odom_tf_broadcaster",
            namespace=name,
            name="odom_tf_broadcaster",
            output="screen",
            parameters=[{"use_sim_time": LaunchConfiguration("use_sim_time")}],
            remappings=tf_remap,
        )
        if previous_spawn is None:
            spawn_actions.append(rsp_node)
            spawn_actions.append(odom_tf_node)
            spawn_actions.append(spawn_node)
        else:
            spawn_actions.append(
                RegisterEventHandler(
                    event_handler=OnProcessExit(
                        target_action=previous_spawn,
                        on_exit=[rsp_node, odom_tf_node, spawn_node],
                    )
                )
            )
        previous_spawn = spawn_node

    controller = Node(
        package="tt_swarm",
        executable="formation_controller",
        name="formation_controller",
        output="screen",
        parameters=[
            formation_config,
            {
                "use_sim_time": LaunchConfiguration("use_sim_time"),
                "drive_leader": drive_leader_value == "true",
                "formation": formation_value,
                "follower_mode": follower_mode_value,
            },
        ],
        remappings=(
            [
                (f"/{name}/cmd_vel", f"/{name}/cmd_vel_raw")
                for name, _, _, _ in layout
            ]
            if use_local_controller
            else []
        ),
    )
    fleet_visualizer = Node(
        package="tt_swarm",
        executable="fleet_visualizer",
        name="fleet_visualizer",
        output="screen",
        parameters=[
            {
                "use_sim_time": LaunchConfiguration("use_sim_time"),
                "fixed_frame": "map" if leader_uses_nav2 else "odom",
                "formation": formation_value,
            }
        ],
    )

    # In central-ORCA mode, suppress formation_controller (it would fight on
    # /<robot>/cmd_vel). fleet_visualizer is harmless and kept for RViz markers.
    on_last_spawn = [fleet_visualizer] if use_orca_swarm else [controller, fleet_visualizer]
    if use_orca_swarm:
        # When Nav2 is co-running for the leader, consume its /<leader>/plan.
        # Otherwise stay in pure goal_pose mode (Phase 2).
        orca_path_topic = f"/{layout[0][0]}/plan" if leader_uses_nav2 else ""
        # Do NOT pass spawn_x/y/yaw here. In tt_swarm sim /tb3_X/odom is
        # already world-framed (see nav2_robot.launch.py:67-79). The ORCA node
        # default spawn=zeros makes pose composition identity, which is what
        # we want. Passing layout here would double-count the spawn offset.
        orca_robot_names = [r[0] for r in layout]
        # Follower offsets per formation preset. With use_trail_follower=true
        # (default), slot_x is interpreted as lag distance along leader's
        # traversed path (must be <=0), slot_y as lateral offset perpendicular
        # to the local path tangent. So "triangle" here means "two followers
        # 0.6m behind on the trail, +/-0.65m laterally" — a Robot-Conga
        # variant, NOT a body-frame rigid triangle. This is the right semantic
        # for path-following formations and avoids the unreachable-slot
        # pathology at sharp leader yaw changes.
        ORCA_FORMATION_OFFSETS = {
            "column":   {"x": [-0.6, -1.2], "y": [0.0,   0.0]},
            "triangle": {"x": [-0.6, -0.6], "y": [0.65, -0.65]},
        }
        # "custom": let user override via launch args (default mirrors column).
        custom_x = LaunchConfiguration("orca_follower_offset_x").perform(context)
        custom_y = LaunchConfiguration("orca_follower_offset_y").perform(context)
        if formation_value in ORCA_FORMATION_OFFSETS:
            orca_off_x = ORCA_FORMATION_OFFSETS[formation_value]["x"]
            orca_off_y = ORCA_FORMATION_OFFSETS[formation_value]["y"]
        else:
            # parse comma-separated launch arg, e.g. "-0.6,-1.2"
            orca_off_x = [float(v) for v in custom_x.split(",") if v.strip()]
            orca_off_y = [float(v) for v in custom_y.split(",") if v.strip()]
        on_last_spawn.append(
            Node(
                package="tt_swarm_orca",
                executable="orca_swarm_controller",
                name="orca_swarm_controller",
                output="screen",
                parameters=[
                    PathJoinSubstitution(
                        [FindPackageShare("tt_swarm_orca"), "config",
                         "orca_swarm_controller.yaml"]
                    ),
                    {
                        "use_sim_time": LaunchConfiguration("use_sim_time"),
                        "goal_topic": LaunchConfiguration("orca_goal_topic"),
                        "path_topic": orca_path_topic,
                        "robot_names": orca_robot_names,
                        "follower_offset_x": orca_off_x,
                        "follower_offset_y": orca_off_y,
                        # Collision-diag launch overrides. Empty/zero falls
                        # back to whatever the yaml has set.
                        "collision_diag_enable": True,
                        "collision_diag_warn_dist":
                            float(LaunchConfiguration(
                                "collision_diag_warn_dist").perform(context)),
                        "collision_diag_log_every_tick":
                            int(LaunchConfiguration(
                                "collision_diag_log_every_tick").perform(context)),
                        "collision_diag_bg_dist":
                            float(LaunchConfiguration(
                                "collision_diag_bg_dist").perform(context)),
                        "pedestrian_radius":
                            float(LaunchConfiguration(
                                "pedestrian_radius").perform(context)),
                        "pedestrian_safety_clearance":
                            float(LaunchConfiguration(
                                "pedestrian_safety_clearance").perform(context)),
                        "pedestrian_ttc_hard_sec":
                            float(LaunchConfiguration(
                                "pedestrian_ttc_hard_sec").perform(context)),
                        "pedestrian_ttc_brake_sec":
                            float(LaunchConfiguration(
                                "pedestrian_ttc_brake_sec").perform(context)),
                        "pedestrian_escape_speed":
                            float(LaunchConfiguration(
                                "pedestrian_escape_speed").perform(context)),
                        "pedestrian_escape_clearance":
                            float(LaunchConfiguration(
                                "pedestrian_escape_clearance").perform(context)),
                        "pedestrian_safety_consider_dist":
                            float(LaunchConfiguration(
                                "pedestrian_safety_consider_dist").perform(context)),
                        "inplace_turn_deg":
                            float(LaunchConfiguration(
                                "inplace_turn_deg").perform(context)),
                        "turning_crawl_min_fraction":
                            float(LaunchConfiguration(
                                "turning_crawl_min_fraction").perform(context)),
                    },
                ],
            )
        )
    if use_local_controller:
        for robot_name, _, _, _ in layout:
            on_last_spawn.append(
                Node(
                    package="tt_swarm",
                    executable="orca_local_controller",
                    namespace=robot_name,
                    name="orca_local_controller",
                    output="screen",
                    parameters=[
                        local_controller_config,
                        {"use_sim_time": LaunchConfiguration("use_sim_time")},
                    ],
                )
            )
    if enable_pedestrians:
        on_last_spawn.append(
            Node(
                package="tt_swarm",
                executable="pedestrian_driver",
                name="pedestrian_driver",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": LaunchConfiguration("use_sim_time"),
                        "frame_id": "map" if leader_uses_nav2 else "odom",
                    }
                ],
            )
        )

    if leader_uses_nav2:
        # Shared global map (one map_server, /map for all robots' static_layer).
        map_launch = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution(
                    [FindPackageShare("tt_swarm"), "launch", "map_server.launch.py"]
                )
            ),
            launch_arguments={
                "use_sim_time": LaunchConfiguration("use_sim_time"),
            }.items(),
        )
        on_last_spawn.append(map_launch)

        # Per-robot Nav2 stacks. Leader uses the stock BT (RViz 2D Goal Pose
        # works as expected). Followers use follow_point_tight.xml so they
        # chase formation_controller's PoseStamped on /<robot>/goal_update.
        follow_point_xml = PathJoinSubstitution(
            [FindPackageShare("tt_swarm"), "bt_xmls", "follow_point_tight.xml"]
        )
        leader_bt_xml = PathJoinSubstitution(
            [
                FindPackageShare("nav2_bt_navigator"),
                "behavior_trees",
                "navigate_to_pose_w_replanning_and_recovery.xml",
            ]
        )
        nav2_params = PathJoinSubstitution(
            [FindPackageShare("tt_swarm"), "config", "nav2_robot.yaml"]
        )
        # (layout_entry, bt_xml). Leader uses stock navigate_to_pose BT so
        # 2D Goal Pose works; followers use follow_point_tight.xml to chase
        # /<robot>/goal_update (which formation_controller fills with points
        # off the leader's traversed obstacle-free path).
        nav_robots = [(layout[0], leader_bt_xml)]
        if followers_use_nav2:
            nav_robots += [(layout[i], follow_point_xml) for i in (1, 2)]
        for (robot_name, init_x, init_y, init_yaw), bt_xml in nav_robots:
            nav2_launch = IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [FindPackageShare("tt_swarm"), "launch", "nav2_robot.launch.py"]
                    )
                ),
                launch_arguments={
                    "use_sim_time": LaunchConfiguration("use_sim_time"),
                    "robot_name": robot_name,
                    "initial_x": str(init_x),
                    "initial_y": str(init_y),
                    "initial_yaw": str(init_yaw),
                    "bt_xml": bt_xml,
                    "params_file": nav2_params,
                    "cmd_vel_topic": (
                        "cmd_vel_raw" if use_local_controller
                        # Sink Nav2's cmd_vel when ORCA owns the bus — we still
                        # need controller_server alive so the BT progresses
                        # through FollowPath and planner keeps publishing
                        # /<leader>/plan, but its velocity output is discarded.
                        else "_nav2_cmd_vel_sink" if use_orca_swarm
                        else "cmd_vel"
                    ),
                }.items(),
            )
            on_last_spawn.append(nav2_launch)

    spawn_actions.append(
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=previous_spawn,
                on_exit=on_last_spawn,
            )
        )
    )
    return spawn_actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("leader_auto_drive", default_value="true"),
            DeclareLaunchArgument("gui", default_value="true"),
            DeclareLaunchArgument("rviz", default_value="true"),
            DeclareLaunchArgument(
                "rviz_config",
                default_value=PathJoinSubstitution(
                    [FindPackageShare("tt_swarm"), "rviz", "three_tb3_dynamic.rviz"]
                ),
            ),
            DeclareLaunchArgument(
                "formation",
                default_value="column",
                description="Formation preset: column | triangle | custom. Sets spawn positions, formation_controller offsets, AND (when use_orca_swarm:=true) the ORCA follower offsets. For 'custom' under ORCA, pass orca_follower_offset_x / _y.",
            ),
            DeclareLaunchArgument(
                "nav2_mode",
                default_value="none",
                description="none | leader | all. 'leader' = Nav2 on tb3_0 only. 'all' = Nav2 on all three; followers use Robot-Conga-style path tracking (target = reference point on leader's traversed obstacle-free path).",
            ),
            DeclareLaunchArgument(
                "use_nav2",
                default_value="false",
                description="Back-compat alias: true is equivalent to nav2_mode:=leader.",
            ),
            DeclareLaunchArgument(
                "use_local_controller",
                default_value="false",
                description="true enables the ORCA-inspired velocity filter: upstream cmd_vel is remapped to cmd_vel_raw, filter publishes cmd_vel.",
            ),
            DeclareLaunchArgument(
                "use_orca_swarm",
                default_value="false",
                description="true switches to central tt_swarm_orca: skips formation_controller and orca_local_controller; tt_swarm_orca owns /<robot>/cmd_vel. Compatible with nav2_mode=leader (Phase 5: leader path goes to ORCA, Nav2 controller_server cmd_vel sinked).",
            ),
            DeclareLaunchArgument(
                "orca_goal_topic",
                # Default to the namespaced goal Nav2 already consumes, so a
                # single RViz click drives both planning and the no-path fallback.
                default_value="/tb3_0/goal_pose",
                description="Topic tt_swarm_orca listens on for one-shot goals (used when no Nav2 path is available).",
            ),
            DeclareLaunchArgument(
                "orca_follower_offset_x",
                default_value="-0.6,-1.2",
                description="Only used when formation:=custom AND use_orca_swarm:=true. Comma-separated lag distances along leader trail (must be <=0 in trail mode). One value per follower.",
            ),
            DeclareLaunchArgument(
                "orca_follower_offset_y",
                default_value="0.0,0.0",
                description="Only used when formation:=custom AND use_orca_swarm:=true. Comma-separated lateral offsets perpendicular to leader trail tangent. One value per follower.",
            ),
            DeclareLaunchArgument(
                "enable_pedestrians",
                default_value="false",
                description="true spawns two lidar-visible moving pedestrian models and starts pedestrian_driver.",
            ),
            DeclareLaunchArgument(
                "collision_diag_warn_dist",
                default_value="0.75",
                description="ORCA diag WARN threshold (m). Pairs (robot, actor) closer than this emit a one-line WARN with clamp_mode, in_rejoin, pref/cmd vectors, angles. CONTACT severity at < robot_radius+ped_radius.",
            ),
            DeclareLaunchArgument(
                "collision_diag_log_every_tick",
                default_value="20",
                description="ORCA diag background sampling period in ticks (20Hz). At 20 -> 1 line/sec/pair when pair is closer than collision_diag_bg_dist. Set 0 to silence background sampling and only log warn/contact.",
            ),
            DeclareLaunchArgument(
                "collision_diag_bg_dist",
                default_value="1.20",
                description="ORCA diag background distance gate (m). Background lines only fire when at least one (robot, actor) pair is closer than this. Set very large (e.g. 100.0) to always sample.",
            ),
            DeclareLaunchArgument(
                "pedestrian_radius",
                default_value="0.25",
                description="ORCA pedestrian footprint radius (m). With robot_radius=0.20, 0.25 means CONTACT at ~0.45m center distance.",
            ),
            DeclareLaunchArgument(
                "pedestrian_safety_clearance",
                default_value="0.25",
                description="Last-resort safety-shell clearance beyond robot_radius+pedestrian_radius. Lower values make robots less likely to reverse early.",
            ),
            DeclareLaunchArgument(
                "pedestrian_ttc_hard_sec",
                default_value="0.80",
                description="Hard escape TTC threshold for pedestrian safety shell.",
            ),
            DeclareLaunchArgument(
                "pedestrian_ttc_brake_sec",
                default_value="1.60",
                description="Brake TTC threshold for pedestrian safety shell.",
            ),
            DeclareLaunchArgument(
                "pedestrian_escape_speed",
                default_value="0.12",
                description="Linear speed used by last-resort pedestrian escape.",
            ),
            DeclareLaunchArgument(
                "pedestrian_escape_clearance",
                default_value="0.08",
                description="Extra margin beyond modeled contact where true reverse/escape is allowed; outside this band the shell brakes/yields instead.",
            ),
            DeclareLaunchArgument(
                "pedestrian_safety_consider_dist",
                default_value="1.80",
                description="Control-side pedestrian distance gate for safety shell; independent of diagnostic background logging.",
            ),
            DeclareLaunchArgument(
                "inplace_turn_deg",
                default_value="60.0",
                description="ORCA holonomic-to-diff in-place turn threshold. Larger values keep moving while turning.",
            ),
            DeclareLaunchArgument(
                "turning_crawl_min_fraction",
                default_value="0.20",
                description="Minimum fraction of ORCA speed retained while turning toward a diagonal command.",
            ),
            DeclareLaunchArgument(
                "world",
                default_value="blocks",
                description="blocks | pedestrians | full path to a Gazebo world file.",
            ),
            SetEnvironmentVariable(
                name="GAZEBO_MODEL_PATH",
                value=[
                    PathJoinSubstitution([FindPackageShare("tt_swarm"), "models"]),
                    ":",
                    EnvironmentVariable("GAZEBO_MODEL_PATH", default_value=""),
                ],
            ),
            OpaqueFunction(function=_spawn_and_controller),
        ]
    )
