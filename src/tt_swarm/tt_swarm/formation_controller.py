import math
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rcl_interfaces.msg import SetParametersResult
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String


# nav2_costmap_2d publishes OccupancyGrid where 100=LETHAL_OBSTACLE,
# 99=INSCRIBED_INFLATED_OBSTACLE, 0=FREE, -1=UNKNOWN. We treat anything >=99
# as "NavfnPlanner will refuse to start from here" and shrink lateral offset
# until the target cell is below this threshold.
COSTMAP_INFLATED_THRESHOLD = 99

# Rescue parameters: when a follower's *current* pose is in INSCRIBED and
# the nav driver has accumulated failures, we briefly reverse it out so
# Navfn can plan again.
#
# With cost_scaling_factor=5, inscribed_radius=0.18, inflation cost falls
# below INSCRIBED_INFLATED_OBSTACLE (99 in OccupancyGrid units) only at
# d ≈ 0.40 m from the obstacle. So a follower that drifted to within
# robot_radius (0.18 m) of a block needs to back off by ~0.25 m to escape
# the "Navfn refuses to plan" zone. 0.12 m/s × 5 s = 0.60 m total —
# comfortably enough, with margin for friction / partial-yaw geometry.
RESCUE_REVERSE_SPEED_M_S = -0.12
RESCUE_MAX_DURATION_SEC = 5.0
RESCUE_TRIGGER_FAILURES = 1  # how many seed failures before rescue kicks in


# follower_offset_x is interpreted as "lag along the leader's traversed
# path" (meters behind on the recorded trajectory, positive value used);
# follower_offset_y is "lateral offset from the path tangent" (positive =
# left of the follower's assigned slot normal). The slot normal is made
# continuous per follower so a 180° leader yaw flip on a return trip does not
# make the left/right triangle slots swap identities.
FORMATION_PRESETS: Dict[str, List[Tuple[float, float]]] = {
    "column": [(-1.0, 0.0), (-2.0, 0.0)],
    "triangle": [(-1.0, 0.65), (-1.0, -0.65)],
}

FOLLOWER_MODES = {"cmd_vel", "nav2_goal"}


@dataclass
class Pose2D:
    x: float
    y: float
    yaw: float
    stamp_sec: float


@dataclass
class ScanSummary:
    front: float
    left: float
    right: float
    stamp_sec: float


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def wrap_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def segments_intersect(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
    d: Tuple[float, float],
) -> bool:
    """True when line segments a-b and c-d properly cross.

    Used as a guard on the *moving goal* trajectories for the two symmetric
    triangle slots. If the targets would cross, Nav2 faithfully makes the
    robots try to exchange slots; the formation layer should prevent that.
    """

    def orient(
        p: Tuple[float, float],
        q: Tuple[float, float],
        r: Tuple[float, float],
    ) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    eps = 1e-6
    return (o1 * o2 < -eps) and (o3 * o4 < -eps)


class LeaderPathBuffer:
    """Arc-length-indexed history of leader poses.

    Followers query points "lag_distance meters behind the current leader
    position along the path the leader actually traversed". This is the core
    of Robot Conga-style trajectory-tracking formation control (arxiv
    2509.16482, 2025): because the leader's path was produced by Nav2 and is
    therefore obstacle-free, followers inheriting reference points on that
    path also inherit safety — no chase term ever drags a follower into a
    wall.

    Entries are (arc_length, x, y, yaw). New leader poses are only appended
    when the leader has moved more than `min_step_m` since the previous
    entry (silences noise; bounds memory). Old entries beyond
    `max_distance_m` of arc are trimmed.

    Thread-safe: writes (from _odom_cb) and reads (from _control_step) may
    happen on different MultiThreadedExecutor threads.
    """

    def __init__(self, max_distance_m: float = 10.0, min_step_m: float = 0.05) -> None:
        self._entries: List[Tuple[float, float, float, float]] = []
        self._max_distance = max_distance_m
        self._min_step = min_step_m
        self._lock = threading.Lock()

    def add(self, x: float, y: float, yaw: float) -> None:
        with self._lock:
            if not self._entries:
                self._entries.append((0.0, x, y, yaw))
                return
            last_s, lx, ly, _ = self._entries[-1]
            step = math.hypot(x - lx, y - ly)
            if step < self._min_step:
                return
            s = last_s + step
            self._entries.append((s, x, y, yaw))
            # Trim trailing entries that are now too far behind the leader.
            while (
                len(self._entries) > 1
                and (s - self._entries[0][0]) > self._max_distance
            ):
                self._entries.pop(0)

    def query_lag(self, lag_distance: float) -> Optional[Tuple[float, float, float]]:
        """Return (x, y, yaw) at `lag_distance` meters behind the current
        leader position along the traversed path, or None if the buffer
        doesn't yet contain that much history."""
        if lag_distance < 0.0:
            lag_distance = 0.0
        with self._lock:
            if not self._entries:
                return None
            current_s = self._entries[-1][0]
            target_s = current_s - lag_distance
            if target_s < self._entries[0][0]:
                return None  # buffer not deep enough yet
            # Walk back from latest until we straddle target_s. With min_step
            # ≥ 5 cm and max_distance 10 m, buffer length is bounded ~200,
            # so linear is fine (and beats binary search on cache locality).
            entries = self._entries
            for i in range(len(entries) - 1, 0, -1):
                s, x, y, yaw = entries[i]
                prev_s, px, py, pyaw = entries[i - 1]
                if prev_s <= target_s <= s:
                    span = max(1e-9, s - prev_s)
                    t = (target_s - prev_s) / span
                    rx = px + t * (x - px)
                    ry = py + t * (y - py)
                    # Use the traversed path segment as the reference tangent,
                    # not the leader's odometry yaw. During a turn-around the
                    # robot can rotate in place or swing its heading while the
                    # path point barely moves; using odom yaw there makes the
                    # triangle slots rotate across each other. Segment geometry
                    # keeps the lateral offset tied to the path the leader
                    # actually drove.
                    dx = x - px
                    dy = y - py
                    if math.hypot(dx, dy) > 1e-6:
                        ryaw = math.atan2(dy, dx)
                    else:
                        ryaw = pyaw + t * wrap_angle(yaw - pyaw)
                    return rx, ry, ryaw
            return None


def yaw_to_quaternion(yaw: float) -> Tuple[float, float, float, float]:
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


class _NavGoalDriver:
    """Drives one follower via its Nav2 stack using the follow_point BT.

    Seeds the BT with a one-shot NavigateToPose action goal, then publishes
    updated formation targets to /<robot>/goal_update as PoseStamped at a
    high rate. Nav2's RateController throttles replanning internally, so
    publishing at 10 Hz is safe.

    State machine:
      PENDING_SEED -> SEEDING -> ACTIVE -> PENDING_SEED (on goal end/failure)
    """

    PENDING_SEED = "pending_seed"
    SEEDING = "seeding"
    ACTIVE = "active"

    # Base cooldown between seed attempts. Doubles on each consecutive failure
    # up to RESEED_COOLDOWN_MAX_SEC, so when Nav2 plan is hopeless (follower
    # trapped near an obstacle) we back off instead of spinning at 0.67 Hz.
    RESEED_COOLDOWN_BASE_SEC = 1.5
    RESEED_COOLDOWN_MAX_SEC = 15.0
    # Skip goal_update publishes if the new target is within this many meters
    # of the previously published target. Avoids flooding controller_server
    # with "received goal" / "reached goal" events every 50 ms when the
    # leader (and therefore the formation target) is stationary.
    GOAL_UPDATE_DEADBAND_M = 0.05
    # Heartbeat: even when deadband says "skip", publish at least this often
    # so the GoalUpdater's "last received" stamp stays fresh. Otherwise after
    # a re-seed the action goal stamp becomes newer than any subscribed
    # goal_update, and Nav2 logs "received goal older than current goal,
    # ignoring" and the follower freezes on the stale re-seed pose.
    GOAL_UPDATE_HEARTBEAT_SEC = 0.5

    def __init__(self, node: Node, robot_name: str, callback_group=None) -> None:
        self._node = node
        self._name = robot_name
        self._action_client = ActionClient(
            node,
            NavigateToPose,
            f"/{robot_name}/navigate_to_pose",
            callback_group=callback_group,
        )
        self._goal_pub = node.create_publisher(
            PoseStamped, f"/{robot_name}/goal_update", 10
        )
        self._state = self.PENDING_SEED
        self._last_log_sec = 0.0
        self._last_seed_attempt_sec = -1e9
        self._last_published_xy: Optional[Tuple[float, float]] = None
        self._last_published_sec: float = 0.0
        self._consecutive_failures: int = 0
        # Live goal handle so we can cancel during rescue.
        self._goal_handle = None
        # When the rescue logic (in FormationController) takes over the
        # follower because it's stuck in INSCRIBED, it pauses this driver so
        # we don't keep publishing goal_update / re-seeding into a position
        # Nav2 can't plan from.
        self._paused: bool = False

    def pause(self) -> None:
        if not self._paused:
            self._node.get_logger().info(
                f"{self._name}: nav goal driver paused (rescue takeover)"
            )
            # Cancel any active Nav2 goal so bt_navigator stops trying to
            # ComputePathToPose from the stuck pose every second. Without this
            # the BT keeps logging "GridBased failed", the action eventually
            # ABORTs, _on_goal_done fires, _consecutive_failures grows — all
            # noise that we don't care about during rescue. After cancel the
            # BT exits cleanly and goes idle until we re-seed on resume.
            if self._goal_handle is not None:
                self._goal_handle.cancel_goal_async()
                self._goal_handle = None
        self._paused = True

    def resume(self) -> None:
        if self._paused:
            self._node.get_logger().info(
                f"{self._name}: nav goal driver resumed (rescue complete)"
            )
        self._paused = False
        # Fresh start so the next tick publishes immediately even if XY is
        # unchanged, and we don't carry over backoff from before the rescue.
        self._last_published_xy = None
        self._last_published_sec = 0.0
        self._consecutive_failures = 0
        # Force a fresh seed on next tick — old action was cancelled during pause.
        self._state = self.PENDING_SEED
        self._last_seed_attempt_sec = -1e9

    def _current_reseed_cooldown(self) -> float:
        # 1.5, 3, 6, 12, 15 (cap). Once a seed stays ACTIVE for >5s without
        # ending, reset (success). See _on_goal_done.
        backoff = self.RESEED_COOLDOWN_BASE_SEC * (2 ** self._consecutive_failures)
        return min(backoff, self.RESEED_COOLDOWN_MAX_SEC)

    def tick(self, target: PoseStamped) -> None:
        if self._paused:
            return
        now = self._node.get_clock().now().nanoseconds * 1e-9
        if self._state == self.PENDING_SEED:
            if now - self._last_seed_attempt_sec < self._current_reseed_cooldown():
                return
            if not self._action_client.server_is_ready():
                self._throttled_log(
                    f"{self._name}: waiting for /{self._name}/navigate_to_pose"
                )
                return
            self._node.get_logger().info(
                f"{self._name}: seeding nav2 with initial formation goal "
                f"(attempt {self._consecutive_failures + 1})"
            )
            # Publish goal_update with the SAME stamp/pose right before sending
            # the action. This way GoalUpdater's last_received cache is already
            # >= action goal stamp before BT first ticks — eliminates the
            # "received goal older than current goal" race when seed action and
            # BT failure happen within the same 100 ms window.
            self._goal_pub.publish(target)
            self._last_published_xy = (target.pose.position.x, target.pose.position.y)
            self._last_published_sec = now

            goal_msg = NavigateToPose.Goal()
            goal_msg.pose = target
            future = self._action_client.send_goal_async(goal_msg)
            future.add_done_callback(self._on_goal_response)
            self._state = self.SEEDING
            self._last_seed_attempt_sec = now
        elif self._state == self.ACTIVE:
            tx, ty = target.pose.position.x, target.pose.position.y
            stale_xy = self._last_published_xy is not None and (
                math.hypot(tx - self._last_published_xy[0], ty - self._last_published_xy[1])
                < self.GOAL_UPDATE_DEADBAND_M
            )
            heartbeat_due = (
                now - self._last_published_sec >= self.GOAL_UPDATE_HEARTBEAT_SEC
            )
            if stale_xy and not heartbeat_due:
                return  # target hasn't moved AND heartbeat not due; spare the BT.
            self._goal_pub.publish(target)
            self._last_published_xy = (tx, ty)
            self._last_published_sec = now
        # SEEDING: do nothing, wait for callback.

    def _on_goal_response(self, future) -> None:
        handle = future.result()
        if not handle.accepted:
            self._node.get_logger().warn(
                f"{self._name}: nav2 rejected seed goal; will retry"
            )
            self._consecutive_failures += 1
            self._state = self.PENDING_SEED
            return
        self._state = self.ACTIVE
        self._active_start_sec = (
            self._node.get_clock().now().nanoseconds * 1e-9
        )
        self._goal_handle = handle  # save so pause() can cancel
        # Reset deadband state on re-seed: action goal stamp is now "current",
        # so the very next tick must publish a fresh goal_update regardless of
        # XY distance. Without this, deadband can permanently suppress publishes
        # whenever the new formation target happens to be within 5 cm of the
        # last published one, leaving GoalUpdater stuck on the stale action pose.
        self._last_published_xy = None
        self._last_published_sec = 0.0
        self._node.get_logger().info(
            f"{self._name}: nav2 seed accepted; switching to goal_update stream"
        )
        handle.get_result_async().add_done_callback(self._on_goal_done)

    def _on_goal_done(self, future) -> None:
        # BT exited (either succeeded — unlikely with KeepRunningUntilFailure —
        # or failed due to unreachable goal, cancel, etc). Re-seed next tick.
        result = future.result()
        status = getattr(result, "status", -1)
        now = self._node.get_clock().now().nanoseconds * 1e-9
        active_for = now - getattr(self, "_active_start_sec", now)
        self._goal_handle = None  # action is over
        # If the BT stayed active for >5 s before failing, treat as a healthy
        # session and reset backoff. If it failed quickly (<5 s), bump counter.
        if active_for >= 5.0:
            self._consecutive_failures = 0
        else:
            self._consecutive_failures += 1
        # Skip the noisy log when we're paused — the cancel during rescue is
        # expected, not a problem.
        if not self._paused:
            self._node.get_logger().warn(
                f"{self._name}: nav2 goal ended (status={status}, active={active_for:.1f}s, "
                f"next retry in {self._current_reseed_cooldown():.1f}s)"
            )
        self._state = self.PENDING_SEED

    def _throttled_log(self, msg: str) -> None:
        now = self._node.get_clock().now().nanoseconds * 1e-9
        if now - self._last_log_sec >= 5.0:
            self._node.get_logger().info(msg)
            self._last_log_sec = now


class FormationController(Node):
    def __init__(self) -> None:
        super().__init__("formation_controller")

        self.declare_parameter("leader_name", "tb3_0")
        self.declare_parameter("follower_names", ["tb3_1", "tb3_2"])
        self.declare_parameter("formation", "column")
        self.declare_parameter("follower_offset_x", [-1.0, -2.0])
        self.declare_parameter("follower_offset_y", [0.0, 0.0])
        self.declare_parameter("drive_leader", True)
        self.declare_parameter("follower_mode", "cmd_vel")
        self.declare_parameter("leader_linear_speed", 0.16)
        self.declare_parameter("leader_angular_speed", 0.08)
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("max_linear_speed", 0.22)
        self.declare_parameter("max_angular_speed", 1.3)
        self.declare_parameter("distance_tolerance", 0.08)
        self.declare_parameter("kp_linear", 0.65)
        self.declare_parameter("kp_angular", 1.9)
        self.declare_parameter("odom_timeout_sec", 1.0)
        self.declare_parameter("obstacle_slow_distance", 0.55)
        self.declare_parameter("obstacle_stop_distance", 0.28)
        self.declare_parameter("obstacle_turn_gain", 1.0)
        # When formation switches at runtime, lerp the per-follower offset
        # from old to new over this duration. A sudden 0.65 m lateral jump
        # (column -> triangle) makes follower's goal cross block_center
        # instantly; Nav2 sees an unreachable goal and the chase term in
        # hybrid mode drags the robot straight into the obstacle. Cosine
        # interp keeps the goal trajectory smooth.
        self.declare_parameter("formation_morph_sec", 2.0)

        self.leader_name = self.get_parameter("leader_name").value
        self.follower_names = list(self.get_parameter("follower_names").value)
        self.formation = str(self.get_parameter("formation").value)
        offset_x = list(self.get_parameter("follower_offset_x").value)
        offset_y = list(self.get_parameter("follower_offset_y").value)
        self.custom_offsets = (offset_x, offset_y)
        self.offsets = self._resolve_offsets(self.formation)

        self.drive_leader = bool(self.get_parameter("drive_leader").value)
        self.follower_mode = str(self.get_parameter("follower_mode").value)
        if self.follower_mode not in FOLLOWER_MODES:
            raise ValueError(
                f"follower_mode '{self.follower_mode}' not in {FOLLOWER_MODES}"
            )
        self.leader_linear_speed = float(self.get_parameter("leader_linear_speed").value)
        self.leader_angular_speed = float(self.get_parameter("leader_angular_speed").value)
        self.max_linear_speed = float(self.get_parameter("max_linear_speed").value)
        self.max_angular_speed = float(self.get_parameter("max_angular_speed").value)
        self.distance_tolerance = float(self.get_parameter("distance_tolerance").value)
        self.kp_linear = float(self.get_parameter("kp_linear").value)
        self.kp_angular = float(self.get_parameter("kp_angular").value)
        self.odom_timeout_sec = float(self.get_parameter("odom_timeout_sec").value)
        self.obstacle_slow_distance = float(self.get_parameter("obstacle_slow_distance").value)
        self.obstacle_stop_distance = float(self.get_parameter("obstacle_stop_distance").value)
        self.obstacle_turn_gain = float(self.get_parameter("obstacle_turn_gain").value)
        self.formation_morph_sec = max(0.05, float(self.get_parameter("formation_morph_sec").value))
        # Active formation morph (None == not interpolating).
        self._morph_from: Optional[Dict[str, Tuple[float, float]]] = None
        self._morph_start_sec: float = 0.0
        # Per-follower lateral slot-normal anchors. Raw path/leader normals
        # can rotate 180° when the leader returns along the same path. If we
        # merely follow that rotation, tb3_1/tb3_2 will try to exchange the
        # symmetric triangle slots. Anchoring the *side* means we still use the
        # current path normal axis, but choose the sign closest to the original
        # assigned side, so returning does not require a crossover.
        self._slot_normals: Dict[str, Tuple[float, float]] = {}
        # Name-to-side assignment for the symmetric two-follower triangle.
        # It is chosen when entering triangle from the robots' current
        # positions, then preserved, so a column->triangle->return workflow
        # does not force the followers to exchange physical slots.
        self._triangle_slot_signs: Dict[str, float] = {}

        self.poses: Dict[str, Pose2D] = {}
        self.scans: Dict[str, ScanSummary] = {}
        self.cmd_pubs: Dict[str, "rclpy.publisher.Publisher"] = {}
        self.nav_drivers: Dict[str, _NavGoalDriver] = {}
        # Last published formation target per follower. For symmetric
        # triangle slots this lets us detect and suppress "moving goal
        # crossover" before Nav2 tries to drive the robots through each other.
        self._last_targets: Dict[str, Tuple[float, float]] = {}
        # Leader trajectory buffer for path-tracking formation control.
        # Capacity covers the biggest follower offset_x we expect (~2 m for
        # column tb3_2) plus headroom for triangle interpolation.
        self.leader_path = LeaderPathBuffer(max_distance_m=10.0, min_step_m=0.05)

        # Three separate callback groups so MultiThreadedExecutor can run them
        # on independent threads:
        #   _timer_cb_group   : the 20 Hz _control_step
        #   _io_cb_group      : odom/scan subscriptions, action client futures
        #   default           : everything we don't explicitly group, most
        #                       importantly the parameter service that
        #                       Node.__init__ registers under the hood.
        # Without this, `ros2 param set` times out because the param service
        # waits behind ~165 msg/s of subscription + timer callbacks on a
        # single-threaded executor.
        self._timer_cb_group = MutuallyExclusiveCallbackGroup()
        self._io_cb_group = MutuallyExclusiveCallbackGroup()

        for robot_name in [self.leader_name, *self.follower_names]:
            # cmd_vel publisher is only needed for robots we drive directly.
            # In nav2_goal follower mode, Nav2 owns /<follower>/cmd_vel and we
            # must not publish there ourselves.
            needs_cmd_vel = (
                robot_name == self.leader_name
                or self.follower_mode == "cmd_vel"
            )
            if needs_cmd_vel:
                self.cmd_pubs[robot_name] = self.create_publisher(
                    Twist, f"/{robot_name}/cmd_vel", 10
                )
            self.create_subscription(
                Odometry,
                f"/{robot_name}/odom",
                lambda msg, name=robot_name: self._odom_cb(name, msg),
                10,
                callback_group=self._io_cb_group,
            )
            self.create_subscription(
                LaserScan,
                f"/{robot_name}/scan",
                lambda msg, name=robot_name: self._scan_cb(name, msg),
                10,
                callback_group=self._io_cb_group,
            )

        # Per-follower global_costmap subscription: lets us validate the
        # path-tracking target (path_point + lateral offset) before publishing.
        # If target lands in INSCRIBED_INFLATED or LETHAL, we shrink |offset_y|
        # toward 0, auto-degrading triangle to column in narrow corridors so
        # Navfn doesn't refuse to plan.
        self.costmaps: Dict[str, OccupancyGrid] = {}
        costmap_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        # Per-follower rescue state: tracks active reverse-cmd_vel manoeuvre
        # used when follower's pose drifts into INSCRIBED inflation (Navfn
        # refuses to plan from there) and re-seeding keeps failing.
        self.rescue_active: Dict[str, bool] = {}
        self.rescue_start_sec: Dict[str, float] = {}
        self.rescue_pubs: Dict[str, "rclpy.publisher.Publisher"] = {}
        if self.follower_mode == "nav2_goal":
            for follower_name in self.follower_names:
                self.nav_drivers[follower_name] = _NavGoalDriver(
                    self, follower_name, callback_group=self._io_cb_group
                )
                self.create_subscription(
                    OccupancyGrid,
                    f"/{follower_name}/global_costmap/costmap",
                    lambda msg, name=follower_name: self._costmap_cb(name, msg),
                    costmap_qos,
                    callback_group=self._io_cb_group,
                )
                # Co-exists with Nav2 controller_server publisher on the same
                # topic. During rescue, Nav2 has no plan and is emitting
                # nothing, so our reverse Twist is the only writer.
                self.rescue_pubs[follower_name] = self.create_publisher(
                    Twist, f"/{follower_name}/cmd_vel", 10
                )
                self.rescue_active[follower_name] = False
                self.rescue_start_sec[follower_name] = 0.0

        # Topic-based formation switcher. `ros2 param set` involves daemon /
        # service-discovery round-trips that time out when Gazebo+RViz peg the
        # CPU (we see this at load avg 30+). A plain topic publish is one-shot,
        # zero handshake, and rides the IO callback group like any other
        # subscription, so it stays responsive even under load.
        #
        # Usage:
        #   ros2 topic pub --once /formation_controller/set_formation \
        #       std_msgs/String "{data: triangle}"
        self.create_subscription(
            String,
            "~/set_formation",
            self._on_formation_command,
            10,
            callback_group=self._io_cb_group,
        )

        rate = float(self.get_parameter("control_rate_hz").value)
        self.timer = self.create_timer(
            1.0 / rate, self._control_step, callback_group=self._timer_cb_group
        )
        self.add_on_set_parameters_callback(self._on_param_change)
        self.get_logger().info(
            f"leader={self.leader_name}, followers={self.follower_names}, "
            f"formation={self.formation}, drive_leader={self.drive_leader}, "
            f"follower_mode={self.follower_mode}"
        )

    def _resolve_offsets(self, formation: str) -> Dict[str, Tuple[float, float]]:
        if formation == "custom":
            offset_x, offset_y = self.custom_offsets
        elif formation in FORMATION_PRESETS:
            preset = FORMATION_PRESETS[formation]
            if len(preset) < len(self.follower_names):
                raise ValueError(
                    f"preset '{formation}' defines {len(preset)} slots but "
                    f"{len(self.follower_names)} followers configured"
                )
            offset_x = [preset[i][0] for i in range(len(self.follower_names))]
            offset_y = [preset[i][1] for i in range(len(self.follower_names))]
        else:
            raise ValueError(
                f"unknown formation '{formation}'; expected one of "
                f"{list(FORMATION_PRESETS)} or 'custom'"
            )
        if len(offset_x) != len(self.follower_names) or len(offset_y) != len(
            self.follower_names
        ):
            raise ValueError("follower offset arrays must match follower_names length")
        return {
            name: (float(offset_x[index]), float(offset_y[index]))
            for index, name in enumerate(self.follower_names)
        }

    def _on_formation_command(self, msg: String) -> None:
        """Topic-based formation switcher; bypasses the parameter service."""
        name = msg.data.strip()
        if not name:
            return
        if name == self.formation:
            return
        try:
            new_offsets = self._resolve_offsets(name)
        except ValueError as exc:
            self.get_logger().warn(
                f"set_formation: rejected '{name}': {exc}"
            )
            return
        # Snapshot the *currently effective* offsets (post any in-flight morph)
        # as the morph's "from" point, then commit the new offsets and start
        # a fresh morph timer. (Variable shadowing: `name` is the new formation
        # string; rename loop var to avoid clobbering it.)
        self._morph_from = {fn: self._effective_offset(fn) for fn in self.follower_names}
        self.formation = name
        self.offsets = new_offsets
        self._update_triangle_slot_assignment()
        self._morph_start_sec = self._now_sec()
        self.get_logger().info(
            f"set_formation: switched to '{name}' "
            f"(morph over {self.formation_morph_sec:.1f}s)"
        )
        # Sync the ROS parameter so `ros2 param get /formation_controller
        # formation` reflects the topic-driven switch. The on-set callback
        # (_on_param_change) will see new_formation == self.formation and
        # return early, so we don't double-apply the morph.
        try:
            self.set_parameters([Parameter("formation", Parameter.Type.STRING, name)])
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"set_formation: param sync failed: {exc}")

    def _effective_offset(self, follower_name: str) -> Tuple[float, float]:
        """Return offset (x, y) at this instant, blending across formation morph."""
        new_x, new_y = self.offsets[follower_name]
        if self.formation == "triangle" and follower_name in self._triangle_slot_signs:
            new_y = abs(new_y) * self._triangle_slot_signs[follower_name]
        if self._morph_from is None:
            return new_x, new_y
        elapsed = self._now_sec() - self._morph_start_sec
        if elapsed >= self.formation_morph_sec:
            self._morph_from = None  # morph done
            return new_x, new_y
        phase = clamp(elapsed / self.formation_morph_sec, 0.0, 1.0)
        # Cosine ease so the goal velocity is continuous at start and end.
        blend = 0.5 * (1.0 - math.cos(math.pi * phase))
        old_x, old_y = self._morph_from.get(follower_name, (new_x, new_y))
        return (
            (1.0 - blend) * old_x + blend * new_x,
            (1.0 - blend) * old_y + blend * new_y,
        )

    def _stable_lateral_normal(
        self, follower_name: str, nx: float, ny: float
    ) -> Tuple[float, float]:
        """Return a per-follower side-anchored lateral normal.

        A raw normal derived from odometry yaw/path tangent is mathematically
        valid, but it can rotate/flip when the leader drives back along the
        same path. For a triangle formation, both sign choices are still a
        triangle; the safer behaviour is to keep each follower's slot side
        anchored and avoid a left/right crossover.
        """
        norm = math.hypot(nx, ny)
        if norm < 1e-9:
            return nx, ny
        nx /= norm
        ny /= norm
        anchor = self._slot_normals.get(follower_name)
        if anchor is None:
            self._slot_normals[follower_name] = (nx, ny)
            return nx, ny
        if (nx * anchor[0] + ny * anchor[1]) < 0.0:
            nx, ny = -nx, -ny
        return nx, ny

    def _on_param_change(self, params) -> SetParametersResult:
        new_formation = self.formation
        new_custom_x, new_custom_y = self.custom_offsets
        for param in params:
            if param.name == "formation":
                new_formation = str(param.value)
            elif param.name == "follower_offset_x":
                new_custom_x = list(param.value)
            elif param.name == "follower_offset_y":
                new_custom_y = list(param.value)
        if (
            new_formation == self.formation
            and new_custom_x == self.custom_offsets[0]
            and new_custom_y == self.custom_offsets[1]
        ):
            return SetParametersResult(successful=True)
        try:
            saved_custom = self.custom_offsets
            self.custom_offsets = (new_custom_x, new_custom_y)
            offsets = self._resolve_offsets(new_formation)
        except ValueError as exc:
            self.custom_offsets = saved_custom
            return SetParametersResult(successful=False, reason=str(exc))
        # Snapshot effective offsets before committing the new ones — see
        # _on_formation_command for rationale.
        self._morph_from = {
            name: self._effective_offset(name) for name in self.follower_names
        }
        self.formation = new_formation
        self.offsets = offsets
        self._update_triangle_slot_assignment()
        self._morph_start_sec = self._now_sec()
        self.get_logger().info(
            f"formation switched to '{self.formation}' "
            f"(morph over {self.formation_morph_sec:.1f}s)"
        )
        return SetParametersResult(successful=True)

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _update_triangle_slot_assignment(self) -> None:
        """Assign triangle +/− lateral slots by nearest current follower pose."""
        if self.formation != "triangle" or len(self.follower_names) != 2:
            self._triangle_slot_signs = {}
            return
        f1, f2 = self.follower_names
        _, y1 = self.offsets[f1]
        _, y2 = self.offsets[f2]
        if abs(y1) < 1e-6 or abs(y2) < 1e-6:
            self._triangle_slot_signs = {}
            return

        default = {f1: 1.0 if y1 >= 0.0 else -1.0, f2: 1.0 if y2 >= 0.0 else -1.0}
        p1 = self._fresh_pose(f1)
        p2 = self._fresh_pose(f2)
        leader = self._fresh_pose(self.leader_name)
        if p1 is None or p2 is None or leader is None:
            self._triangle_slot_signs = default
            return

        lag = max(abs(self.offsets[f1][0]), abs(self.offsets[f2][0]))
        ref = self.leader_path.query_lag(lag)
        if ref is not None:
            rx, ry, ryaw = ref
        else:
            rx, ry, ryaw = leader.x, leader.y, leader.yaw
        nx, ny = self._stable_lateral_normal(f1, -math.sin(ryaw), math.cos(ryaw))
        lateral = max(abs(y1), abs(y2))
        plus = (rx + lateral * nx, ry + lateral * ny)
        minus = (rx - lateral * nx, ry - lateral * ny)

        def dist(p: Pose2D, q: Tuple[float, float]) -> float:
            return math.hypot(p.x - q[0], p.y - q[1])

        default_cost = dist(p1, plus) + dist(p2, minus)
        swapped_cost = dist(p1, minus) + dist(p2, plus)
        if swapped_cost + 0.05 < default_cost:
            self._triangle_slot_signs = {f1: -1.0, f2: 1.0}
        else:
            self._triangle_slot_signs = {f1: 1.0, f2: -1.0}
        self.get_logger().info(
            "triangle slot assignment: "
            f"{f1}={'+' if self._triangle_slot_signs[f1] > 0.0 else '-'}, "
            f"{f2}={'+' if self._triangle_slot_signs[f2] > 0.0 else '-'}"
        )

    def _odom_cb(self, robot_name: str, msg: Odometry) -> None:
        pose = msg.pose.pose
        yaw = yaw_from_quaternion(pose.orientation)
        self.poses[robot_name] = Pose2D(
            x=pose.position.x,
            y=pose.position.y,
            yaw=yaw,
            stamp_sec=self._now_sec(),
        )
        # Feed leader poses into the trajectory buffer so followers can pick
        # reference points off the obstacle-free path Nav2 just executed.
        if robot_name == self.leader_name:
            self.leader_path.add(pose.position.x, pose.position.y, yaw)

    def _costmap_cb(self, robot_name: str, msg: OccupancyGrid) -> None:
        # Costmap is published at ~1 Hz; just keep the latest. The validator
        # below does world->grid lookup using msg.info on every call.
        self.costmaps[robot_name] = msg

    def _cost_at(self, robot_name: str, world_x: float, world_y: float) -> int:
        """Return the cost (0-100) of the costmap cell at world (x,y), or 0
        if the costmap hasn't arrived yet / point is outside the grid."""
        cm = self.costmaps.get(robot_name)
        if cm is None:
            return 0
        info = cm.info
        gx = int((world_x - info.origin.position.x) / info.resolution)
        gy = int((world_y - info.origin.position.y) / info.resolution)
        if gx < 0 or gx >= info.width or gy < 0 or gy >= info.height:
            return 0  # outside known map; assume free, Nav2 will sort it out
        cost = cm.data[gy * info.width + gx]
        return cost if cost >= 0 else 0  # unknown (-1) -> treat as free

    def _line_passable(
        self,
        robot_name: str,
        sx: float, sy: float,
        tx: float, ty: float,
        step: float = 0.1,
    ) -> bool:
        """True if every sample on the straight line from (sx,sy) to (tx,ty)
        has cost < INSCRIBED_INFLATED. Catches the "target free but the
        connecting corridor goes through inflation" case where Navfn would
        still NO_PATH because the wavefront can't propagate through a high-
        cost moat.

        Note: this is a straight-line approximation, not a true reachability
        check. Navfn can find non-straight paths, so we might false-reject in
        some cases — that just means we degrade to a smaller offset_y, which
        is the conservative behaviour we want.
        """
        dx, dy = tx - sx, ty - sy
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            return True
        n = max(2, int(dist / step))
        # Skip i=0 (start point) — its cost is whatever the follower's current
        # pose is; checked separately in the rescue logic. Sample interior + end.
        for i in range(1, n + 1):
            u = i / n
            x = sx + u * dx
            y = sy + u * dy
            if self._cost_at(robot_name, x, y) >= COSTMAP_INFLATED_THRESHOLD:
                return False
        return True

    def _scan_cb(self, robot_name: str, msg: LaserScan) -> None:
        front = self._sector_min(msg, -0.45, 0.45)
        left = self._sector_min(msg, 0.45, 1.25)
        right = self._sector_min(msg, -1.25, -0.45)
        self.scans[robot_name] = ScanSummary(
            front=front,
            left=left,
            right=right,
            stamp_sec=self._now_sec(),
        )

    def _sector_min(self, msg: LaserScan, start_angle: float, end_angle: float) -> float:
        values = []
        for index, distance in enumerate(msg.ranges):
            if not math.isfinite(distance):
                continue
            angle = msg.angle_min + index * msg.angle_increment
            angle = math.atan2(math.sin(angle), math.cos(angle))
            if start_angle <= angle <= end_angle:
                values.append(distance)
        return min(values) if values else float("inf")

    def _control_step(self) -> None:
        if self.drive_leader:
            leader_cmd = Twist()
            leader_cmd.linear.x = self.leader_linear_speed
            leader_cmd.angular.z = self.leader_angular_speed
            leader_cmd = self._apply_obstacle_avoidance(self.leader_name, leader_cmd)
            self.cmd_pubs[self.leader_name].publish(leader_cmd)

        leader_pose = self._fresh_pose(self.leader_name)
        if leader_pose is None:
            self._stop_followers()
            return

        if self.follower_mode == "cmd_vel":
            for follower_name in self.follower_names:
                follower_pose = self._fresh_pose(follower_name)
                cmd = Twist()
                if follower_pose is not None:
                    cmd = self._follower_command(follower_name, leader_pose, follower_pose)
                    cmd = self._apply_obstacle_avoidance(follower_name, cmd)
                self.cmd_pubs[follower_name].publish(cmd)
        else:  # nav2_goal
            targets: Dict[str, PoseStamped] = {}
            for follower_name in self.follower_names:
                if self._rescue_tick(follower_name):
                    # Rescue owns the cmd_vel this tick; don't drive Nav2.
                    continue
                targets[follower_name] = self._formation_target_pose(
                    follower_name, leader_pose
                )
            targets = self._stabilize_triangle_targets(targets)
            for follower_name, target in targets.items():
                self.nav_drivers[follower_name].tick(target)
                self._last_targets[follower_name] = (
                    target.pose.position.x,
                    target.pose.position.y,
                )

    def _stabilize_triangle_targets(
        self, targets: Dict[str, PoseStamped]
    ) -> Dict[str, PoseStamped]:
        """Keep the two symmetric triangle targets from swapping sides.

        The triangle slots are semantically unlabeled for this project: if the
        leader goes back along the same route, tb3_1/tb3_2 do *not* need to
        exchange physical positions. This guard operates after normal target
        generation/costmap shrink and before Nav2 goal_update publication.
        """
        if self.formation != "triangle" or len(self.follower_names) != 2:
            return targets
        f1, f2 = self.follower_names
        if f1 not in targets or f2 not in targets:
            return targets

        def xy(name: str) -> Tuple[float, float]:
            msg = targets[name]
            return (msg.pose.position.x, msg.pose.position.y)

        t1 = xy(f1)
        t2 = xy(f2)
        if f1 in self._last_targets and f2 in self._last_targets:
            ref1 = self._last_targets[f1]
            ref2 = self._last_targets[f2]
        else:
            p1 = self._fresh_pose(f1)
            p2 = self._fresh_pose(f2)
            if p1 is None or p2 is None:
                return targets
            ref1 = (p1.x, p1.y)
            ref2 = (p2.x, p2.y)

        ref_sep = (ref1[0] - ref2[0], ref1[1] - ref2[1])
        new_sep = (t1[0] - t2[0], t1[1] - t2[1])
        ref_norm = math.hypot(*ref_sep)
        new_norm = math.hypot(*new_sep)
        if ref_norm < 0.10 or new_norm < 0.10:
            return targets
        # Guard the moving-goal paths themselves. If both targets
        # move across each other in one update, hold the last safe target for
        # this tick rather than feeding Nav2 a crossover command.
        if (
            f1 in self._last_targets
            and f2 in self._last_targets
            and segments_intersect(self._last_targets[f1], t1, self._last_targets[f2], t2)
        ):
            targets[f1].pose.position.x, targets[f1].pose.position.y = (
                self._last_targets[f1]
            )
            targets[f2].pose.position.x, targets[f2].pose.position.y = (
                self._last_targets[f2]
            )
            self.get_logger().debug(
                "triangle target crossover suppressed; holding previous targets"
            )
        return targets

    def _rescue_tick(self, follower_name: str) -> bool:
        """Decide whether the follower needs (or is already in) a rescue
        manoeuvre, and drive reverse cmd_vel if so.

        Returns True iff the rescue logic handled this tick (caller should
        skip the normal nav_driver.tick). The transition rules are:

          - If follower's current pose is in INSCRIBED inflation AND the
            nav driver has registered ≥ RESCUE_TRIGGER_FAILURES seed failures,
            enter / continue rescue. Pause the nav driver, publish a slow
            reverse Twist directly to /<follower>/cmd_vel.
          - End rescue when follower escapes inflation OR after
            RESCUE_MAX_DURATION_SEC (safety bound for the case the robot is
            physically pinned and reversing isn't helping).
        """
        driver = self.nav_drivers[follower_name]
        pose = self._fresh_pose(follower_name)
        if pose is None:
            return False
        in_inflation = (
            self._cost_at(follower_name, pose.x, pose.y)
            >= COSTMAP_INFLATED_THRESHOLD
        )
        now = self._now_sec()

        if self.rescue_active[follower_name]:
            elapsed = now - self.rescue_start_sec[follower_name]
            timed_out = elapsed >= RESCUE_MAX_DURATION_SEC
            if not in_inflation or timed_out:
                self.rescue_active[follower_name] = False
                driver.resume()
                self.get_logger().info(
                    f"{follower_name}: rescue exit "
                    f"(escaped={not in_inflation}, elapsed={elapsed:.2f}s)"
                )
                return False  # let normal logic run this same tick
            twist = Twist()
            twist.linear.x = RESCUE_REVERSE_SPEED_M_S
            self.rescue_pubs[follower_name].publish(twist)
            return True

        # Not currently rescuing. Maybe start.
        if in_inflation and driver._consecutive_failures >= RESCUE_TRIGGER_FAILURES:
            self.rescue_active[follower_name] = True
            self.rescue_start_sec[follower_name] = now
            driver.pause()
            self.get_logger().warn(
                f"{follower_name}: pose ({pose.x:.2f},{pose.y:.2f}) is in "
                f"INSCRIBED with {driver._consecutive_failures} nav failures; "
                f"reversing at {RESCUE_REVERSE_SPEED_M_S:.2f} m/s for up to "
                f"{RESCUE_MAX_DURATION_SEC:.1f}s"
            )
            twist = Twist()
            twist.linear.x = RESCUE_REVERSE_SPEED_M_S
            self.rescue_pubs[follower_name].publish(twist)
            return True
        return False

    def _formation_target_pose(
        self, follower_name: str, leader_pose: Pose2D
    ) -> PoseStamped:
        """Compute the PoseStamped target for one follower.

        Path-tracking variant: offset_x is interpreted as lag along the
        traversed path, offset_y as lateral offset from the path tangent.
        The reference point on the path is obstacle-free (Nav2 produced it),
        so even triangle followers don't drift into walls just because the
        leader squeezed through a gap. When the buffer hasn't accumulated
        `abs(offset_x)` meters yet (early seconds after launch, or leader
        hasn't moved), we fall back to the leader-frame geometric target so
        followers still have something to track during startup.
        """
        offset_x, offset_y = self._effective_offset(follower_name)
        lag = abs(offset_x)
        ref = self.leader_path.query_lag(lag)
        if ref is not None:
            rx, ry, ryaw = ref
            # Path normal = +90° from tangent, then stabilized per follower.
            # This makes +offset_y mean "assigned side" across 180° yaw flips,
            # not "swap to the other robot's side when returning".
            nx, ny = -math.sin(ryaw), math.cos(ryaw)
            nx, ny = self._stable_lateral_normal(follower_name, nx, ny)
            # Two-stage candidate validation:
            #   (a) cell check: is the candidate point itself in INSCRIBED?
            #   (b) line check: does the straight line from follower's current
            #       pose to candidate cross INSCRIBED? Catches the
            #       "target free but the corridor connecting us is blocked"
            #       case that pure cell-check missed.
            # _line_passable skips i=0 (the follower's own cell), so it
            # remains useful even when the follower is itself in inflation —
            # we'll still reject candidates whose midpoint crosses a wall.
            # When all scales fail, fall through to scale=0 default and let
            # the rescue logic in _control_step do its job.
            follower_pose = self._fresh_pose(follower_name)
            if follower_pose is not None:
                sx, sy = follower_pose.x, follower_pose.y
            else:
                sx, sy = rx, ry

            effective_offset_y = 0.0  # safe default
            for scale in (1.0, 0.7, 0.4, 0.0):
                tx_try = rx + scale * offset_y * nx
                ty_try = ry + scale * offset_y * ny
                if (
                    self._cost_at(follower_name, tx_try, ty_try)
                    >= COSTMAP_INFLATED_THRESHOLD
                ):
                    continue
                if not self._line_passable(follower_name, sx, sy, tx_try, ty_try):
                    continue
                effective_offset_y = scale * offset_y
                break
            target_x = rx + effective_offset_y * nx
            target_y = ry + effective_offset_y * ny
            target_yaw = ryaw
        else:
            # Cold-start fallback: leader-frame geometric target.
            cos_yaw = math.cos(leader_pose.yaw)
            sin_yaw = math.sin(leader_pose.yaw)
            nx, ny = self._stable_lateral_normal(
                follower_name, -sin_yaw, cos_yaw
            )
            target_x = leader_pose.x + cos_yaw * offset_x + offset_y * nx
            target_y = leader_pose.y + sin_yaw * offset_x + offset_y * ny
            target_yaw = leader_pose.yaw

        msg = PoseStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = target_x
        msg.pose.position.y = target_y
        qx, qy, qz, qw = yaw_to_quaternion(target_yaw)
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        return msg

    def _fresh_pose(self, robot_name: str) -> Optional[Pose2D]:
        pose = self.poses.get(robot_name)
        if pose is None:
            return None
        if self._now_sec() - pose.stamp_sec > self.odom_timeout_sec:
            return None
        return pose

    def _follower_command(
        self, follower_name: str, leader_pose: Pose2D, follower_pose: Pose2D
    ) -> Twist:
        offset_x, offset_y = self._effective_offset(follower_name)
        cos_yaw = math.cos(leader_pose.yaw)
        sin_yaw = math.sin(leader_pose.yaw)
        nx, ny = self._stable_lateral_normal(follower_name, -sin_yaw, cos_yaw)
        target_x = leader_pose.x + cos_yaw * offset_x + offset_y * nx
        target_y = leader_pose.y + sin_yaw * offset_x + offset_y * ny

        dx = target_x - follower_pose.x
        dy = target_y - follower_pose.y
        distance = math.hypot(dx, dy)
        target_heading = math.atan2(dy, dx)
        heading_error = wrap_angle(target_heading - follower_pose.yaw)

        cmd = Twist()
        if distance > self.distance_tolerance:
            cmd.linear.x = clamp(
                self.kp_linear * distance, -self.max_linear_speed, self.max_linear_speed
            )
        cmd.angular.z = clamp(
            self.kp_angular * heading_error,
            -self.max_angular_speed,
            self.max_angular_speed,
        )
        return cmd

    def _apply_obstacle_avoidance(self, robot_name: str, cmd: Twist) -> Twist:
        scan = self.scans.get(robot_name)
        if scan is None:
            return cmd
        if self._now_sec() - scan.stamp_sec > self.odom_timeout_sec:
            return cmd

        nearest = min(scan.front, scan.left, scan.right)
        if nearest < self.obstacle_stop_distance:
            cmd.linear.x = min(0.0, cmd.linear.x)
        elif nearest < self.obstacle_slow_distance:
            scale = (nearest - self.obstacle_stop_distance) / (
                self.obstacle_slow_distance - self.obstacle_stop_distance
            )
            cmd.linear.x *= clamp(scale, 0.0, 1.0)

        if scan.front < self.obstacle_slow_distance:
            turn_direction = 1.0 if scan.left > scan.right else -1.0
            turn = turn_direction * self.obstacle_turn_gain * (
                self.obstacle_slow_distance - scan.front
            )
            cmd.angular.z = clamp(
                cmd.angular.z + turn,
                -self.max_angular_speed,
                self.max_angular_speed,
            )
        return cmd

    def _stop_followers(self) -> None:
        # In nav2_goal mode we don't own /<follower>/cmd_vel, so stopping
        # means "stop publishing goal updates"; Nav2 will time out / hold.
        stop = Twist()
        for follower_name in self.follower_names:
            pub = self.cmd_pubs.get(follower_name)
            if pub is not None:
                pub.publish(stop)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FormationController()
    # 3 threads: timer group, io group, default group (parameter service +
    # action-future done_callbacks). MultiThreadedExecutor schedules each
    # MutuallyExclusiveCallbackGroup on whichever thread is free, so
    # `ros2 param set` no longer waits behind the 20 Hz control loop and
    # the ~165 msg/s subscription stream.
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()
