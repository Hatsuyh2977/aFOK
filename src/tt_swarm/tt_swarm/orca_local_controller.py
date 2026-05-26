from contextlib import suppress
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


@dataclass
class Pose2D:
    x: float
    y: float
    yaw: float


@dataclass
class Obstacle:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    stamp_sec: float


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def copy_twist(msg: Twist) -> Twist:
    out = Twist()
    out.linear.x = msg.linear.x
    out.linear.y = msg.linear.y
    out.linear.z = msg.linear.z
    out.angular.x = msg.angular.x
    out.angular.y = msg.angular.y
    out.angular.z = msg.angular.z
    return out


class OrcaLocalController(Node):
    """ORCA-inspired local velocity filter for differential-drive robots.

    The node is intentionally a compatibility layer: it does not replace Nav2
    or the existing formation controller. It filters a desired velocity on
    cmd_vel_raw, predicts collisions against scan-derived circular obstacles,
    and publishes a safer velocity on cmd_vel. With no obstacle risk the output
    is exactly the desired input.
    """

    def __init__(self) -> None:
        super().__init__("orca_local_controller")

        self.declare_parameter("cmd_vel_in_topic", "cmd_vel_raw")
        self.declare_parameter("cmd_vel_out_topic", "cmd_vel")
        self.declare_parameter("scan_topic", "scan")
        self.declare_parameter("odom_topic", "odom")
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("cmd_timeout_sec", 0.5)
        self.declare_parameter("scan_timeout_sec", 0.5)

        self.declare_parameter("robot_radius", 0.18)
        self.declare_parameter("safety_margin", 0.08)
        self.declare_parameter("time_horizon_sec", 2.0)
        self.declare_parameter("simulation_dt_sec", 0.1)
        self.declare_parameter("obstacle_max_range", 2.5)
        self.declare_parameter("obstacle_min_points", 3)
        self.declare_parameter("segment_jump_m", 0.18)
        self.declare_parameter("min_obstacle_radius", 0.08)
        self.declare_parameter("max_obstacle_radius", 0.55)
        self.declare_parameter("association_distance", 0.45)
        self.declare_parameter("max_obstacle_speed", 1.2)

        self.declare_parameter("max_linear_speed", 0.22)
        self.declare_parameter("max_reverse_speed", 0.08)
        self.declare_parameter("max_angular_speed", 1.3)
        self.declare_parameter("linear_samples", 7)
        self.declare_parameter("angular_samples", 13)
        self.declare_parameter("angular_weight", 0.35)
        self.declare_parameter("clearance_weight", 1.2)
        self.declare_parameter("time_to_collision_weight", 0.9)
        self.declare_parameter("keep_desired_clearance_m", 0.20)

        self.cmd_timeout_sec = float(self.get_parameter("cmd_timeout_sec").value)
        self.scan_timeout_sec = float(self.get_parameter("scan_timeout_sec").value)
        self.robot_radius = float(self.get_parameter("robot_radius").value)
        self.safety_margin = float(self.get_parameter("safety_margin").value)
        self.time_horizon_sec = float(self.get_parameter("time_horizon_sec").value)
        self.simulation_dt_sec = max(
            0.02, float(self.get_parameter("simulation_dt_sec").value)
        )
        self.obstacle_max_range = float(self.get_parameter("obstacle_max_range").value)
        self.obstacle_min_points = int(self.get_parameter("obstacle_min_points").value)
        self.segment_jump_m = float(self.get_parameter("segment_jump_m").value)
        self.min_obstacle_radius = float(self.get_parameter("min_obstacle_radius").value)
        self.max_obstacle_radius = float(self.get_parameter("max_obstacle_radius").value)
        self.association_distance = float(self.get_parameter("association_distance").value)
        self.max_obstacle_speed = float(self.get_parameter("max_obstacle_speed").value)
        self.max_linear_speed = float(self.get_parameter("max_linear_speed").value)
        self.max_reverse_speed = float(self.get_parameter("max_reverse_speed").value)
        self.max_angular_speed = float(self.get_parameter("max_angular_speed").value)
        self.linear_samples = max(3, int(self.get_parameter("linear_samples").value))
        self.angular_samples = max(3, int(self.get_parameter("angular_samples").value))
        self.angular_weight = float(self.get_parameter("angular_weight").value)
        self.clearance_weight = float(self.get_parameter("clearance_weight").value)
        self.time_to_collision_weight = float(
            self.get_parameter("time_to_collision_weight").value
        )
        self.keep_desired_clearance_m = float(
            self.get_parameter("keep_desired_clearance_m").value
        )

        self.pose: Optional[Pose2D] = None
        self.desired_cmd = Twist()
        self.last_cmd_sec = -1e9
        self.last_scan_sec = -1e9
        self.obstacles: List[Obstacle] = []
        self.previous_obstacles: List[Obstacle] = []

        self.create_subscription(
            Twist,
            str(self.get_parameter("cmd_vel_in_topic").value),
            self._cmd_cb,
            10,
        )
        self.create_subscription(
            LaserScan,
            str(self.get_parameter("scan_topic").value),
            self._scan_cb,
            10,
        )
        self.create_subscription(
            Odometry,
            str(self.get_parameter("odom_topic").value),
            self._odom_cb,
            20,
        )
        self.cmd_pub = self.create_publisher(
            Twist, str(self.get_parameter("cmd_vel_out_topic").value), 10
        )

        rate = float(self.get_parameter("control_rate_hz").value)
        self.create_timer(1.0 / rate, self._control_step)
        self.get_logger().info(
            "orca_local_controller ready: cmd_vel_raw -> cmd_vel"
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _cmd_cb(self, msg: Twist) -> None:
        self.desired_cmd = copy_twist(msg)
        self.last_cmd_sec = self._now_sec()

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        self.pose = Pose2D(p.x, p.y, yaw_from_quaternion(msg.pose.pose.orientation))

    def _scan_cb(self, msg: LaserScan) -> None:
        if self.pose is None:
            return
        now = self._now_sec()
        detections = self._extract_obstacles(msg, self.pose, now)
        self.obstacles = self._track_obstacles(detections, now)
        self.previous_obstacles = self.obstacles
        self.last_scan_sec = now

    def _extract_obstacles(
        self, msg: LaserScan, pose: Pose2D, stamp_sec: float
    ) -> List[Obstacle]:
        segments: List[List[Tuple[float, float]]] = []
        current: List[Tuple[float, float]] = []
        previous_point: Optional[Tuple[float, float]] = None

        for index, distance in enumerate(msg.ranges):
            if not math.isfinite(distance):
                previous_point = None
                if current:
                    segments.append(current)
                    current = []
                continue
            if distance < msg.range_min or distance > msg.range_max:
                previous_point = None
                if current:
                    segments.append(current)
                    current = []
                continue
            if distance > self.obstacle_max_range:
                previous_point = None
                if current:
                    segments.append(current)
                    current = []
                continue

            angle = msg.angle_min + index * msg.angle_increment
            bx = distance * math.cos(angle)
            by = distance * math.sin(angle)
            point = (bx, by)
            if (
                previous_point is not None
                and math.hypot(bx - previous_point[0], by - previous_point[1])
                > self.segment_jump_m
            ):
                if current:
                    segments.append(current)
                current = []
            current.append(point)
            previous_point = point

        if current:
            segments.append(current)

        obstacles: List[Obstacle] = []
        cos_yaw = math.cos(pose.yaw)
        sin_yaw = math.sin(pose.yaw)
        for segment in segments:
            if len(segment) < self.obstacle_min_points:
                continue
            cx = sum(p[0] for p in segment) / len(segment)
            cy = sum(p[1] for p in segment) / len(segment)
            radius = max(math.hypot(px - cx, py - cy) for px, py in segment)
            radius = clamp(radius, self.min_obstacle_radius, self.max_obstacle_radius)
            wx = pose.x + cos_yaw * cx - sin_yaw * cy
            wy = pose.y + sin_yaw * cx + cos_yaw * cy
            obstacles.append(Obstacle(wx, wy, 0.0, 0.0, radius, stamp_sec))
        return obstacles

    def _track_obstacles(
        self, detections: List[Obstacle], stamp_sec: float
    ) -> List[Obstacle]:
        tracked: List[Obstacle] = []
        used_previous = set()
        for det in detections:
            best_index = None
            best_dist = self.association_distance
            for index, previous in enumerate(self.previous_obstacles):
                if index in used_previous:
                    continue
                dist = math.hypot(det.x - previous.x, det.y - previous.y)
                if dist < best_dist:
                    best_index = index
                    best_dist = dist
            if best_index is None:
                tracked.append(det)
                continue

            previous = self.previous_obstacles[best_index]
            used_previous.add(best_index)
            dt = max(1e-3, stamp_sec - previous.stamp_sec)
            vx = clamp(
                (det.x - previous.x) / dt,
                -self.max_obstacle_speed,
                self.max_obstacle_speed,
            )
            vy = clamp(
                (det.y - previous.y) / dt,
                -self.max_obstacle_speed,
                self.max_obstacle_speed,
            )
            tracked.append(Obstacle(det.x, det.y, vx, vy, det.radius, stamp_sec))
        return tracked

    def _control_step(self) -> None:
        now = self._now_sec()
        if now - self.last_cmd_sec > self.cmd_timeout_sec:
            self.cmd_pub.publish(Twist())
            return

        desired = copy_twist(self.desired_cmd)
        desired.linear.x = clamp(
            desired.linear.x, -self.max_reverse_speed, self.max_linear_speed
        )
        desired.angular.z = clamp(
            desired.angular.z, -self.max_angular_speed, self.max_angular_speed
        )

        if (
            self.pose is None
            or now - self.last_scan_sec > self.scan_timeout_sec
            or not self.obstacles
        ):
            self.cmd_pub.publish(desired)
            return

        selected = self._select_velocity(desired, now)
        self.cmd_pub.publish(selected)

    def _select_velocity(self, desired: Twist, now: float) -> Twist:
        metrics = self._evaluate_velocity(
            desired.linear.x, desired.angular.z, self.pose, now
        )
        desired_safe, desired_clearance, _ = metrics
        if desired_safe and desired_clearance >= self.keep_desired_clearance_m:
            return desired

        candidates = self._candidate_velocities(desired.linear.x, desired.angular.z)
        best_score = float("inf")
        best = (0.0, 0.0)
        found_safe = False

        for v, w in candidates:
            safe, min_clearance, first_collision_t = self._evaluate_velocity(
                v, w, self.pose, now
            )
            if not safe:
                continue
            found_safe = True
            linear_cost = abs(v - desired.linear.x) / max(1e-6, self.max_linear_speed)
            angular_cost = abs(w - desired.angular.z) / max(1e-6, self.max_angular_speed)
            clearance_cost = 1.0 / max(0.05, min_clearance)
            ttc_cost = 0.0
            if first_collision_t is not None:
                ttc_cost = 1.0 / max(0.1, first_collision_t)
            score = (
                linear_cost
                + self.angular_weight * angular_cost
                + self.clearance_weight * clearance_cost
                + self.time_to_collision_weight * ttc_cost
            )
            if score < best_score:
                best_score = score
                best = (v, w)

        if not found_safe:
            best = self._emergency_stop_turn()
        elif (
            desired.linear.x > 0.03
            and best[0] <= 0.02
            and desired_clearance < self.keep_desired_clearance_m
        ):
            # A pure stop is safe but unhelpful for differential-drive local
            # avoidance. If forward motion is blocked, rotate toward the side
            # with more room so Nav2 / the upstream controller can resume with
            # a feasible heading on the next ticks.
            best = self._emergency_stop_turn()

        cmd = Twist()
        cmd.linear.x = best[0]
        cmd.angular.z = best[1]
        return cmd

    def _candidate_velocities(self, desired_v: float, desired_w: float):
        min_v = -self.max_reverse_speed
        max_v = self.max_linear_speed
        if abs(desired_v) < 1e-3:
            min_v = 0.0
            max_v = 0.0

        velocities = {0.0, desired_v}
        if max_v > min_v:
            for i in range(self.linear_samples):
                u = i / max(1, self.linear_samples - 1)
                velocities.add(min_v + u * (max_v - min_v))

        angulars = {0.0, desired_w}
        for i in range(self.angular_samples):
            u = i / max(1, self.angular_samples - 1)
            angulars.add(-self.max_angular_speed + u * 2.0 * self.max_angular_speed)

        # Desired first preserves transparent behavior whenever it is safe.
        yield (desired_v, desired_w)
        yielded = {(round(desired_v, 5), round(desired_w, 5))}
        for v in sorted(velocities, key=lambda value: abs(value - desired_v)):
            for w in sorted(angulars, key=lambda value: abs(value - desired_w)):
                key = (round(v, 5), round(w, 5))
                if key in yielded:
                    continue
                yielded.add(key)
                yield (v, w)

    def _evaluate_velocity(
        self, linear_x: float, angular_z: float, pose: Optional[Pose2D], now: float
    ) -> Tuple[bool, float, Optional[float]]:
        if pose is None:
            return True, float("inf"), None

        x = pose.x
        y = pose.y
        yaw = pose.yaw
        min_clearance = float("inf")
        first_collision_t: Optional[float] = None
        collision_radius = self.robot_radius + self.safety_margin
        steps = max(1, int(self.time_horizon_sec / self.simulation_dt_sec))

        for step in range(1, steps + 1):
            t = step * self.simulation_dt_sec
            if abs(angular_z) < 1e-5:
                x = pose.x + linear_x * t * math.cos(pose.yaw)
                y = pose.y + linear_x * t * math.sin(pose.yaw)
                yaw = pose.yaw
            else:
                yaw = pose.yaw + angular_z * t
                radius = linear_x / angular_z
                x = pose.x + radius * (math.sin(yaw) - math.sin(pose.yaw))
                y = pose.y - radius * (math.cos(yaw) - math.cos(pose.yaw))

            _ = yaw  # kept for readability; future footprint checks may use it.
            for obstacle in self.obstacles:
                age = max(0.0, now - obstacle.stamp_sec)
                ox = obstacle.x + obstacle.vx * (age + t)
                oy = obstacle.y + obstacle.vy * (age + t)
                clearance = (
                    math.hypot(x - ox, y - oy) - collision_radius - obstacle.radius
                )
                min_clearance = min(min_clearance, clearance)
                if clearance < 0.0 and first_collision_t is None:
                    first_collision_t = t

        return first_collision_t is None, min_clearance, first_collision_t

    def _emergency_stop_turn(self) -> Tuple[float, float]:
        if self.pose is None or not self.obstacles:
            return 0.0, 0.0
        nearest = min(
            self.obstacles,
            key=lambda obs: math.hypot(obs.x - self.pose.x, obs.y - self.pose.y),
        )
        dx = nearest.x - self.pose.x
        dy = nearest.y - self.pose.y
        rel_y = -math.sin(self.pose.yaw) * dx + math.cos(self.pose.yaw) * dy
        turn = -0.5 * self.max_angular_speed if rel_y >= 0.0 else 0.5 * self.max_angular_speed
        return 0.0, turn


def main(args=None) -> None:
    rclpy.init(args=args)
    node = OrcaLocalController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        with suppress(Exception, KeyboardInterrupt):
            node.destroy_node()
        with suppress(Exception, KeyboardInterrupt):
            if rclpy.ok():
                rclpy.shutdown()
