import math
from contextlib import suppress
from dataclasses import dataclass
from typing import Dict, List, Tuple

import rclpy
from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import SetEntityState
from geometry_msgs.msg import Point, PoseStamped, Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray


@dataclass(frozen=True)
class Waypoint:
    time_sec: float
    x: float
    y: float
    yaw: float


ROUTES: Dict[str, List[Waypoint]] = {
    # Crosses the leader corridor near the first static block approach.
    "actor_1": [
        Waypoint(0.0, 0.85, -1.35, math.pi / 2.0),
        Waypoint(24.0, 0.85, 1.35, math.pi / 2.0),
        Waypoint(48.0, 0.85, -1.35, -math.pi / 2.0),
    ],
    # Crosses farther down the map, after the robot has passed block_center.
    # This is the "farther along x" pedestrian. Its lateral translation span is
    # doubled while the period is doubled too, so the path is wider without
    # making the actor twice as fast.
    "actor_2": [
        Waypoint(0.0, 4.20, 2.60, -math.pi / 2.0),
        Waypoint(48.0, 4.20, -2.60, -math.pi / 2.0),
        Waypoint(96.0, 4.20, 2.60, math.pi / 2.0),
    ],
}


def yaw_to_quaternion(yaw: float) -> Tuple[float, float, float, float]:
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def interpolate_route(route: List[Waypoint], t: float) -> Tuple[float, float, float, float, float]:
    period = route[-1].time_sec
    if period <= 0.0:
        wp = route[0]
        return wp.x, wp.y, wp.yaw, 0.0, 0.0
    local_t = t % period
    for index in range(len(route) - 1):
        a = route[index]
        b = route[index + 1]
        if a.time_sec <= local_t <= b.time_sec:
            span = max(1e-6, b.time_sec - a.time_sec)
            u = (local_t - a.time_sec) / span
            x = a.x + u * (b.x - a.x)
            y = a.y + u * (b.y - a.y)
            vx = (b.x - a.x) / span
            vy = (b.y - a.y) / span
            yaw = math.atan2(vy, vx) if math.hypot(vx, vy) > 1e-6 else a.yaw
            return x, y, yaw, vx, vy
    wp = route[-1]
    return wp.x, wp.y, wp.yaw, 0.0, 0.0


class PedestrianDriver(Node):
    """Moves Gazebo pedestrian models along repeatable waypoint routes.

    This mirrors the reference project's world-scripted walking actors, but it
    keeps the motion in a ROS 2 node so tests can publish pose/twist and reuse
    the same static world/map.
    """

    def __init__(self) -> None:
        super().__init__("pedestrian_driver")
        self.declare_parameter("actor_names", ["actor_1", "actor_2"])
        self.declare_parameter("update_rate_hz", 20.0)
        self.declare_parameter("z", 0.0)
        self.declare_parameter("marker_radius", 0.25)
        self.declare_parameter("frame_id", "map")

        self.actor_names = [
            str(name)
            for name in list(self.get_parameter("actor_names").value)
            if str(name) in ROUTES
        ]
        self.z = float(self.get_parameter("z").value)
        self.marker_radius = float(self.get_parameter("marker_radius").value)
        self.frame_id = str(self.get_parameter("frame_id").value)

        self.state_client = self.create_client(SetEntityState, "/set_entity_state")
        self.pose_pubs = {
            name: self.create_publisher(PoseStamped, f"/{name}/pose", 10)
            for name in self.actor_names
        }
        self.vel_pubs = {
            name: self.create_publisher(Twist, f"/{name}/predicted_vel", 10)
            for name in self.actor_names
        }
        self.marker_pub = self.create_publisher(MarkerArray, "/pedestrians/markers", 10)
        self.start_sec = None
        self._warned_service = False

        rate = float(self.get_parameter("update_rate_hz").value)
        self.create_timer(1.0 / max(1.0, rate), self._tick)
        self.get_logger().info(f"pedestrian_driver routes={self.actor_names}")

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _tick(self) -> None:
        now = self._now_sec()
        if now <= 0.0:
            return
        if self.start_sec is None:
            self.start_sec = now
        service_ready = self.state_client.service_is_ready()
        if not service_ready and not self._warned_service:
            self.get_logger().info("waiting for /set_entity_state")
            self._warned_service = True

        elapsed = now - self.start_sec
        markers = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        for marker_id, name in enumerate(self.actor_names):
            x, y, yaw, vx, vy = interpolate_route(ROUTES[name], elapsed)
            self._publish_state(name, x, y, yaw, vx, vy, stamp)
            if service_ready:
                self._request_gazebo_state(name, x, y, yaw, vx, vy)
            markers.markers.append(self._route_marker(marker_id, name, stamp))
            markers.markers.append(self._body_marker(marker_id + 100, name, x, y, yaw, stamp))
        self.marker_pub.publish(markers)

    def _request_gazebo_state(
        self, name: str, x: float, y: float, yaw: float, vx: float, vy: float
    ) -> None:
        qx, qy, qz, qw = yaw_to_quaternion(yaw)
        state = EntityState()
        state.name = name
        state.reference_frame = "world"
        state.pose.position.x = x
        state.pose.position.y = y
        state.pose.position.z = self.z
        state.pose.orientation.x = qx
        state.pose.orientation.y = qy
        state.pose.orientation.z = qz
        state.pose.orientation.w = qw
        state.twist.linear.x = vx
        state.twist.linear.y = vy

        req = SetEntityState.Request()
        req.state = state
        self.state_client.call_async(req)

    def _publish_state(
        self, name: str, x: float, y: float, yaw: float, vx: float, vy: float, stamp
    ) -> None:
        qx, qy, qz, qw = yaw_to_quaternion(yaw)
        pose = PoseStamped()
        pose.header.frame_id = self.frame_id
        pose.header.stamp = stamp
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = self.z
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        self.pose_pubs[name].publish(pose)

        twist = Twist()
        twist.linear.x = vx
        twist.linear.y = vy
        self.vel_pubs[name].publish(twist)

    def _route_marker(self, marker_id: int, name: str, stamp) -> Marker:
        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = stamp
        marker.ns = "pedestrian_routes"
        marker.id = marker_id
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.035
        marker.color.r = 1.0
        marker.color.g = 0.84
        marker.color.b = 0.15
        marker.color.a = 0.55
        for wp in ROUTES[name]:
            point = Point()
            point.x = wp.x
            point.y = wp.y
            point.z = 0.03
            marker.points.append(point)
        return marker

    def _body_marker(self, marker_id: int, name: str, x: float, y: float, yaw: float, stamp) -> Marker:
        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = stamp
        marker.ns = "pedestrians"
        marker.id = marker_id
        marker.type = Marker.MESH_RESOURCE
        marker.action = Marker.ADD
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = self.z
        qx, qy, qz, qw = yaw_to_quaternion(yaw)
        marker.pose.orientation.x = qx
        marker.pose.orientation.y = qy
        marker.pose.orientation.z = qz
        marker.pose.orientation.w = qw
        marker.scale.x = 1.0
        marker.scale.y = 1.0
        marker.scale.z = 1.0
        marker.mesh_resource = "package://tt_swarm/models/person_standing/meshes/standing.dae"
        marker.mesh_use_embedded_materials = True
        marker.color.a = 1.0
        return marker


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PedestrianDriver()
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
