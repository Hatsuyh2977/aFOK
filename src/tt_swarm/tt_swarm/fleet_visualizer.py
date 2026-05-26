import math
from typing import Dict, List

from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray


ROBOT_NAMES = ("tb3_0", "tb3_1", "tb3_2")
COLORS = {
    "tb3_0": (0.1, 0.45, 1.0),
    "tb3_1": (0.1, 0.8, 0.35),
    "tb3_2": (1.0, 0.35, 0.15),
}


class FleetVisualizer(Node):
    def __init__(self) -> None:
        super().__init__("fleet_visualizer")
        self.declare_parameter("fixed_frame", "map")
        self.declare_parameter("trail_enabled", True)
        self.declare_parameter("trail_min_distance", 0.03)
        self.declare_parameter("trail_max_points", 2000)
        self.fixed_frame = str(self.get_parameter("fixed_frame").value)
        self.trail_enabled = bool(self.get_parameter("trail_enabled").value)
        self.trail_min_distance = max(
            0.0, float(self.get_parameter("trail_min_distance").value)
        )
        self.trail_max_points = max(
            2, int(self.get_parameter("trail_max_points").value)
        )
        self.poses: Dict[str, Odometry] = {}
        self.trails: Dict[str, List[Point]] = {name: [] for name in ROBOT_NAMES}
        self.publisher = self.create_publisher(MarkerArray, "fleet_markers", 10)
        # Separate topic for RViz trajectory display. MarkerArray keeps all
        # robot trails on one topic and works for both DWB and ORCA because it
        # only depends on /tb3_*/odom.
        self.trail_publisher = self.create_publisher(MarkerArray, "fleet_trails", 10)

        for name in ROBOT_NAMES:
            self.create_subscription(
                Odometry,
                f"/{name}/odom",
                lambda msg, robot=name: self._odom_cb(robot, msg),
                20,
            )

        self.create_timer(0.1, self._publish_markers)

    def _odom_cb(self, robot: str, msg: Odometry) -> None:
        self.poses[robot] = msg
        if self.trail_enabled:
            self._append_trail_point(robot, msg)

    def _append_trail_point(self, robot: str, msg: Odometry) -> None:
        position = msg.pose.pose.position
        trail = self.trails[robot]
        if trail:
            last = trail[-1]
            if (
                math.hypot(position.x - last.x, position.y - last.y)
                < self.trail_min_distance
            ):
                return
        point = Point()
        point.x = position.x
        point.y = position.y
        point.z = 0.04
        trail.append(point)
        if len(trail) > self.trail_max_points:
            del trail[: len(trail) - self.trail_max_points]

    def _publish_markers(self) -> None:
        now = self.get_clock().now().to_msg()
        markers = MarkerArray()
        marker_id = 0
        robot_positions = {}

        for robot in ROBOT_NAMES:
            odom = self.poses.get(robot)
            if odom is None:
                continue
            color = COLORS[robot]
            pose = odom.pose.pose
            robot_positions[robot] = pose.position

            body = Marker()
            body.header.frame_id = self.fixed_frame
            body.header.stamp = now
            body.ns = robot
            body.id = marker_id
            marker_id += 1
            body.type = Marker.CYLINDER
            body.action = Marker.ADD
            body.pose.position.x = pose.position.x
            body.pose.position.y = pose.position.y
            body.pose.position.z = 0.08
            body.pose.orientation.w = 1.0
            body.scale.x = 0.36
            body.scale.y = 0.36
            body.scale.z = 0.16
            body.color.r = color[0]
            body.color.g = color[1]
            body.color.b = color[2]
            body.color.a = 0.88
            markers.markers.append(body)

            heading = Marker()
            heading.header.frame_id = self.fixed_frame
            heading.header.stamp = now
            heading.ns = robot
            heading.id = marker_id
            marker_id += 1
            heading.type = Marker.ARROW
            heading.action = Marker.ADD
            heading.pose.position.x = pose.position.x
            heading.pose.position.y = pose.position.y
            heading.pose.position.z = 0.22
            heading.pose.orientation = pose.orientation
            heading.scale.x = 0.45
            heading.scale.y = 0.07
            heading.scale.z = 0.12
            heading.color.r = color[0]
            heading.color.g = color[1]
            heading.color.b = color[2]
            heading.color.a = 1.0
            markers.markers.append(heading)

        marker_id = self._add_formation_links(markers, marker_id, now, robot_positions)
        markers.markers.extend(self._delete_stale_markers(marker_id, now))
        self.publisher.publish(markers)
        if self.trail_enabled:
            self._publish_trails(now)

    def _publish_trails(self, stamp) -> None:
        markers = MarkerArray()
        for marker_id, robot in enumerate(ROBOT_NAMES):
            trail = self.trails.get(robot, [])
            color = COLORS[robot]
            marker = Marker()
            marker.header.frame_id = self.fixed_frame
            marker.header.stamp = stamp
            marker.ns = "fleet_trails"
            marker.id = marker_id
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD if len(trail) >= 2 else Marker.DELETE
            marker.scale.x = 0.045
            marker.color.r = color[0]
            marker.color.g = color[1]
            marker.color.b = color[2]
            marker.color.a = 0.95
            marker.points = list(trail)
            markers.markers.append(marker)
        self.trail_publisher.publish(markers)

    def _add_formation_links(self, markers: MarkerArray, marker_id: int, stamp, positions) -> int:
        leader = positions.get("tb3_0")
        if leader is None:
            return marker_id
        for follower in ("tb3_1", "tb3_2"):
            follower_position = positions.get(follower)
            if follower_position is None:
                continue
            marker = Marker()
            marker.header.frame_id = self.fixed_frame
            marker.header.stamp = stamp
            marker.ns = "formation_links"
            marker.id = marker_id
            marker_id += 1
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.scale.x = 0.035
            marker.color.r = 0.95
            marker.color.g = 0.95
            marker.color.b = 0.95
            marker.color.a = 0.65
            marker.points.append(leader)
            marker.points.append(follower_position)
            markers.markers.append(marker)
        return marker_id

    def _delete_stale_markers(self, start_id: int, stamp):
        stale = []
        for marker_id in range(start_id, 32):
            marker = Marker()
            marker.header.frame_id = self.fixed_frame
            marker.header.stamp = stamp
            marker.ns = "stale"
            marker.id = marker_id
            marker.action = Marker.DELETE
            stale.append(marker)
        return stale


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FleetVisualizer()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
