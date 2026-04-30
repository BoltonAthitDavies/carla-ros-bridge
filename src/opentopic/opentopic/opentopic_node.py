"""
opentopic_node — ROS2 node that plans a path with Hybrid A* and publishes
waypoints one at a time on /carla/<role_name>/trajectory_cmd (Pose2D).

Flow
----
1. Wait for the first odometry message to obtain the start pose.
2. Run Hybrid A* from start → goal (all config loaded from opentopic.yaml).
3. Publish the current target waypoint at 10 Hz.
4. Advance to the next waypoint when the car is within `waypoint_radius` metres.
5. Stop publishing once the final waypoint is reached.
"""

import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose2D
from nav_msgs.msg import Odometry
from transforms3d.euler import quat2euler

from opentopic.hybrid_astar import CarConfig, RoadNetwork, plan


class OpenTopicNode(Node):

    def __init__(self):
        super().__init__("opentopic")

        # ------------------------------------------------------------------
        # Declare all parameters (values come from opentopic.yaml at launch)
        # ------------------------------------------------------------------

        # Goal
        self.declare_parameter("goal_x",     50.0)
        self.declare_parameter("goal_y",      0.0)

        # Vehicle
        self.declare_parameter("role_name", "ego_vehicle")

        # Car kinematic constraints
        self.declare_parameter("wheelbase",     2.875)
        self.declare_parameter("max_steer_deg", 70.0)
        self.declare_parameter("step_size",     1.5)
        self.declare_parameter("n_steer",       5)

        # Planner tuning
        self.declare_parameter("xy_resolution",   1.0)
        self.declare_parameter("waypoint_radius",  3.0)

        # World bounds
        self.declare_parameter("xmin", -450.0)
        self.declare_parameter("xmax",  450.0)
        self.declare_parameter("ymin", -450.0)
        self.declare_parameter("ymax",  450.0)

        # Road network (optional — empty string disables road constraint)
        self.declare_parameter("xodr_path",       "")
        self.declare_parameter("road_half_width",  6.0)

        # ------------------------------------------------------------------
        # Read parameters
        # ------------------------------------------------------------------
        role            = self.get_parameter("role_name").value
        self.goal_x     = float(self.get_parameter("goal_x").value)
        self.goal_y     = float(self.get_parameter("goal_y").value)
        self.xy_res     = float(self.get_parameter("xy_resolution").value)
        self.wp_radius  = float(self.get_parameter("waypoint_radius").value)
        self.bounds     = (
            float(self.get_parameter("xmin").value),
            float(self.get_parameter("xmax").value),
            float(self.get_parameter("ymin").value),
            float(self.get_parameter("ymax").value),
        )

        # Road network
        xodr_path = self.get_parameter("xodr_path").value
        if xodr_path:
            road_half_width = float(self.get_parameter("road_half_width").value)
            self.road_network = RoadNetwork(xodr_path, road_half_width=road_half_width)
            self.get_logger().info(f"Road constraint active: {xodr_path}")
        else:
            self.road_network = None

        # Build car config from YAML parameters
        self.car = CarConfig(
            wheelbase=float(self.get_parameter("wheelbase").value),
            max_steer=math.radians(float(self.get_parameter("max_steer_deg").value)),
            step_size=float(self.get_parameter("step_size").value),
            n_steer=int(self.get_parameter("n_steer").value),
        )

        # ------------------------------------------------------------------
        # State
        # ------------------------------------------------------------------
        self.cur_x: float = 0.0
        self.cur_y: float = 0.0
        self.cur_theta: float = 0.0
        self.odom_ready: bool = False

        self.path = []
        self.wp_idx: int = 0

        # ------------------------------------------------------------------
        # ROS interfaces
        # ------------------------------------------------------------------
        self.pub = self.create_publisher(
            Pose2D, f"/carla/{role}/trajectory_cmd", 10)

        self.odom_sub = self.create_subscription(
            Odometry, f"/carla/{role}/odometry",
            self._odom_cb, 10)

        # Publish current waypoint at 10 Hz
        self.timer = self.create_timer(0.1, self._timer_cb)

        self.get_logger().info(
            f"OpenTopic ready — "
            f"goal: ({self.goal_x:.1f}, {self.goal_y:.1f}) | "
            f"car: wheelbase={self.car.wheelbase}m "
            f"max_steer={math.degrees(self.car.max_steer):.0f}deg "
            f"step={self.car.step_size}m | "
            f"grid: {self.xy_res}m | "
            f"Waiting for odometry...")

    # ------------------------------------------------------------------
    # Odometry callback
    # ------------------------------------------------------------------

    def _odom_cb(self, msg: Odometry):
        self.cur_x = msg.pose.pose.position.x
        self.cur_y = msg.pose.pose.position.y

        _, _, yaw = quat2euler([
            msg.pose.pose.orientation.w,
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
        ])
        self.cur_theta = yaw

        if not self.odom_ready:
            self.odom_ready = True
            self.get_logger().info(
                f"Start: ({self.cur_x:.1f}, {self.cur_y:.1f}, "
                f"{math.degrees(self.cur_theta):.1f} deg). Running planner...")
            self._run_planner()
            return

        # Advance waypoint index when car is close enough
        if self.path and self.wp_idx < len(self.path) - 1:
            wp = self.path[self.wp_idx]
            if math.hypot(wp[0] - self.cur_x, wp[1] - self.cur_y) < self.wp_radius:
                self.wp_idx += 1
                self.get_logger().info(
                    f"Waypoint {self.wp_idx + 1}/{len(self.path)}: "
                    f"({self.path[self.wp_idx][0]:.1f}, "
                    f"{self.path[self.wp_idx][1]:.1f})")

    # ------------------------------------------------------------------
    # Planner
    # ------------------------------------------------------------------

    def _run_planner(self):
        self.get_logger().info("Running Hybrid A*...")
        self.path = plan(
            self.cur_x,  self.cur_y,  self.cur_theta,
            self.goal_x, self.goal_y,
            self.car,
            xy_res=self.xy_res,
            bounds=self.bounds,
            road_network=self.road_network,
        )

        if self.path:
            self.get_logger().info(f"Path found: {len(self.path)} waypoints.")
            self.wp_idx = 0
        else:
            self.get_logger().warn(
                "Hybrid A* found no path. "
                "Check goal coordinates or increase max_iter in hybrid_astar.py.")

    # ------------------------------------------------------------------
    # Timer: publish current target waypoint
    # ------------------------------------------------------------------

    def _timer_cb(self):
        if not self.path:
            return

        # Keep publishing the final goal once the path is done
        wp = self.path[min(self.wp_idx, len(self.path) - 1)]

        msg = Pose2D()
        msg.x     = wp[0]
        msg.y     = wp[1]
        msg.theta = wp[2]
        self.pub.publish(msg)


# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = OpenTopicNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
