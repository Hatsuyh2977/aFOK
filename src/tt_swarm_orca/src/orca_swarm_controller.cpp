// Central ORCA (RVO2) swarm controller.
//
// Single RVOSimulator owns N robot agents (and later M pedestrians + static
// obstacles). Each tick: pull per-robot odom -> apply spawn offset to land in
// a shared world frame -> set agent state, compute pref_velocity (leader =
// pure-pursuit along Nav2 global path, or straight-line toward /goal_pose;
// followers = toward formation slot in leader frame), sim.doStep(), then
// convert each agent's holonomic newVelocity into a diff-drive Twist and
// publish per-robot cmd_vel.
//
// Pose model: this node does NOT use TF. Reason: tt_swarm broadcasts /<name>/tf
// per robot (each TF tree namespaced), so a single tf_buffer cannot resolve
// map -> <name>/base_footprint for every robot.
//
// Instead we read /<name>/odom and treat its pose as already-in-world. In the
// tt_swarm Gazebo sim libgazebo_ros_diff_drive starts /tb3_X/odom at the
// model's *world* spawn pose (not (0,0)) — see the long comment in
// nav2_robot.launch.py about map -> odom being identity for this exact reason.
// Adding spawn_x/y/yaw on top would double-count and the robots would think
// they are 2x as far from origin as they really are (causing followers to
// chase phantom slots even with no goal).
//
// The spawn_x/y/yaw parameters are kept as an optional composition layer for
// the alternate case where someone swaps in a model whose odom plugin starts
// at (0,0) from spawn; in that case set spawn_* to the actual world spawn
// poses. Default = all zeros = pure passthrough.

#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>

#include "tt_swarm_rvo2/RVOSimulator.h"
#include "tt_swarm_rvo2/Vector2.h"

namespace tt_swarm_orca {

static double yaw_from_quat(double x, double y, double z, double w) {
  tf2::Quaternion q(x, y, z, w);
  double r, p, yw;
  tf2::Matrix3x3(q).getRPY(r, p, yw);
  return yw;
}

// Arclength-indexed history of leader pose. Follower targets are queried as
// "the leader pose lag_distance meters behind the current leader along the
// path the leader actually traversed". This avoids the body-frame slot
// pathology where a leader yaw flip relocates the slot to a geometrically
// hard-to-reach side; the trail keeps the slot strictly on past leader
// positions, which are by construction reachable (leader walked through them).
// Ported from formation_controller.py:LeaderPathBuffer.
class LeaderTrail {
 public:
  void add(double x, double y, double yaw, double min_step, double max_dist) {
    if (entries_.empty()) {
      entries_.push_back({0.0, x, y, yaw});
      return;
    }
    const auto& last = entries_.back();
    const double step = std::hypot(x - last.x, y - last.y);
    if (step < min_step) return;
    const double s = last.s + step;
    entries_.push_back({s, x, y, yaw});
    while (entries_.size() > 1 && (s - entries_.front().s) > max_dist) {
      entries_.erase(entries_.begin());
    }
  }

  // Returns (x, y, yaw) lag_distance meters behind the latest leader pose.
  // false if trail isn't deep enough yet.
  bool query_lag(double lag, double& x, double& y, double& yaw) const {
    if (entries_.empty()) return false;
    const double target_s = entries_.back().s - std::max(0.0, lag);
    if (target_s < entries_.front().s) return false;
    for (size_t i = entries_.size() - 1; i > 0; --i) {
      const auto& e = entries_[i];
      const auto& p = entries_[i - 1];
      if (p.s <= target_s && target_s <= e.s) {
        const double span = std::max(1e-9, e.s - p.s);
        const double t = (target_s - p.s) / span;
        x = p.x + t * (e.x - p.x);
        y = p.y + t * (e.y - p.y);
        double dyaw = e.yaw - p.yaw;
        while (dyaw > M_PI) dyaw -= 2.0 * M_PI;
        while (dyaw < -M_PI) dyaw += 2.0 * M_PI;
        yaw = p.yaw + t * dyaw;
        return true;
      }
    }
    return false;
  }

  void clear() { entries_.clear(); }

  // Find the trail entry whose (x,y) is closest to (fx,fy). Used by the
  // collapsed-to-column clamp branch: when the original lag-point lookup
  // would have the follower cut a corner from its current sideways pose to
  // a trail point further forward, projecting to nearest trail point gives
  // a target whose approach vector is roughly perpendicular to the trail,
  // not slicing across the obstacle.
  bool project_nearest(double fx, double fy, double& x, double& y,
                       double& yaw) const {
    if (entries_.empty()) return false;
    double best_d2 = std::numeric_limits<double>::infinity();
    const Entry* best = nullptr;
    for (const auto& e : entries_) {
      const double dx = e.x - fx;
      const double dy = e.y - fy;
      const double d2 = dx * dx + dy * dy;
      if (d2 < best_d2) { best_d2 = d2; best = &e; }
    }
    if (!best) return false;
    x = best->x; y = best->y; yaw = best->yaw;
    return true;
  }

  // Same as project_nearest but also returns the lag (= back.s - node.s)
  // of the chosen trail node. Used by rejoin recovery: starting from the
  // follower's actual projection on the trail (rather than its nominal
  // base_lag) makes the first rejoin hop a short adjacent-node segment
  // that's almost always safe, instead of a long cross-block leap.
  bool project_nearest_with_lag(double fx, double fy, double& x, double& y,
                                double& yaw, double& lag) const {
    if (entries_.empty()) return false;
    double best_d2 = std::numeric_limits<double>::infinity();
    const Entry* best = nullptr;
    for (const auto& e : entries_) {
      const double dx = e.x - fx;
      const double dy = e.y - fy;
      const double d2 = dx * dx + dy * dy;
      if (d2 < best_d2) { best_d2 = d2; best = &e; }
    }
    if (!best) return false;
    x = best->x; y = best->y; yaw = best->yaw;
    lag = entries_.back().s - best->s;
    return true;
  }

 private:
  struct Entry { double s, x, y, yaw; };
  std::vector<Entry> entries_;
};

// Pedestrian agent in the RVO sim. Modelled "non-cooperative" (a.k.a. the
// reference Dynamic-Obstacle-Tracker-and-Avoidance-ORCA's treatment of
// humans): maxSpeed = 0 prevents the pedestrian's own LP from changing its
// externally driven motion, and avoidanceResponsibility = 0 makes robot
// neighbours take the full agent-agent ORCA correction. Effectively the
// pedestrian is "a moving obstacle with known intent".
struct PedestrianState {
  std::string name;
  size_t rvo_id{0};
  bool have_pose{false};
  bool have_vel{false};
  double x{0.0}, y{0.0};
  double vx{0.0}, vy{0.0};
  rclcpp::Time last_pose_stamp;
  rclcpp::Time last_vel_stamp;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr vel_sub;
};

// Diagnostic-only snapshot of which branch wrote target_slot_w* this tick.
// Pure mirror, no control effect. Used by the collision diagnostic dump
// so we can tell whether a near-miss occurred while a forced-target
// override (rejoin / column_fallback / carrot) was clamping pref_vel.
enum class LastClampMode {
  GEOMETRIC_SLOT,        // trail miss path: leader_ref + rotated slot
  TRAIL,                 // trail hit + no costmap clamp engaged
  LATERAL,               // costmap clamp shrank lateral
  EXTRA_LAG,             // costmap clamp walked deeper into trail
  COLUMN_FALLBACK,       // triangle degraded to column carrot
  REJOIN,                // sticky rejoin branch (in_rejoin=true)
  REJOIN_UNAVAILABLE,    // in_rejoin true but no candidate, parked
  STOP,                  // clamp returned STOP, pref forced to 0
  UNCLAMPED              // raw trail+lateral target, ORCA decides
};

inline const char* to_str(LastClampMode m) {
  switch (m) {
    case LastClampMode::GEOMETRIC_SLOT:     return "geometric_slot";
    case LastClampMode::TRAIL:              return "trail";
    case LastClampMode::LATERAL:            return "lateral";
    case LastClampMode::EXTRA_LAG:          return "extra_lag";
    case LastClampMode::COLUMN_FALLBACK:    return "column_fallback";
    case LastClampMode::REJOIN:             return "rejoin";
    case LastClampMode::REJOIN_UNAVAILABLE: return "rejoin_unavailable";
    case LastClampMode::STOP:               return "stop";
    case LastClampMode::UNCLAMPED:          return "unclamped";
  }
  return "?";
}

struct RobotState {
  std::string name;
  size_t rvo_id{0};
  // Slot offset in leader frame: (forward_lag, lateral). (0,0) for leader.
  // slot_x/y is the currently *applied* slot, morphed toward target_slot_x/y
  // at slot_morph_rate m/s. Runtime formation switches only update target_*;
  // the morph keeps follower pref_vel continuous so we don't get a 0.65m
  // lateral jump on column->triangle.
  double slot_x{0.0};
  double slot_y{0.0};
  double target_slot_x{0.0};
  double target_slot_y{0.0};

  // Spawn pose in world frame (== odom origin for this robot in sim).
  double spawn_x{0.0};
  double spawn_y{0.0};
  double spawn_yaw{0.0};
  double spawn_cos{1.0};
  double spawn_sin{0.0};

  // Latest world-frame state (filled from /odom + spawn offset).
  bool have_odom{false};
  double x{0.0}, y{0.0}, yaw{0.0};
  double vx_world{0.0}, vy_world{0.0};

  // Filled each tick during pref-vel computation; consumed in publish loop
  // to decide if the follower has settled in its slot.
  double target_slot_wx{0.0};
  double target_slot_wy{0.0};
  // Cached pref velocity (the geometric "what I want" before ORCA touches it).
  // Used as the stable direction for holonomic->diff conversion so that
  // RVO's reciprocal-avoidance jitter doesn't spin the diff-drive.
  double pref_vx{0.0};
  double pref_vy{0.0};
  // Consecutive ticks the clamp has returned "collapsed" (LATERAL scale=0
  // with |slot_y|>0, or STOP). Drives the persistent-collapse recovery
  // that walks the trail toward the leader to find a reachable rejoin
  // point. Reset on any non-collapsed clamp result.
  int collapsed_ticks{0};
  // Sticky rejoin state: once collapse persists past the threshold, we
  // enter a "follow the trail forward" mode that bypasses normal clamp
  // until the follower catches up to its nominal base_lag (V slot can
  // be reached) OR find_rejoin yields nothing for too many ticks (give
  // up — stays stopped at current position). Without stickiness, every
  // successful rejoin step reset collapsed_ticks and the next tick had
  // to wait 40 ticks again before rejoin re-fired (T2 stop-go-stop).
  bool in_rejoin{false};
  int rejoin_fail_ticks{0};
  // Monotone cursor along trail (in lag-distance). On rejoin entry we set
  // it to the follower's current trail projection; each tick we advance
  // (decrement) it by lag_step only when the follower has closed in on
  // the current carrot. Re-projecting every tick gave non-monotone lag
  // (T2: 1.75 -> 1.80 -> 1.74) because trail curvature lets nearest-node
  // drift backward when the follower walks tangent to a curved trail.
  double rejoin_cursor_lag{-1.0};
  // Last sampled position for displacement-based cursor advance (so the
  // cursor moves at the same pace the follower actually moves, instead
  // of racing ahead via a distance-threshold heuristic).
  double rejoin_last_x{0.0};
  double rejoin_last_y{0.0};

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub;

  LastClampMode last_clamp_mode{LastClampMode::GEOMETRIC_SLOT};
  // Last published cmd_vel mirror (for collision diagnostics only).
  double last_cmd_vx{0.0};
  double last_cmd_wz{0.0};
};

class OrcaSwarmController : public rclcpp::Node {
 public:
  OrcaSwarmController() : Node("orca_swarm_controller") {
    declare_parameter<std::vector<std::string>>(
        "robot_names", std::vector<std::string>{"tb3_0", "tb3_1", "tb3_2"});
    declare_parameter<std::vector<double>>(
        "follower_offset_x", std::vector<double>{-1.0, -2.0});
    declare_parameter<std::vector<double>>(
        "follower_offset_y", std::vector<double>{0.0, 0.0});
    // Default identity — /tb3_X/odom in tt_swarm sim is already world-framed.
    // Set non-zero only if your odom plugin starts each robot at (0,0,0).
    declare_parameter<std::vector<double>>(
        "spawn_x", std::vector<double>{0.0, 0.0, 0.0});
    declare_parameter<std::vector<double>>(
        "spawn_y", std::vector<double>{0.0, 0.0, 0.0});
    declare_parameter<std::vector<double>>(
        "spawn_yaw", std::vector<double>{0.0, 0.0, 0.0});

    declare_parameter<double>("control_rate_hz", 20.0);
    declare_parameter<double>("max_linear_speed", 0.20);
    declare_parameter<double>("max_angular_speed", 1.3);
    declare_parameter<double>("robot_radius", 0.20);
    declare_parameter<double>("neighbor_dist", 3.0);
    declare_parameter<int>("max_neighbors", 8);
    declare_parameter<double>("time_horizon", 2.0);
    declare_parameter<double>("time_horizon_obst", 1.0);

    declare_parameter<double>("follower_gain", 1.0);
    declare_parameter<double>("leader_goal_tolerance", 0.20);
    // Final yaw-align tolerance. After xy is inside leader_goal_tolerance,
    // the leader rotates in place until |yaw_err| < this. Must be <= Nav2's
    // yaw_goal_tolerance (0.40 in nav2_robot.yaml) so the action succeeds.
    declare_parameter<double>("leader_yaw_tolerance", 0.10);
    // End-of-path crawl floor. Without this, the lookahead slowdown formula
    // drops pref_vel below ~1mm/s in the last few cm and the leader stalls
    // just outside leader_goal_tolerance, never triggering yaw align.
    declare_parameter<double>("min_approach_speed", 0.04);
    // Holonomic->diff conversion deadband. ORCA can output ~mm/s residuals
    // from reciprocal avoidance even when prefVel is zero; atan2 of such a
    // tiny vector is direction-noise, which would otherwise saturate the
    // diff-drive angular cmd forever. Below this speed, output zero.
    declare_parameter<double>("min_command_speed", 0.02);
    // Per-follower stop radius. Inside this distance from its slot, the
    // follower's cmd_vel is forced to zero (bypassing ORCA), so RVO residual
    // noise can't drive endless rotation. Bigger than typical formation
    // precision is fine — it's an "I'm there" deadband.
    declare_parameter<double>("follower_settle_radius", 0.08);
    // Runtime formation switch morph speed. When set_formation updates the
    // target slot, current slot moves toward it at this rate (m/s). 0 = jump
    // instantly. ~0.4 m/s gives ~1.6s for a 0.65m lateral switch — slow enough
    // that follower pref_vel direction stays continuous, fast enough to feel
    // responsive.
    declare_parameter<double>("slot_morph_rate", 0.4);
    // Costmap-aware follower target clamp. ORCA itself has zero static-obstacle
    // knowledge (no addObstacle()), so a triangle/custom slot_y can land the
    // follower target inside a wall/block. We subscribe the leader's global
    // costmap and, before publishing the follower pref velocity, check the
    // target footprint. If occupied: first shrink |slot_y| in discrete steps,
    // then extend lag along the trail (leader walked those points -> usually
    // free). If everything fails, follower stops this tick.
    declare_parameter<bool>("enable_follower_costmap_clamp", true);
    declare_parameter<std::string>("follower_costmap_topic",
                                    "/tb3_0/global_costmap/costmap");
    // Nav2 inflation layer publishes 0..99 with a gradient near obstacles.
    // ~60 corresponds to the "definitely close to obstacle" band; lethal=100,
    // inscribed=99. Below 60 the inflation tail is mostly safe.
    // Only inscribed(99)/lethal(100) reject. Earlier default 60 made the
    // inflation gradient itself "unsafe", which broke the trail-trust
    // invariant — Nav2 will route the leader through cost-30..80 zones
    // and follower would then reject those same cells.
    declare_parameter<int>("follower_obstacle_cost_threshold", 90);
    // Disk radius for footprint check, meters. Equal to robot_radius so
    // follower is no stricter than leader; bigger radius made follower
    // reject cells leader could pass.
    declare_parameter<double>("follower_clearance_radius", 0.20);
    // scale ratios tried in order; first safe wins. 0.0 means lateral=0
    // (target falls back to pure trail point, which is leader-walked).
    declare_parameter<std::vector<double>>(
        "follower_lateral_clamp_scales",
        std::vector<double>{1.0, 0.75, 0.5, 0.25, 0.0});
    // After scale=0 is still unsafe, walk further back along trail by these
    // additive lag steps (meters). First safe wins. If all exhausted, stop.
    declare_parameter<double>("follower_extra_lag_step", 0.15);
    declare_parameter<double>("follower_max_extra_lag", 0.6);
    // What to do when no clamp option is safe. "unclamped" = use the
    // original trail+lateral target and let ORCA agent logic handle it
    // (better than freezing the follower for the whole run). "stop" = old
    // behavior, park follower until something becomes safe.
    declare_parameter<std::string>("follower_clamp_fallback", "unclamped");
    // When the lateral scale collapses to 0 (i.e. all positive lateral
    // scales rejected, |slot_y|>0), the original behavior picked the trail
    // point at the configured lag distance. The straight line from a
    // sideways follower to that point can cut corners through obstacles.
    // With this flag, the target is instead the nearest trail node to the
    // follower — approach vector becomes roughly perpendicular to trail.
    // No effect when slot_y is already ~0 (column).
    declare_parameter<bool>("follower_trail_project_on_collapse", true);
    // Sample N points along the (current_pos -> candidate_target) segment
    // and reject the candidate if any sample is unsafe. Cheap (~10 cells
    // per follower per tick) but catches the residual "target safe but
    // approach line cuts obstacle" case.
    declare_parameter<bool>("follower_target_segment_check", true);
    declare_parameter<int>("follower_segment_samples", 8);
    // Persistent-collapse recovery (Option 2). When a triangle/custom
    // follower's clamp returns scale=0 (or STOP) for collapse_ticks ticks
    // AND the leader has arrived (locked) or is in yaw-align, walk the
    // trail toward the leader (lag -> 0 in lag_step increments) looking
    // for a (lag, scale) pair whose target + segment is safe. This breaks
    // the "stuck at scale=0 forever after passing a block" failure mode
    // without adding a follower-side planner.
    // Traverse-time safety degrade: triangle/custom follower auto-falls
    // back to "column" behavior (target = trail-lag point, lateral=0)
    // when no safe lateral target exists. Without this, follower STOPs
    // mid-traverse and the leader pulls away unbounded. Each tick still
    // tries lateral scales first — V-fan auto-resumes once the geometry
    // clears. Default ON; set false to restore pre-fix STOP behavior.
    declare_parameter<bool>("follower_triangle_degrade_to_column", true);
    // When degrading to column fallback, target a "carrot" point on the
    // trail this much forward (toward leader) from the follower's trail
    // projection. Pure project_nearest gave a target ~0m from follower
    // → settle deadband → cmd_vel=0 → permanent freeze (tb3_2 cursor
    // stuck at 5.68 for entire run). The lookahead is capped at base_lag
    // so the carrot never overshoots the follower's nominal V position.
    // Stepped down to 0 if the carrot's approach segment is unsafe.
    declare_parameter<double>("follower_column_fallback_lookahead", 0.30);
    // If the follower's actual trail projection is this much deeper than
    // its nominal base_lag, skip the lateral-scale + extra_lag loops
    // entirely and use the trail carrot. Reason: extra_lag walks the
    // target deeper into the past (= further behind base_lag), which
    // for an already-behind follower keeps pref_vel pointed backward
    // or stalled. carrot anchors on follower's projection and walks
    // forward step by step, guaranteeing forward motion. Without this
    // catch-up override, T1_long column saw tb3_2 collapse to 6m+
    // behind leader because extra_lag never helped close the gap.
    declare_parameter<double>("follower_catchup_lag_threshold", 0.50);
    declare_parameter<bool>("follower_recovery_enable", true);
    declare_parameter<int>("follower_recovery_collapse_ticks", 40);
    declare_parameter<double>("follower_recovery_lag_step", 0.06);
    // Once in rejoin, give up after this many ticks where no candidate is
    // found (~3s at 20Hz). On give-up the follower stays put at its last
    // safe target; ORCA core + leader_locked still keep things sane.
    declare_parameter<int>("follower_recovery_giveup_ticks", 60);
    // Robot-Conga trail: when true, follower target = a point lag_distance
    // meters behind the current leader along the trajectory the leader
    // actually traversed (slot_x interpreted as lag distance; slot_y is
    // ignored in trail mode). Falls back to body-frame slot when the trail
    // is shorter than the requested lag (cold start / very short trips).
    // Solves the "yaw=pi/2 at goal" pathology where the body-frame slot
    // discontinuously jumps to a side the follower can't easily reach.
    declare_parameter<bool>("use_trail_follower", true);
    declare_parameter<double>("trail_min_step", 0.05);
    declare_parameter<double>("trail_max_distance", 10.0);
    // Phase 4: pedestrian agents in the shared RVO sim. Each name listed
    // here gets two subscribers (/<name>/pose + /<name>/predicted_vel) and
    // one RVO agent slot pre-allocated at startup. With maxSpeed=0 the
    // ORCA LP forces the pedestrian's own newVelocity to 0 each tick;
    // neighbours still see the velocity we set via setAgentVelocity (the
    // last measurement), so they yield as if it were an obstacle moving
    // along the prediction. Default matches pedestrian_driver actors.
    declare_parameter<std::vector<std::string>>(
        "pedestrian_names", std::vector<std::string>{"actor_1", "actor_2"});
    declare_parameter<double>("pedestrian_radius", 0.25);
    declare_parameter<double>("pedestrian_stale_sec", 1.0);
    // Pre-allocated parking spot for pedestrians without fresh data — far
    // enough that they don't influence the robot agents. Recomputed lazily.
    declare_parameter<double>("pedestrian_idle_x", 1000.0);
    declare_parameter<double>("pedestrian_idle_y", 1000.0);
    // Stuck detection + Nav2 replan trigger. When the leader hasn't moved
    // for stuck_time_window seconds while a path is active and the goal is
    // still far, re-publish the latest goal on goal_topic to make Nav2's BT
    // tear down the current ComputePathToPose+FollowPath and start fresh.
    // The planner will use the CURRENT costmap, which already contains the
    // pedestrian via the scan/obstacle layer, so the new path detours.
    declare_parameter<bool>("enable_stuck_replan", true);
    declare_parameter<double>("stuck_distance_threshold", 0.05);
    declare_parameter<double>("stuck_time_window_sec", 5.0);
    declare_parameter<double>("stuck_replan_cooldown_sec", 10.0);
    // Default just above leader_goal_tolerance so "stuck near goal" cases
    // (last few dozen cm blocked by a dynamic obstacle) still fire replan.
    declare_parameter<double>("stuck_min_dist_to_goal", 0.15);
    declare_parameter<double>("inplace_turn_deg", 60.0);
    // When ORCA asks for a diagonal sidestep that a diff-drive base cannot
    // execute directly, keep a small crawl component instead of converting the
    // whole command into pure spin. This preserves progress during pedestrian
    // avoidance and long follower catch-up while still allowing in-place turns
    // for directions mostly behind the robot.
    declare_parameter<double>("turning_crawl_min_fraction", 0.20);
    declare_parameter<double>("angular_gain", 1.6);

    // Collision diagnostics (read-only, no control effect). When enabled,
    // each tick we compute min dist over (robot_i, actor_j) pairs and dump
    // a one-line summary if any pair drops under collision_diag_warn_dist.
    // Background sampling: if collision_diag_log_every_tick > 0, we also
    // emit one diag line every N ticks regardless of distance, so we can
    // see "ORCA was working fine" baselines.
    declare_parameter<bool>("collision_diag_enable", true);
    declare_parameter<double>("collision_diag_warn_dist", 0.75);
    declare_parameter<int>("collision_diag_log_every_tick", 20);
    declare_parameter<double>("collision_diag_bg_dist", 1.20);
    // Dynamic-pedestrian last-resort safety shell. ORCA still computes the
    // nominal velocity; this gate only edits the final cmd_vel when an
    // externally driven actor is already too close or predicted to enter the
    // physical radius. It deliberately sits after rejoin/carrot/catchup/clamp
    // so those formation semantics remain unchanged.
    declare_parameter<bool>("pedestrian_cmd_safety_enable", true);
    declare_parameter<double>("pedestrian_safety_clearance", 0.25);
    declare_parameter<double>("pedestrian_ttc_hard_sec", 0.80);
    declare_parameter<double>("pedestrian_ttc_brake_sec", 1.60);
    declare_parameter<double>("pedestrian_escape_speed", 0.12);
    // Inside this extra margin beyond modeled contact, the safety shell may
    // command a true escape/reverse. Outside it, hard TTC/clearance conditions
    // only brake/turn so the robot yields without looking "afraid" far away.
    declare_parameter<double>("pedestrian_escape_clearance", 0.08);
    // Control-side search radius for the last-resort pedestrian safety shell.
    // Keep separate from collision_diag_bg_dist_: diagnostics must not change
    // control behavior.
    declare_parameter<double>("pedestrian_safety_consider_dist", 1.80);

    declare_parameter<std::string>("goal_topic", "/tb3_0/goal_pose");
    // Nav2 path consumption. Empty -> disabled; leader uses goal_topic only.
    declare_parameter<std::string>("path_topic", "");
    declare_parameter<double>("leader_lookahead", 0.6);
    declare_parameter<double>("path_stale_sec", 5.0);
    // When path_topic is configured (Nav2 path mode), the leader MUST follow
    // path. If a fresh path is unavailable (Nav2 still planning, plan failed,
    // path went stale), leader stops and waits — straight-line goal_pose
    // fallback would bypass the global costmap and drive into static
    // obstacles. Set true only for Phase-2 standalone (no Nav2) tests.
    declare_parameter<bool>("allow_goal_fallback_without_path", false);

    auto robot_names = get_parameter("robot_names").as_string_array();
    auto off_x = get_parameter("follower_offset_x").as_double_array();
    auto off_y = get_parameter("follower_offset_y").as_double_array();
    auto sp_x = get_parameter("spawn_x").as_double_array();
    auto sp_y = get_parameter("spawn_y").as_double_array();
    auto sp_yaw = get_parameter("spawn_yaw").as_double_array();
    if (robot_names.empty()) throw std::runtime_error("robot_names is empty");
    if (off_x.size() != robot_names.size() - 1 ||
        off_y.size() != robot_names.size() - 1) {
      throw std::runtime_error("follower_offset_x/y must have size = N-1");
    }
    if (sp_x.size() != robot_names.size() ||
        sp_y.size() != robot_names.size() ||
        sp_yaw.size() != robot_names.size()) {
      throw std::runtime_error("spawn_x/y/yaw must have size = N");
    }

    max_v_ = get_parameter("max_linear_speed").as_double();
    max_w_ = get_parameter("max_angular_speed").as_double();
    follower_gain_ = get_parameter("follower_gain").as_double();
    leader_goal_tol_ = get_parameter("leader_goal_tolerance").as_double();
    leader_yaw_tol_ = get_parameter("leader_yaw_tolerance").as_double();
    min_approach_speed_ = get_parameter("min_approach_speed").as_double();
    min_command_speed_ = get_parameter("min_command_speed").as_double();
    follower_settle_radius_ = get_parameter("follower_settle_radius").as_double();
    slot_morph_rate_ = get_parameter("slot_morph_rate").as_double();
    enable_follower_costmap_clamp_ =
        get_parameter("enable_follower_costmap_clamp").as_bool();
    follower_obstacle_cost_threshold_ =
        get_parameter("follower_obstacle_cost_threshold").as_int();
    follower_clearance_radius_ =
        get_parameter("follower_clearance_radius").as_double();
    follower_lateral_clamp_scales_ =
        get_parameter("follower_lateral_clamp_scales").as_double_array();
    follower_extra_lag_step_ =
        get_parameter("follower_extra_lag_step").as_double();
    follower_max_extra_lag_ =
        get_parameter("follower_max_extra_lag").as_double();
    follower_clamp_fallback_ =
        get_parameter("follower_clamp_fallback").as_string();
    follower_trail_project_on_collapse_ =
        get_parameter("follower_trail_project_on_collapse").as_bool();
    follower_target_segment_check_ =
        get_parameter("follower_target_segment_check").as_bool();
    follower_segment_samples_ =
        get_parameter("follower_segment_samples").as_int();
    follower_triangle_degrade_to_column_ =
        get_parameter("follower_triangle_degrade_to_column").as_bool();
    follower_column_fallback_lookahead_ =
        get_parameter("follower_column_fallback_lookahead").as_double();
    follower_catchup_lag_threshold_ =
        get_parameter("follower_catchup_lag_threshold").as_double();
    follower_recovery_enable_ =
        get_parameter("follower_recovery_enable").as_bool();
    follower_recovery_collapse_ticks_ =
        get_parameter("follower_recovery_collapse_ticks").as_int();
    follower_recovery_lag_step_ =
        get_parameter("follower_recovery_lag_step").as_double();
    follower_recovery_giveup_ticks_ =
        get_parameter("follower_recovery_giveup_ticks").as_int();
    if (follower_clamp_fallback_ != "unclamped" &&
        follower_clamp_fallback_ != "stop") {
      RCLCPP_WARN(get_logger(),
                  "follower_clamp_fallback='%s' unknown; using 'unclamped'",
                  follower_clamp_fallback_.c_str());
      follower_clamp_fallback_ = "unclamped";
    }
    use_trail_follower_ = get_parameter("use_trail_follower").as_bool();
    trail_min_step_ = get_parameter("trail_min_step").as_double();
    trail_max_distance_ = get_parameter("trail_max_distance").as_double();
    pedestrian_stale_sec_ = get_parameter("pedestrian_stale_sec").as_double();
    pedestrian_idle_x_ = get_parameter("pedestrian_idle_x").as_double();
    pedestrian_idle_y_ = get_parameter("pedestrian_idle_y").as_double();
    enable_stuck_replan_ = get_parameter("enable_stuck_replan").as_bool();
    stuck_distance_threshold_ =
        get_parameter("stuck_distance_threshold").as_double();
    stuck_time_window_sec_ =
        get_parameter("stuck_time_window_sec").as_double();
    stuck_replan_cooldown_sec_ =
        get_parameter("stuck_replan_cooldown_sec").as_double();
    stuck_min_dist_to_goal_ =
        get_parameter("stuck_min_dist_to_goal").as_double();
    collision_diag_enable_ =
        get_parameter("collision_diag_enable").as_bool();
    collision_diag_warn_dist_ =
        get_parameter("collision_diag_warn_dist").as_double();
    collision_diag_log_every_tick_ =
        get_parameter("collision_diag_log_every_tick").as_int();
    collision_diag_bg_dist_ =
        get_parameter("collision_diag_bg_dist").as_double();
    pedestrian_cmd_safety_enable_ =
        get_parameter("pedestrian_cmd_safety_enable").as_bool();
    pedestrian_safety_clearance_ =
        get_parameter("pedestrian_safety_clearance").as_double();
    pedestrian_ttc_hard_sec_ =
        get_parameter("pedestrian_ttc_hard_sec").as_double();
    pedestrian_ttc_brake_sec_ =
        get_parameter("pedestrian_ttc_brake_sec").as_double();
    pedestrian_escape_speed_ =
        get_parameter("pedestrian_escape_speed").as_double();
    pedestrian_escape_clearance_ =
        get_parameter("pedestrian_escape_clearance").as_double();
    pedestrian_safety_consider_dist_ =
        get_parameter("pedestrian_safety_consider_dist").as_double();
    inplace_turn_rad_ =
        get_parameter("inplace_turn_deg").as_double() * M_PI / 180.0;
    turning_crawl_min_fraction_ = std::clamp(
        get_parameter("turning_crawl_min_fraction").as_double(), 0.0, 1.0);
    angular_gain_ = get_parameter("angular_gain").as_double();
    leader_lookahead_ = get_parameter("leader_lookahead").as_double();
    path_stale_sec_ = get_parameter("path_stale_sec").as_double();
    allow_goal_fallback_without_path_ =
        get_parameter("allow_goal_fallback_without_path").as_bool();

    const double rate = get_parameter("control_rate_hz").as_double();
    const double rvo_dt = 1.0 / rate;
    control_dt_ = rvo_dt;
    robot_radius_ = get_parameter("robot_radius").as_double();
    const double radius = robot_radius_;
    const double neighbor_dist = get_parameter("neighbor_dist").as_double();
    const int max_neighbors = get_parameter("max_neighbors").as_int();
    const double time_horizon = get_parameter("time_horizon").as_double();
    const double time_horizon_obst =
        get_parameter("time_horizon_obst").as_double();

    sim_ = std::make_unique<RVO::RVOSimulator>();
    sim_->setTimeStep(static_cast<float>(rvo_dt));
    sim_->setAgentDefaults(
        static_cast<float>(neighbor_dist),
        static_cast<size_t>(max_neighbors),
        static_cast<float>(time_horizon),
        static_cast<float>(time_horizon_obst),
        static_cast<float>(radius),
        static_cast<float>(max_v_));

    robots_.resize(robot_names.size());
    for (size_t i = 0; i < robot_names.size(); ++i) {
      auto& r = robots_[i];
      r.name = robot_names[i];
      r.rvo_id = sim_->addAgent(RVO::Vector2(0.0f, 0.0f));
      if (i == 0) {
        r.slot_x = 0.0;
        r.slot_y = 0.0;
      } else {
        r.slot_x = off_x[i - 1];
        r.slot_y = off_y[i - 1];
      }
      // Morph target starts equal to current — no morph until set_formation
      // changes the target.
      r.target_slot_x = r.slot_x;
      r.target_slot_y = r.slot_y;
      r.spawn_x = sp_x[i];
      r.spawn_y = sp_y[i];
      r.spawn_yaw = sp_yaw[i];
      r.spawn_cos = std::cos(r.spawn_yaw);
      r.spawn_sin = std::sin(r.spawn_yaw);

      const std::string odom_topic = "/" + r.name + "/odom";
      const std::string cmd_topic = "/" + r.name + "/cmd_vel";
      r.odom_sub = create_subscription<nav_msgs::msg::Odometry>(
          odom_topic, rclcpp::SensorDataQoS(),
          [this, idx = i](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
            on_odom(idx, *msg);
          });
      r.cmd_pub = create_publisher<geometry_msgs::msg::Twist>(cmd_topic, 10);
      RCLCPP_INFO(get_logger(),
                  "robot[%zu] name=%s slot=(%.2f, %.2f) spawn=(%.2f, %.2f, %.2f)",
                  i, r.name.c_str(), r.slot_x, r.slot_y, r.spawn_x, r.spawn_y,
                  r.spawn_yaw);
    }

    // Pre-allocate RVO agent slots for every named pedestrian. They start at
    // the idle parking spot — far away — so until first measurement arrives
    // they don't influence the robot agents. maxSpeed=0 + custom radius are
    // set on the per-agent overrides; pref/vel updated each tick.
    auto ped_names = get_parameter("pedestrian_names").as_string_array();
    pedestrian_radius_ = get_parameter("pedestrian_radius").as_double();
    const double ped_radius = pedestrian_radius_;
    pedestrians_.resize(ped_names.size());
    for (size_t i = 0; i < ped_names.size(); ++i) {
      auto& p = pedestrians_[i];
      p.name = ped_names[i];
      p.rvo_id = sim_->addAgent(RVO::Vector2(
          static_cast<float>(pedestrian_idle_x_),
          static_cast<float>(pedestrian_idle_y_)));
      sim_->setAgentMaxSpeed(p.rvo_id, 0.0f);
      sim_->setAgentAvoidanceResponsibility(p.rvo_id, 0.0f);
      sim_->setAgentRadius(p.rvo_id, static_cast<float>(ped_radius));
      const std::string pose_topic = "/" + p.name + "/pose";
      const std::string vel_topic = "/" + p.name + "/predicted_vel";
      p.pose_sub = create_subscription<geometry_msgs::msg::PoseStamped>(
          pose_topic, 10,
          [this, idx = i](geometry_msgs::msg::PoseStamped::ConstSharedPtr msg) {
            std::lock_guard<std::mutex> lk(mu_);
            auto& pp = pedestrians_[idx];
            pp.x = msg->pose.position.x;
            pp.y = msg->pose.position.y;
            pp.have_pose = true;
            pp.last_pose_stamp = now();
          });
      p.vel_sub = create_subscription<geometry_msgs::msg::Twist>(
          vel_topic, 10,
          [this, idx = i](geometry_msgs::msg::Twist::ConstSharedPtr msg) {
            std::lock_guard<std::mutex> lk(mu_);
            auto& pp = pedestrians_[idx];
            pp.vx = msg->linear.x;
            pp.vy = msg->linear.y;
            pp.have_vel = true;
            pp.last_vel_stamp = now();
          });
      RCLCPP_INFO(get_logger(),
                  "pedestrian[%zu] name=%s rvo_id=%zu radius=%.2f topics=%s,%s",
                  i, p.name.c_str(), p.rvo_id, ped_radius,
                  pose_topic.c_str(), vel_topic.c_str());
    }

    const std::string goal_topic = get_parameter("goal_topic").as_string();
    // BestEffort so we accept both RViz 2D Goal Pose (BestEffort publisher)
    // and `ros2 topic pub` defaults (Reliable publisher). A BestEffort
    // subscription is compatible with both reliability policies.
    const auto goal_qos = rclcpp::QoS(10).best_effort();
    goal_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
        goal_topic, goal_qos,
        [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr msg) {
          const double gy = yaw_from_quat(
              msg->pose.orientation.x, msg->pose.orientation.y,
              msg->pose.orientation.z, msg->pose.orientation.w);
          std::lock_guard<std::mutex> lk(mu_);
          // Stash full message so we can re-publish it verbatim later when
          // stuck-replan fires (frame_id, orientation, etc. preserved).
          last_goal_msg_ = *msg;
          have_last_goal_msg_ = true;
          goal_x_ = msg->pose.position.x;
          goal_y_ = msg->pose.position.y;
          goal_yaw_ = gy;
          have_goal_ = true;
          leader_align_active_ = false;
          leader_locked_ = false;
          // Reset stuck tracking for the new run.
          stuck_anchor_x_ = std::numeric_limits<double>::quiet_NaN();
          stuck_anchor_y_ = std::numeric_limits<double>::quiet_NaN();
          RCLCPP_INFO(get_logger(),
                      "new goal: (%.2f, %.2f, yaw=%.2f) frame='%s'",
                      *goal_x_, *goal_y_, gy, msg->header.frame_id.c_str());
        });

    const std::string path_topic = get_parameter("path_topic").as_string();
    path_mode_ = !path_topic.empty();
    if (path_mode_) {
      // Match nav2_planner default publisher QoS (reliable, volatile, depth 1).
      // Do NOT use transient_local — that triggers incompatible-QoS warnings
      // and the subscription silently drops messages.
      path_sub_ = create_subscription<nav_msgs::msg::Path>(
          path_topic, rclcpp::QoS(1),
          [this](nav_msgs::msg::Path::ConstSharedPtr msg) {
            if (msg->poses.empty()) return;
            const auto& tail = msg->poses.back();
            const double tail_yaw = yaw_from_quat(
                tail.pose.orientation.x, tail.pose.orientation.y,
                tail.pose.orientation.z, tail.pose.orientation.w);
            std::lock_guard<std::mutex> lk(mu_);
            path_points_.clear();
            path_points_.reserve(msg->poses.size());
            for (const auto& ps : msg->poses) {
              path_points_.emplace_back(ps.pose.position.x,
                                        ps.pose.position.y);
            }
            last_path_stamp_ = now();
            // Trust goal_pose yaw if already set (more reliable than path
            // tail orientation, which can be identity). Otherwise use tail yaw.
            if (!goal_yaw_) goal_yaw_ = tail_yaw;
            leader_align_active_ = false;
            leader_locked_ = false;
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
                                 "path update: %zu poses, tail=(%.2f, %.2f, yaw=%.2f) frame='%s'",
                                 path_points_.size(), path_points_.back().first,
                                 path_points_.back().second, tail_yaw,
                                 msg->header.frame_id.c_str());
          });
      RCLCPP_INFO(get_logger(), "leader path topic = %s", path_topic.c_str());
    }
    // Publisher used by stuck-replan to re-emit the latest goal on the same
    // topic Nav2 BT subscribes to. The ORCA goal_sub_ above also receives
    // our own publish, which is fine — it resets our state to the same goal
    // (idempotent), and Nav2 BT tears down its current navigation and starts
    // a fresh ComputePathToPose with the current costmap.
    goal_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>(
        goal_topic, rclcpp::QoS(10).best_effort());
    RCLCPP_INFO(get_logger(), "goal topic = %s", goal_topic.c_str());

    // Runtime formation switch. Accepts "column", "triangle", or
    // "custom:x1,y1;x2,y2;..." (one entry per follower). Updates target slot
    // only — the morph in control_step interpolates current slot at
    // slot_morph_rate m/s. Nav2 goal/path/RVO agents untouched.
    if (enable_follower_costmap_clamp_) {
      const std::string cm_topic =
          get_parameter("follower_costmap_topic").as_string();
      // Nav2 publishes global_costmap with TRANSIENT_LOCAL durability so late
      // subscribers get the latest grid. Match to avoid the "subscription set
      // up but never fires until next periodic publish" trap.
      auto qos = rclcpp::QoS(1).reliable().transient_local();
      costmap_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
          cm_topic, qos,
          [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr msg) {
            std::lock_guard<std::mutex> lk(mu_);
            last_costmap_ = msg;
          });
      RCLCPP_INFO(get_logger(),
                  "follower costmap clamp ON, topic=%s threshold=%d radius=%.2f",
                  cm_topic.c_str(), follower_obstacle_cost_threshold_,
                  follower_clearance_radius_);
    }

    set_formation_sub_ = create_subscription<std_msgs::msg::String>(
        "~/set_formation", 10,
        [this](std_msgs::msg::String::ConstSharedPtr msg) {
          handle_set_formation(msg->data);
        });
    RCLCPP_INFO(get_logger(),
                "set_formation topic = %s (column|triangle|custom:x,y;...) "
                "morph_rate=%.2f m/s",
                set_formation_sub_->get_topic_name(), slot_morph_rate_);

    timer_ = create_wall_timer(
        std::chrono::duration<double>(1.0 / rate),
        [this]() { control_step(); });

    RCLCPP_INFO(get_logger(),
                "orca_swarm_controller ready, %zu agents (no TF, using "
                "/<name>/odom + spawn offset)",
                robots_.size());
  }

 private:
  void on_odom(size_t idx, const nav_msgs::msg::Odometry& msg) {
    auto& r = robots_[idx];
    const double ox = msg.pose.pose.position.x;
    const double oy = msg.pose.pose.position.y;
    const double oyaw = yaw_from_quat(msg.pose.pose.orientation.x,
                                      msg.pose.pose.orientation.y,
                                      msg.pose.pose.orientation.z,
                                      msg.pose.pose.orientation.w);

    std::lock_guard<std::mutex> lk(mu_);
    // World pose = spawn_pose ⊕ odom_pose. Composition: rotate odom xy by
    // spawn_yaw then translate; add yaws.
    r.x = r.spawn_x + r.spawn_cos * ox - r.spawn_sin * oy;
    r.y = r.spawn_y + r.spawn_sin * ox + r.spawn_cos * oy;
    r.yaw = r.spawn_yaw + oyaw;
    // Wrap yaw to (-pi, pi].
    while (r.yaw > M_PI) r.yaw -= 2.0 * M_PI;
    while (r.yaw <= -M_PI) r.yaw += 2.0 * M_PI;

    const double v = msg.twist.twist.linear.x;
    r.vx_world = std::cos(r.yaw) * v;
    r.vy_world = std::sin(r.yaw) * v;
    r.have_odom = true;
  }

  void control_step() {
    std::lock_guard<std::mutex> lk(mu_);

    bool all_ready = true;
    for (const auto& r : robots_) {
      if (!r.have_odom) { all_ready = false; break; }
    }
    if (!all_ready) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "waiting for /<name>/odom from all robots ...");
      return;
    }

    // 1) Push state into the simulator.
    for (const auto& r : robots_) {
      sim_->setAgentPosition(
          r.rvo_id,
          RVO::Vector2(static_cast<float>(r.x), static_cast<float>(r.y)));
      sim_->setAgentVelocity(
          r.rvo_id, RVO::Vector2(static_cast<float>(r.vx_world),
                                 static_cast<float>(r.vy_world)));
    }
    // Pedestrians: feed measured pose+vel into the sim. With maxSpeed=0 the
    // pedestrian's own LP solves to velocity 0, but neighbours see the
    // velocity we set here in their ORCA-line computation — so robots
    // anticipate and yield. If the pose feed went stale, park the agent far
    // away so it stops influencing the robots (better than holding a stale
    // forecast that the robot keeps yielding to).
    const rclcpp::Time tn = now();
    for (auto& p : pedestrians_) {
      const bool fresh_pose =
          p.have_pose &&
          (tn - p.last_pose_stamp).seconds() < pedestrian_stale_sec_;
      const bool fresh_vel =
          p.have_vel &&
          (tn - p.last_vel_stamp).seconds() < pedestrian_stale_sec_;
      if (fresh_pose) {
        sim_->setAgentPosition(
            p.rvo_id,
            RVO::Vector2(static_cast<float>(p.x), static_cast<float>(p.y)));
      } else {
        sim_->setAgentPosition(
            p.rvo_id,
            RVO::Vector2(static_cast<float>(pedestrian_idle_x_),
                         static_cast<float>(pedestrian_idle_y_)));
      }
      const float vx = fresh_vel ? static_cast<float>(p.vx) : 0.0f;
      const float vy = fresh_vel ? static_cast<float>(p.vy) : 0.0f;
      sim_->setAgentVelocity(p.rvo_id, RVO::Vector2(vx, vy));
      // Pref = measured velocity so the pedestrian's "intent" is its actual
      // motion — RVO would only modify this if it had non-zero maxSpeed,
      // which it doesn't; but setting it correctly keeps the sim consistent.
      sim_->setAgentPrefVelocity(p.rvo_id, RVO::Vector2(vx, vy));
    }

    // 2) Leader preferred velocity: path (preferred) > goal_pose > zero.
    //    Also detect xy-arrival to trigger the post-arrival yaw-align phase.
    auto& leader = robots_[0];
    bool xy_at_target = false;
    {
      RVO::Vector2 pref(0.0f, 0.0f);
      const bool path_fresh =
          !path_points_.empty() &&
          (now() - last_path_stamp_).seconds() < path_stale_sec_;
      if (path_fresh) {
        double tx = 0.0, ty = 0.0;
        if (lookahead_point(leader.x, leader.y, tx, ty)) {
          const double dx = tx - leader.x;
          const double dy = ty - leader.y;
          const double d = std::hypot(dx, dy);
          const double dist_to_end =
              std::hypot(path_points_.back().first - leader.x,
                         path_points_.back().second - leader.y);
          if (dist_to_end < leader_goal_tol_) {
            // Inside the goal ring — trigger align and stop.
            path_points_.clear();
            xy_at_target = true;
            RCLCPP_INFO(get_logger(),
                        "reached path tail; clearing, entering yaw align");
          } else if (d > 1e-6) {
            // Slow down near tail but never below the crawl floor — without
            // a floor the leader stalls just outside leader_goal_tolerance.
            double scale = max_v_;
            if (dist_to_end < leader_lookahead_) {
              scale = std::max(0.0, dist_to_end - leader_goal_tol_) /
                      leader_lookahead_ * max_v_;
              scale = std::max(scale, min_approach_speed_);
            }
            pref = RVO::Vector2(static_cast<float>(dx / d * scale),
                                static_cast<float>(dy / d * scale));
          }
        }
      } else if (path_mode_ && !allow_goal_fallback_without_path_) {
        // Nav2 path mode but no fresh path. Stop leader. Straight-line
        // goal-pose fallback here would bypass the global costmap and
        // potentially drive into static obstacles (observed in T1 — leader
        // walked into block_center while planner was returning
        // "failed to create plan"). Stuck-replan will re-publish the goal
        // after stuck_time_window_sec, giving Nav2 another try.
        if (have_goal_) {
          RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                               "leader: no fresh Nav2 path, stopping "
                               "(have_goal=true; waiting for /<leader>/plan)");
        }
      } else if (have_goal_) {
        // Phase-2 standalone (no path_topic) OR explicit override.
        const double dx = *goal_x_ - leader.x;
        const double dy = *goal_y_ - leader.y;
        const double d = std::hypot(dx, dy);
        if (d <= leader_goal_tol_) {
          xy_at_target = true;
        } else {
          // Same crawl floor in straight-line fallback mode.
          double scale = max_v_;
          if (d < leader_lookahead_) {
            scale = std::max(d - leader_goal_tol_, 0.0) /
                    leader_lookahead_ * max_v_;
            scale = std::max(scale, min_approach_speed_);
          }
          pref = RVO::Vector2(static_cast<float>(dx / d * scale),
                              static_cast<float>(dy / d * scale));
        }
      }
      leader.pref_vx = pref.x();
      leader.pref_vy = pref.y();
      sim_->setAgentPrefVelocity(leader.rvo_id, pref);
    }
    if (xy_at_target && goal_yaw_) leader_align_active_ = true;

    // 3) Followers chase slot. Two modes:
    //    (a) Robot-Conga trail (default): target = lag_distance behind leader
    //        along the path the leader actually walked. Always geometrically
    //        reachable (leader was just there). Insensitive to leader yaw
    //        flips at the goal.
    //    (b) Body-frame fallback: leader pose ⊕ slot offset. Used when the
    //        trail isn't long enough yet (cold start) or use_trail_follower
    //        is false.
    //
    //    When leader is locked, the trail stops growing and we ALSO honor the
    //    leader_locked snapshot for body-frame fallback so physical pushes
    //    don't drag the slot.
    if (!leader_locked_) {
      leader_trail_.add(leader.x, leader.y, leader.yaw, trail_min_step_,
                        trail_max_distance_);
    }
    // Morph each follower's current slot toward its target at slot_morph_rate.
    // Rate <= 0 means snap (no morph). Done before follower target-slot calc
    // so the same tick that fires the morph sees the updated slot.
    if (slot_morph_rate_ > 0.0) {
      const double max_step = slot_morph_rate_ * control_dt_;
      for (size_t i = 1; i < robots_.size(); ++i) {
        auto& f = robots_[i];
        const double dx = f.target_slot_x - f.slot_x;
        const double dy = f.target_slot_y - f.slot_y;
        const double d = std::hypot(dx, dy);
        if (d <= max_step) {
          f.slot_x = f.target_slot_x;
          f.slot_y = f.target_slot_y;
        } else {
          f.slot_x += dx * (max_step / d);
          f.slot_y += dy * (max_step / d);
        }
      }
    } else {
      for (size_t i = 1; i < robots_.size(); ++i) {
        auto& f = robots_[i];
        f.slot_x = f.target_slot_x;
        f.slot_y = f.target_slot_y;
      }
    }
    const double leader_ref_x = leader_locked_ ? leader_locked_x_ : leader.x;
    const double leader_ref_y = leader_locked_ ? leader_locked_y_ : leader.y;
    const double leader_ref_yaw =
        leader_locked_ ? leader_locked_yaw_ : leader.yaw;
    const double cy = std::cos(leader_ref_yaw), sy = std::sin(leader_ref_yaw);
    for (size_t i = 1; i < robots_.size(); ++i) {
      auto& f = robots_[i];
      bool trail_hit = false;
      bool stop_follower = false;
      // column (|slot_y|~=0) routes through full clamp + segment check for
      // safety (T1 regression showed leader-trust on the point alone is
      // not enough when the approach line cuts a block). is_column only
      // gates *log noise*: UNCLAMPED is the expected outcome when column's
      // trail-detour line clips inflation, no need to WARN about it.
      const bool is_column = std::fabs(f.slot_y) < 1e-3;
      const bool wants_lateral = !is_column;
      double clamp_base_lag = 0.0;
      if (use_trail_follower_ && f.slot_x <= 0.0) {
        const double lag = -f.slot_x;
        clamp_base_lag = lag;
        double tx = 0.0, ty = 0.0, tyaw = 0.0;
        if (leader_trail_.query_lag(lag, tx, ty, tyaw)) {
          const double raw_lx = -std::sin(tyaw) * f.slot_y;
          const double raw_ly = std::cos(tyaw) * f.slot_y;
          const double raw_tx = tx + raw_lx;
          const double raw_ty = ty + raw_ly;
          trail_hit = true;

          const bool near_end = leader_locked_ || leader_align_active_;
          const bool recovery_armed =
              follower_recovery_enable_ && wants_lateral && near_end &&
              enable_follower_costmap_clamp_ && last_costmap_;
          if (!recovery_armed && f.in_rejoin) {
            f.in_rejoin = false;
            f.rejoin_fail_ticks = 0;
            f.collapsed_ticks = 0;
          }

          // If the follower is still far behind its nominal lag, sticky rejoin
          // is the wrong tool: rejoin advances its cursor only by the
          // follower's measured along-trail displacement, so an 8m gap can take
          // minutes to unwind. Drop back to the trail-carrot catch-up path; the
          // normal clamp branch below already has the dedicated catch-up
          // override for this case.
          if (recovery_armed && f.in_rejoin &&
              f.rejoin_cursor_lag >
                  clamp_base_lag + follower_catchup_lag_threshold_) {
            RCLCPP_INFO_THROTTLE(
                get_logger(), *get_clock(), 2000,
                "follower %s exiting rejoin for catchup: cursor=%.2f base_lag=%.2f threshold=%.2f",
                f.name.c_str(), f.rejoin_cursor_lag, clamp_base_lag,
                follower_catchup_lag_threshold_);
            f.in_rejoin = false;
            f.rejoin_fail_ticks = 0;
            f.collapsed_ticks = 0;
          }

          // ─── In-rejoin branch (sticky, bypasses normal clamp) ───
          if (recovery_armed && f.in_rejoin) {
            RejoinResult rj = find_rejoin(f.rejoin_cursor_lag, f.slot_y,
                                          f.x, f.y);
            if (rj.ok) {
              f.target_slot_wx = rj.tx;
              f.target_slot_wy = rj.ty;
              f.rejoin_fail_ticks = 0;
              f.last_clamp_mode = LastClampMode::REJOIN;
              RCLCPP_INFO_THROTTLE(
                  get_logger(), *get_clock(), 1500,
                  "follower %s clamp: mode=rejoin lag=%.2f scale=%.2f cursor=%.2f",
                  f.name.c_str(), rj.lag, rj.scale, f.rejoin_cursor_lag);
              // Advance cursor by follower's actual displacement projected
              // onto the trail tangent at the cursor. Guarantees cursor
              // travels exactly as far along the trail as the follower
              // travels in that direction — no racing ahead, no stalling
              // when follower is blocked, no oscillation from nearest-node
              // re-projection on curved trails.
              double tcx = 0, tcy = 0, tcyaw = 0;
              if (leader_trail_.query_lag(f.rejoin_cursor_lag, tcx, tcy,
                                          tcyaw)) {
                const double dx = f.x - f.rejoin_last_x;
                const double dy = f.y - f.rejoin_last_y;
                const double tang_x = std::cos(tcyaw);
                const double tang_y = std::sin(tcyaw);
                const double along = dx * tang_x + dy * tang_y;
                if (along > 0.0) {
                  f.rejoin_cursor_lag -= along;
                  if (f.rejoin_cursor_lag < 0.0) f.rejoin_cursor_lag = 0.0;
                }
              }
              f.rejoin_last_x = f.x;
              f.rejoin_last_y = f.y;
              // Exit only when fully caught up: cursor at/past base_lag
              // AND full-V (scale=1.0) is reachable. Either alone was
              // wrong — scale=1.0 at a deep cursor lag (the open trail
              // section) doesn't mean clamp at base_lag can do the same.
              if (rj.scale > 1.0 - 1e-3 &&
                  f.rejoin_cursor_lag <= clamp_base_lag + 0.05) {
                f.in_rejoin = false;
                f.collapsed_ticks = 0;
              }
            } else {
              // No find_rejoin candidate. With degrade on, use the same
              // trail-carrot fallback as the clamp side (project + look
              // ahead + segment_safe). project_nearest alone freezes the
              // follower in settle band; the lookahead carrot guarantees
              // forward motion until segment_check truly fails.
              TrailCarrot tc;
              if (follower_triangle_degrade_to_column_) {
                tc = find_trail_carrot(f.x, f.y, clamp_base_lag);
              }
              if (tc.ok) {
                f.target_slot_wx = tc.tx;
                f.target_slot_wy = tc.ty;
                f.rejoin_fail_ticks++;
                f.rejoin_last_x = f.x;
                f.rejoin_last_y = f.y;
                f.last_clamp_mode = LastClampMode::COLUMN_FALLBACK;
                const double dist = std::hypot(tc.tx - f.x, tc.ty - f.y);
                RCLCPP_INFO_THROTTLE(
                    get_logger(), *get_clock(), 2000,
                    "follower %s clamp: mode=column_fallback reason=rejoin_unavailable carrot_lag=%.2f dist=%.2f tgt=(%.2f,%.2f)",
                    f.name.c_str(), tc.lag, dist, tc.tx, tc.ty);
              } else {
                stop_follower = true;
                f.target_slot_wx = f.x;
                f.target_slot_wy = f.y;
                f.rejoin_fail_ticks++;
                f.rejoin_last_x = f.x;
                f.rejoin_last_y = f.y;
                f.last_clamp_mode = LastClampMode::REJOIN_UNAVAILABLE;
                RCLCPP_WARN_THROTTLE(
                    get_logger(), *get_clock(), 5000,
                    "follower %s clamp: mode=rejoin_unavailable (cursor=%.2f, parked) carrot_fail=%s proj_lag=%.2f hop_dist=%.2f proj=(%.2f,%.2f) follower=(%.2f,%.2f)",
                    f.name.c_str(), f.rejoin_cursor_lag,
                    trail_carrot_fail_str(tc.fail),
                    tc.proj_lag, tc.hop_dist,
                    tc.px, tc.py, f.x, f.y);
              }
            }
          } else {
            // ─── Normal clamp branch ───
            ClampMode result_mode = ClampMode::UNCLAMPED;
            double result_scale = 1.0;
            if (enable_follower_costmap_clamp_ && last_costmap_) {
              ClampResult cr = clamp_follower_target(
                  tx, ty, tyaw, lag, f.slot_y, f.x, f.y);
              result_mode = cr.mode;
              switch (cr.mode) {
                case ClampMode::LATERAL:
                  f.target_slot_wx = cr.tx;
                  f.target_slot_wy = cr.ty;
                  result_scale = cr.scale;
                  f.last_clamp_mode = LastClampMode::LATERAL;
                  if (cr.scale < 1.0 - 1e-9) {
                    RCLCPP_INFO_THROTTLE(
                        get_logger(), *get_clock(), 1500,
                        "follower %s clamp: mode=lateral scale=%.2f",
                        f.name.c_str(), cr.scale);
                  }
                  break;
                case ClampMode::EXTRA_LAG:
                  f.target_slot_wx = cr.tx;
                  f.target_slot_wy = cr.ty;
                  f.last_clamp_mode = LastClampMode::EXTRA_LAG;
                  RCLCPP_INFO_THROTTLE(
                      get_logger(), *get_clock(), 1500,
                      "follower %s clamp: mode=extra_lag extra_lag=%.2f",
                      f.name.c_str(), cr.extra_lag);
                  break;
                case ClampMode::UNCLAMPED:
                  f.target_slot_wx = raw_tx;
                  f.target_slot_wy = raw_ty;
                  f.last_clamp_mode = LastClampMode::UNCLAMPED;
                  if (!is_column) {
                    RCLCPP_WARN_THROTTLE(
                        get_logger(), *get_clock(), 2000,
                        "follower %s clamp: mode=unclamped_fallback (no safe clamped target, using raw)",
                        f.name.c_str());
                  }
                  break;
                case ClampMode::STOP:
                  stop_follower = true;
                  f.last_clamp_mode = LastClampMode::STOP;
                  RCLCPP_WARN_THROTTLE(
                      get_logger(), *get_clock(), 2000,
                      "follower %s clamp: mode=stop (no safe target, parking)",
                      f.name.c_str());
                  break;
                case ClampMode::COLUMN_FALLBACK: {
                  f.target_slot_wx = cr.tx;
                  f.target_slot_wy = cr.ty;
                  f.last_clamp_mode = LastClampMode::COLUMN_FALLBACK;
                  const double dist = std::hypot(cr.tx - f.x, cr.ty - f.y);
                  const char* reason = is_column
                      ? "column_catchup"   // no other recovery for column
                      : "no_safe_lateral"; // triangle degrade
                  RCLCPP_INFO_THROTTLE(
                      get_logger(), *get_clock(), 2000,
                      "follower %s clamp: mode=column_fallback reason=%s dist=%.2f tgt=(%.2f,%.2f)",
                      f.name.c_str(), reason, dist, cr.tx, cr.ty);
                  break;
                }
              }
            } else {
              f.target_slot_wx = raw_tx;
              f.target_slot_wy = raw_ty;
              f.last_clamp_mode = LastClampMode::TRAIL;
            }

            // Collapse signal feeds the sticky rejoin entry. Includes
            // column_fallback so that persistent traverse-time degrade
            // (~2s after leader locks) still triggers V-recovery attempt.
            const bool collapsed_now =
                wants_lateral &&
                ((result_mode == ClampMode::LATERAL &&
                  std::fabs(result_scale) < 1e-6) ||
                 result_mode == ClampMode::STOP ||
                 result_mode == ClampMode::COLUMN_FALLBACK);
            if (collapsed_now) f.collapsed_ticks++;
            else f.collapsed_ticks = 0;

            // Enter sticky rejoin when collapse persists long enough.
            // Initialize cursor from follower's current trail projection.
            if (recovery_armed && collapsed_now &&
                f.collapsed_ticks > follower_recovery_collapse_ticks_) {
              double px = 0, py = 0, pyaw = 0, plag = 0;
              if (leader_trail_.project_nearest_with_lag(f.x, f.y, px, py,
                                                          pyaw, plag)) {
                const bool local_rejoin =
                    plag <= clamp_base_lag + follower_catchup_lag_threshold_;
                if (local_rejoin) {
                  f.in_rejoin = true;
                  f.rejoin_fail_ticks = 0;
                  f.rejoin_cursor_lag = std::max(0.0, plag);
                  f.rejoin_last_x = f.x;
                  f.rejoin_last_y = f.y;
                  RCLCPP_INFO(get_logger(),
                              "follower %s entering rejoin: cursor=%.2f (base_lag=%.2f)",
                              f.name.c_str(), f.rejoin_cursor_lag, clamp_base_lag);
                } else {
                  RCLCPP_INFO_THROTTLE(
                      get_logger(), *get_clock(), 2000,
                      "follower %s skipping rejoin for catchup: cursor=%.2f base_lag=%.2f threshold=%.2f",
                      f.name.c_str(), plag, clamp_base_lag,
                      follower_catchup_lag_threshold_);
              }
	      }
            }
          }
        }
      }
      if (!trail_hit) {
        f.target_slot_wx = leader_ref_x + cy * f.slot_x - sy * f.slot_y;
        f.target_slot_wy = leader_ref_y + sy * f.slot_x + cy * f.slot_y;
        f.collapsed_ticks = 0;
        f.last_clamp_mode = LastClampMode::GEOMETRIC_SLOT;
      }
      if (stop_follower) {
        f.pref_vx = 0.0;
        f.pref_vy = 0.0;
        sim_->setAgentPrefVelocity(f.rvo_id, RVO::Vector2(0.0f, 0.0f));
        // Also pin target_slot_w* to current pose so the settle_radius branch
        // in the publish loop fires and outputs zero (rather than chasing a
        // NaN we never wrote).
        f.target_slot_wx = f.x;
        f.target_slot_wy = f.y;
        f.last_clamp_mode = LastClampMode::STOP;
        continue;
      }
      const double ex = f.target_slot_wx - f.x;
      const double ey = f.target_slot_wy - f.y;
      double vx = follower_gain_ * ex;
      double vy = follower_gain_ * ey;
      const double n = std::hypot(vx, vy);
      if (n > max_v_) {
        vx *= max_v_ / n;
        vy *= max_v_ / n;
      }
      f.pref_vx = vx;
      f.pref_vy = vy;
      sim_->setAgentPrefVelocity(
          f.rvo_id,
          RVO::Vector2(static_cast<float>(vx), static_cast<float>(vy)));
    }

    sim_->doStep();
    for (size_t i = 0; i < robots_.size(); ++i) {
      auto& r = robots_[i];
      geometry_msgs::msg::Twist tw;
      // Leader has three modes that bypass ORCA's holonomic output:
      //   (a) yaw align: rotate in place until aligned with goal yaw.
      //   (b) locked (post-arrival): always publish zero. Prevents follower
      //       motion from pushing the leader off the goal pose via RVO's
      //       reciprocal avoidance. The lock breaks when a new goal arrives.
      //   (c) normal: ORCA output -> holonomic_to_diff.
      if (i == 0 && leader_align_active_ && goal_yaw_) {
        double err = *goal_yaw_ - r.yaw;
        while (err > M_PI) err -= 2.0 * M_PI;
        while (err <= -M_PI) err += 2.0 * M_PI;
        if (std::fabs(err) < leader_yaw_tol_) {
          RCLCPP_INFO(get_logger(),
                      "leader yaw aligned (err=%.3f rad); goal complete, locking leader",
                      err);
          leader_align_active_ = false;
          leader_locked_ = true;
          // Snapshot leader pose now — followers' slot computations switch
          // to this fixed reference, immune to physics pushing the leader.
          leader_locked_x_ = r.x;
          leader_locked_y_ = r.y;
          leader_locked_yaw_ = *goal_yaw_;
          goal_yaw_.reset();
          have_goal_ = false;
          goal_x_.reset();
          goal_y_.reset();
          // tw stays zero
        } else {
          tw.angular.z = std::clamp(angular_gain_ * err, -max_w_, max_w_);
        }
      } else if (i == 0 && leader_locked_) {
        // tw stays zero — leader holds pose against follower-induced RVO push.
      } else if (i > 0) {
        // Follower: settle deadband first.
        const double slot_err = std::hypot(r.target_slot_wx - r.x,
                                           r.target_slot_wy - r.y);
        if (slot_err < follower_settle_radius_) {
          // tw stays zero.
        } else {
          const RVO::Vector2 vd = sim_->getAgentVelocity(r.rvo_id);
          tw = holonomic_to_diff(vd.x(), vd.y(), r.yaw);
        }
      } else {
        const RVO::Vector2 vd = sim_->getAgentVelocity(r.rvo_id);
        tw = holonomic_to_diff(vd.x(), vd.y(), r.yaw);
      }
      tw = apply_pedestrian_cmd_safety(r, tw);
      r.last_cmd_vx = tw.linear.x;
      r.last_cmd_wz = tw.angular.z;
      r.cmd_pub->publish(tw);
    }

    dump_collision_diag();
    check_stuck_and_maybe_replan(leader);
  }

  // Read-only diagnostic. Computes min dist over (robot, pedestrian) pairs
  // and emits a one-line CSV-friendly RCLCPP_WARN whenever any pair drops
  // under collision_diag_warn_dist_, or every collision_diag_log_every_tick_
  // ticks if that param > 0 (background sampling).
  //
  // Output format (single line, grep-friendly):
  //   [orca_diag] robot=NAME actor=NAME dist=X.XX
  //     ROBOT pos=(x,y) yaw=Y cmd=(vx,wz) pref=(vx,vy) clamp=MODE
  //       in_rejoin=B tgt=(tx,ty)
  //     ACTOR pos=(x,y) vel=(vx,vy) rvo_max_speed=S stale=B
  //     angle_pref_to_actor=DEG angle_cmd_to_actor=DEG
  //
  // angle_pref/cmd_to_actor: 0deg = pointing straight at actor (BAD if pref);
  //                          180deg = pointing straight away (GOOD).
  // For cmd we synthesize a holonomic-equivalent direction from (vx, wz).
  // Since cmd is diff-drive, we treat the heading vector as the robot's
  // current yaw rotated by sign(wz)*small at the speed |vx|; the practical
  // proxy is just "robot yaw direction scaled by vx" which is what diff
  // drive actually produces in world frame at this instant.
  void dump_collision_diag() {
    if (!collision_diag_enable_) return;
    diag_tick_count_++;
    if (pedestrians_.empty() || robots_.empty()) return;

    const bool background_tick =
        collision_diag_log_every_tick_ > 0 &&
        (diag_tick_count_ % static_cast<uint64_t>(
                                collision_diag_log_every_tick_)) == 0;

    // Pair iteration: warn/contact always logged; background only when
    // dist < collision_diag_bg_dist_ (avoid spam when actors are far).
    // Also compute global min for the per-tick summary line.
    double global_min = std::numeric_limits<double>::infinity();
    std::string global_min_robot, global_min_actor;
    for (size_t i = 0; i < robots_.size(); ++i) {
      const auto& r = robots_[i];
      if (!r.have_odom) continue;
      for (size_t j = 0; j < pedestrians_.size(); ++j) {
        const auto& p = pedestrians_[j];
        if (!p.have_pose) continue;
        const double d = std::hypot(r.x - p.x, r.y - p.y);
        if (d < global_min) {
          global_min = d;
          global_min_robot = r.name;
          global_min_actor = p.name;
        }
        const bool warn = d < collision_diag_warn_dist_;
        const bool bg = background_tick && d < collision_diag_bg_dist_;
        if (!warn && !bg) continue;
        // ORCA-internal pedestrian state.
        const float ped_max_speed =
            sim_ ? sim_->getAgentMaxSpeed(p.rvo_id) : 0.0f;
        // Stale := no pose update within pedestrian_stale_sec_.
        const rclcpp::Time tn = now();
        const bool stale = !p.have_pose ||
            (tn - p.last_pose_stamp).seconds() > pedestrian_stale_sec_;

        // Vector from robot to actor (target direction).
        const double rx_to_a = p.x - r.x;
        const double ry_to_a = p.y - r.y;
        const double da = std::hypot(rx_to_a, ry_to_a);
        // pref vector (geometric "what follower wants").
        double pref_vx = r.pref_vx, pref_vy = r.pref_vy;
        // For leader pref_vx/vy aren't tracked the same way; use 0 fallback.
        // (Leader pref is set in set_leader_pref but not mirrored to RobotState.)
        // Angle between pref and (actor-robot). 0 = pref directly at actor.
        auto angle_deg = [](double ax, double ay, double bx, double by) {
          const double na = std::hypot(ax, ay);
          const double nb = std::hypot(bx, by);
          if (na < 1e-6 || nb < 1e-6) return -1.0;  // sentinel: undefined
          double c = (ax * bx + ay * by) / (na * nb);
          c = std::clamp(c, -1.0, 1.0);
          return std::acos(c) * 180.0 / M_PI;
        };
        const double ang_pref =
            angle_deg(pref_vx, pref_vy, rx_to_a, ry_to_a);
        // Synthesize cmd world-frame direction: diff-drive at this instant
        // moves along (cos(yaw), sin(yaw)) scaled by linear.x. We use that
        // as the cmd "intent vector", scale by vx so a reverse cmd correctly
        // yields ~180deg.
        const double cmd_dx = std::cos(r.yaw) * r.last_cmd_vx;
        const double cmd_dy = std::sin(r.yaw) * r.last_cmd_vx;
        const double ang_cmd =
            angle_deg(cmd_dx, cmd_dy, rx_to_a, ry_to_a);

        // Distinguish severities. < robot_radius+ped_radius == physical
        // contact already, log as ERROR.
        const double contact_dist = robot_radius_ + pedestrian_radius_;
        const char* sev = (d < contact_dist)        ? "CONTACT"
                          : (d < collision_diag_warn_dist_) ? "NEAR_MISS"
                          : "BG";
        // Use INFO for background, WARN/ERROR otherwise. Single-line dump.
        const auto severity_log = [&](const char* fmt, auto&&... args) {
          if (d < contact_dist) {
            RCLCPP_ERROR(get_logger(), fmt,
                         std::forward<decltype(args)>(args)...);
          } else if (warn) {
            RCLCPP_WARN(get_logger(), fmt,
                        std::forward<decltype(args)>(args)...);
          } else {
            RCLCPP_INFO(get_logger(), fmt,
                        std::forward<decltype(args)>(args)...);
          }
        };
        severity_log(
            "[orca_diag] sev=%s robot=%s actor=%s dist=%.3f "
            "ROBOT pos=(%.2f,%.2f) yaw=%.2f cmd=(%.2f,%.2f) pref=(%.2f,%.2f) "
            "clamp=%s in_rejoin=%d tgt=(%.2f,%.2f) "
            "ACTOR pos=(%.2f,%.2f) vel=(%.2f,%.2f) rvo_max_speed=%.2f stale=%d "
            "actor_dist=%.3f angle_pref_to_actor=%.1f angle_cmd_to_actor=%.1f",
            sev, r.name.c_str(), p.name.c_str(), d,
            r.x, r.y, r.yaw, r.last_cmd_vx, r.last_cmd_wz,
            pref_vx, pref_vy,
            to_str(r.last_clamp_mode), r.in_rejoin ? 1 : 0,
            r.target_slot_wx, r.target_slot_wy,
            p.x, p.y, p.vx, p.vy,
            static_cast<double>(ped_max_speed), stale ? 1 : 0,
            da, ang_pref, ang_cmd);
      }
    }

    // Per-tick global min-dist summary. Emits once per background tick when
    // every pair is outside bg_dist (so per-pair lines didn't fire). Lets
    // us see "ORCA is fine, closest actor is 2.3m away" instead of silence.
    if (background_tick &&
        std::isfinite(global_min) &&
        global_min >= collision_diag_bg_dist_) {
      RCLCPP_INFO(get_logger(),
                  "[orca_diag] sev=BG_MIN min_pair=%s/%s dist=%.3f",
                  global_min_robot.c_str(), global_min_actor.c_str(),
                  global_min);
    }
  }

  // If the leader hasn't moved meaningfully in stuck_time_window_sec while
  // navigating, re-publish the last goal so Nav2 BT recomputes the path
  // against the current costmap (which has scan-derived obstacles, including
  // pedestrians the original plan didn't see).
  void check_stuck_and_maybe_replan(const RobotState& leader) {
    if (!enable_stuck_replan_) return;
    if (!have_last_goal_msg_) return;
    // Only meaningful while we're actively navigating.
    if (leader_locked_ || leader_align_active_) {
      stuck_anchor_x_ = std::numeric_limits<double>::quiet_NaN();
      return;
    }
    if (!have_goal_) return;
    const double dist_to_goal =
        std::hypot(*goal_x_ - leader.x, *goal_y_ - leader.y);
    if (dist_to_goal < stuck_min_dist_to_goal_) return;

    const rclcpp::Time tn = now();
    if (std::isnan(stuck_anchor_x_)) {
      stuck_anchor_x_ = leader.x;
      stuck_anchor_y_ = leader.y;
      stuck_anchor_time_ = tn;
      return;
    }
    const double moved =
        std::hypot(leader.x - stuck_anchor_x_, leader.y - stuck_anchor_y_);
    if (moved > stuck_distance_threshold_) {
      // Real progress: reset anchor.
      stuck_anchor_x_ = leader.x;
      stuck_anchor_y_ = leader.y;
      stuck_anchor_time_ = tn;
      return;
    }
    const double stuck_for = (tn - stuck_anchor_time_).seconds();
    if (stuck_for < stuck_time_window_sec_) return;

    const double since_last_replan =
        last_replan_pub_time_.nanoseconds() == 0
            ? 1e9
            : (tn - last_replan_pub_time_).seconds();
    if (since_last_replan < stuck_replan_cooldown_sec_) return;

    RCLCPP_WARN(get_logger(),
                "leader stuck (%.2fs, moved %.3fm, dist_to_goal %.2fm); "
                "re-publishing goal to trigger Nav2 replan",
                stuck_for, moved, dist_to_goal);
    auto msg = last_goal_msg_;
    msg.header.stamp = tn;
    goal_pub_->publish(msg);
    last_replan_pub_time_ = tn;
    // Restart stuck window so we don't immediately re-fire.
    stuck_anchor_time_ = tn;
  }

  bool lookahead_point(double px, double py, double& tx, double& ty) const {
    if (path_points_.size() < 2) {
      if (path_points_.size() == 1) {
        tx = path_points_[0].first;
        ty = path_points_[0].second;
        return true;
      }
      return false;
    }
    size_t best_i = 0;
    double best_d2 = std::numeric_limits<double>::infinity();
    double best_t = 0.0;
    for (size_t i = 0; i + 1 < path_points_.size(); ++i) {
      const double ax = path_points_[i].first, ay = path_points_[i].second;
      const double bx = path_points_[i + 1].first,
                   by = path_points_[i + 1].second;
      const double sx = bx - ax, sy = by - ay;
      const double seg_len2 = sx * sx + sy * sy;
      double t = 0.0;
      if (seg_len2 > 1e-9) {
        t = ((px - ax) * sx + (py - ay) * sy) / seg_len2;
        t = std::clamp(t, 0.0, 1.0);
      }
      const double cx = ax + t * sx, cy = ay + t * sy;
      const double d2 = (cx - px) * (cx - px) + (cy - py) * (cy - py);
      if (d2 < best_d2) {
        best_d2 = d2;
        best_i = i;
        best_t = t;
      }
    }
    double remaining = leader_lookahead_;
    double cx = path_points_[best_i].first +
                best_t * (path_points_[best_i + 1].first -
                          path_points_[best_i].first);
    double cy = path_points_[best_i].second +
                best_t * (path_points_[best_i + 1].second -
                          path_points_[best_i].second);
    for (size_t i = best_i; i + 1 < path_points_.size(); ++i) {
      const double ax = (i == best_i) ? cx : path_points_[i].first;
      const double ay = (i == best_i) ? cy : path_points_[i].second;
      const double bx = path_points_[i + 1].first,
                   by = path_points_[i + 1].second;
      const double seg_len = std::hypot(bx - ax, by - ay);
      if (seg_len >= remaining) {
        const double r = remaining / std::max(1e-9, seg_len);
        tx = ax + r * (bx - ax);
        ty = ay + r * (by - ay);
        return true;
      }
      remaining -= seg_len;
    }
    tx = path_points_.back().first;
    ty = path_points_.back().second;
    return true;
  }

  // World (x,y) -> costmap cell value. Returns -1 if outside the grid (treat
  // unknown as "skip", caller decides). Costmap origin is the bottom-left of
  // cell (0,0) in costmap frame (= map frame for global_costmap).
  int costmap_value_at(const nav_msgs::msg::OccupancyGrid& cm,
                       double x, double y) const {
    const double res = cm.info.resolution;
    if (res <= 0.0) return -1;
    const double ox = cm.info.origin.position.x;
    const double oy = cm.info.origin.position.y;
    const int ix = static_cast<int>(std::floor((x - ox) / res));
    const int iy = static_cast<int>(std::floor((y - oy) / res));
    if (ix < 0 || iy < 0) return -1;
    if (ix >= static_cast<int>(cm.info.width) ||
        iy >= static_cast<int>(cm.info.height)) return -1;
    return cm.data[iy * cm.info.width + ix];
  }

  // Footprint safety: sample a disk of follower_clearance_radius around (x,y)
  // and require all sampled cells to be < threshold (unknown = -1 is treated
  // as free, to avoid never accepting any target before costmap stabilizes).
  // Lethal=100 or inscribed=99 always reject.
  bool is_target_safe(double x, double y) const {
    if (!last_costmap_) return true;  // no costmap yet -> don't clamp
    const auto& cm = *last_costmap_;
    const int thr = follower_obstacle_cost_threshold_;
    const int center = costmap_value_at(cm, x, y);
    if (center >= thr) return false;
    // 8 radial samples + center is enough for a 0.25m disk vs a 0.05m grid.
    const double r = follower_clearance_radius_;
    static const double offs[8][2] = {
        { 1, 0}, { 0, 1}, {-1, 0}, { 0,-1},
        { 0.707, 0.707}, {-0.707, 0.707},
        { 0.707,-0.707}, {-0.707,-0.707}};
    for (const auto& o : offs) {
      const int v = costmap_value_at(cm, x + o[0] * r, y + o[1] * r);
      if (v >= thr) return false;
    }
    return true;
  }

  // Sample N points on the segment (x1,y1) -> (x2,y2) and check each via
  // the footprint test. Endpoint 0 (= current follower) is skipped — the
  // follower is currently there and we can't unblock the past; only the
  // forward path matters. We do include t=1 (target) since some callers
  // pass us a target that wasn't pre-checked.
  bool segment_safe(double x1, double y1, double x2, double y2) const {
    if (!follower_target_segment_check_) return true;
    if (!last_costmap_) return true;
    const int n = std::max(2, follower_segment_samples_);
    for (int i = 1; i <= n; ++i) {
      const double t = static_cast<double>(i) / n;
      const double x = x1 + t * (x2 - x1);
      const double y = y1 + t * (y2 - y1);
      if (!is_target_safe(x, y)) return false;
    }
    return true;
  }

  enum class ClampMode { LATERAL, EXTRA_LAG, UNCLAMPED, STOP, COLUMN_FALLBACK };

  struct ClampResult {
    ClampMode mode{ClampMode::LATERAL};
    double scale{1.0};      // for LATERAL
    double extra_lag{0.0};  // for EXTRA_LAG
    double tx{0.0};
    double ty{0.0};
  };

  // Resolve a safe follower target. Strategy:
  //   1) Try each lateral scale. Pure-trail point (effective lateral ~0,
  //      either because slot_y=0 in column OR scale=0 in the list) is
  //      *trusted* — leader walked there, follower at <= leader radius is
  //      by assumption fine. This restores the trail-safety invariant.
  //   2) If no scale yields a safe (or trusted) target, walk back along the
  //      trail in extra-lag steps; same trust applies once on the trail.
  //   3) If still nothing, return UNCLAMPED (the unclamped trail+lateral
  //      target is handed back; caller decides) or STOP, per fallback param.
  ClampResult clamp_follower_target(double trail_x, double trail_y,
                                    double trail_yaw,
                                    double base_lag, double slot_y,
                                    double fx, double fy) const {
    ClampResult r;
    const bool wants_lateral = std::fabs(slot_y) > 1e-6;
    bool collapsed_to_zero = false;

    // Catch-up override: if the follower is significantly behind its
    // nominal base_lag, the lateral+extra_lag loops will either give a
    // distant unreachable target (lateral at base_lag's V slot) or push
    // even deeper into the past (extra_lag) — both lose ground. Use the
    // trail carrot (anchored on follower's projection, walks forward
    // by lookahead) so pref_vel always points along the trail toward
    // the leader. Triggers for both column and triangle whenever the
    // gap is real, not just when other modes fail.
    if (follower_triangle_degrade_to_column_) {
      double px = 0, py = 0, pyaw = 0, proj_lag = 0;
      if (leader_trail_.project_nearest_with_lag(fx, fy, px, py, pyaw,
                                                  proj_lag) &&
          proj_lag > base_lag + follower_catchup_lag_threshold_) {
        TrailCarrot tc = find_trail_carrot(fx, fy, base_lag);
        if (tc.ok) {
          r.mode = ClampMode::COLUMN_FALLBACK;
          r.tx = tc.tx;
          r.ty = tc.ty;
          return r;
        }
      }
    }

    for (double s : follower_lateral_clamp_scales_) {
      const double effective_lat = slot_y * s;
      double cx = trail_x + (-std::sin(trail_yaw)) * effective_lat;
      double cy = trail_y + (std::cos(trail_yaw)) * effective_lat;
      const bool trust_trail = std::fabs(effective_lat) < 1e-6;

      // Endpoint footprint check (skipped on trust).
      if (!trust_trail && !is_target_safe(cx, cy)) continue;

      // Collapse case: we were asked for lateral but ended up at scale=0.
      // Switch target to the trail node closest to the follower so the
      // approach line is roughly perpendicular to the trail tangent,
      // avoiding the corner-cutting that just sliced through a block.
      if (trust_trail && wants_lateral && follower_trail_project_on_collapse_) {
        double px = 0, py = 0, pyaw = 0;
        if (leader_trail_.project_nearest(fx, fy, px, py, pyaw)) {
          cx = px;
          cy = py;
        }
        collapsed_to_zero = true;
      }

      // Segment-safety check from follower current pose to candidate target.
      if (!segment_safe(fx, fy, cx, cy)) continue;

      r.mode = ClampMode::LATERAL;
      r.scale = s;
      r.tx = cx;
      r.ty = cy;
      return r;
    }

    // Lateral exhausted. Walk back along trail in extra_lag_step
    // increments until either a (trust + segment_safe) point is found or
    // we exceed max_extra_lag. Single-shot was too weak when the leader's
    // detour kept the whole near-trail region inside inflation (T1
    // tb3_1: one step of 0.15 wasn't enough to leave inflation gradient).
    if (follower_extra_lag_step_ > 0.0) {
      double extra = follower_extra_lag_step_;
      while (extra <= follower_max_extra_lag_ + 1e-9) {
        double bx = 0.0, by = 0.0, byaw = 0.0;
        if (leader_trail_.query_lag(base_lag + extra, bx, by, byaw) &&
            is_target_safe(bx, by) &&
            segment_safe(fx, fy, bx, by)) {
          r.mode = ClampMode::EXTRA_LAG;
          r.extra_lag = extra;
          r.tx = bx;
          r.ty = by;
          return r;
        }
        extra += follower_extra_lag_step_;
      }
    }

    // Nothing safe found by lateral scaling or extra_lag.
    //
    // For wants_lateral (triangle/custom) the old behavior was STOP, which
    // caused traverse-time abandonment: follower hit an obstacle area,
    // stopped, leader kept walking, the gap grew unbounded (observed:
    // leader at x=8.28 with followers at x=0.43/1.25 → 7m gap, queue
    // permanently broken).
    //
    // Degrade: pick a forward "carrot" on the trail (project_nearest +
    // lookahead, capped at base_lag). This applies to BOTH column and
    // triangle/custom — column has no other catch-up mechanism, and
    // extra_lag for column actually makes things worse when follower
    // is already behind (extra_lag pushes target *deeper* into the past,
    // which can be behind the follower itself → pref_vel points
    // backward → follower stops moving forward → gap grows). The
    // carrot is computed relative to the follower's actual trail
    // projection, so it's always reachable and forward-pointing.
    //
    // First-hop segment_safe (follower → projection) ensures we don't
    // leap across a block to reach trail; trail-to-trail forward motion
    // is trusted (leader walked the polyline). If even the first hop
    // is unsafe, fall through to STOP (truly geometrically stuck).
    if (follower_triangle_degrade_to_column_) {
      TrailCarrot tc = find_trail_carrot(fx, fy, base_lag);
      if (tc.ok) {
        r.mode = ClampMode::COLUMN_FALLBACK;
        r.tx = tc.tx;
        r.ty = tc.ty;
        return r;
      }
    }
    if (collapsed_to_zero || wants_lateral) {
      r.mode = ClampMode::STOP;
    } else {
      r.mode = (follower_clamp_fallback_ == "stop") ? ClampMode::STOP
                                                     : ClampMode::UNCLAMPED;
    }
    return r;
  }

  struct RejoinResult {
    bool ok{false};
    double tx{0.0};
    double ty{0.0};
    double lag{0.0};
    double scale{0.0};
  };

  // Persistent-collapse recovery (Option 2). The follower has been pinned
  // at scale=0 (or STOP) for too many ticks AND leader is locked or
  // aligning — the trail+lateral target geometry is unreachable from the
  // current pose (e.g. block between follower and V-slot). Walk the trail
  // *toward the leader* (decreasing lag) and at each candidate lag try
  // lateral scales 1.0 -> 0.0. Return the first (lag, scale) whose target
  // + approach segment are safe. Caller treats this as a temporary target;
  // once the follower closes the distance, normal clamp at the original
  // base_lag will succeed at higher scale and the V-fan rebuilds.
  struct TrailCarrot {
    bool ok{false};
    double tx{0.0};
    double ty{0.0};
    double lag{0.0};
    // Diagnostic fields populated on every call (ok or fail). Caller can
    // log them to investigate why a carrot couldn't be issued (T2_long
    // tb3_2 hypothesis: first-hop segment_safe fails because follower
    // is at V offset and block sits between follower and trail).
    enum class Fail {
      OK,                 // no failure
      EMPTY_TRAIL,        // trail has no entries
      FIRST_HOP_UNSAFE,   // segment_safe(follower -> projection) failed
      NO_TARGET_TRAIL,    // trail too short at target_lag (shouldn't happen)
    };
    Fail fail{Fail::OK};
    double proj_lag{0.0};
    double px{0.0};     // projection point
    double py{0.0};
    double hop_dist{0.0};  // follower -> projection distance
  };

  static const char* trail_carrot_fail_str(TrailCarrot::Fail f) {
    switch (f) {
      case TrailCarrot::Fail::OK:               return "ok";
      case TrailCarrot::Fail::EMPTY_TRAIL:      return "empty_trail";
      case TrailCarrot::Fail::FIRST_HOP_UNSAFE: return "first_hop_unsafe";
      case TrailCarrot::Fail::NO_TARGET_TRAIL:  return "no_target_trail";
    }
    return "?";
  }

  // Pick a "carrot" target along the trail for column-fallback degrade.
  // Strategy:
  //   1. Project follower onto trail → (px, py, proj_lag).
  //   2. Check segment_safe(follower, projection). This is the ONLY
  //      "leaving the trail" hop — it's a straight line through possibly
  //      hostile space and must pass cost-based sampling.
  //   3. If the first hop is safe, carrot = trail point at
  //      (proj_lag - lookahead), capped at base_lag (never overshoot V's
  //      nominal position). Trail-to-trail forward motion is *trusted*:
  //      leader walked every point on the trail polyline, so sliding
  //      along it is safe by construction.
  //
  // The earlier design ran segment_safe on (follower → carrot) straight
  // line and stepped lookahead down to 0 when samples failed. Sample
  // points landed on trail-adjacent inflation gradient (leader vehicle-
  // sized footprint passed but sample-point check rejects cost ≥ 70),
  // so lookahead collapsed to 0 → target = follower's own projection →
  // settle deadband → cmd_vel = 0 → permanent freeze (T2_long tb3_2
  // cursor stuck at 5.74). Trusting the trail polyline forward motion
  // resolves it: once follower is on trail, leader's safety attestation
  // covers the entire forward path.
  //
  // Shared between clamp's COLUMN_FALLBACK mode and rejoin's "no
  // candidate" branch.
  TrailCarrot find_trail_carrot(double fx, double fy, double base_lag) const {
    TrailCarrot r;
    double px = 0, py = 0, pyaw = 0, proj_lag = 0;
    if (!leader_trail_.project_nearest_with_lag(fx, fy, px, py, pyaw,
                                                 proj_lag)) {
      r.fail = TrailCarrot::Fail::EMPTY_TRAIL;
      return r;
    }
    r.proj_lag = proj_lag;
    r.px = px;
    r.py = py;
    r.hop_dist = std::hypot(px - fx, py - fy);
    // First hop: follower → projection. Must be segment_safe UNLESS the
    // hop is essentially zero (< settle_radius), in which case the
    // follower is already on the trail and segment_safe would only
    // reject because the projection cell itself is in static inflation
    // (cost ≥ threshold). Trail-trust covers it: leader walked here,
    // and a micro-hop is geometrically equivalent to standing still —
    // can't introduce a collision the follower isn't already in.
    // Diagnostic from T2_long tb3_2: hop_dist=0.01, follower on trail,
    // segment_safe still failed because the sample point is in
    // inflation; carrot couldn't launch; tb3_2 parked forever.
    if (r.hop_dist > follower_settle_radius_) {
      if (!segment_safe(fx, fy, px, py)) {
        r.fail = TrailCarrot::Fail::FIRST_HOP_UNSAFE;
        return r;
      }
    }
    // Forward carrot on trail. Trust trail-to-trail forward motion.
    //
    // If the leader trail doubles back or is pruned near the old tail, one
    // fixed arclength step can map to a point still inside follower_settle_radius.
    // That makes the publish loop output zero even though proj_lag is many
    // meters behind base_lag (observed after column->triangle: tb3_1 stayed at
    // dist=0.07 while cursor≈9.6). Keep walking the target forward until it is
    // outside settle or we reach the nominal base_lag.
    const double step = std::max(follower_column_fallback_lookahead_,
                                 follower_settle_radius_);
    double target_lag = std::max({0.0, base_lag, proj_lag - step});
    double rx = 0, ry = 0, ryaw = 0;
    bool have_target = false;
    for (int tries = 0; tries < 32; ++tries) {
      if (!leader_trail_.query_lag(target_lag, rx, ry, ryaw)) break;
      have_target = true;
      if (std::hypot(rx - fx, ry - fy) >= follower_settle_radius_ * 1.5 ||
          target_lag <= base_lag + 1e-6) {
        break;
      }
      const double next_lag = std::max(base_lag, target_lag - step);
      if (std::fabs(next_lag - target_lag) < 1e-6) break;
      target_lag = next_lag;
    }
    if (!have_target) {
      r.fail = TrailCarrot::Fail::NO_TARGET_TRAIL;
      r.lag = target_lag;
      return r;
    }
    r.ok = true;
    r.tx = rx;
    r.ty = ry;
    r.lag = target_lag;
    return r;
  }

  // Search for a safe (target_safe + segment_safe + outside-settle) rejoin
  // target at or forward of `cursor_lag`. Cursor is maintained externally
  // (in RobotState) so successive calls produce monotone progress; this
  // function just picks the first valid scale at the cursor or, if none
  // works there, walks forward until something is reachable.
  RejoinResult find_rejoin(double cursor_lag, double slot_y,
                           double fx, double fy) const {
    RejoinResult r;
    if (!follower_recovery_enable_) return r;
    if (follower_recovery_lag_step_ <= 0.0) return r;
    double try_lag = std::max(0.0, cursor_lag);
    // Rejoin target must be far enough from follower to escape the
    // settle deadband, otherwise the publish loop forces cmd_vel=0 and
    // the follower never moves (proj_lag stays, same candidate found
    // again next tick -> permanent freeze). Add a small buffer so the
    // diff-drive holonomic conversion gets a real velocity to convert.
    const double min_target_dist = follower_settle_radius_ + 0.06;
    while (try_lag > -1e-9) {
      const double q_lag = std::max(0.0, try_lag);
      double rx = 0.0, ry = 0.0, ryaw = 0.0;
      if (!leader_trail_.query_lag(q_lag, rx, ry, ryaw)) break;
      for (double s : follower_lateral_clamp_scales_) {
        const double el = slot_y * s;
        const double cx = rx + (-std::sin(ryaw)) * el;
        const double cy = ry + (std::cos(ryaw)) * el;
        const bool trust = std::fabs(el) < 1e-6;
        if (!trust && !is_target_safe(cx, cy)) continue;
        if (std::hypot(cx - fx, cy - fy) < min_target_dist) continue;
        if (!segment_safe(fx, fy, cx, cy)) continue;
        r.ok = true;
        r.tx = cx;
        r.ty = cy;
        r.lag = q_lag;
        r.scale = s;
        return r;
      }
      if (q_lag <= 0.0) break;
      try_lag -= follower_recovery_lag_step_;
    }
    return r;
  }

  // Parse "custom:x1,y1;x2,y2;..." into offsets. Returns false on any parse
  // failure or wrong arity. Does NOT mutate any state — caller decides what
  // to do with the parsed arrays.
  bool parse_custom_offsets(const std::string& payload,
                            std::vector<double>& xs,
                            std::vector<double>& ys) const {
    xs.clear();
    ys.clear();
    size_t pos = 0;
    while (pos < payload.size()) {
      size_t semi = payload.find(';', pos);
      std::string entry = payload.substr(
          pos, semi == std::string::npos ? std::string::npos : semi - pos);
      if (!entry.empty()) {
        const size_t comma = entry.find(',');
        if (comma == std::string::npos) return false;
        try {
          xs.push_back(std::stod(entry.substr(0, comma)));
          ys.push_back(std::stod(entry.substr(comma + 1)));
        } catch (const std::exception&) {
          return false;
        }
      }
      if (semi == std::string::npos) break;
      pos = semi + 1;
    }
    return true;
  }

  void handle_set_formation(const std::string& cmd) {
    std::vector<double> xs, ys;
    std::string label;
    if (cmd == "column") {
      xs = {-0.6, -1.2};
      ys = {0.0, 0.0};
      label = "column";
    } else if (cmd == "triangle") {
      xs = {-0.6, -0.6};
      ys = {0.65, -0.65};
      label = "triangle";
    } else if (cmd.rfind("custom:", 0) == 0) {
      if (!parse_custom_offsets(cmd.substr(7), xs, ys)) {
        RCLCPP_WARN(get_logger(),
                    "set_formation: rejected '%s'; expected "
                    "column|triangle|custom:x,y;x,y",
                    cmd.c_str());
        return;
      }
      label = "custom";
    } else {
      RCLCPP_WARN(get_logger(),
                  "set_formation: rejected '%s'; expected "
                  "column|triangle|custom:x,y;x,y",
                  cmd.c_str());
      return;
    }

    std::lock_guard<std::mutex> lk(mu_);
    const size_t expected = robots_.empty() ? 0 : robots_.size() - 1;
    if (xs.size() != expected || ys.size() != expected) {
      RCLCPP_WARN(get_logger(),
                  "set_formation: rejected '%s'; expected %zu (x,y) pairs, got %zu",
                  cmd.c_str(), expected, xs.size());
      return;
    }
    // Trail mode requires lag (x) <= 0 — positive x means "ahead of leader"
    // which has no trail history to query. Reject rather than silently fall
    // back to body-frame, which would cause a discontinuous slot relocation.
    if (use_trail_follower_) {
      for (size_t i = 0; i < xs.size(); ++i) {
        if (xs[i] > 0.0) {
          RCLCPP_WARN(get_logger(),
                      "set_formation: rejected '%s'; trail mode requires x<=0, "
                      "got x[%zu]=%.2f",
                      cmd.c_str(), i, xs[i]);
          return;
        }
      }
    }

    std::string offsets_str;
    for (size_t i = 0; i < xs.size(); ++i) {
      robots_[i + 1].target_slot_x = xs[i];
      robots_[i + 1].target_slot_y = ys[i];
      char buf[48];
      std::snprintf(buf, sizeof(buf), "(%.2f,%.2f)%s", xs[i], ys[i],
                    i + 1 < xs.size() ? "," : "");
      offsets_str += buf;
    }
    RCLCPP_INFO(get_logger(),
                "set_formation: switched to %s target_offsets=[%s] morph_rate=%.2f",
                label.c_str(), offsets_str.c_str(), slot_morph_rate_);
  }

  // Use ORCA output direction so reciprocal avoidance actually steers the
  // diff-drive around neighbors. (Earlier attempt at pref_vel-direction
  // dropped that and let followers physically push the locked leader.)
  // Direction-jitter near LP boundaries is mitigated upstream by the
  // leader_locked_pose snapshot — followers chase a stable slot once the
  // leader is locked, instead of a slot that drifts with the leader getting
  // pushed.
  geometry_msgs::msg::Twist apply_pedestrian_cmd_safety(
      const RobotState& r, geometry_msgs::msg::Twist tw) const {
    if (!pedestrian_cmd_safety_enable_ || pedestrians_.empty()) return tw;

    const double contact_dist = robot_radius_ + pedestrian_radius_;
    const double clearance_dist = contact_dist + pedestrian_safety_clearance_;
    const double heading_x = std::cos(r.yaw);
    const double heading_y = std::sin(r.yaw);

    enum class PedThreat { NONE = 0, BRAKE = 1, HARD_YIELD = 2, ESCAPE = 3 };
    PedThreat threat = PedThreat::NONE;
    double threat_dist = std::numeric_limits<double>::infinity();
    double threat_ttc = std::numeric_limits<double>::infinity();
    double threat_cpa = std::numeric_limits<double>::infinity();
    double threat_away_x = 0.0;
    double threat_away_y = 0.0;
    double best_away_err = 0.0;
    double brake_scale = 1.0;
    const rclcpp::Time tn = now();

    auto maybe_update_threat = [&](PedThreat candidate, double dist,
                                   double ttc, double cpa,
                                   double away_x, double away_y) {
      if (candidate == PedThreat::NONE) return;
      const int cand_rank = static_cast<int>(candidate);
      const int threat_rank = static_cast<int>(threat);
      const bool same_rank = cand_rank == threat_rank;
      const bool better_same =
          same_rank && (ttc < threat_ttc ||
                        (ttc == threat_ttc && cpa < threat_cpa) ||
                        (ttc == threat_ttc && cpa == threat_cpa &&
                         dist < threat_dist));
      if (cand_rank > threat_rank || better_same) {
        threat = candidate;
        threat_dist = dist;
        threat_ttc = ttc;
        threat_cpa = cpa;
        threat_away_x = away_x;
        threat_away_y = away_y;
      }
    };

    for (const auto& p : pedestrians_) {
      if (!p.have_pose) continue;
      const bool fresh_pose =
          (tn - p.last_pose_stamp).seconds() < pedestrian_stale_sec_;
      if (!fresh_pose) continue;

      const double rel_x = p.x - r.x;  // robot -> pedestrian
      const double rel_y = p.y - r.y;
      const double dist = std::hypot(rel_x, rel_y);
      if (dist < 1e-6) continue;
      if (dist > pedestrian_safety_consider_dist_) continue;
      const bool fresh_vel =
          p.have_vel &&
          (tn - p.last_vel_stamp).seconds() < pedestrian_stale_sec_;

      const double away_x = -rel_x / dist;  // pedestrian -> robot
      const double away_y = -rel_y / dist;

      const double robot_vx = heading_x * tw.linear.x;
      const double robot_vy = heading_y * tw.linear.x;
      const double ped_vx = fresh_vel ? p.vx : 0.0;
      const double ped_vy = fresh_vel ? p.vy : 0.0;
      const double sep_vx = ped_vx - robot_vx;
      const double sep_vy = ped_vy - robot_vy;
      const double sep_v2 = sep_vx * sep_vx + sep_vy * sep_vy;
      double ttc = std::numeric_limits<double>::infinity();
      double cpa = dist;
      if (sep_v2 > 1e-8) {
        const double dot = rel_x * sep_vx + rel_y * sep_vy;
        if (dot < 0.0) {
          ttc = -dot / sep_v2;
          const double cpa_x = rel_x + sep_vx * ttc;
          const double cpa_y = rel_y + sep_vy * ttc;
          cpa = std::hypot(cpa_x, cpa_y);
        }
      }

      if (dist < contact_dist + pedestrian_escape_clearance_) {
        maybe_update_threat(PedThreat::ESCAPE, dist, ttc, cpa, away_x, away_y);
      } else if (dist < clearance_dist ||
                 (ttc <= pedestrian_ttc_hard_sec_ &&
                  cpa < contact_dist + pedestrian_safety_clearance_)) {
        maybe_update_threat(PedThreat::HARD_YIELD, dist, ttc, cpa, away_x, away_y);
      } else if (ttc <= pedestrian_ttc_brake_sec_ &&
                 cpa < contact_dist + pedestrian_safety_clearance_) {
        const double denom = std::max(1e-6,
            pedestrian_ttc_brake_sec_ - pedestrian_ttc_hard_sec_);
        const double s = std::clamp(
            (ttc - pedestrian_ttc_hard_sec_) / denom, 0.0, 1.0);
        brake_scale = std::min(brake_scale, s);
        maybe_update_threat(PedThreat::BRAKE, dist, ttc, cpa, away_x, away_y);
      }
    }

    if (std::isfinite(threat_dist)) {
      const double away_yaw = std::atan2(threat_away_y, threat_away_x);
      best_away_err = away_yaw - r.yaw;
      while (best_away_err > M_PI) best_away_err -= 2.0 * M_PI;
      while (best_away_err < -M_PI) best_away_err += 2.0 * M_PI;
    }

    if (threat == PedThreat::ESCAPE && std::isfinite(threat_dist)) {
      geometry_msgs::msg::Twist escape;
      const double along_heading =
          threat_away_x * heading_x + threat_away_y * heading_y;
      if (std::abs(along_heading) > 0.05) {
        const double sign = along_heading >= 0.0 ? 1.0 : -1.0;
        escape.linear.x = sign * std::min(max_v_, pedestrian_escape_speed_);
      } else {
        escape.linear.x = 0.0;
      }
      escape.angular.z = std::clamp(angular_gain_ * best_away_err, -max_w_, max_w_);
      return escape;
    }

    if (threat == PedThreat::HARD_YIELD && std::isfinite(threat_dist)) {
      const double along_heading =
          threat_away_x * heading_x + threat_away_y * heading_y;
      if (along_heading > 0.05) {
        // Do not reverse in the yield band, but once the diff-drive nose has
        // any safe away component, crawl out of the pedestrian's fixed path
        // instead of waiting for the externally driven actor to walk into us.
        tw.linear.x = std::min(tw.linear.x,
                               std::min(max_v_, pedestrian_escape_speed_) *
                                   std::clamp(along_heading, 0.25, 1.0));
      } else {
        tw.linear.x = 0.0;
      }
      tw.angular.z = std::clamp(angular_gain_ * best_away_err, -max_w_, max_w_);
      return tw;
    }

    if (brake_scale < 1.0) {
      tw.linear.x *= brake_scale;
      tw.angular.z *= std::max(0.5, brake_scale);
    }
    return tw;
  }

  geometry_msgs::msg::Twist holonomic_to_diff(double vx, double vy,
                                              double yaw) const {
    geometry_msgs::msg::Twist out;
    const double speed = std::hypot(vx, vy);
    if (speed < min_command_speed_) return out;
    const double desired_yaw = std::atan2(vy, vx);
    double err = desired_yaw - yaw;
    while (err > M_PI) err -= 2.0 * M_PI;
    while (err < -M_PI) err += 2.0 * M_PI;
    out.angular.z = std::clamp(angular_gain_ * err, -max_w_, max_w_);
    if (std::fabs(err) > inplace_turn_rad_) {
      if (std::fabs(err) < M_PI_2 && turning_crawl_min_fraction_ > 0.0) {
        out.linear.x = std::clamp(
            speed * std::max(turning_crawl_min_fraction_, std::cos(err)),
            0.0, max_v_);
      } else {
        out.linear.x = 0.0;
      }
    } else {
      out.linear.x = std::clamp(speed * std::cos(err), 0.0, max_v_);
    }
    return out;
  }

  std::unique_ptr<RVO::RVOSimulator> sim_;
  std::vector<RobotState> robots_;
  std::vector<PedestrianState> pedestrians_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr goal_pub_;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr path_sub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr costmap_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr set_formation_sub_;
  rclcpp::TimerBase::SharedPtr timer_;

  std::mutex mu_;
  std::optional<double> goal_x_;
  std::optional<double> goal_y_;
  std::optional<double> goal_yaw_;
  bool have_goal_{false};
  bool leader_align_active_{false};
  bool leader_locked_{false};
  // Snapshot of leader pose at the moment lock fires. While locked, follower
  // slots are computed from this snapshot instead of leader.x/y/yaw. Without
  // this, any physical push on the locked leader (followers pressing into
  // it) moves the slot, follower chases, push intensifies — self-reinforcing.
  double leader_locked_x_{0.0};
  double leader_locked_y_{0.0};
  double leader_locked_yaw_{0.0};
  LeaderTrail leader_trail_;
  std::vector<std::pair<double, double>> path_points_;
  rclcpp::Time last_path_stamp_;

  double max_v_{0.2};
  double max_w_{1.3};
  double follower_gain_{1.0};
  double leader_goal_tol_{0.2};
  double leader_yaw_tol_{0.10};
  double min_approach_speed_{0.04};
  double min_command_speed_{0.02};
  double follower_settle_radius_{0.08};
  double slot_morph_rate_{0.4};
  double control_dt_{0.05};
  bool enable_follower_costmap_clamp_{true};
  int follower_obstacle_cost_threshold_{60};
  double follower_clearance_radius_{0.25};
  std::vector<double> follower_lateral_clamp_scales_;
  double follower_extra_lag_step_{0.15};
  double follower_max_extra_lag_{0.6};
  std::string follower_clamp_fallback_{"unclamped"};
  bool follower_trail_project_on_collapse_{true};
  bool follower_target_segment_check_{true};
  int follower_segment_samples_{8};
  bool follower_triangle_degrade_to_column_{true};
  double follower_column_fallback_lookahead_{0.30};
  double follower_catchup_lag_threshold_{0.50};
  bool follower_recovery_enable_{true};
  int follower_recovery_collapse_ticks_{40};
  double follower_recovery_lag_step_{0.06};
  int follower_recovery_giveup_ticks_{60};
  nav_msgs::msg::OccupancyGrid::ConstSharedPtr last_costmap_;
  bool use_trail_follower_{true};
  double trail_min_step_{0.05};
  double trail_max_distance_{10.0};
  double pedestrian_stale_sec_{1.0};
  double pedestrian_idle_x_{1000.0};
  double pedestrian_idle_y_{1000.0};
  double robot_radius_{0.20};
  double pedestrian_radius_{0.25};

  // Stuck-replan state.
  bool enable_stuck_replan_{true};
  double stuck_distance_threshold_{0.05};
  double stuck_time_window_sec_{5.0};
  double stuck_replan_cooldown_sec_{10.0};
  double stuck_min_dist_to_goal_{0.15};

  bool collision_diag_enable_{true};
  double collision_diag_warn_dist_{0.75};
  int collision_diag_log_every_tick_{20};
  double collision_diag_bg_dist_{1.20};
  bool pedestrian_cmd_safety_enable_{true};
  double pedestrian_safety_clearance_{0.25};
  double pedestrian_ttc_hard_sec_{0.80};
  double pedestrian_ttc_brake_sec_{1.60};
  double pedestrian_escape_speed_{0.12};
  double pedestrian_escape_clearance_{0.08};
  double pedestrian_safety_consider_dist_{1.80};
  uint64_t diag_tick_count_{0};
  geometry_msgs::msg::PoseStamped last_goal_msg_;
  bool have_last_goal_msg_{false};
  double stuck_anchor_x_{std::numeric_limits<double>::quiet_NaN()};
  double stuck_anchor_y_{0.0};
  rclcpp::Time stuck_anchor_time_;
  rclcpp::Time last_replan_pub_time_;

  double inplace_turn_rad_{0.6};
  double turning_crawl_min_fraction_{0.20};
  double angular_gain_{1.6};
  double leader_lookahead_{0.6};
  double path_stale_sec_{5.0};
  bool path_mode_{false};
  bool allow_goal_fallback_without_path_{false};
};

}  // namespace tt_swarm_orca

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<tt_swarm_orca::OrcaSwarmController>());
  rclcpp::shutdown();
  return 0;
}
