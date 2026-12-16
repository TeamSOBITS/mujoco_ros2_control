/**
 * Copyright (c) 2026, the mujoco_ros2_control authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// MuJoCo world host: runs a world MJCF and spawns / deletes robots in it at run time (simulation_interfaces),
// so a world can be started first and robots added later, as in Gazebo and Isaac Sim.
//
//   ros2 run mujoco_ros2_control mujoco_sim_server --ros-args -p world:=<world.xml> [-p integrator:=implicitfast]
//     [-p command_filter:=0.02]   (s; first-order filter on every entity position target, 0 = none)
//     [-p camera_near:=0.01]      (m; near clipping of every camera, 0 = MuJoCo's 1 % of the model extent)
//       [-p real_time_factor:=1.0]
//
// Services (under the node name): spawn_entity, delete_entity, get_entities, get_entity_state, set_entity_state,
// reset_simulation, set_simulation_state / get_simulation_state (pause, play), get_simulator_features. Publishes
// /clock. Spawned entities are named "<name>/<element>" in the scene. The world's own free bodies (children of the
// world with a free joint) are entities too, by body name; deleting one, or a fixed top-level body (furniture),
// leaves it out of the scene until a reset with SCOPE_SPAWNED. Entity names may start with '/' (ignored).
//
// Joint exchange per entity (SimEntitySystem is the ros2_control side), names without the entity prefix:
//   ~/<entity>/joint_states    sensor_msgs/JointState, every physics step, sim-time stamp
//                              (position, velocity, effort = actuator force on the joint)
//   ~/<entity>/joint_commands  sensor_msgs/JointState: position -> ctrl of the joint's position actuators,
//                              velocity -> its velocity actuators; NaN or a missing array leaves them as they are
// Ground truth per entity at ground_truth_rate Hz (0: off): <ns>/mujoco/ground_truth nav_msgs/Odometry, frame world,
// child = the entity's model frame as in get_entity_state (its root body if there, else base_footprint, merged into
// it), twist in the child frame (zero for a fixed or mocap root).
//
// Cameras of spawned entities are rendered by mujoco_ros2_control_plugins/CameraPlugin at camera_rate Hz (0: off):
// <ns>/<cam>/color/image_raw, <ns>/<cam>/color/camera_info, <ns>/<cam>/depth/image_float with frame
// <cam>_optical_frame, ns = SpawnEntity entity_namespace (default /<name>). Override per camera before spawning with
// the parameters mujoco_plugins.cameras.<entity>/<cam>.{frame_name,image_topic,info_topic,depth_topic,policy}.
// World cameras stay off unless their policy is set. The renderer restarts with every rebuild (a short gap).
// Lidars (MJCF mujoco.plugin.lidar sensors) of spawned entities are published by
// mujoco_ros2_control_plugins/Mujoco3dLidarPlugin: <ns>/<sensor>/scan (2-D) or /points (3-D), frame = the sensor's
// site; override before spawning with mujoco_plugins.lidars.<entity>/<sensor>.{frame_name,topic}.
//
// Pose drive of an entity's root body, set before spawning with mujoco_plugins.pose_drives.<entity>.<key> (strings):
//   topic       geometry_msgs/PoseStamped target of the root body (relative: under the entity namespace); unset = none
//   frame_pose  "x y z qw qx qy qz", the world pose of the targets' frame when their frame_id is not world / empty
//   frequency   [Hz] and damping (ratio) of the mass-normalized PD (defaults 10, 1)
//   max_force   [N] and max_torque [N m]: clamp of the PD wrench (defaults 50, 5); gravity is compensated on top
//   tf          true (default): <tf_frame> -> <root body> on /tf at ground_truth_rate
//   tf_frame    parent frame of that transform (default world; another frame is the one at frame_pose)
// A free root gets the clamped wrench (xfrc_applied) every physics step, a mocap root is put at the target; with no
// target yet, or after a set_entity_state / reset, the root holds where it is.

#include <malloc.h>

#include <array>
#include <atomic>
#include <cmath>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <pluginlib/class_loader.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <simulation_interfaces/msg/simulator_features.hpp>
#include <simulation_interfaces/srv/delete_entity.hpp>
#include <simulation_interfaces/srv/get_entities.hpp>
#include <simulation_interfaces/srv/get_entity_state.hpp>
#include <simulation_interfaces/srv/get_simulator_features.hpp>
#include <simulation_interfaces/srv/get_simulation_state.hpp>
#include <simulation_interfaces/srv/set_simulation_state.hpp>
#include <simulation_interfaces/srv/reset_simulation.hpp>
#include <simulation_interfaces/srv/set_entity_state.hpp>
#include <simulation_interfaces/srv/spawn_entity.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include "mujoco_ros2_control/scene_builder.hpp"
#include "mujoco_ros2_control_plugins/mujoco_ros2_control_plugins_base.hpp"

namespace mujoco_ros2_control
{

namespace si = simulation_interfaces;
using si::msg::Result;

class MujocoSimServer : public rclcpp::Node
{
public:
  explicit MujocoSimServer(const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
    : rclcpp::Node("mujoco_sim_server", options)
  {
    world_ = declare_parameter<std::string>("world", "");
    options_.integrator = declare_parameter<std::string>("integrator", "");
    options_.command_filter = declare_parameter<double>("command_filter", 0.0);
    options_.camera_near = declare_parameter<double>("camera_near", 0.01);
    real_time_factor_ = declare_parameter<double>("real_time_factor", 1.0);
    camera_rate_ = declare_parameter<double>("camera_rate", 30.0);
    ground_truth_rate_ = declare_parameter<double>("ground_truth_rate", 100.0);
    if (world_.empty())
    {
      throw std::runtime_error("parameter 'world' (MJCF path) is required");
    }
    load_mujoco_plugin_libraries();  // before any MJCF that uses a plugin is parsed
    std::string error;
    world_spec_ = parse_mjcf(world_, "", error);
    model_ = world_spec_ ? build_scene(world_spec_, {}, options_, error) : nullptr;
    if (!model_)
    {
      throw std::runtime_error(error);
    }
    data_ = carry_state(nullptr, nullptr, model_);
    RCLCPP_INFO(get_logger(), "World '%s' loaded: %d bodies, timestep %.4f s", world_.c_str(),
                static_cast<int>(model_->nbody), model_->opt.timestep);

    clock_pub_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::ClockQoS());
    tf_pub_ = create_publisher<tf2_msgs::msg::TFMessage>("/tf", rclcpp::QoS(100));
    services_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    using namespace std::placeholders;
    spawn_srv_ = create_service<si::srv::SpawnEntity>("~/spawn_entity", std::bind(&MujocoSimServer::spawn, this, _1, _2),
                                                     rclcpp::ServicesQoS(), services_);
    delete_srv_ = create_service<si::srv::DeleteEntity>(
        "~/delete_entity", std::bind(&MujocoSimServer::remove, this, _1, _2), rclcpp::ServicesQoS(), services_);
    entities_srv_ = create_service<si::srv::GetEntities>(
        "~/get_entities", std::bind(&MujocoSimServer::get_entities, this, _1, _2), rclcpp::ServicesQoS(), services_);
    state_srv_ = create_service<si::srv::GetEntityState>(
        "~/get_entity_state", std::bind(&MujocoSimServer::get_entity_state, this, _1, _2), rclcpp::ServicesQoS(),
        services_);
    set_state_srv_ = create_service<si::srv::SetEntityState>(
        "~/set_entity_state", std::bind(&MujocoSimServer::set_entity_state, this, _1, _2), rclcpp::ServicesQoS(),
        services_);
    reset_srv_ = create_service<si::srv::ResetSimulation>(
        "~/reset_simulation", std::bind(&MujocoSimServer::reset_simulation, this, _1, _2), rclcpp::ServicesQoS(),
        services_);
    sim_state_srv_ = create_service<si::srv::SetSimulationState>(
        "~/set_simulation_state", std::bind(&MujocoSimServer::set_simulation_state, this, _1, _2),
        rclcpp::ServicesQoS(), services_);
    get_sim_state_srv_ = create_service<si::srv::GetSimulationState>(
        "~/get_simulation_state", std::bind(&MujocoSimServer::get_simulation_state, this, _1, _2),
        rclcpp::ServicesQoS(), services_);
    features_srv_ = create_service<si::srv::GetSimulatorFeatures>(
        "~/get_simulator_features", std::bind(&MujocoSimServer::get_features, this, _1, _2), rclcpp::ServicesQoS(),
        services_);
    plugin_loader_ = std::make_unique<PluginLoader>("mujoco_ros2_control_plugins",
                                                    "mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase");
    lidar_node_ = create_sub_node("lidars");
    if (camera_rate_ > 0.0)
    {
      camera_node_ = create_sub_node("cameras");
      set_parameter(rclcpp::Parameter("mujoco_plugins.cameras.camera_publish_rate", camera_rate_));
    }
    physics_ = std::thread(&MujocoSimServer::physics_loop, this);
  }

  ~MujocoSimServer() override
  {
    stop_ = true;
    if (physics_.joinable())
    {
      physics_.join();
    }
    for (auto* plugin : { &camera_, &lidar_ })
    {
      if (*plugin)
      {
        (*plugin)->cleanup();
        plugin->reset();
      }
    }
    mj_deleteData(data_);
    mj_deleteModel(model_);
  }

private:
  struct Entity
  {
    SceneEntity scene;
    std::string ns;
    std::array<double, 3> spawn_pos{ { 0.0, 0.0, 0.0 } };  // scene pose at spawn, restored by a state reset
    std::array<double, 4> spawn_quat{ { 1.0, 0.0, 0.0, 0.0 } };
    // Root body in the model frame: the entity pose (spawn, get / set state) is the model frame's
    std::array<double, 3> root_pos{ { 0.0, 0.0, 0.0 } };
    std::array<double, 4> root_quat{ { 1.0, 0.0, 0.0, 0.0 } };
  };

  // Pose drive of an entity's root body (header comment); the target is kept in the world frame
  struct PoseDrive
  {
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr sub;
    std::array<double, 3> frame_pos{ { 0.0, 0.0, 0.0 } };
    std::array<double, 4> frame_quat{ { 1.0, 0.0, 0.0, 0.0 } };
    double frequency{ 10.0 }, damping{ 1.0 }, max_force{ 50.0 }, max_torque{ 5.0 };
    bool tf{ true };
    std::string tf_frame{ "world" };
    bool has_target{ false };
    std::array<double, 3> pos{ { 0.0, 0.0, 0.0 } };
    std::array<double, 4> quat{ { 1.0, 0.0, 0.0, 0.0 } };
    std::string child;  // root body name without the entity prefix
  };

  // Joint exchange of one entity; joints are re-resolved on every rebuild
  struct EntityIo
  {
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr state_pub;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr command_sub;
    std::vector<EntityJoint> joints;
    std::map<std::string, size_t> by_name;
    sensor_msgs::msg::JointState msg;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub;
    int root{ -1 };     // root body
    int root_dof{ -1 };  // its free joint's first dof, -1 if fixed
    std::array<double, 3> root_pos{ { 0.0, 0.0, 0.0 } };  // root body in the model frame (Entity::root_pos)
    std::array<double, 4> root_quat{ { 1.0, 0.0, 0.0, 0.0 } };
    double next_odom{ 0.0 };
    nav_msgs::msg::Odometry odom;
    std::unique_ptr<PoseDrive> drive;
  };

  // Steps in real time (times real_time_factor); publishes /clock after each step
  void physics_loop()
  {
    using clock = std::chrono::steady_clock;
    reset_pacing_ = true;
    clock::time_point wall_ref;
    double sim_ref = 0.0;
    while (!stop_ && rclcpp::ok())
    {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto now = clock::now();
        if (paused_)
        {
          reset_pacing_ = true;  // playing again starts its real-time reference anew
        }
        else if (reset_pacing_)
        {
          wall_ref = now;
          sim_ref = data_->time;
          reset_pacing_ = false;
        }
        const double target = sim_ref + std::chrono::duration<double>(now - wall_ref).count() * real_time_factor_;
        // More than 0.1 s behind (a slow step, a debugger): drop the backlog instead of racing to catch up
        if (target - data_->time > 0.1)
        {
          wall_ref = now;
          sim_ref = data_->time;
        }
        int steps = 0;
        while (!paused_ && data_->time < target && steps < 50)
        {
          apply_pose_drives();
          mj_step(model_, data_);
          ++steps;
          publish_clock();
          publish_joint_states();
          publish_ground_truth();
          if (camera_)
          {
            camera_->update_write(model_, data_);
          }
          if (lidar_)
          {
            lidar_->update_write(model_, data_);
          }
        }
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }

  void publish_clock()
  {
    rosgraph_msgs::msg::Clock msg;
    msg.clock = rclcpp::Time(static_cast<int64_t>(data_->time * 1e9), RCL_ROS_TIME);
    clock_pub_->publish(msg);
  }

  // Clamped PD wrench (free root) or the target pose (mocap root) of every pose drive; call before mj_step
  void apply_pose_drives()
  {
    for (auto& [name, io] : io_)
    {
      if (!io.drive || io.root < 0)
      {
        continue;
      }
      auto& d = *io.drive;
      const int b = io.root;
      if (!d.has_target)
      {
        mju_copy3(d.pos.data(), data_->xpos + 3 * b);
        mju_copy4(d.quat.data(), data_->xquat + 4 * b);
        d.has_target = true;
      }
      if (const int mocap = model_->body_mocapid[b]; mocap >= 0)
      {
        mju_copy3(data_->mocap_pos + 3 * mocap, d.pos.data());
        mju_copy4(data_->mocap_quat + 4 * mocap, d.quat.data());
        continue;
      }
      if (io.root_dof < 0)
      {
        continue;
      }
      const int dof = io.root_dof;
      const double w = 2.0 * mjPI * d.frequency, kp = w * w, kd = 2.0 * d.damping * w;
      const double mass = model_->body_subtreemass[b];
      // composite inertia of the subtree (the hand with its fingers) about its centre of mass, world axes, last step
      const mjtNum* crb = data_->crb + 10 * b;
      mjtNum force[3], err_local[3], err[3], spin[3], torque[3];
      for (int i = 0; i < 3; i++)
      {
        force[i] = mass * (kp * (d.pos[i] - data_->xpos[3 * b + i]) - kd * data_->qvel[dof + i]);
      }
      // rotation error and angular velocity in the world frame: quat(target) = quat(body) * exp(err_local)
      mju_subQuat(err_local, d.quat.data(), data_->xquat + 4 * b);
      mju_rotVecQuat(err, err_local, data_->xquat + 4 * b);
      mju_mulMatVec3(spin, data_->xmat + 9 * b, data_->qvel + dof + 3);
      for (int i = 0; i < 3; i++)
      {
        const double inertia = crb[i] > 0.0 ? crb[i] : 1e-4;
        torque[i] = inertia * (kp * err[i] - kd * spin[i]);
      }
      for (auto [v, limit] : { std::pair<mjtNum*, double>{ force, d.max_force }, { torque, d.max_torque } })
      {
        const double n = mju_norm3(v);
        if (n > limit && n > 0.0)
        {
          mju_scl3(v, v, limit / n);
        }
      }
      // gravity of the subtree, applied at the root's centre of mass: its moment about the subtree's
      mjtNum weight[3], arm[3], moment[3];
      mju_scl3(weight, model_->opt.gravity, -mass);
      mju_sub3(arm, data_->subtree_com + 3 * b, data_->xipos + 3 * b);
      mju_cross(moment, arm, weight);
      mjtNum* f = data_->xfrc_applied + 6 * b;
      mju_add3(f, force, weight);
      mju_add3(f + 3, torque, moment);
    }
  }

  // A teleported / reset entity's drive holds the new pose until the next target (mutex_ held)
  void hold_pose_drive(const std::string& entity)
  {
    const auto io = io_.find(entity);
    if (io != io_.end() && io->second.drive)
    {
      io->second.drive->has_target = false;
    }
  }

  void on_pose_target(const std::string& entity, const geometry_msgs::msg::PoseStamped& msg)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto io = io_.find(entity);
    if (io == io_.end() || !io->second.drive)
    {
      return;
    }
    auto& d = *io->second.drive;
    const auto& o = msg.pose.orientation;
    const double qn = std::sqrt(o.w * o.w + o.x * o.x + o.y * o.y + o.z * o.z);
    if (qn < 1e-9 || !std::isfinite(qn) || !std::isfinite(msg.pose.position.x) ||
        !std::isfinite(msg.pose.position.y) || !std::isfinite(msg.pose.position.z))
    {
      return;
    }
    const mjtNum pos[3] = { msg.pose.position.x, msg.pose.position.y, msg.pose.position.z };
    const mjtNum quat[4] = { o.w / qn, o.x / qn, o.y / qn, o.z / qn };
    const auto& frame = msg.header.frame_id;
    if (frame.empty() || frame == "world")
    {
      mju_copy3(d.pos.data(), pos);
      mju_copy4(d.quat.data(), quat);
    }
    else
    {
      mjtNum rotated[3];
      mju_rotVecQuat(rotated, pos, d.frame_quat.data());
      mju_add3(d.pos.data(), rotated, d.frame_pos.data());
      mju_mulQuat(d.quat.data(), d.frame_quat.data(), quat);
    }
    d.has_target = true;
  }

  // The pose drive of a newly spawned entity from its mujoco_plugins.pose_drives.<entity>.* parameters, or null
  std::unique_ptr<PoseDrive> make_pose_drive(const Entity& e)
  {
    const std::string p = "mujoco_plugins.pose_drives." + e.scene.name + ".";
    const auto text = [&](const std::string& key, const std::string& fallback) {
      if (!has_parameter(p + key))
      {
        return fallback;
      }
      const auto v = get_parameter(p + key);
      switch (v.get_type())
      {
        case rclcpp::ParameterType::PARAMETER_STRING:
          return v.as_string();
        case rclcpp::ParameterType::PARAMETER_BOOL:
          return std::string(v.as_bool() ? "true" : "false");
        default:
          return v.value_to_string();
      }
    };
    const std::string topic = text("topic", "");
    if (topic.empty())
    {
      return nullptr;
    }
    auto d = std::make_unique<PoseDrive>();
    d->frequency = std::stod(text("frequency", "10"));
    d->damping = std::stod(text("damping", "1"));
    d->max_force = std::stod(text("max_force", "50"));
    d->max_torque = std::stod(text("max_torque", "5"));
    d->tf = text("tf", "true") == "true";
    d->tf_frame = text("tf_frame", "world");
    const std::string frame = text("frame_pose", "");
    if (!frame.empty())
    {
      std::istringstream in(frame);
      std::array<double, 7> v{};
      for (auto& x : v)
      {
        if (!(in >> x))
        {
          throw std::runtime_error(p + "frame_pose must be 'x y z qw qx qy qz'");
        }
      }
      d->frame_pos = { { v[0], v[1], v[2] } };
      mjtNum q[4] = { v[3], v[4], v[5], v[6] };
      mju_normalize4(q);
      d->frame_quat = { { q[0], q[1], q[2], q[3] } };
    }
    const std::string resolved = topic[0] == '/' ? topic : (e.ns == "/" ? "" : e.ns) + "/" + topic;
    const std::string name = e.scene.name;
    d->sub = create_subscription<geometry_msgs::msg::PoseStamped>(
        resolved, rclcpp::SensorDataQoS(),
        [this, name](const geometry_msgs::msg::PoseStamped& msg) { on_pose_target(name, msg); });
    RCLCPP_INFO(get_logger(), "Pose drive of '%s' on %s (%.1f Hz, %.0f N, %.1f N m)", name.c_str(), resolved.c_str(),
                d->frequency, d->max_force, d->max_torque);
    return d;
  }

  void publish_ground_truth()
  {
    if (ground_truth_rate_ <= 0.0)
    {
      return;
    }
    const auto stamp = rclcpp::Time(static_cast<int64_t>(data_->time * 1e9), RCL_ROS_TIME);
    if (data_->time >= next_tf_)
    {
      next_tf_ = data_->time + 1.0 / ground_truth_rate_;
      tf2_msgs::msg::TFMessage tf;
      for (auto& [name, io] : io_)
      {
        if (!io.drive || !io.drive->tf || io.root < 0)
        {
          continue;
        }
        geometry_msgs::msg::TransformStamped t;
        t.header.stamp = stamp;
        t.header.frame_id = io.drive->tf_frame;
        t.child_frame_id = io.drive->child;
        mjtNum x[3], q[4];
        mju_copy3(x, data_->xpos + 3 * io.root);
        mju_copy4(q, data_->xquat + 4 * io.root);
        if (io.drive->tf_frame != "world")  // the root in the frame at frame_pose
        {
          const auto& d = *io.drive;
          mjtNum inv[4], rel[3];
          mju_negQuat(inv, d.frame_quat.data());
          mju_sub3(rel, x, d.frame_pos.data());
          mju_rotVecQuat(x, rel, inv);
          mjtNum world_q[4];
          mju_copy4(world_q, q);
          mju_mulQuat(q, inv, world_q);
        }
        t.transform.translation.x = x[0];
        t.transform.translation.y = x[1];
        t.transform.translation.z = x[2];
        t.transform.rotation.w = q[0];
        t.transform.rotation.x = q[1];
        t.transform.rotation.y = q[2];
        t.transform.rotation.z = q[3];
        tf.transforms.push_back(t);
      }
      if (!tf.transforms.empty())
      {
        tf_pub_->publish(tf);
      }
    }
    for (auto& [name, io] : io_)
    {
      if (!io.odom_pub || io.root < 0 || data_->time < io.next_odom)
      {
        continue;
      }
      io.next_odom = data_->time + 1.0 / ground_truth_rate_;
      auto& o = io.odom;
      o.header.stamp = stamp;
      // the model frame's pose; its velocity from the root body's (a rigid offset)
      mjtNum p[3], q[4], frame_mat[9], w[3] = { 0.0, 0.0, 0.0 }, v[3] = { 0.0, 0.0, 0.0 }, arm[3], spin[3];
      body_to_frame(io.root_pos.data(), io.root_quat.data(), data_->xpos + 3 * io.root, data_->xquat + 4 * io.root, p,
                    q);
      o.pose.pose.position.x = p[0];
      o.pose.pose.position.y = p[1];
      o.pose.pose.position.z = p[2];
      o.pose.pose.orientation.w = q[0];
      o.pose.pose.orientation.x = q[1];
      o.pose.pose.orientation.y = q[2];
      o.pose.pose.orientation.z = q[3];
      double linear[3] = { 0.0, 0.0, 0.0 };
      double angular[3] = { 0.0, 0.0, 0.0 };
      if (io.root_dof >= 0)
      {
        // Free joint: linear velocity of the body origin in the world frame, angular in the body frame
        mju_mulMatVec3(w, data_->xmat + 9 * io.root, data_->qvel + io.root_dof + 3);
        mju_sub3(arm, p, data_->xpos + 3 * io.root);
        mju_cross(spin, w, arm);
        mju_add3(v, data_->qvel + io.root_dof, spin);
        mju_quat2Mat(frame_mat, q);
        mju_mulMatTVec3(linear, frame_mat, v);
        mju_mulMatTVec3(angular, frame_mat, w);
      }
      o.twist.twist.linear.x = linear[0];
      o.twist.twist.linear.y = linear[1];
      o.twist.twist.linear.z = linear[2];
      o.twist.twist.angular.x = angular[0];
      o.twist.twist.angular.y = angular[1];
      o.twist.twist.angular.z = angular[2];
      io.odom_pub->publish(o);
    }
  }

  void publish_joint_states()
  {
    const auto stamp = rclcpp::Time(static_cast<int64_t>(data_->time * 1e9), RCL_ROS_TIME);
    for (auto& [name, io] : io_)
    {
      auto& msg = io.msg;
      msg.header.stamp = stamp;
      for (size_t i = 0; i < io.joints.size(); i++)
      {
        msg.position[i] = data_->qpos[io.joints[i].qposadr];
        msg.velocity[i] = data_->qvel[io.joints[i].dofadr];
        msg.effort[i] = data_->qfrc_actuator[io.joints[i].dofadr];
      }
      io.state_pub->publish(msg);
    }
  }

  void on_command(const std::string& entity, const sensor_msgs::msg::JointState& msg)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto io = io_.find(entity);
    if (io == io_.end())
    {
      return;
    }
    // NaN (or a missing array) leaves that kind of actuator alone
    for (size_t i = 0; i < msg.name.size(); i++)
    {
      const auto j = io->second.by_name.find(msg.name[i]);
      if (j == io->second.by_name.end())
      {
        continue;
      }
      const auto& joint = io->second.joints[j->second];
      if (i < msg.position.size() && !std::isnan(msg.position[i]))
      {
        for (const int a : joint.position_actuators)
        {
          data_->ctrl[a] = msg.position[i];
        }
      }
      if (i < msg.velocity.size() && !std::isnan(msg.velocity[i]))
      {
        for (const int a : joint.velocity_actuators)
        {
          data_->ctrl[a] = msg.velocity[i];
        }
      }
    }
  }

  // Parameter defaults for the cameras of the current model (call with mutex_ held); values set before stay
  void declare_camera_defaults()
  {
    const std::string prefix = "mujoco_plugins.cameras.";
    const auto set_default = [this](const std::string& name, const std::string& value) {
      if (!has_parameter(name))
      {
        set_parameter(rclcpp::Parameter(name, value));
      }
    };
    for (int c = 0; c < model_->ncam; c++)
    {
      const std::string cam = mj_id2name(model_, mjOBJ_CAMERA, c) ? mj_id2name(model_, mjOBJ_CAMERA, c) : "";
      const auto slash = cam.find('/');
      const Entity* entity = owner(cam);
      const std::string p = prefix + cam + ".";
      if (!entity)
      {
        set_default(p + "policy", "disabled");  // a world camera
        continue;
      }
      const std::string local = cam.substr(slash + 1);
      const std::string base = (entity->ns == "/" ? "" : entity->ns) + "/" + local;
      set_default(p + "policy", "streaming");
      set_default(p + "frame_name", local + "_optical_frame");
      set_default(p + "image_topic", base + "/color/image_raw");
      set_default(p + "info_topic", base + "/color/camera_info");
      set_default(p + "depth_topic", base + "/depth/image_float");
    }
  }

  // The spawned entity a scene element "<entity>/<local>" belongs to (nullptr: the world's own)
  const Entity* owner(const std::string& element) const
  {
    const auto slash = element.find('/');
    for (const auto& e : entities_)
    {
      if (slash != std::string::npos && element.substr(0, slash) == e.scene.name)
      {
        return &e;
      }
    }
    return nullptr;
  }

  // The lidar sensors of spawned entities in the current model, with parameter defaults (mutex_ held)
  int declare_lidar_defaults()
  {
    int count = 0;
    for (int i = 0; i < model_->nsensor; i++)
    {
      const mjpPlugin* plugin = model_->sensor_type[i] == mjSENS_PLUGIN ?
                                    mjp_getPluginAtSlot(model_->plugin[model_->sensor_plugin[i]]) :
                                    nullptr;
      const char* name = mj_id2name(model_, mjOBJ_SENSOR, i);
      const Entity* entity = name ? owner(name) : nullptr;
      if (!plugin || std::string(plugin->name) != "mujoco.plugin.lidar" || !entity)
      {
        continue;  // the plugin starts only with an entity lidar (it then also takes the world's, with its defaults)
      }
      const std::string local = std::string(name).substr(entity->scene.name.size() + 1);
      const char* site = mj_id2name(model_, mjOBJ_SITE, model_->sensor_objid[i]);
      const char* res = mj_getPluginConfig(model_, model_->sensor_plugin[i], "resolution");
      const bool is_3d = res && std::string(res).find(' ') != std::string::npos &&
                         std::atoi(std::string(res).substr(std::string(res).find(' ') + 1).c_str()) > 1;
      const std::string p = std::string("mujoco_plugins.lidars.") + name + ".";
      const std::string base = (entity->ns == "/" ? "" : entity->ns) + "/" + local;
      if (!has_parameter(p + "frame_name"))
      {
        set_parameter(rclcpp::Parameter(p + "frame_name",
                                        site ? std::string(site).substr(entity->scene.name.size() + 1) : local));
      }
      if (!has_parameter(p + "topic"))
      {
        set_parameter(rclcpp::Parameter(p + "topic", base + (is_3d ? "/points" : "/scan")));
      }
      count++;
    }
    return count;
  }

  // A plugin instance for the current model (nullptr when it fails to start; mutex_ held)
  std::shared_ptr<mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase> start_plugin(
      const std::string& type, const rclcpp::Node::SharedPtr& node)
  {
    try
    {
      auto plugin = plugin_loader_->createSharedInstance(type);
      if (plugin->init(node, model_, data_))
      {
        return plugin;
      }
      RCLCPP_ERROR(get_logger(), "%s failed to start", type.c_str());
    }
    catch (const std::exception& e)
    {
      RCLCPP_ERROR(get_logger(), "%s: %s", type.c_str(), e.what());
    }
    return nullptr;
  }

  // Sensor plugins (cameras, lidars) for the current model; the previous ones are returned for cleanup outside the
  // lock (mutex_ held)
  std::vector<std::shared_ptr<mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase>> restart_sensors()
  {
    std::vector<std::shared_ptr<mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase>> old;
    old.push_back(std::move(camera_));
    old.push_back(std::move(lidar_));
    camera_.reset();
    lidar_.reset();
    if (camera_node_)
    {
      declare_camera_defaults();
      camera_ = start_plugin("mujoco_ros2_control_plugins/CameraPlugin", camera_node_);
    }
    if (declare_lidar_defaults() > 0)
    {
      lidar_ = start_plugin("mujoco_ros2_control_plugins/Mujoco3dLidarPlugin", lidar_node_);
    }
    return old;
  }

  // Match io_ to entities_ and re-resolve joint addresses in the current model (call with mutex_ held)
  void update_io()
  {
    for (auto it = io_.begin(); it != io_.end();)
    {
      it = exists(it->first) ? std::next(it) : io_.erase(it);
    }
    for (const auto& e : entities_)
    {
      const auto& name = e.scene.name;
      auto [it, created] = io_.try_emplace(name);
      auto& io = it->second;
      if (created)
      {
        io.state_pub = create_publisher<sensor_msgs::msg::JointState>("~/" + name + "/joint_states",
                                                                      rclcpp::SensorDataQoS());
        io.command_sub = create_subscription<sensor_msgs::msg::JointState>(
            "~/" + name + "/joint_commands", rclcpp::SensorDataQoS(),
            [this, name](const sensor_msgs::msg::JointState& msg) { on_command(name, msg); });
      }
      io.joints = entity_joints(model_, name);
      io.by_name.clear();
      io.msg.name.clear();
      for (size_t i = 0; i < io.joints.size(); i++)
      {
        io.by_name[io.joints[i].name] = i;
        io.msg.name.push_back(io.joints[i].name);
      }
      io.msg.header.frame_id = name;
      io.root = entity_root_body(model_, name);
      io.root_dof = -1;
      if (io.root >= 0 && has_free_joint(model_, io.root))
      {
        io.root_dof = model_->jnt_dofadr[model_->body_jntadr[io.root]];
      }
      if (created && ground_truth_rate_ > 0.0)
      {
        io.odom_pub = create_publisher<nav_msgs::msg::Odometry>(e.ns + "/mujoco/ground_truth", 10);
      }
      if (created)
      {
        io.drive = make_pose_drive(e);
      }
      if (io.drive && io.root >= 0)
      {
        io.drive->child = std::string(mj_id2name(model_, mjOBJ_BODY, io.root)).substr(entity_prefix(name).size());
      }
      io.root_pos = e.root_pos;
      io.root_quat = e.root_quat;
      io.odom.header.frame_id = "world";
      if (io.root >= 0)
      {
        const bool at_frame = e.root_pos == std::array<double, 3>{ { 0.0, 0.0, 0.0 } } &&
                              e.root_quat == std::array<double, 4>{ { 1.0, 0.0, 0.0, 0.0 } };
        const std::string root = mj_id2name(model_, mjOBJ_BODY, io.root);
        io.odom.child_frame_id = at_frame ? root.substr(entity_prefix(name).size()) : "base_footprint";
      }
      io.msg.position.assign(io.joints.size(), 0.0);
      io.msg.velocity.assign(io.joints.size(), 0.0);
      io.msg.effort.assign(io.joints.size(), 0.0);
    }
  }

  // Swap in a scene with `entities` and without the `removed` world objects, carrying the running state; `spawned`
  // starts from its own keyframe
  bool rebuild(const std::vector<Entity>& entities, const Entity* spawned, const std::set<std::string>& removed,
               std::string& error)
  {
    SceneOptions options = options_;
    options.removed_world_bodies = removed;
    std::vector<SceneEntity> scene;
    for (const auto& e : entities)
    {
      scene.push_back(e.scene);
    }
    const auto t0 = std::chrono::steady_clock::now();
    mjModel* model = build_scene(world_spec_, scene, options, error);  // the slow part, outside the sim lock
    if (!model)
    {
      return false;
    }
    // The old renderer is stopped after the lock is released (it joins its render thread), and only then the old
    // model and data it renders from are freed
    struct Retired
    {
      std::vector<std::shared_ptr<mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase>> sensors;
      mjModel* model{ nullptr };
      mjData* data{ nullptr };
      ~Retired()
      {
        for (auto& sensor : sensors)
        {
          if (sensor)
          {
            sensor->cleanup();
          }
        }
        mj_deleteData(data);
        mj_deleteModel(model);
      }
    } retired;
    std::lock_guard<std::mutex> lock(mutex_);
    mjData* data = carry_state(model_, data_, model);
    if (!data)
    {
      mj_deleteModel(model);
      error = "could not allocate data";
      return false;
    }
    if (spawned && !apply_entity_keyframe(spawned->scene, model, data, error))
    {
      mj_deleteData(data);
      mj_deleteModel(model);
      return false;
    }
    retired.model = model_;
    retired.data = data_;
    model_ = model;
    data_ = data;
    entities_ = entities;
    removed_ = removed;
    update_io();
    retired.sensors = restart_sensors();
    reset_pacing_ = true;
    RCLCPP_INFO(get_logger(), "Scene rebuilt in %.0f ms: %zu entities, nq=%d nu=%d",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                entities.size(), static_cast<int>(model_->nq), static_cast<int>(model_->nu));
    return true;
  }

  // file path, file://path or package://<pkg>/path -> absolute path ("" with error when unresolved)
  static std::string resolve_uri(const std::string& uri, std::string& error)
  {
    if (uri.rfind("file://", 0) == 0)
    {
      return uri.substr(7);
    }
    if (uri.rfind("package://", 0) == 0)
    {
      const auto rest = uri.substr(10);
      const auto slash = rest.find('/');
      try
      {
        return ament_index_cpp::get_package_share_directory(rest.substr(0, slash)) +
               (slash == std::string::npos ? "" : rest.substr(slash));
      }
      catch (const std::exception& e)
      {
        error = e.what();
        return "";
      }
    }
    if (uri.find("://") != std::string::npos)
    {
      error = "unsupported uri scheme: " + uri;
      return "";
    }
    return uri;
  }

  // Entity names as given by clients: a leading '/' (a topic-like name) is ignored
  static std::string bare(const std::string& name)
  {
    return name.rfind('/', 0) == 0 ? name.substr(1) : name;
  }

  // Body id of a free body of the world itself (not of a spawned entity) named `name`, or -1 (mutex_ held)
  int world_object(const std::string& name) const
  {
    const int b = world_body(name);
    return b >= 0 && has_free_joint(model_, b) ? b : -1;
  }

  // Body id of a top-level body of the world itself, free or fixed (furniture), named `name`, or -1 (mutex_ held)
  int world_body(const std::string& name) const
  {
    for (const auto& e : entities_)
    {
      if (name.rfind(entity_prefix(e.scene.name), 0) == 0)
      {
        return -1;
      }
    }
    const int b = name.empty() ? -1 : mj_name2id(model_, mjOBJ_BODY, name.c_str());
    return b > 0 && model_->body_parentid[b] == 0 ? b : -1;
  }

  Entity* find(const std::string& name)
  {
    for (auto& e : entities_)
    {
      if (e.scene.name == name)
      {
        return &e;
      }
    }
    return nullptr;
  }

  // A spawned entity or a world object has this name
  bool taken(const std::string& name)
  {
    if (exists(name))
    {
      return true;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    return world_object(name) >= 0;
  }

  bool exists(const std::string& name) const
  {
    for (const auto& e : entities_)
    {
      if (e.scene.name == name)
      {
        return true;
      }
    }
    return false;
  }

  void spawn(const std::shared_ptr<si::srv::SpawnEntity::Request> req, std::shared_ptr<si::srv::SpawnEntity::Response> res)
  {
    std::lock_guard<std::mutex> rebuild_lock(rebuild_mutex_);
    auto fail = [&](uint8_t code, const std::string& msg) {
      res->result.result = code;
      res->result.error_message = msg;
      // A taken name is routine (clients spawn-or-teleport); the rest are errors
      if (code == si::srv::SpawnEntity::Response::NAME_NOT_UNIQUE)
      {
        RCLCPP_WARN(get_logger(), "spawn '%s': %s", req->name.c_str(), msg.c_str());
      }
      else
      {
        RCLCPP_ERROR(get_logger(), "spawn '%s': %s", req->name.c_str(), msg.c_str());
      }
    };
    if (req->uri.empty() && req->resource_string.empty())
    {
      return fail(si::srv::SpawnEntity::Response::NO_RESOURCE, "uri and resource_string are both empty");
    }
    std::string name = bare(req->name);
    // The name becomes a topic name token and the scene prefix
    if (!std::regex_match(name, std::regex("[A-Za-z_][A-Za-z0-9_]*")))
    {
      return fail(si::srv::SpawnEntity::Response::NAME_INVALID, "name must match [A-Za-z_][A-Za-z0-9_]*");
    }
    if (taken(name))
    {
      if (!req->allow_renaming)
      {
        return fail(si::srv::SpawnEntity::Response::NAME_NOT_UNIQUE, "an entity named '" + name + "' exists");
      }
      int n = 1;
      while (taken(name + "_" + std::to_string(n)))
      {
        ++n;
      }
      name += "_" + std::to_string(n);
    }
    const auto& frame = req->initial_pose.header.frame_id;
    if (!frame.empty() && frame != "world")
    {
      return fail(si::srv::SpawnEntity::Response::INVALID_POSE, "initial_pose must be in 'world' (got '" + frame + "')");
    }
    const auto& p = req->initial_pose.pose;
    const double qn = std::sqrt(p.orientation.w * p.orientation.w + p.orientation.x * p.orientation.x +
                                p.orientation.y * p.orientation.y + p.orientation.z * p.orientation.z);
    Entity entity;
    entity.scene.name = name;
    entity.scene.pos = { { p.position.x, p.position.y, p.position.z } };
    entity.scene.quat = qn < 1e-9 ? std::array<double, 4>{ { 1.0, 0.0, 0.0, 0.0 } } :
                                    std::array<double, 4>{ { p.orientation.w / qn, p.orientation.x / qn,
                                                             p.orientation.y / qn, p.orientation.z / qn } };
    std::string error;
    if (!req->uri.empty())
    {
      entity.scene.file = resolve_uri(req->uri, error);
      if (entity.scene.file.empty())
      {
        return fail(si::srv::SpawnEntity::Response::UNSUPPORTED_FORMAT, error);
      }
    }
    entity.scene.xml = req->resource_string;
    // Parsed once here; rebuilds copy the parsed spec instead of reading the file again
    entity.scene.spec = parse_mjcf(entity.scene.file, entity.scene.xml, error);
    if (!entity.scene.spec)
    {
      return fail(si::srv::SpawnEntity::Response::RESOURCE_PARSE_ERROR, error);
    }
    if (!entity_root_offset(entity.scene, entity.root_pos.data(), entity.root_quat.data(), error))
    {
      return fail(si::srv::SpawnEntity::Response::RESOURCE_PARSE_ERROR, error);
    }
    entity.ns = req->entity_namespace.empty() ? "/" + name : req->entity_namespace;
    entity.spawn_pos = entity.scene.pos;
    entity.spawn_quat = entity.scene.quat;

    auto entities = entities_;
    entities.push_back(entity);
    if (!rebuild(entities, &entities.back(), removed_, error))
    {
      return fail(si::srv::SpawnEntity::Response::RESOURCE_PARSE_ERROR, error);
    }
    res->result.result = Result::RESULT_OK;
    res->entity_name = name;
    RCLCPP_INFO(get_logger(), "Spawned '%s' at (%.3f %.3f %.3f)", name.c_str(), p.position.x, p.position.y,
                p.position.z);
  }

  void remove(const std::shared_ptr<si::srv::DeleteEntity::Request> req,
              std::shared_ptr<si::srv::DeleteEntity::Response> res)
  {
    std::lock_guard<std::mutex> rebuild_lock(rebuild_mutex_);
    const std::string name = bare(req->entity);
    std::vector<Entity> entities;
    for (const auto& e : entities_)
    {
      if (e.scene.name != name)
      {
        entities.push_back(e);
      }
    }
    auto removed = removed_;
    if (entities.size() == entities_.size())
    {
      bool in_world;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        in_world = world_body(name) >= 0;  // a world object, or furniture (a task replaces it with its own model)
      }
      if (!in_world)
      {
        res->result.result = Result::RESULT_NOT_FOUND;
        res->result.error_message = "no entity '" + name + "'";
        return;
      }
      removed.insert(name);  // a world object
    }
    std::string error;
    if (!rebuild(entities, nullptr, removed, error))
    {
      res->result.result = Result::RESULT_OPERATION_FAILED;
      res->result.error_message = error;
      return;
    }
    res->result.result = Result::RESULT_OK;
    RCLCPP_INFO(get_logger(), "Deleted '%s'", name.c_str());
  }

  void get_entities(const std::shared_ptr<si::srv::GetEntities::Request> req,
                    std::shared_ptr<si::srv::GetEntities::Response> res)
  {
    std::lock_guard<std::mutex> rebuild_lock(rebuild_mutex_);
    try
    {
      const std::regex filter(req->filters.filter.empty() ? ".*" : req->filters.filter);
      for (const auto& e : entities_)
      {
        if (std::regex_search(e.scene.name, filter))
        {
          res->entities.push_back(e.scene.name);
        }
      }
      std::lock_guard<std::mutex> lock(mutex_);
      for (const int b : free_bodies(model_))
      {
        const char* body = mj_id2name(model_, mjOBJ_BODY, b);
        if (body && world_object(body) == b && std::regex_search(body, filter))
        {
          res->entities.push_back(body);
        }
      }
      res->result.result = Result::RESULT_OK;
    }
    catch (const std::regex_error& e)
    {
      res->result.result = Result::RESULT_OPERATION_FAILED;
      res->result.error_message = std::string("bad filter: ") + e.what();
    }
  }

  void get_entity_state(const std::shared_ptr<si::srv::GetEntityState::Request> req,
                        std::shared_ptr<si::srv::GetEntityState::Response> res)
  {
    std::lock_guard<std::mutex> rebuild_lock(rebuild_mutex_);
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string name = bare(req->entity);
    const Entity* entity = find(name);
    const int body = entity ? entity_root_body(model_, name) : world_object(name);
    if (body < 0)
    {
      res->result.result = Result::RESULT_NOT_FOUND;
      res->result.error_message = "no entity '" + name + "'";
      return;
    }
    // An entity's model frame (as spawned), a world object's body frame
    const Entity none;
    const Entity& e = entity ? *entity : none;
    mjtNum pos[3], quat[4], arm[3], spin[3];
    body_to_frame(e.root_pos.data(), e.root_quat.data(), data_->xpos + 3 * body, data_->xquat + 4 * body, pos, quat);
    mjtNum vel[6];  // angular, linear at the body origin; world frame
    mj_objectVelocity(model_, data_, mjOBJ_XBODY, body, vel, 0);
    mju_sub3(arm, pos, data_->xpos + 3 * body);
    mju_cross(spin, vel, arm);
    auto& s = res->state;
    s.header.frame_id = "world";
    s.header.stamp = rclcpp::Time(static_cast<int64_t>(data_->time * 1e9), RCL_ROS_TIME);
    s.pose.position.x = pos[0];
    s.pose.position.y = pos[1];
    s.pose.position.z = pos[2];
    s.pose.orientation.w = quat[0];
    s.pose.orientation.x = quat[1];
    s.pose.orientation.y = quat[2];
    s.pose.orientation.z = quat[3];
    s.twist.angular.x = vel[0];
    s.twist.angular.y = vel[1];
    s.twist.angular.z = vel[2];
    s.twist.linear.x = vel[3] + spin[0];
    s.twist.linear.y = vel[4] + spin[1];
    s.twist.linear.z = vel[5] + spin[2];
    res->result.result = Result::RESULT_OK;
  }

  void set_entity_state(const std::shared_ptr<si::srv::SetEntityState::Request> req,
                        std::shared_ptr<si::srv::SetEntityState::Response> res)
  {
    std::lock_guard<std::mutex> rebuild_lock(rebuild_mutex_);
    const std::string name = bare(req->entity);
    auto fail = [&](uint8_t code, const std::string& msg) {
      res->result.result = code;
      res->result.error_message = msg;
      RCLCPP_ERROR(get_logger(), "set_entity_state '%s': %s", name.c_str(), msg.c_str());
    };
    const auto& st = req->state;
    if (!st.header.frame_id.empty() && st.header.frame_id != "world")
    {
      return fail(Result::RESULT_OPERATION_FAILED, "state must be in 'world' (got '" + st.header.frame_id + "')");
    }
    const auto& o = st.pose.orientation;
    const double qn = std::sqrt(o.w * o.w + o.x * o.x + o.y * o.y + o.z * o.z);
    const std::array<double, 3> pos{ { st.pose.position.x, st.pose.position.y, st.pose.position.z } };
    const std::array<double, 4> quat = qn < 1e-9 ? std::array<double, 4>{ { 1.0, 0.0, 0.0, 0.0 } } :
                                                   std::array<double, 4>{ { o.w / qn, o.x / qn, o.y / qn, o.z / qn } };
    const double lin[3] = { st.twist.linear.x, st.twist.linear.y, st.twist.linear.z };
    const double ang[3] = { st.twist.angular.x, st.twist.angular.y, st.twist.angular.z };
    const bool moving = lin[0] != 0.0 || lin[1] != 0.0 || lin[2] != 0.0 || ang[0] != 0.0 || ang[1] != 0.0 ||
                        ang[2] != 0.0;
    Entity* entity = find(name);
    // The requested pose is the entity's model frame (a world object's body frame); its root body goes there
    const Entity none;
    const Entity& e = entity ? *entity : none;
    mjtNum body_pos[3], body_quat[4];
    frame_to_body(e.root_pos.data(), e.root_quat.data(), pos.data(), quat.data(), body_pos, body_quat);
    std::lock_guard<std::mutex> lock(mutex_);
    const int body = entity ? entity_root_body(model_, name) : world_object(name);
    if (body < 0)
    {
      return fail(Result::RESULT_NOT_FOUND, "no entity '" + name + "'");
    }
    if (has_free_joint(model_, body))
    {
      // the free joint's linear velocity is the body origin's
      mjtNum arm[3], spin[3], body_lin[3];
      mju_sub3(arm, body_pos, pos.data());
      mju_cross(spin, ang, arm);
      mju_add3(body_lin, lin, spin);
      set_free_body_state(model_, data_, body, body_pos, body_quat, body_lin, ang);
      hold_pose_drive(name);
      res->result.result = Result::RESULT_OK;
      return;
    }
    if (moving)
    {
      return fail(Result::RESULT_OPERATION_FAILED, "'" + name + "' is fixed to the world: twist must be zero");
    }
    // A fixed entity moves by its scene pose (kept by later rebuilds) and, now, its compiled root
    mju_copy3(model_->body_pos + 3 * body, body_pos);
    mju_copy4(model_->body_quat + 4 * body, body_quat);
    // A mocap root (an anchored rig) is posed by mocap_pos / mocap_quat; body_pos only seeds them at a reset
    if (const int mocap = model_->body_mocapid[body]; mocap >= 0)
    {
      mju_copy3(data_->mocap_pos + 3 * mocap, body_pos);
      mju_copy4(data_->mocap_quat + 4 * mocap, body_quat);
    }
    mj_forward(model_, data_);
    hold_pose_drive(name);
    entity->scene.pos = pos;
    entity->scene.quat = quat;
    res->result.result = Result::RESULT_OK;
  }

  // SCOPE_SPAWNED deletes the spawned entities and brings deleted world objects back; SCOPE_STATE puts the world back to its initial state and each entity
  // at its spawn pose and keyframe (sim time kept); SCOPE_TIME sets sim time to 0; SCOPE_DEFAULT = all
  void reset_simulation(const std::shared_ptr<si::srv::ResetSimulation::Request> req,
                        std::shared_ptr<si::srv::ResetSimulation::Response> res)
  {
    using Req = si::srv::ResetSimulation::Request;
    std::lock_guard<std::mutex> rebuild_lock(rebuild_mutex_);
    const uint8_t scope = req->scope == Req::SCOPE_DEFAULT ? Req::SCOPE_ALL : req->scope;
    auto fail = [&](const std::string& msg) {
      res->result.result = Result::RESULT_OPERATION_FAILED;
      res->result.error_message = msg;
      RCLCPP_ERROR(get_logger(), "reset_simulation: %s", msg.c_str());
    };
    std::string error;
    std::vector<Entity> entities = (scope & Req::SCOPE_SPAWNED) ? std::vector<Entity>{} : entities_;
    bool moved = false;
    if (scope & Req::SCOPE_STATE)
    {
      for (auto& e : entities)
      {
        moved = moved || e.scene.pos != e.spawn_pos || e.scene.quat != e.spawn_quat;
        e.scene.pos = e.spawn_pos;
        e.scene.quat = e.spawn_quat;
      }
    }
    const std::set<std::string> removed = (scope & Req::SCOPE_SPAWNED) ? std::set<std::string>{} : removed_;
    if ((entities.size() != entities_.size() || removed != removed_ || moved) &&
        !rebuild(entities, nullptr, removed, error))
    {
      return fail(error);
    }
    if (scope & Req::SCOPE_STATE)
    {
      // The reset state is made on fresh data outside the sim lock (keyframes compile each entity), then copied in;
      // model_ only changes under rebuild_mutex_, held here
      mjData* fresh = mj_makeData(model_);
      if (!fresh)
      {
        return fail("could not allocate data");
      }
      mj_forward(model_, fresh);
      for (const auto& e : entities_)
      {
        if (!apply_entity_keyframe(e.scene, model_, fresh, error))
        {
          mj_deleteData(fresh);
          return fail(error);
        }
      }
      std::lock_guard<std::mutex> lock(mutex_);
      fresh->time = data_->time;
      mj_copyData(data_, model_, fresh);
      mj_deleteData(fresh);
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (scope & Req::SCOPE_TIME)
      {
        data_->time = 0.0;
      }
      for (auto& [name, io] : io_)
      {
        hold_pose_drive(name);
      }
      reset_pacing_ = true;
    }
    res->result.result = Result::RESULT_OK;
    RCLCPP_INFO(get_logger(), "Reset (scope %u): %zu entities", static_cast<unsigned>(scope), entities_.size());
  }

  // Pause / play (STATE_PAUSED / STATE_PLAYING): no step after the answer to a pause (the physics loop steps under
  // mutex_), so a client can read and render a frozen state; joint states and /clock stop with it.
  void set_simulation_state(const std::shared_ptr<si::srv::SetSimulationState::Request> req,
                            std::shared_ptr<si::srv::SetSimulationState::Response> res)
  {
    using S = si::msg::SimulationState;
    const auto state = req->state.state;
    if (state != S::STATE_PAUSED && state != S::STATE_PLAYING)
    {
      res->result.result = Result::RESULT_FEATURE_UNSUPPORTED;
      res->result.error_message = "only STATE_PAUSED and STATE_PLAYING are supported";
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    paused_ = state == S::STATE_PAUSED;
    res->result.result = Result::RESULT_OK;
  }

  void get_simulation_state(const std::shared_ptr<si::srv::GetSimulationState::Request>,
                            std::shared_ptr<si::srv::GetSimulationState::Response> res)
  {
    using S = si::msg::SimulationState;
    std::lock_guard<std::mutex> lock(mutex_);
    res->state.state = paused_ ? S::STATE_PAUSED : S::STATE_PLAYING;
    res->result.result = Result::RESULT_OK;
  }

  void get_features(const std::shared_ptr<si::srv::GetSimulatorFeatures::Request>,
                    std::shared_ptr<si::srv::GetSimulatorFeatures::Response> res)
  {
    using F = si::msg::SimulatorFeatures;
    res->features.features = { F::SPAWNING,
                               F::DELETING,
                               F::SPAWNING_RESOURCE_STRING,
                               F::ENTITY_STATE_GETTING,
                               F::ENTITY_STATE_SETTING,
                               F::SIMULATION_RESET,
                               F::SIMULATION_RESET_TIME,
                               F::SIMULATION_RESET_STATE,
                               F::SIMULATION_RESET_SPAWNED,
                               F::SIMULATION_STATE_GETTING,
                               F::SIMULATION_STATE_SETTING,
                               F::SIMULATION_STATE_PAUSE };
    res->features.spawn_formats = { "mjcf" };
    res->features.custom_info = "mujoco_sim_server: spawned entities are named <name>/<element> in the scene";
  }

  std::string world_;
  SpecHandle world_spec_;
  SceneOptions options_;
  double real_time_factor_{ 1.0 };
  double camera_rate_{ 30.0 };
  double ground_truth_rate_{ 100.0 };

  using PluginLoader = pluginlib::ClassLoader<mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase>;
  std::unique_ptr<PluginLoader> plugin_loader_;  // before the instances: the plugin libraries outlive them
  rclcpp::Node::SharedPtr camera_node_;
  rclcpp::Node::SharedPtr lidar_node_;
  std::shared_ptr<mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase> camera_;
  std::shared_ptr<mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase> lidar_;

  std::mutex mutex_;          // model_, data_ (physics thread and service callbacks)
  std::mutex rebuild_mutex_;  // entities_ and one rebuild at a time
  mjModel* model_{ nullptr };
  mjData* data_{ nullptr };
  std::vector<Entity> entities_;
  std::set<std::string> removed_;  // deleted world objects
  std::map<std::string, EntityIo> io_;
  bool reset_pacing_{ true };
  double next_tf_{ 0.0 };
  rclcpp::Publisher<tf2_msgs::msg::TFMessage>::SharedPtr tf_pub_;
  bool paused_{ false };  // set_simulation_state (mutex_ held)

  std::atomic<bool> stop_{ false };
  std::thread physics_;
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_pub_;
  rclcpp::CallbackGroup::SharedPtr services_;
  rclcpp::Service<si::srv::SpawnEntity>::SharedPtr spawn_srv_;
  rclcpp::Service<si::srv::DeleteEntity>::SharedPtr delete_srv_;
  rclcpp::Service<si::srv::GetEntities>::SharedPtr entities_srv_;
  rclcpp::Service<si::srv::GetEntityState>::SharedPtr state_srv_;
  rclcpp::Service<si::srv::SetEntityState>::SharedPtr set_state_srv_;
  rclcpp::Service<si::srv::ResetSimulation>::SharedPtr reset_srv_;
  rclcpp::Service<si::srv::SetSimulationState>::SharedPtr sim_state_srv_;
  rclcpp::Service<si::srv::GetSimulationState>::SharedPtr get_sim_state_srv_;
  rclcpp::Service<si::srv::GetSimulatorFeatures>::SharedPtr features_srv_;
};

}  // namespace mujoco_ros2_control

int main(int argc, char** argv)
{
  // One malloc arena: per-thread arenas can leave errno set after successful allocations, which MuJoCo's
  // XML number parser (3.12) reads as a parse error (see parse_mjcf)
  mallopt(M_ARENA_MAX, 1);
  rclcpp::init(argc, argv);
  int rc = 0;
  try
  {
    // Undeclared parameters: camera settings can be set for an entity before it is spawned
    auto node = std::make_shared<mujoco_ros2_control::MujocoSimServer>(
        rclcpp::NodeOptions().allow_undeclared_parameters(true));
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 2);
    executor.add_node(node);
    executor.spin();
  }
  catch (const std::exception& e)
  {
    RCLCPP_FATAL(rclcpp::get_logger("mujoco_sim_server"), "%s", e.what());
    rc = 1;
  }
  rclcpp::shutdown();
  return rc;
}
