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
//       [-p real_time_factor:=1.0]
//
// Services (under the node name): spawn_entity, delete_entity, get_entities, get_entity_state,
// get_simulator_features. Publishes /clock. Spawned entities are named "<name>/<element>" in the scene.
//
// Joint exchange per entity (MujocoRemoteSystem is the ros2_control side), names without the entity prefix:
//   ~/<entity>/joint_states    sensor_msgs/JointState, every physics step, sim-time stamp
//                              (position, velocity, effort = actuator force on the joint)
//   ~/<entity>/joint_commands  sensor_msgs/JointState (name + position): ctrl of the joint's position actuators
//
// Cameras of spawned entities are rendered by mujoco_ros2_control_plugins/CameraPlugin at camera_rate Hz (0: off):
// <ns>/<cam>/color/image_raw, <ns>/<cam>/color/camera_info, <ns>/<cam>/depth/image_float with frame
// <cam>_optical_frame, ns = SpawnEntity entity_namespace (default /<name>). Override per camera before spawning with
// the parameters mujoco_plugins.cameras.<entity>/<cam>.{frame_name,image_topic,info_topic,depth_topic,policy}.
// World cameras stay off unless their policy is set. The renderer restarts with every rebuild (a short gap).

#include <malloc.h>

#include <atomic>
#include <cmath>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <string>
#include <thread>
#include <vector>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <pluginlib/class_loader.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <simulation_interfaces/msg/simulator_features.hpp>
#include <simulation_interfaces/srv/delete_entity.hpp>
#include <simulation_interfaces/srv/get_entities.hpp>
#include <simulation_interfaces/srv/get_entity_state.hpp>
#include <simulation_interfaces/srv/get_simulator_features.hpp>
#include <simulation_interfaces/srv/spawn_entity.hpp>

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
    real_time_factor_ = declare_parameter<double>("real_time_factor", 1.0);
    camera_rate_ = declare_parameter<double>("camera_rate", 30.0);
    if (world_.empty())
    {
      throw std::runtime_error("parameter 'world' (MJCF path) is required");
    }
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
    features_srv_ = create_service<si::srv::GetSimulatorFeatures>(
        "~/get_simulator_features", std::bind(&MujocoSimServer::get_features, this, _1, _2), rclcpp::ServicesQoS(),
        services_);
    if (camera_rate_ > 0.0)
    {
      camera_node_ = create_sub_node("cameras");
      set_parameter(rclcpp::Parameter("mujoco_plugins.cameras.camera_publish_rate", camera_rate_));
      camera_loader_ = std::make_unique<CameraLoader>("mujoco_ros2_control_plugins",
                                                      "mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase");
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
    if (camera_)
    {
      camera_->cleanup();
      camera_.reset();
    }
    mj_deleteData(data_);
    mj_deleteModel(model_);
  }

private:
  struct Entity
  {
    SceneEntity scene;
    std::string ns;
  };

  // Joint exchange of one entity; joints are re-resolved on every rebuild
  struct EntityIo
  {
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr state_pub;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr command_sub;
    std::vector<EntityJoint> joints;
    std::map<std::string, size_t> by_name;
    sensor_msgs::msg::JointState msg;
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
        if (reset_pacing_)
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
        while (data_->time < target && steps < 50)
        {
          mj_step(model_, data_);
          ++steps;
          publish_clock();
          publish_joint_states();
          if (camera_)
          {
            camera_->update_write(model_, data_);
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
    for (size_t i = 0; i < msg.name.size() && i < msg.position.size(); i++)
    {
      const auto j = io->second.by_name.find(msg.name[i]);
      if (j == io->second.by_name.end() || std::isnan(msg.position[i]))
      {
        continue;
      }
      for (const int a : io->second.joints[j->second].position_actuators)
      {
        data_->ctrl[a] = msg.position[i];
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
      const Entity* entity = nullptr;
      for (const auto& e : entities_)
      {
        entity = (slash != std::string::npos && cam.substr(0, slash) == e.scene.name) ? &e : entity;
      }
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

  // A renderer for the current model; the previous one is returned for cleanup outside the lock (mutex_ held)
  std::shared_ptr<mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase> restart_cameras()
  {
    auto old = std::move(camera_);
    if (!camera_loader_)
    {
      return old;
    }
    declare_camera_defaults();
    try
    {
      camera_ = camera_loader_->createSharedInstance("mujoco_ros2_control_plugins/CameraPlugin");
      if (!camera_->init(camera_node_, model_, data_))
      {
        RCLCPP_ERROR(get_logger(), "Camera plugin failed to start: no camera images");
        camera_.reset();
      }
    }
    catch (const std::exception& e)
    {
      RCLCPP_ERROR(get_logger(), "Camera plugin: %s", e.what());
      camera_.reset();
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
      io.msg.position.assign(io.joints.size(), 0.0);
      io.msg.velocity.assign(io.joints.size(), 0.0);
      io.msg.effort.assign(io.joints.size(), 0.0);
    }
  }

  // Swap in a scene with `entities`, carrying the running state; `spawned` start from their own keyframe
  bool rebuild(const std::vector<Entity>& entities, const Entity* spawned, std::string& error)
  {
    std::vector<SceneEntity> scene;
    for (const auto& e : entities)
    {
      scene.push_back(e.scene);
    }
    const auto t0 = std::chrono::steady_clock::now();
    mjModel* model = build_scene(world_spec_, scene, options_, error);  // the slow part, outside the sim lock
    if (!model)
    {
      return false;
    }
    // The old renderer is stopped after the lock is released (it joins its render thread), and only then the old
    // model and data it renders from are freed
    struct Retired
    {
      std::shared_ptr<mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase> camera;
      mjModel* model{ nullptr };
      mjData* data{ nullptr };
      ~Retired()
      {
        if (camera)
        {
          camera->cleanup();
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
    update_io();
    retired.camera = restart_cameras();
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
      RCLCPP_ERROR(get_logger(), "spawn '%s': %s", req->name.c_str(), msg.c_str());
    };
    if (req->uri.empty() && req->resource_string.empty())
    {
      return fail(si::srv::SpawnEntity::Response::NO_RESOURCE, "uri and resource_string are both empty");
    }
    std::string name = req->name;
    // The name becomes a topic name token and the scene prefix
    if (!std::regex_match(name, std::regex("[A-Za-z_][A-Za-z0-9_]*")))
    {
      return fail(si::srv::SpawnEntity::Response::NAME_INVALID, "name must match [A-Za-z_][A-Za-z0-9_]*");
    }
    if (exists(name))
    {
      if (!req->allow_renaming)
      {
        return fail(si::srv::SpawnEntity::Response::NAME_NOT_UNIQUE, "an entity named '" + name + "' exists");
      }
      int n = 1;
      while (exists(name + "_" + std::to_string(n)))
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
    entity.ns = req->entity_namespace.empty() ? "/" + name : req->entity_namespace;

    auto entities = entities_;
    entities.push_back(entity);
    if (!rebuild(entities, &entities.back(), error))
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
    std::vector<Entity> entities;
    for (const auto& e : entities_)
    {
      if (e.scene.name != req->entity)
      {
        entities.push_back(e);
      }
    }
    if (entities.size() == entities_.size())
    {
      res->result.result = Result::RESULT_NOT_FOUND;
      res->result.error_message = "no entity '" + req->entity + "'";
      return;
    }
    std::string error;
    if (!rebuild(entities, nullptr, error))
    {
      res->result.result = Result::RESULT_OPERATION_FAILED;
      res->result.error_message = error;
      return;
    }
    res->result.result = Result::RESULT_OK;
    RCLCPP_INFO(get_logger(), "Deleted '%s'", req->entity.c_str());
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
    const int body = exists(req->entity) ? entity_root_body(model_, req->entity) : -1;
    if (body < 0)
    {
      res->result.result = Result::RESULT_NOT_FOUND;
      res->result.error_message = "no entity '" + req->entity + "'";
      return;
    }
    auto& s = res->state;
    s.header.frame_id = "world";
    s.header.stamp = rclcpp::Time(static_cast<int64_t>(data_->time * 1e9), RCL_ROS_TIME);
    s.pose.position.x = data_->xpos[3 * body];
    s.pose.position.y = data_->xpos[3 * body + 1];
    s.pose.position.z = data_->xpos[3 * body + 2];
    s.pose.orientation.w = data_->xquat[4 * body];
    s.pose.orientation.x = data_->xquat[4 * body + 1];
    s.pose.orientation.y = data_->xquat[4 * body + 2];
    s.pose.orientation.z = data_->xquat[4 * body + 3];
    mjtNum vel[6];  // angular, linear; world frame
    mj_objectVelocity(model_, data_, mjOBJ_BODY, body, vel, 0);
    s.twist.angular.x = vel[0];
    s.twist.angular.y = vel[1];
    s.twist.angular.z = vel[2];
    s.twist.linear.x = vel[3];
    s.twist.linear.y = vel[4];
    s.twist.linear.z = vel[5];
    res->result.result = Result::RESULT_OK;
  }

  void get_features(const std::shared_ptr<si::srv::GetSimulatorFeatures::Request>,
                    std::shared_ptr<si::srv::GetSimulatorFeatures::Response> res)
  {
    using F = si::msg::SimulatorFeatures;
    res->features.features = { F::SPAWNING, F::DELETING, F::SPAWNING_RESOURCE_STRING, F::ENTITY_STATE_GETTING };
    res->features.spawn_formats = { "mjcf" };
    res->features.custom_info = "mujoco_sim_server: spawned entities are named <name>/<element> in the scene";
  }

  std::string world_;
  SpecHandle world_spec_;
  SceneOptions options_;
  double real_time_factor_{ 1.0 };
  double camera_rate_{ 30.0 };

  using CameraLoader = pluginlib::ClassLoader<mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase>;
  std::unique_ptr<CameraLoader> camera_loader_;  // before camera_: the plugin library outlives the instance
  rclcpp::Node::SharedPtr camera_node_;
  std::shared_ptr<mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase> camera_;

  std::mutex mutex_;          // model_, data_ (physics thread and service callbacks)
  std::mutex rebuild_mutex_;  // entities_ and one rebuild at a time
  mjModel* model_{ nullptr };
  mjData* data_{ nullptr };
  std::vector<Entity> entities_;
  std::map<std::string, EntityIo> io_;
  bool reset_pacing_{ true };

  std::atomic<bool> stop_{ false };
  std::thread physics_;
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_pub_;
  rclcpp::CallbackGroup::SharedPtr services_;
  rclcpp::Service<si::srv::SpawnEntity>::SharedPtr spawn_srv_;
  rclcpp::Service<si::srv::DeleteEntity>::SharedPtr delete_srv_;
  rclcpp::Service<si::srv::GetEntities>::SharedPtr entities_srv_;
  rclcpp::Service<si::srv::GetEntityState>::SharedPtr state_srv_;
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
