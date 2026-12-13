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

// ros2_control hardware for an entity of a running simulator that serves the per-entity joint topics: joint states
// come from and commands go to <server>/<entity>/joint_states | joint_commands (sensor_msgs/JointState), so the
// controller_manager runs in the robot's own process. Served by mujoco_sim_server and the Isaac runner (/isaac_sim).
//
//   <hardware>
//     <plugin>mujoco_ros2_control/SimEntitySystem</plugin>
//     <param name="entity">sobit_home</param>              <!-- the SpawnEntity name -->
//     <param name="server">/mujoco_sim_server</param>      <!-- optional; /isaac_sim for Isaac Sim -->
//     <param name="state_timeout">30.0</param>             <!-- s to wait for the entity at configure; optional -->
//   </hardware>
//
// Joints: position and / or velocity commands (to the joint's MJCF <position> / <velocity> actuators); position /
// velocity / effort states. Joints the entity lacks are refused at configure.

#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <hardware_interface/system_interface.hpp>
#include <hardware_interface/types/hardware_interface_type_values.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

namespace mujoco_ros2_control
{

using hardware_interface::CallbackReturn;
using hardware_interface::return_type;

class SimEntitySystem : public hardware_interface::SystemInterface
{
public:
  ~SimEntitySystem() override
  {
    stop_node();
  }

#if ROS_DISTRO_HUMBLE
  CallbackReturn on_init(const hardware_interface::HardwareInfo& params) override
#else
  CallbackReturn on_init(const hardware_interface::HardwareComponentInterfaceParams& params) override
#endif
  {
    if (hardware_interface::SystemInterface::on_init(params) != CallbackReturn::SUCCESS)
    {
      return CallbackReturn::ERROR;
    }
    const auto& hw = get_hardware_info().hardware_parameters;
    const auto param = [&hw](const std::string& key, const std::string& fallback) {
      const auto it = hw.find(key);
      return it == hw.end() ? fallback : it->second;
    };
    entity_ = param("entity", "");
    server_ = param("server", "/mujoco_sim_server");
    state_timeout_ = std::stod(param("state_timeout", "30.0"));
    if (entity_.empty())
    {
      RCLCPP_FATAL(get_logger(), "hardware parameter 'entity' (the spawned entity name) is required");
      return CallbackReturn::ERROR;
    }

    for (const auto& joint : get_hardware_info().joints)
    {
      Joint j;
      j.name = joint.name;
      for (const auto& c : joint.command_interfaces)
      {
        if (c.name == hardware_interface::HW_IF_POSITION)
        {
          j.position_commanded = true;
        }
        else if (c.name == hardware_interface::HW_IF_VELOCITY)
        {
          j.velocity_commanded = true;
        }
        else
        {
          RCLCPP_FATAL(get_logger(), "joint '%s': command interface '%s' is not supported (position, velocity)",
                       joint.name.c_str(), c.name.c_str());
          return CallbackReturn::ERROR;
        }
      }
      for (const auto& s : joint.state_interfaces)
      {
        if (s.name != hardware_interface::HW_IF_POSITION && s.name != hardware_interface::HW_IF_VELOCITY &&
            s.name != hardware_interface::HW_IF_EFFORT)
        {
          RCLCPP_FATAL(get_logger(), "joint '%s': state interface '%s' is not supported", joint.name.c_str(),
                       s.name.c_str());
          return CallbackReturn::ERROR;
        }
      }
      joints_.push_back(j);
    }
    return CallbackReturn::SUCCESS;
  }

  std::vector<hardware_interface::StateInterface> export_state_interfaces() override
  {
    std::vector<hardware_interface::StateInterface> out;
    for (size_t i = 0; i < joints_.size(); i++)
    {
      for (const auto& s : get_hardware_info().joints[i].state_interfaces)
      {
        double* value = s.name == hardware_interface::HW_IF_POSITION ? &joints_[i].position :
                        s.name == hardware_interface::HW_IF_VELOCITY ? &joints_[i].velocity :
                                                                       &joints_[i].effort;
        out.emplace_back(joints_[i].name, s.name, value);
      }
    }
    return out;
  }

  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override
  {
    std::vector<hardware_interface::CommandInterface> out;
    for (auto& j : joints_)
    {
      if (j.position_commanded)
      {
        out.emplace_back(j.name, hardware_interface::HW_IF_POSITION, &j.command);
      }
      if (j.velocity_commanded)
      {
        out.emplace_back(j.name, hardware_interface::HW_IF_VELOCITY, &j.velocity_command);
      }
    }
    return out;
  }

  // Connect to the entity's topics and wait for its first joint states
  CallbackReturn on_configure(const rclcpp_lifecycle::State&) override
  {
    rclcpp::NodeOptions options;
    options.append_parameter_override("use_sim_time", rclcpp::ParameterValue(true));
    node_ = std::make_shared<rclcpp::Node>(entity_ + "_mujoco_remote", options);
    const std::string topic = server_ + "/" + entity_;
    command_pub_ = node_->create_publisher<sensor_msgs::msg::JointState>(topic + "/joint_commands",
                                                                         rclcpp::SensorDataQoS());
    state_sub_ = node_->create_subscription<sensor_msgs::msg::JointState>(
        topic + "/joint_states", rclcpp::SensorDataQoS(), [this](const sensor_msgs::msg::JointState& msg) {
          std::lock_guard<std::mutex> lock(state_mutex_);
          latest_ = msg;
          have_state_ = true;
        });
    executor_ = std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
    executor_->add_node(node_);
    executor_thread_ = std::thread([this]() { executor_->spin(); });

    RCLCPP_INFO(get_logger(), "Waiting up to %.0f s for '%s/joint_states'...", state_timeout_, topic.c_str());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(state_timeout_);
    while (!have_state_ && std::chrono::steady_clock::now() < deadline && rclcpp::ok())
    {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!have_state_)
    {
      RCLCPP_FATAL(get_logger(), "No joint states for entity '%s' from %s: is it spawned?", entity_.c_str(),
                   server_.c_str());
      stop_node();
      return CallbackReturn::ERROR;
    }

    // Map the URDF joints onto the entity's state message once (the server keeps its joint order per entity)
    std::lock_guard<std::mutex> lock(state_mutex_);
    std::map<std::string, size_t> index;
    for (size_t i = 0; i < latest_.name.size(); i++)
    {
      index[latest_.name[i]] = i;
    }
    for (auto& j : joints_)
    {
      const auto it = index.find(j.name);
      if (it == index.end())
      {
        RCLCPP_FATAL(get_logger(), "entity '%s' has no joint '%s'", entity_.c_str(), j.name.c_str());
        stop_node();
        return CallbackReturn::ERROR;
      }
      j.index = it->second;
    }
    state_names_ = latest_.name;
    copy_state();
    hold();
    command_msg_.name.clear();
    for (const auto& j : joints_)
    {
      if (j.commanded())
      {
        command_msg_.name.push_back(j.name);
      }
    }
    command_msg_.position.assign(command_msg_.name.size(), kNaN);
    command_msg_.velocity.assign(command_msg_.name.size(), kNaN);
    RCLCPP_INFO(get_logger(), "Connected to entity '%s': %zu joints", entity_.c_str(), joints_.size());
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_activate(const rclcpp_lifecycle::State&) override
  {
    hold();
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_cleanup(const rclcpp_lifecycle::State&) override
  {
    stop_node();
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_shutdown(const rclcpp_lifecycle::State&) override
  {
    stop_node();
    return CallbackReturn::SUCCESS;
  }

  return_type read(const rclcpp::Time&, const rclcpp::Duration&) override
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (latest_.name != state_names_)
    {
      // The server re-resolved the entity (e.g. after another spawn); joint order is per entity, so this means
      // the entity was replaced by a different robot under the same name
      RCLCPP_ERROR_THROTTLE(get_logger(), *node_->get_clock(), 5000,
                            "entity '%s' changed its joints; restart this controller_manager", entity_.c_str());
      return return_type::ERROR;
    }
    copy_state();
    return return_type::OK;
  }

  return_type write(const rclcpp::Time&, const rclcpp::Duration&) override
  {
    size_t k = 0;
    bool any = false;
    for (const auto& j : joints_)
    {
      if (j.commanded())
      {
        command_msg_.position[k] = j.position_commanded ? j.command : kNaN;
        command_msg_.velocity[k] = j.velocity_commanded ? j.velocity_command : kNaN;
        any = any || !std::isnan(command_msg_.position[k]) || !std::isnan(command_msg_.velocity[k]);
        k++;
      }
    }
    if (any && command_pub_)
    {
      command_pub_->publish(command_msg_);
    }
    return return_type::OK;
  }

private:
  static constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

  struct Joint
  {
    std::string name;
    bool position_commanded{ false };
    bool velocity_commanded{ false };
    size_t index{ 0 };
    double position{ 0.0 };
    double velocity{ 0.0 };
    double effort{ 0.0 };
    double command{ kNaN };           // position
    double velocity_command{ kNaN };  // velocity
    bool commanded() const
    {
      return position_commanded || velocity_commanded;
    }
  };

  // Hold where the entity is: position commands at the current positions, velocity commands at rest
  void hold()
  {
    for (auto& j : joints_)
    {
      j.command = j.position;
      j.velocity_command = 0.0;
    }
  }

  // latest_ -> joint values (call with state_mutex_ held)
  void copy_state()
  {
    for (auto& j : joints_)
    {
      j.position = latest_.position[j.index];
      j.velocity = j.index < latest_.velocity.size() ? latest_.velocity[j.index] : 0.0;
      j.effort = j.index < latest_.effort.size() ? latest_.effort[j.index] : 0.0;
    }
  }

  void stop_node()
  {
    if (executor_)
    {
      executor_->cancel();
    }
    if (executor_thread_.joinable())
    {
      executor_thread_.join();
    }
    state_sub_.reset();
    command_pub_.reset();
    executor_.reset();
    node_.reset();
  }

  std::string entity_;
  std::string server_;
  double state_timeout_{ 30.0 };
  std::vector<Joint> joints_;

  rclcpp::Node::SharedPtr node_;
  std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> executor_;
  std::thread executor_thread_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr command_pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr state_sub_;

  std::mutex state_mutex_;
  sensor_msgs::msg::JointState latest_;
  std::vector<std::string> state_names_;
  std::atomic<bool> have_state_{ false };
  sensor_msgs::msg::JointState command_msg_;
};

}  // namespace mujoco_ros2_control

PLUGINLIB_EXPORT_CLASS(mujoco_ros2_control::SimEntitySystem, hardware_interface::SystemInterface)
