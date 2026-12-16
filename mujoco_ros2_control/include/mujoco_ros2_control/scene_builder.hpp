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

#pragma once

#include <array>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>

namespace mujoco_ros2_control
{

/**
 * @brief A robot (or object) MJCF spawned into a world at a pose.
 *
 * Every element of the entity is named "<name>/<original name>" in the scene, so several copies of one robot can
 * coexist. The entity's own keyframes are not carried into the scene: `apply_entity_keyframe` sets them by name.
 */
/// A parsed MJCF, shared read-only between rebuilds (each build works on a copy).
using SpecHandle = std::shared_ptr<const mjSpec>;

/**
 * @brief Parse an MJCF file, or `xml` when non-empty (relative assets then resolve from `file`'s directory).
 *
 * Retries the parse when MuJoCo reports "unknown error in attribute": MuJoCo 3.12 checks errno after a
 * reallocation in StringToVector, and glibc may leave errno set there in multithreaded processes, so a valid
 * attribute is rejected at random. Returns nullptr with `error` set on failure.
 */
SpecHandle parse_mjcf(const std::string& file, const std::string& xml, std::string& error);

struct SceneEntity
{
  std::string name;
  std::string file;           ///< MJCF path; used when `xml` is empty
  std::string xml;            ///< MJCF content (SpawnEntity resource_string); asset paths resolve from `file`'s dir
  SpecHandle spec;            ///< pre-parsed MJCF (parse_mjcf); when set, `file` and `xml` are not read again
  std::array<double, 3> pos{ { 0.0, 0.0, 0.0 } };
  std::array<double, 4> quat{ { 1.0, 0.0, 0.0, 0.0 } };  ///< w x y z
  std::string keyframe{ "home" };                    ///< applied at spawn when the MJCF has it
};

struct SceneOptions
{
  /// Integrator for the whole scene ("" = the world's own): euler | rk4 | implicit | implicitfast
  std::string integrator;
  /// Top-level bodies of the world left out of the scene (deleted world objects); unknown names are ignored
  std::set<std::string> removed_world_bodies;
  /// Time constant [s] of a first-order filter on the target of every entity position actuator without dynamics
  /// (0 = none). Remote commands arrive in irregular steps; a servo does not jump to each new target either.
  double command_filter{ 0.0 };
  /// Camera near clipping distance [m] for every camera (0 = MuJoCo's own, 1 % of the model extent: in a room-sized
  /// world that hides a wrist camera's fingers and held object). Set after every compile, as the extent changes.
  double camera_near{ 0.0 };
};

/// "<entity name>/": the prefix of every element of an entity in the scene.
std::string entity_prefix(const std::string& entity_name);

/**
 * @brief Compile the world MJCF with the entities attached at their poses.
 *
 * The scene is rebuilt from the files every time instead of editing one long-lived mjSpec: deleting attached
 * subtrees with mjs_delete corrupted the spec (MuJoCo 3.12), and mj_recompile left mjData kinematics stale.
 *
 * @return The new model (caller owns it), or nullptr with `error` set.
 */
mjModel* build_scene(const std::string& world_file, const std::vector<SceneEntity>& entities,
                     const SceneOptions& options, std::string& error);

/// As above, from a pre-parsed world (parse_mjcf).
mjModel* build_scene(const SpecHandle& world, const std::vector<SceneEntity>& entities, const SceneOptions& options,
                     std::string& error);

/**
 * @brief New data for `new_model` carrying the state of (`old_model`, `old_data`) by name.
 *
 * Copies time, joint positions and velocities (joints matched by name, unnamed ones by body name and index),
 * actuator controls and activations, and mocap poses; elements without a match keep the new model's defaults, except
 * a command filter's state, which starts at its actuator's control.
 * A null `old_data` gives fresh data. Runs mj_forward. The caller owns the result.
 */
mjData* carry_state(const mjModel* old_model, const mjData* old_data, const mjModel* new_model);

/**
 * @brief Apply the entity's own keyframe (`entity.keyframe` in its MJCF) to its joints and position actuators.
 *
 * Hinge and slide joints take the keyframe position; actuators take the keyframe position of the joint they drive,
 * so position actuators hold the pose (a command filter's state starts there too). Free and ball joints keep their
 * spawn pose. Runs mj_forward.
 *
 * @return false with `error` set when the MJCF cannot be loaded; true (and nothing changes) when it has no such key.
 */
bool apply_entity_keyframe(const SceneEntity& entity, const mjModel* model, mjData* data, std::string& error);

/// Body id of the entity's root body (the first body of its MJCF), or -1.
int entity_root_body(const mjModel* model, const std::string& entity_name);

/// True when the body's first joint is a free joint (its pose lives in qpos).
bool has_free_joint(const mjModel* model, int body);

/// Children of the world body with a free joint (movable objects of the world or of entities), in body order.
std::vector<int> free_bodies(const mjModel* model);

/**
 * @brief Pose of the entity's root body in its own model frame (`pos`, `quat` w x y z): the root's MJCF pos and
 * orientation (euler / axisangle resolved). The entity pose (spawn, get / set state) is this frame's world pose.
 *
 * @return false with `error` set when the MJCF cannot be loaded or has no body.
 */
bool entity_root_offset(const SceneEntity& entity, double pos[3], double quat[4], std::string& error);

/// World pose of a root body at local `off_pos` / `off_quat` in a model frame at world `frame_pos` / `frame_quat`.
void frame_to_body(const double off_pos[3], const double off_quat[4], const double frame_pos[3],
                   const double frame_quat[4], double body_pos[3], double body_quat[4]);

/// The model frame's world pose from its root body's (the inverse of frame_to_body).
void body_to_frame(const double off_pos[3], const double off_quat[4], const double body_pos[3],
                   const double body_quat[4], double frame_pos[3], double frame_quat[4]);

/**
 * @brief Set the world pose and twist of a body with a free joint and run mj_forward.
 *
 * `linear` and `angular` are in the world frame (angular is converted to the free joint's body-frame velocity).
 */
void set_free_body_state(const mjModel* model, mjData* data, int body, const double pos[3], const double quat[4],
                         const double linear[3], const double angular[3]);

/// A hinge or slide joint of an entity, with the scene addresses needed to read and command it.
struct EntityJoint
{
  std::string name;  ///< without the entity prefix (the robot's own joint name)
  int id{ -1 };
  int qposadr{ -1 };
  int dofadr{ -1 };
  std::vector<int> position_actuators;  ///< actuators that track a position of this joint
  std::vector<int> velocity_actuators;  ///< actuators that track a velocity of this joint
};

/// Registers the MuJoCo plugin libraries (MUJOCO_PLUGIN_PATH, the mujoco_plugins ament resources, the stock
/// plugin directory) once per process; MJCF that uses a plugin (e.g. mujoco.plugin.lidar) needs it before parsing.
/// Defined with the plugin loader in mujoco_simulation.cpp.
void load_mujoco_plugin_libraries();

/// The entity's hinge and slide joints in model order.
std::vector<EntityJoint> entity_joints(const mjModel* model, const std::string& entity_name);

/// True for a joint actuator with a position-like affine bias (MJCF <position>, or <general> set up as one).
bool is_position_actuator(const mjModel* model, int actuator);

/// True for a joint actuator with a velocity-only affine bias (MJCF <velocity>, or <general> set up as one).
bool is_velocity_actuator(const mjModel* model, int actuator);

}  // namespace mujoco_ros2_control
