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

#include "mujoco_ros2_control/scene_builder.hpp"

#include <map>
#include <memory>

namespace mujoco_ros2_control
{

namespace
{

constexpr int kErrorLength = 2048;

struct SpecDeleter
{
  void operator()(mjSpec* s) const
  {
    mj_deleteSpec(s);
  }
};
using SpecPtr = std::unique_ptr<mjSpec, SpecDeleter>;

struct ModelDeleter
{
  void operator()(mjModel* m) const
  {
    mj_deleteModel(m);
  }
};
using ModelPtr = std::unique_ptr<mjModel, ModelDeleter>;

SpecPtr copy_or_parse(const SceneEntity& entity, std::string& error)
{
  SpecHandle spec = entity.spec ? entity.spec : parse_mjcf(entity.file, entity.xml, error);
  if (!spec)
  {
    error = "entity '" + entity.name + "': " + error;
    return nullptr;
  }
  SpecPtr copy(mj_copySpec(spec.get()));
  if (!copy)
  {
    error = "entity '" + entity.name + "': could not copy its spec";
  }
  return copy;
}

// Every position actuator (joint transmission, affine bias with a position term) without dynamics of its own follows
// its target through an exact first-order filter of time constant tau
void filter_position_targets(mjSpec* spec, double tau)
{
  for (mjsElement* e = mjs_firstElement(spec, mjOBJ_ACTUATOR); e; e = mjs_nextElement(spec, e))
  {
    mjsActuator* a = mjs_asActuator(e);
    if (a->trntype == mjTRN_JOINT && a->biastype == mjBIAS_AFFINE && a->biasprm[1] != 0 && a->dyntype == mjDYN_NONE)
    {
      a->dyntype = mjDYN_FILTEREXACT;
      a->dynprm[0] = tau;
    }
  }
}

// A command filter's state at its actuator's control: a new target starts from where the actuator already holds
void settle_filter(const mjModel* model, mjData* data, int actuator)
{
  if (model->actuator_dyntype[actuator] == mjDYN_FILTEREXACT && model->actuator_actnum[actuator] == 1)
  {
    data->act[model->actuator_actadr[actuator]] = data->ctrl[actuator];
  }
}

// The entity's root body (first body of its MJCF) and its own orientation as a quaternion; euler / axisangle / ...
// are resolved and the root switched to quat, so a composed quat is what compiles
mjsBody* root_body(mjSpec* spec, const std::string& entity_name, double quat[4], std::string& error)
{
  mjsElement* first = mjs_firstChild(mjs_findBody(spec, "world"), mjOBJ_BODY, 0);
  mjsBody* root = first ? mjs_asBody(first) : nullptr;
  if (!root)
  {
    error = "entity '" + entity_name + "' has no body";
    return nullptr;
  }
  if (root->alt.type == mjORIENTATION_QUAT)
  {
    mju_copy4(quat, root->quat);
  }
  else if (const char* err = mjs_resolveOrientation(quat, spec->compiler.degree, spec->compiler.eulerseq, &root->alt))
  {
    error = "entity '" + entity_name + "' root orientation: " + err;
    return nullptr;
  }
  mju_normalize4(quat);
  root->alt.type = mjORIENTATION_QUAT;
  return root;
}

int integrator_from_name(const std::string& name)
{
  static const std::map<std::string, int> names{ { "euler", mjINT_EULER },
                                                 { "rk4", mjINT_RK4 },
                                                 { "implicit", mjINT_IMPLICIT },
                                                 { "implicitfast", mjINT_IMPLICITFAST } };
  const auto it = names.find(name);
  return it == names.end() ? -1 : it->second;
}

// Joint key that survives recompiles: its name, or "<body name>#<index in body>" when unnamed.
std::string joint_key(const mjModel* m, int j)
{
  const char* name = mj_id2name(m, mjOBJ_JOINT, j);
  if (name && *name)
  {
    return name;
  }
  const int body = m->jnt_bodyid[j];
  const char* body_name = mj_id2name(m, mjOBJ_BODY, body);
  return std::string(body_name ? body_name : "") + "#" + std::to_string(j - m->body_jntadr[body]);
}

int joint_qpos_size(int type)
{
  return type == mjJNT_FREE ? 7 : type == mjJNT_BALL ? 4 : 1;
}

int joint_dof_size(int type)
{
  return type == mjJNT_FREE ? 6 : type == mjJNT_BALL ? 3 : 1;
}

}  // namespace

std::string entity_prefix(const std::string& entity_name)
{
  return entity_name + "/";
}

SpecHandle parse_mjcf(const std::string& file, const std::string& xml, std::string& error)
{
  constexpr int kAttempts = 5;
  for (int attempt = 0; attempt < kAttempts; attempt++)
  {
    char buf[kErrorLength] = "";
    mjSpec* spec = xml.empty() ? mj_parseXML(file.c_str(), nullptr, buf, kErrorLength) :
                                 mj_parseXMLString(xml.c_str(), nullptr, buf, kErrorLength);
    if (spec)
    {
      if (!xml.empty() && !file.empty())
      {
        const auto slash = file.find_last_of('/');
        if (slash != std::string::npos)
        {
          mjs_setString(spec->modelfiledir, file.substr(0, slash + 1).c_str());
        }
      }
      return SpecHandle(spec, [](const mjSpec* s) { mj_deleteSpec(const_cast<mjSpec*>(s)); });
    }
    error = buf;
    if (error.find("unknown error in attribute") == std::string::npos)
    {
      break;
    }
  }
  return nullptr;
}

mjModel* build_scene(const std::string& world_file, const std::vector<SceneEntity>& entities,
                     const SceneOptions& options, std::string& error)
{
  const SpecHandle world = parse_mjcf(world_file, "", error);
  if (!world)
  {
    error = "world '" + world_file + "': " + error;
    return nullptr;
  }
  return build_scene(world, entities, options, error);
}

mjModel* build_scene(const SpecHandle& world_spec, const std::vector<SceneEntity>& entities,
                     const SceneOptions& options, std::string& error)
{
  SpecPtr world(world_spec ? mj_copySpec(world_spec.get()) : nullptr);
  if (!world)
  {
    error = "no world spec";
    return nullptr;
  }
  if (!options.integrator.empty())
  {
    const int integrator = integrator_from_name(options.integrator);
    if (integrator < 0)
    {
      error = "unknown integrator '" + options.integrator + "'";
      return nullptr;
    }
    world->option.integrator = integrator;
  }
  // Deleting from this fresh copy is safe (deleting attached subtrees in place was not, see build_scene's doc)
  for (const auto& name : options.removed_world_bodies)
  {
    mjsBody* body = mjs_findBody(world.get(), name.c_str());
    if (body && mjs_getParent(body->element) == mjs_findBody(world.get(), "world") && mjs_delete(world.get(), body->element))
    {
      error = "removing world body '" + name + "': " + mjs_getError(world.get());
      return nullptr;
    }
  }
  // Attach copies the entity, so its spec can be freed right after
  mjs_setDeepCopy(world.get(), 1);
  mjsBody* world_body = mjs_findBody(world.get(), "world");

  for (const auto& entity : entities)
  {
    SpecPtr spec = copy_or_parse(entity, error);
    if (!spec)
    {
      return nullptr;
    }
    if (options.command_filter > 0.0)
    {
      filter_position_targets(spec.get(), options.command_filter);
    }
    // Keyframes are sized for the entity alone; apply_entity_keyframe sets them in the scene instead
    for (mjsElement* key = mjs_firstElement(spec.get(), mjOBJ_KEY); key; key = mjs_firstElement(spec.get(), mjOBJ_KEY))
    {
      mjs_delete(spec.get(), key);
    }
    mjtNum own[4];
    mjsBody* root = root_body(spec.get(), entity.name, own, error);
    if (!root)
    {
      return nullptr;
    }
    // The spawn pose composed with the root body's own pose (the attach frame's pose is not applied in MuJoCo 3.12)
    mjtNum pos[3], quat[4];
    mju_rotVecQuat(pos, root->pos, entity.quat.data());
    for (int i = 0; i < 3; i++)
    {
      root->pos[i] = entity.pos[i] + pos[i];
    }
    mju_mulQuat(quat, entity.quat.data(), own);
    mju_normalize4(quat);
    for (int i = 0; i < 4; i++)
    {
      root->quat[i] = quat[i];
    }
    mjsFrame* frame = mjs_addFrame(world_body, nullptr);
    if (!mjs_attach(frame->element, root->element, entity_prefix(entity.name).c_str(), ""))
    {
      error = "attaching '" + entity.name + "': " + mjs_getError(world.get());
      return nullptr;
    }
  }

  mjModel* model = mj_compile(world.get(), nullptr);
  if (!model)
  {
    error = std::string("compile: ") + mjs_getError(world.get());
  }
  else if (options.camera_near > 0.0 && model->stat.extent > 0.0)
  {
    model->vis.map.znear = static_cast<float>(options.camera_near / model->stat.extent);  // znear is relative
  }
  return model;
}

mjData* carry_state(const mjModel* old_model, const mjData* old_data, const mjModel* new_model)
{
  mjData* data = mj_makeData(new_model);
  if (!data)
  {
    return nullptr;
  }
  if (old_model && old_data)
  {
    data->time = old_data->time;

    std::map<std::string, int> old_joints;
    for (int j = 0; j < old_model->njnt; j++)
    {
      old_joints.emplace(joint_key(old_model, j), j);
    }
    for (int j = 0; j < new_model->njnt; j++)
    {
      const auto it = old_joints.find(joint_key(new_model, j));
      if (it == old_joints.end() || old_model->jnt_type[it->second] != new_model->jnt_type[j])
      {
        continue;
      }
      const int type = new_model->jnt_type[j];
      mju_copy(data->qpos + new_model->jnt_qposadr[j], old_data->qpos + old_model->jnt_qposadr[it->second],
               joint_qpos_size(type));
      mju_copy(data->qvel + new_model->jnt_dofadr[j], old_data->qvel + old_model->jnt_dofadr[it->second],
               joint_dof_size(type));
    }

    for (int a = 0; a < new_model->nu; a++)
    {
      const char* name = mj_id2name(new_model, mjOBJ_ACTUATOR, a);
      const int old_a = name ? mj_name2id(old_model, mjOBJ_ACTUATOR, name) : -1;
      if (old_a < 0)
      {
        continue;
      }
      data->ctrl[a] = old_data->ctrl[old_a];
      const int n = new_model->actuator_actnum[a];
      if (n > 0 && old_model->actuator_actnum[old_a] == n)
      {
        mju_copy(data->act + new_model->actuator_actadr[a], old_data->act + old_model->actuator_actadr[old_a], n);
      }
      else
      {
        settle_filter(new_model, data, a);
      }
    }

    for (int b = 0; b < new_model->nbody; b++)
    {
      const int mocap = new_model->body_mocapid[b];
      const char* name = mj_id2name(new_model, mjOBJ_BODY, b);
      const int old_b = (mocap >= 0 && name) ? mj_name2id(old_model, mjOBJ_BODY, name) : -1;
      if (old_b < 0 || old_model->body_mocapid[old_b] < 0)
      {
        continue;
      }
      mju_copy3(data->mocap_pos + 3 * mocap, old_data->mocap_pos + 3 * old_model->body_mocapid[old_b]);
      mju_copy4(data->mocap_quat + 4 * mocap, old_data->mocap_quat + 4 * old_model->body_mocapid[old_b]);
    }
  }
  mj_forward(new_model, data);
  return data;
}

bool apply_entity_keyframe(const SceneEntity& entity, const mjModel* model, mjData* data, std::string& error)
{
  if (entity.keyframe.empty())
  {
    return true;
  }
  SpecPtr spec = copy_or_parse(entity, error);
  if (!spec)
  {
    return false;
  }
  ModelPtr own(mj_compile(spec.get(), nullptr));
  if (!own)
  {
    error = "entity '" + entity.name + "': " + mjs_getError(spec.get());
    return false;
  }
  const int key = mj_name2id(own.get(), mjOBJ_KEY, entity.keyframe.c_str());
  if (key < 0)
  {
    return true;
  }
  const mjtNum* key_qpos = own->key_qpos + key * own->nq;
  const std::string prefix = entity_prefix(entity.name);
  for (int j = 0; j < own->njnt; j++)
  {
    const int type = own->jnt_type[j];
    const char* name = mj_id2name(own.get(), mjOBJ_JOINT, j);
    if (type == mjJNT_FREE || type == mjJNT_BALL || !name)
    {
      continue;
    }
    const int scene_j = mj_name2id(model, mjOBJ_JOINT, (prefix + name).c_str());
    if (scene_j >= 0)
    {
      data->qpos[model->jnt_qposadr[scene_j]] = key_qpos[own->jnt_qposadr[j]];
    }
  }
  for (int a = 0; a < own->nu; a++)
  {
    const char* name = mj_id2name(own.get(), mjOBJ_ACTUATOR, a);
    const int scene_a = name ? mj_name2id(model, mjOBJ_ACTUATOR, (prefix + name).c_str()) : -1;
    if (scene_a < 0)
    {
      continue;
    }
    // Position-like actuators (affine bias with a position term) hold the keyframe pose of their joint;
    // every other actuator takes the keyframe's own ctrl
    data->ctrl[scene_a] = is_position_actuator(own.get(), a) ? key_qpos[own->jnt_qposadr[own->actuator_trnid[2 * a]]] :
                                                                own->key_ctrl[key * own->nu + a];
    settle_filter(model, data, scene_a);
  }
  mj_forward(model, data);
  return true;
}

int entity_root_body(const mjModel* model, const std::string& entity_name)
{
  const std::string prefix = entity_prefix(entity_name);
  for (int b = 1; b < model->nbody; b++)
  {
    const char* name = mj_id2name(model, mjOBJ_BODY, b);
    if (model->body_parentid[b] == 0 && name && std::string(name).rfind(prefix, 0) == 0)
    {
      return b;
    }
  }
  return -1;
}

bool has_free_joint(const mjModel* model, int body)
{
  return body > 0 && body < model->nbody && model->body_jntnum[body] > 0 &&
         model->jnt_type[model->body_jntadr[body]] == mjJNT_FREE;
}

std::vector<int> free_bodies(const mjModel* model)
{
  std::vector<int> bodies;
  for (int b = 1; b < model->nbody; b++)
  {
    if (model->body_parentid[b] == 0 && has_free_joint(model, b))
    {
      bodies.push_back(b);
    }
  }
  return bodies;
}

bool entity_root_offset(const SceneEntity& entity, double pos[3], double quat[4], std::string& error)
{
  SpecPtr spec = copy_or_parse(entity, error);
  if (!spec)
  {
    return false;
  }
  mjsBody* root = root_body(spec.get(), entity.name, quat, error);
  if (!root)
  {
    return false;
  }
  mju_copy3(pos, root->pos);
  return true;
}

void frame_to_body(const double off_pos[3], const double off_quat[4], const double frame_pos[3],
                   const double frame_quat[4], double body_pos[3], double body_quat[4])
{
  mjtNum offset[3];
  mju_rotVecQuat(offset, off_pos, frame_quat);
  mju_add3(body_pos, frame_pos, offset);
  mju_mulQuat(body_quat, frame_quat, off_quat);
  mju_normalize4(body_quat);
}

void body_to_frame(const double off_pos[3], const double off_quat[4], const double body_pos[3],
                   const double body_quat[4], double frame_pos[3], double frame_quat[4])
{
  mjtNum inv[4], offset[3];
  mju_negQuat(inv, off_quat);
  mju_mulQuat(frame_quat, body_quat, inv);
  mju_normalize4(frame_quat);
  mju_rotVecQuat(offset, off_pos, frame_quat);
  mju_sub3(frame_pos, body_pos, offset);
}

void set_free_body_state(const mjModel* model, mjData* data, int body, const double pos[3], const double quat[4],
                         const double linear[3], const double angular[3])
{
  const int j = model->body_jntadr[body];
  mjtNum* qpos = data->qpos + model->jnt_qposadr[j];
  mjtNum* qvel = data->qvel + model->jnt_dofadr[j];
  mju_copy3(qpos, pos);
  mju_copy4(qpos + 3, quat);
  mju_normalize4(qpos + 3);
  // Free joint velocity: linear in the world frame, angular in the body frame
  mjtNum inv[4];
  mju_negQuat(inv, qpos + 3);
  mju_copy3(qvel, linear);
  mju_rotVecQuat(qvel + 3, angular, inv);
  mj_forward(model, data);
}

bool is_position_actuator(const mjModel* model, int actuator)
{
  if (model->actuator_trntype[actuator] != mjTRN_JOINT || model->actuator_biastype[actuator] != mjBIAS_AFFINE ||
      model->actuator_biasprm[actuator * mjNBIAS + 1] == 0)
  {
    return false;
  }
  const int type = model->jnt_type[model->actuator_trnid[2 * actuator]];
  return type == mjJNT_HINGE || type == mjJNT_SLIDE;
}

bool is_velocity_actuator(const mjModel* model, int actuator)
{
  if (model->actuator_trntype[actuator] != mjTRN_JOINT || model->actuator_biastype[actuator] != mjBIAS_AFFINE ||
      model->actuator_biasprm[actuator * mjNBIAS + 1] != 0 || model->actuator_biasprm[actuator * mjNBIAS + 2] == 0)
  {
    return false;
  }
  const int type = model->jnt_type[model->actuator_trnid[2 * actuator]];
  return type == mjJNT_HINGE || type == mjJNT_SLIDE;
}

std::vector<EntityJoint> entity_joints(const mjModel* model, const std::string& entity_name)
{
  const std::string prefix = entity_prefix(entity_name);
  std::vector<EntityJoint> joints;
  std::map<int, size_t> by_id;
  for (int j = 0; j < model->njnt; j++)
  {
    const char* name = mj_id2name(model, mjOBJ_JOINT, j);
    const int type = model->jnt_type[j];
    if (!name || std::string(name).rfind(prefix, 0) != 0 || (type != mjJNT_HINGE && type != mjJNT_SLIDE))
    {
      continue;
    }
    by_id[j] = joints.size();
    joints.push_back({ std::string(name).substr(prefix.size()), j, model->jnt_qposadr[j], model->jnt_dofadr[j], {} });
  }
  for (int a = 0; a < model->nu; a++)
  {
    const auto it = model->actuator_trntype[a] == mjTRN_JOINT ? by_id.find(model->actuator_trnid[2 * a]) : by_id.end();
    if (it == by_id.end())
    {
      continue;
    }
    if (is_position_actuator(model, a))
    {
      joints[it->second].position_actuators.push_back(a);
    }
    else if (is_velocity_actuator(model, a))
    {
      joints[it->second].velocity_actuators.push_back(a);
    }
  }
  return joints;
}

}  // namespace mujoco_ros2_control
