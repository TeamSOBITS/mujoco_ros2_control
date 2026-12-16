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

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "mujoco_ros2_control/scene_builder.hpp"

namespace fs = std::filesystem;
using mujoco_ros2_control::SceneEntity;
using mujoco_ros2_control::SceneOptions;

namespace
{

constexpr char kWorld[] = R"(<mujoco model="world">
  <option timestep="0.002"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="box" pos="1 0 0.5">
      <freejoint name="box_joint"/>
      <geom type="box" size="0.05 0.05 0.05" mass="0.2"/>
    </body>
  </worldbody>
</mujoco>)";

// Fixed base 0.1 m up, a slide on a position actuator and a hinge on a motor and a velocity actuator; "home" key
constexpr char kBot[] = R"(<mujoco model="bot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.1">
      <geom type="box" size="0.1 0.1 0.05" mass="1"/>
      <body name="link" pos="0 0 0.1">
        <joint name="slide" type="slide" axis="0 0 1" range="0 1"/>
        <geom type="sphere" size="0.05" mass="0.1"/>
        <body name="arm">
          <joint name="hinge" axis="0 0 1" range="-3 3"/>
          <geom type="capsule" size="0.02" fromto="0 0 0 0.2 0 0" mass="0.1"/>
          <camera name="cam" pos="0.2 0 0"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="slide_pos" joint="slide" kp="100" kv="10"/>
    <motor name="hinge_motor" joint="hinge"/>
    <velocity name="hinge_vel" joint="hinge" kv="1"/>
  </actuator>
  <keyframe>
    <key name="home" qpos="0.5 0.3" ctrl="0.4 0.2 0"/>
  </keyframe>
</mujoco>)";

class SceneBuilderTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    dir_ = fs::temp_directory_path() / ("scene_builder_test_" + std::to_string(::getpid()));
    fs::create_directories(dir_);
    world_ = write("world.xml", kWorld);
    bot_ = write("bot.xml", kBot);
  }

  void TearDown() override
  {
    if (data_)
    {
      mj_deleteData(data_);
    }
    if (model_)
    {
      mj_deleteModel(model_);
    }
    fs::remove_all(dir_);
  }

  std::string write(const std::string& name, const char* content)
  {
    const auto path = (dir_ / name).string();
    std::ofstream(path) << content;
    return path;
  }

  SceneEntity bot(const std::string& name, double x, double y, double yaw)
  {
    SceneEntity e;
    e.name = name;
    e.file = bot_;
    e.pos = { { x, y, 0.0 } };
    e.quat = { { std::cos(yaw / 2), 0.0, 0.0, std::sin(yaw / 2) } };
    return e;
  }

  // Rebuild the scene with `entities`, carrying the running state; keyframes for `spawned`
  void rebuild(const std::vector<SceneEntity>& entities, const std::vector<SceneEntity>& spawned = {})
  {
    std::string error;
    mjModel* model = mujoco_ros2_control::build_scene(world_, entities, options_, error);
    ASSERT_NE(model, nullptr) << error;
    mjData* data = mujoco_ros2_control::carry_state(model_, data_, model);
    ASSERT_NE(data, nullptr);
    for (const auto& e : spawned)
    {
      ASSERT_TRUE(mujoco_ros2_control::apply_entity_keyframe(e, model, data, error)) << error;
    }
    if (data_)
    {
      mj_deleteData(data_);
    }
    if (model_)
    {
      mj_deleteModel(model_);
    }
    model_ = model;
    data_ = data;
  }

  void step(int n)
  {
    for (int i = 0; i < n; i++)
    {
      mj_step(model_, data_);
    }
  }

  double qpos(const std::string& joint) const
  {
    const int j = mj_name2id(model_, mjOBJ_JOINT, joint.c_str());
    EXPECT_GE(j, 0) << joint;
    return j < 0 ? NAN : data_->qpos[model_->jnt_qposadr[j]];
  }

  const mjtNum* box() const
  {
    return data_->qpos + model_->jnt_qposadr[mj_name2id(model_, mjOBJ_JOINT, "box_joint")];
  }

  fs::path dir_;
  std::string world_, bot_;
  SceneOptions options_;
  mjModel* model_{ nullptr };
  mjData* data_{ nullptr };
};

TEST_F(SceneBuilderTest, WorldAloneCompiles)
{
  rebuild({});
  EXPECT_EQ(model_->njnt, 1);
  step(500);
  EXPECT_NEAR(box()[2], 0.05, 0.002);  // the box fell to the floor
}

TEST_F(SceneBuilderTest, EntityIsPlacedAtThePoseComposedWithItsRoot)
{
  const auto a = bot("a", 1.0, 2.0, M_PI / 2);
  rebuild({ a }, { a });
  const int root = mujoco_ros2_control::entity_root_body(model_, "a");
  ASSERT_GE(root, 0);
  EXPECT_STREQ(mj_id2name(model_, mjOBJ_BODY, root), "a/base");
  EXPECT_NEAR(data_->xpos[3 * root + 0], 1.0, 1e-9);
  EXPECT_NEAR(data_->xpos[3 * root + 1], 2.0, 1e-9);
  EXPECT_NEAR(data_->xpos[3 * root + 2], 0.1, 1e-9);  // the root's own 0.1 m is kept
  // yaw 90 deg: the arm (along +x at hinge 0.3 rad) points mostly along +y
  const int cam = mj_name2id(model_, mjOBJ_CAMERA, "a/cam");
  ASSERT_GE(cam, 0);
  EXPECT_NEAR(data_->cam_xpos[3 * cam + 0], 1.0 - 0.2 * std::sin(0.3), 1e-6);
  EXPECT_NEAR(data_->cam_xpos[3 * cam + 1], 2.0 + 0.2 * std::cos(0.3), 1e-6);
}

TEST_F(SceneBuilderTest, KeyframeSetsJointsAndActuators)
{
  const auto a = bot("a", 0.0, 0.0, 0.0);
  rebuild({ a }, { a });
  EXPECT_DOUBLE_EQ(qpos("a/slide"), 0.5);
  EXPECT_DOUBLE_EQ(qpos("a/hinge"), 0.3);
  // position actuator holds the key pose; the motor takes the key's ctrl
  EXPECT_DOUBLE_EQ(data_->ctrl[mj_name2id(model_, mjOBJ_ACTUATOR, "a/slide_pos")], 0.5);
  EXPECT_DOUBLE_EQ(data_->ctrl[mj_name2id(model_, mjOBJ_ACTUATOR, "a/hinge_motor")], 0.2);
  EXPECT_EQ(model_->nkey, 0);  // the entity's keys are not copied into the scene
}

TEST_F(SceneBuilderTest, SpawnKeepsTheRunningWorldState)
{
  rebuild({});
  step(500);
  const double t = data_->time;
  const std::vector<double> before(box(), box() + 7);
  const auto a = bot("a", -1.0, 0.0, 0.0);
  rebuild({ a }, { a });
  EXPECT_DOUBLE_EQ(data_->time, t);
  for (int i = 0; i < 7; i++)
  {
    EXPECT_DOUBLE_EQ(box()[i], before[i]) << i;
  }
}

TEST_F(SceneBuilderTest, DeleteKeepsTheOtherEntitiesState)
{
  const auto a = bot("a", -1.0, 0.0, 0.0);
  const auto b = bot("b", -2.0, 0.0, 0.0);
  rebuild({ a, b }, { a, b });
  data_->ctrl[mj_name2id(model_, mjOBJ_ACTUATOR, "b/slide_pos")] = 0.8;
  step(1000);
  const double slide_b = qpos("b/slide");
  EXPECT_NEAR(slide_b, 0.8, 0.02);
  // a's joints come first in qpos: deleting it shifts b's addresses
  rebuild({ b });
  EXPECT_EQ(mj_name2id(model_, mjOBJ_JOINT, "a/slide"), -1);
  EXPECT_DOUBLE_EQ(qpos("b/slide"), slide_b);
  EXPECT_DOUBLE_EQ(data_->ctrl[mj_name2id(model_, mjOBJ_ACTUATOR, "b/slide_pos")], 0.8);
  step(100);
  EXPECT_NEAR(qpos("b/slide"), 0.8, 0.02);  // still held, no jump
}

TEST_F(SceneBuilderTest, RespawnUnderTheSameNameStartsFromItsKeyframe)
{
  const auto a = bot("a", 0.0, 0.0, 0.0);
  rebuild({ a }, { a });
  data_->ctrl[mj_name2id(model_, mjOBJ_ACTUATOR, "a/slide_pos")] = 0.9;
  step(1000);
  rebuild({});
  rebuild({ a }, { a });
  EXPECT_DOUBLE_EQ(qpos("a/slide"), 0.5);
}

TEST_F(SceneBuilderTest, StringResourceIsSpawnedLikeAFile)
{
  SceneEntity a = bot("a", 0.0, 0.0, 0.0);
  a.xml = kBot;
  a.file.clear();
  rebuild({ a }, { a });
  EXPECT_DOUBLE_EQ(qpos("a/slide"), 0.5);
}

TEST_F(SceneBuilderTest, PreParsedSpecsAreReusedUnchanged)
{
  std::string error;
  const auto world = mujoco_ros2_control::parse_mjcf(world_, "", error);
  ASSERT_TRUE(world) << error;
  SceneEntity a = bot("a", 1.0, 2.0, M_PI / 2);
  a.spec = mujoco_ros2_control::parse_mjcf(bot_, "", error);
  ASSERT_TRUE(a.spec) << error;
  a.file = (dir_ / "gone.xml").string();  // never read again
  for (int i = 0; i < 3; i++)
  {
    mjModel* m = mujoco_ros2_control::build_scene(world, { a }, options_, error);
    ASSERT_NE(m, nullptr) << error;
    mjData* d = mj_makeData(m);
    mj_forward(m, d);
    const int root = mujoco_ros2_control::entity_root_body(m, "a");
    EXPECT_NEAR(d->xpos[3 * root + 0], 1.0, 1e-9) << "build " << i;  // the pose is not applied twice
    EXPECT_NEAR(d->xpos[3 * root + 2], 0.1, 1e-9) << "build " << i;
    std::string key_error;
    EXPECT_TRUE(mujoco_ros2_control::apply_entity_keyframe(a, m, d, key_error)) << key_error;
    EXPECT_DOUBLE_EQ(d->qpos[m->jnt_qposadr[mj_name2id(m, mjOBJ_JOINT, "a/slide")]], 0.5);
    mj_deleteData(d);
    mj_deleteModel(m);
  }
}

TEST_F(SceneBuilderTest, EntityJointsListTheRobotsJointsAndTheirActuators)
{
  const auto a = bot("a", 0.0, 0.0, 0.0);
  const auto b = bot("b", 1.0, 0.0, 0.0);
  rebuild({ a, b }, { a, b });
  const auto joints = mujoco_ros2_control::entity_joints(model_, "b");
  ASSERT_EQ(joints.size(), 2u);  // the world's free box and a's joints are not listed
  EXPECT_EQ(joints[0].name, "slide");
  EXPECT_EQ(joints[0].qposadr, model_->jnt_qposadr[mj_name2id(model_, mjOBJ_JOINT, "b/slide")]);
  ASSERT_EQ(joints[0].position_actuators.size(), 1u);
  EXPECT_STREQ(mj_id2name(model_, mjOBJ_ACTUATOR, joints[0].position_actuators[0]), "b/slide_pos");
  EXPECT_TRUE(joints[0].velocity_actuators.empty());  // a position actuator's damping is not a velocity target
  EXPECT_EQ(joints[1].name, "hinge");
  EXPECT_TRUE(joints[1].position_actuators.empty());  // a motor is neither
  ASSERT_EQ(joints[1].velocity_actuators.size(), 1u);
  EXPECT_STREQ(mj_id2name(model_, mjOBJ_ACTUATOR, joints[1].velocity_actuators[0]), "b/hinge_vel");
  EXPECT_TRUE(mujoco_ros2_control::entity_joints(model_, "c").empty());
}

TEST_F(SceneBuilderTest, Errors)
{
  std::string error;
  EXPECT_EQ(mujoco_ros2_control::build_scene(world_, { bot("a", 0, 0, 0), bot("a", 1, 0, 0) }, options_, error),
            nullptr);
  EXPECT_FALSE(error.empty());
  error.clear();
  SceneEntity missing = bot("m", 0, 0, 0);
  missing.file = (dir_ / "missing.xml").string();
  EXPECT_EQ(mujoco_ros2_control::build_scene(world_, { missing }, options_, error), nullptr);
  EXPECT_NE(error.find("'m'"), std::string::npos) << error;
  SceneOptions bad;
  bad.integrator = "leapfrog";
  error.clear();
  EXPECT_EQ(mujoco_ros2_control::build_scene(world_, {}, bad, error), nullptr);
  EXPECT_NE(error.find("leapfrog"), std::string::npos) << error;
}

TEST_F(SceneBuilderTest, IntegratorOverride)
{
  options_.integrator = "implicitfast";
  rebuild({});
  EXPECT_EQ(model_->opt.integrator, mjINT_IMPLICITFAST);
}

TEST_F(SceneBuilderTest, CameraNearIsAbsolute)
{
  rebuild({});
  const double own = model_->vis.map.znear * model_->stat.extent;
  options_.camera_near = 0.01;
  const auto a = bot("a", 5.0, 0.0, 0.0);  // a far entity grows the extent; the near distance stays 1 cm
  rebuild({ a }, { a });
  EXPECT_NEAR(model_->vis.map.znear * model_->stat.extent, 0.01, 1e-6);
  EXPECT_GT(own, 0.0);
}

TEST_F(SceneBuilderTest, CommandFilterSmoothsPositionTargets)
{
  options_.command_filter = 0.02;
  const auto a = bot("a", 0.0, 0.0, 0.0);
  rebuild({ a }, { a });
  const int pos = mj_name2id(model_, mjOBJ_ACTUATOR, "a/slide_pos");
  const int motor = mj_name2id(model_, mjOBJ_ACTUATOR, "a/hinge_motor");
  const int vel = mj_name2id(model_, mjOBJ_ACTUATOR, "a/hinge_vel");
  EXPECT_EQ(model_->actuator_dyntype[pos], mjDYN_FILTEREXACT);
  EXPECT_EQ(model_->actuator_dyntype[motor], mjDYN_NONE);  // only position actuators
  EXPECT_EQ(model_->actuator_dyntype[vel], mjDYN_NONE);
  // the filter starts at the keyframe target, so the spawned pose is held without a transient
  EXPECT_DOUBLE_EQ(data_->act[model_->actuator_actadr[pos]], 0.5);
  // a step to 0.9 reaches 1 - 1/e of the way after one time constant (10 steps of 2 ms)
  data_->ctrl[pos] = 0.9;
  step(10);
  EXPECT_NEAR(data_->act[model_->actuator_actadr[pos]], 0.5 + 0.4 * (1 - std::exp(-1.0)), 0.01);
  // a rebuild keeps the filter state; a respawn of another entity starts its own at its keyframe
  const double held = data_->act[model_->actuator_actadr[pos]];
  const auto b = bot("b", 1.0, 0.0, 0.0);
  rebuild({ a, b }, { b });
  EXPECT_DOUBLE_EQ(data_->act[model_->actuator_actadr[mj_name2id(model_, mjOBJ_ACTUATOR, "a/slide_pos")]], held);
  EXPECT_DOUBLE_EQ(data_->act[model_->actuator_actadr[mj_name2id(model_, mjOBJ_ACTUATOR, "b/slide_pos")]], 0.5);
}

}  // namespace

// Root orientation given as euler (not quat): the spawn yaw still composes with it
TEST_F(SceneBuilderTest, EulerRootComposesWithTheSpawnYaw)
{
  std::string xml = kBot;
  const std::string from = "<body name=\"base\" pos=\"0 0 0.1\">";
  xml.replace(xml.find(from), from.size(), "<body name=\"base\" pos=\"0 0 0.1\" euler=\"0 0 1\">");
  SceneEntity a = bot("a", 0.0, 0.0, 0.5);
  a.file = write("bot_euler.xml", xml.c_str());
  rebuild({ a }, { a });
  const int root = mujoco_ros2_control::entity_root_body(model_, "a");
  const mjtNum* q = data_->xquat + 4 * root;
  EXPECT_NEAR(2.0 * std::atan2(q[3], q[0]), 1.5, 1e-9);  // 0.5 spawn + 1.0 own
  double off_pos[3], off_quat[4];
  std::string error;
  ASSERT_TRUE(mujoco_ros2_control::entity_root_offset(a, off_pos, off_quat, error)) << error;
  EXPECT_NEAR(2.0 * std::atan2(off_quat[3], off_quat[0]), 1.0, 1e-9);  // the offset has the root's own yaw
}

TEST_F(SceneBuilderTest, FreeBodiesAreTheWorldsAndEntitiesMovableRoots)
{
  const auto a = bot("a", 0.0, 0.0, 0.0);
  rebuild({ a }, { a });
  const auto bodies = mujoco_ros2_control::free_bodies(model_);
  ASSERT_EQ(bodies.size(), 1u);  // the box; the bot's root is fixed
  EXPECT_STREQ(mj_id2name(model_, mjOBJ_BODY, bodies[0]), "box");
  EXPECT_TRUE(mujoco_ros2_control::has_free_joint(model_, bodies[0]));
  EXPECT_FALSE(mujoco_ros2_control::has_free_joint(model_, mujoco_ros2_control::entity_root_body(model_, "a")));
}

// The entity pose is its model frame: the spawn pose comes back from the compiled root, and a new frame pose put
// in the scene lands the root where frame_to_body says
TEST_F(SceneBuilderTest, TheEntityPoseIsItsModelFrame)
{
  auto a = bot("a", 1.0, 0.0, 0.3);
  rebuild({ a }, { a });
  std::string error;
  double off_pos[3], off_quat[4];
  ASSERT_TRUE(mujoco_ros2_control::entity_root_offset(a, off_pos, off_quat, error)) << error;
  EXPECT_NEAR(off_pos[2], 0.1, 1e-12);  // kBot's root sits 0.1 m above its model frame
  int root = mujoco_ros2_control::entity_root_body(model_, "a");
  double pos[3], quat[4];
  mujoco_ros2_control::body_to_frame(off_pos, off_quat, data_->xpos + 3 * root, data_->xquat + 4 * root, pos, quat);
  EXPECT_NEAR(pos[0], 1.0, 1e-9);
  EXPECT_NEAR(pos[2], 0.0, 1e-9);
  EXPECT_NEAR(2.0 * std::atan2(quat[3], quat[0]), 0.3, 1e-9);

  const double yaw = -0.7;
  a.pos = { { 2.0, -1.0, 0.4 } };
  a.quat = { { std::cos(yaw / 2), 0.0, 0.0, std::sin(yaw / 2) } };
  double body_pos[3], body_quat[4];
  mujoco_ros2_control::frame_to_body(off_pos, off_quat, a.pos.data(), a.quat.data(), body_pos, body_quat);
  EXPECT_NEAR(body_pos[2], 0.5, 1e-9);
  rebuild({ a });
  root = mujoco_ros2_control::entity_root_body(model_, "a");
  for (int i = 0; i < 3; i++)
  {
    EXPECT_NEAR(data_->xpos[3 * root + i], body_pos[i], 1e-9);
  }
  EXPECT_NEAR(2.0 * std::atan2(data_->xquat[4 * root + 3], data_->xquat[4 * root]), yaw, 1e-9);
  EXPECT_DOUBLE_EQ(qpos("a/slide"), 0.5);  // joints carried
}

TEST_F(SceneBuilderTest, FreeBodyStateIsSetInTheWorldFrame)
{
  rebuild({});
  const int b = mj_name2id(model_, mjOBJ_BODY, "box");
  const double pos[3] = { 0.5, 0.5, 1.0 };
  const double quat[4] = { std::cos(M_PI / 4), 0.0, 0.0, std::sin(M_PI / 4) };  // yaw 90 deg
  const double lin[3] = { 0.1, 0.0, 0.0 };
  const double ang[3] = { 1.0, 0.0, 0.0 };  // about world x = body -y after the yaw
  mujoco_ros2_control::set_free_body_state(model_, data_, b, pos, quat, lin, ang);
  EXPECT_NEAR(data_->xpos[3 * b + 2], 1.0, 1e-9);
  mjtNum vel[6];
  mj_objectVelocity(model_, data_, mjOBJ_BODY, b, vel, 0);
  EXPECT_NEAR(vel[0], 1.0, 1e-9);
  EXPECT_NEAR(vel[1], 0.0, 1e-9);
  EXPECT_NEAR(vel[3], 0.1, 1e-9);
}

TEST_F(SceneBuilderTest, RemovedWorldBodiesAreLeftOutAndComeBack)
{
  const auto a = bot("a", 0.0, 0.0, 0.0);
  rebuild({ a }, { a });
  step(10);
  const double slide = qpos("a/slide");
  options_.removed_world_bodies = { "box", "not_a_body" };
  rebuild({ a });
  EXPECT_LT(mj_name2id(model_, mjOBJ_BODY, "box"), 0);
  EXPECT_DOUBLE_EQ(qpos("a/slide"), slide);  // the rest carried
  options_.removed_world_bodies.clear();
  rebuild({ a });
  EXPECT_GE(mj_name2id(model_, mjOBJ_BODY, "box"), 0);
  EXPECT_NEAR(box()[0], 1.0, 1e-9);  // back at its world pose
}
