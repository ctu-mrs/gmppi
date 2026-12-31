#include <ros/console.h>
#include <ros/package.h>
#include <ros/ros.h>

#include <mrs_uav_managers/controller.h>

#include <geometry_msgs/PoseArray.h>

#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Dense>
#include <eigen3/unsupported/Eigen/CXX11/Tensor>

#include <mrs_lib/attitude_converter.h>
#include <mrs_lib/mutex.h>
#include <mrs_lib/param_loader.h>

#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>

#include <math.h>

#include <std_msgs/Int32.h>

#include "cnpy.h" // Loading .npz parameter data.

#include "gmppi_controller.hpp"
#include "gmppi_cuda.cuh"

#define DEBUG(str)                                                                                                                                             \
  if (ctrl_iter % 100 == 0) {                                                                                                                                  \
    ROS_DEBUG_STREAM("[GMPPIController]: " << str);                                                                                                            \
  }
#define INFO(str)                                                                                                                                              \
  if (ctrl_iter % 100 == 0) {                                                                                                                                  \
    ROS_INFO_STREAM("[GMPPIController]: " << str);                                                                                                             \
  }
#define WARN(str)                                                                                                                                              \
  if (ctrl_iter % 100 == 0) {                                                                                                                                  \
    ROS_WARN_STREAM("[GMPPIController]: " << str);                                                                                                             \
  }

namespace gmppi_controller
{
template <int rows = Eigen::Dynamic>
using Vector = Eigen::Matrix<double, rows, 1>;
using Matrix = Eigen::Tensor<float, 2, Eigen::RowMajor>;

/* ------------------------------------------------------------------------- */
/* Controller Interface ---------------------------------------------------- */
/* ------------------------------------------------------------------------- */

GMPPIController::~GMPPIController() {
  if (img_thread_.joinable()) {
    ros::shutdown();
    img_thread_.join();
  }
}

bool GMPPIController::initialize(const ros::NodeHandle &nh, std::shared_ptr<mrs_uav_managers::control_manager::CommonHandlers_t> common_handlers,
                                 std::shared_ptr<mrs_uav_managers::control_manager::PrivateHandlers_t> private_handlers) {
  // During testing set logging level to DEBUG
  if (ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME, ros::console::levels::Debug)) {
    ros::console::notifyLoggerLevelsChanged();
  }

  nh_               = nh;
  common_handlers_  = common_handlers;
  private_handlers_ = private_handlers;
  uav_mass_         = common_handlers_->getMass();

  ros::Time::waitForValid();

  if (!loadParameters()) {
    return false;
  }

  setupSystemModelAndCuda();
  setupPublishersAndSubscribers();

  ROS_INFO("[GMPPIController]: Initialization done.");

  is_initialized_ = true;
  return true;
}

bool GMPPIController::loadParameters() {
  std::string package_path = ros::package::getPath("gmppi_controller");

  /* Loading YAML parameters ----------------------------------------------- */
  mrs_lib::ParamLoader param_loader_parent(common_handlers_->parent_nh, "GMPPIController");

  std::string config_path = "/cfg/config.yaml";
  if (!private_handlers_->loadConfigFile(package_path + config_path)) {
    ROS_ERROR("[GMPPIController]: Could not load YAML parameters!");
    return false;
  }

  mrs_lib::ParamLoader param_loader(nh_, "GMPPIController");
  load_yaml_params(param_loader);
  if (!param_loader.loadedSuccessfully()) {
    ROS_ERROR("[GMPPIController]: YAML parameters did not load successfuly!");
    return false;
  }

  /* Loading NPZ parameters ------------------------------------------------ */
  std::string npy_path = package_path + "/cfg/config.npz";
  load_npy_params(npy_path);

  return true;
}

void GMPPIController::setupSystemModelAndCuda() {
  /* Setup matrices -------------------------------------------------------- */
  Eigen::MatrixXd mix = common_handlers_->detailed_model_params->force_torque_mixer;

  double rpm2_to_thrust_const = mix(3, 0);
  mix /= rpm2_to_thrust_const;
  Eigen::MatrixXd mix_inv = mix.inverse();

  Eigen::Matrix<float, 4, 4, Eigen::RowMajor> mix_f     = mix.cast<float>();
  Eigen::Matrix<float, 4, 4, Eigen::RowMajor> mix_inv_f = mix_inv.cast<float>();

  const auto     &inertia     = common_handlers_->detailed_model_params->inertia;
  Eigen::MatrixXd inertia_inv = inertia.inverse();

  Eigen::Matrix<float, 3, 3, Eigen::RowMajor> inertia_f     = inertia.cast<float>();
  Eigen::Matrix<float, 3, 3, Eigen::RowMajor> inertia_inv_f = inertia_inv.cast<float>();

  /* Limit compute and quad config setup ----------------------------------- */
  float T_min = quad.rpm_min * quad.rpm_min * rpm2_to_thrust_const;
  float T_max = quad.rpm_max * quad.rpm_max * rpm2_to_thrust_const;

  quad.g     = common_handlers_->g;
  quad.mass  = uav_mass_;
  quad.T_min = T_min;
  quad.T_max = T_max;

  /* CUDA Initialization --------------------------------------------------- */
  mppi_cuda.init(config, camera, quad, 0, se3_params_);

  init_cuda_config_transfer();

  /* Copy system matrices to GPU ------------------------------------------- */
  _cuda_force_torque_mixer()     = Eigen::TensorMap<Matrix>(mix_f.data(), 4, 4);
  _cuda_force_torque_mixer_inv() = Eigen::TensorMap<Matrix>(mix_inv_f.data(), 4, 4);

  _cuda_quad_I()     = Eigen::TensorMap<Matrix>(inertia_f.data(), 3, 3);
  _cuda_quad_I_inv() = Eigen::TensorMap<Matrix>(inertia_inv_f.data(), 3, 3);

  /* Set control limits constraints ---------------------------------------- */
  u_min = Eigen::Tensor<float, 1, RM>(config.nu);
  u_min.setValues({4.0f * T_min, -quad.omega_max_xy, -quad.omega_max_xy, -quad.omega_max_z});

  u_max = Eigen::Tensor<float, 1, RM>(config.nu);
  u_max.setValues({4.0f * T_max, quad.omega_max_xy, quad.omega_max_xy, quad.omega_max_z});

  _cuda_u_min() = u_min;
  _cuda_u_max() = u_max;

  /* Initialize collective thrust to hover value --------------------------- */
  _cuda_nominal_mppi_commands().chip(0, 1).setConstant(quad.mass * quad.g);
}

void GMPPIController::setupPublishersAndSubscribers() {
  /* Publishers ------------------------------------------------------------ */
  pub_reference_trajectory_ = nh_.advertise<visualization_msgs::Marker>("ReferenceTrajectory", 1);
  pub_nominal_trajectory_   = nh_.advertise<geometry_msgs::PoseArray>("NominalTrajectory", 1);
  pub_rollout_trajectories_ = nh_.advertise<geometry_msgs::PoseArray>("RolloutTrajectories", 1);

  // This is not actually an image, but we turn it into an image so we don't
  // need to create a custom message...
  pub_annotation_positions_ = nh_.advertise<sensor_msgs::Image>("AnnotationPositions", 1);
  pub_run_times_            = nh_.advertise<std_msgs::Int32>("RunTimes", 1);

  /* Subscribing to image data --------------------------------------------- */
  image_sub_  = nh_.subscribe(config.camera_topic, 1, &GMPPIController::image_callback, this);
  img_thread_ = std::thread(&GMPPIController::img_thread_func, this);

  /* Camera mount matrix setup --------------------------------------------- */
  const int   tilt_up_deg = camera.tilt_up_deg;
  const float tilt_up     = (float)tilt_up_deg / 180.0f * M_PI;
  quad_mount_mat_ << 0.0f, -std::sin(tilt_up), std::cos(tilt_up), 1.0f, 0.0f, 0.0f, 0.0f, std::cos(tilt_up), std::sin(tilt_up);
}

#define LOAD_NPY_ARR_NOISE_1D(type, name, dtype)                                                                                                               \
  {                                                                                                                                                            \
    auto name = npz_file[#name];                                                                                                                               \
    config.type.name.resize(name.shape[0]);                                                                                                                    \
    memcpy(config.type.name.data(), name.data<dtype>(), config.type.name.size() * sizeof(dtype));                                                              \
  }

#define LOAD_NPY_ARR_NOISE_2D(type, name, dtype)                                                                                                               \
  {                                                                                                                                                            \
    auto name = npz_file[#name];                                                                                                                               \
    config.type.name.resize(name.shape[0], name.shape[1]);                                                                                                     \
    memcpy(config.type.name.data(), name.data<dtype>(), config.type.name.size() * sizeof(dtype));                                                              \
  }

#define LOAD_NPY_ARR_NOISE_3D(type, name, dtype)                                                                                                               \
  {                                                                                                                                                            \
    auto name = npz_file[#name];                                                                                                                               \
    config.type.name.resize(name.shape[0], name.shape[1], name.shape[2]);                                                                                      \
    memcpy(config.type.name.data(), name.data<dtype>(), config.type.name.size() * sizeof(dtype));                                                              \
  }

void GMPPIController::load_yaml_params(mrs_lib::ParamLoader &param_loader) {
  /** NOTE! */
  /* A lot of these parameters are unused, they just weren't yet removed! */

  param_loader.loadParam("img_height", camera.img_height);
  param_loader.loadParam("img_width", camera.img_width);
  param_loader.loadParam("cam_f_x", camera.cam_f_x);
  param_loader.loadParam("cam_f_y", camera.cam_f_y);
  param_loader.loadParam("assumed_obstacle_depth", camera.assumed_obstacle_depth);
  param_loader.loadParam("obstacle_front_buffer", camera.obstacle_front_buffer);
  param_loader.loadParam("tilt_up_deg", camera.tilt_up_deg);

  param_loader.loadParam("dt", config.dt);
  param_loader.loadParam("seed", config.seed);

  param_loader.loadParam("kpxy", se3_params_.kpxy);
  param_loader.loadParam("kvxy", se3_params_.kvxy);
  param_loader.loadParam("krxy", se3_params_.krxy);
  param_loader.loadParam("kpz", se3_params_.kpz);
  param_loader.loadParam("kvz", se3_params_.kvz);
  param_loader.loadParam("krz", se3_params_.krz);

  param_loader.loadParam("K", config.K);
  param_loader.loadParam("SE3_K", config.SE3_K);
  param_loader.loadParam("REG_K", config.REG_K);
  param_loader.loadParam("T", config.T);

  param_loader.loadParam("min_speed_for_heading", config.min_speed_for_heading);
  param_loader.loadParam("krz_deterministic", config.krz_deterministic);

  param_loader.loadParam("lookahead_distance", config.lookahead_distance);
  param_loader.loadParam("warm_up", config.warm_up);
  param_loader.loadParam("nx", config.nx);
  param_loader.loadParam("nu", config.nu);

  param_loader.loadParam("double_run", config.double_run);
  param_loader.loadParam("filter_command_count", config.filter_command_count);
  param_loader.loadParam("update_nominal_with_avgs", config.update_nominal_with_avgs);
  param_loader.loadParam("lambda", config.lambda);

  param_loader.loadParam("omega_max_xy", quad.omega_max_xy);
  param_loader.loadParam("omega_max_z", quad.omega_max_z);
  param_loader.loadParam("rpm_min", quad.rpm_min);
  param_loader.loadParam("rpm_max", quad.rpm_max);

  param_loader.loadParam("quad_dim_x", quad.dim_x);
  param_loader.loadParam("quad_dim_y", quad.dim_y);
  param_loader.loadParam("quad_dim_z", quad.dim_z);

  param_loader.loadParam("drag_x", quad.drag_x);
  param_loader.loadParam("drag_y", quad.drag_y);
  param_loader.loadParam("drag_z", quad.drag_z);

  param_loader.loadParam("inter_step_smoothing", config.inter_step_smoothing);

  param_loader.loadParam("camera_topic", config.camera_topic);
}

void GMPPIController::load_npy_params(std::string &file_path) {
  /** NOTE: A lot of these might be unused! */

  cnpy::npz_t npz_file = cnpy::npz_load(file_path);

  LOAD_NPY_ARR_NOISE_1D(noise, n_array, int);
  LOAD_NPY_ARR_NOISE_1D(noise, se3_noise, float);
  LOAD_NPY_ARR_NOISE_3D(noise, mean, float);
  LOAD_NPY_ARR_NOISE_3D(noise, std_dev, float);
  LOAD_NPY_ARR_NOISE_3D(noise, uniform_bound, float);
  LOAD_NPY_ARR_NOISE_3D(noise, uniform_p, float);

  LOAD_NPY_ARR_NOISE_2D(cost, error_vector_p, float);
  LOAD_NPY_ARR_NOISE_2D(cost, error_vector_v, float);
  LOAD_NPY_ARR_NOISE_2D(cost, error_vector_q, float);
  LOAD_NPY_ARR_NOISE_2D(cost, error_vector_w, float);
  LOAD_NPY_ARR_NOISE_2D(cost, error_scalar_speed, float);
  LOAD_NPY_ARR_NOISE_2D(cost, error_vector_p_proj_on_ref, float);

  LOAD_NPY_ARR_NOISE_2D(cost, allowed_p_diff, float);
  LOAD_NPY_ARR_NOISE_2D(cost, allowed_v_diff, float);
  LOAD_NPY_ARR_NOISE_2D(cost, allowed_q_diff, float);
  LOAD_NPY_ARR_NOISE_2D(cost, allowed_w_diff, float);
  LOAD_NPY_ARR_NOISE_2D(cost, allowed_speed_diff, float);
  LOAD_NPY_ARR_NOISE_2D(cost, allowed_p_proj_on_ref_diff, float);

  LOAD_NPY_ARR_NOISE_2D(cost, error_excess_ang_vel_changes, float);
  LOAD_NPY_ARR_NOISE_2D(cost, error_excess_throttle_change, float);

  LOAD_NPY_ARR_NOISE_2D(cost, allowed_ang_vel_change_multiple, float);
  LOAD_NPY_ARR_NOISE_2D(cost, allowed_throttle_change_multiple, float);

  LOAD_NPY_ARR_NOISE_2D(cost, error_obstacle_hit, float);
  LOAD_NPY_ARR_NOISE_2D(cost, error_heading, float);
}

bool GMPPIController::activate(const ControlOutput &last_control_output) {
  activation_control_output_ = last_control_output;

  first_iteration_  = true;
  is_active_        = true;
  last_update_time_ = std::chrono::steady_clock::now();
  start_time_       = last_update_time_;

  ROS_INFO("[GMPPIController]: activated");

  return true;
}

void GMPPIController::deactivate(void) {
  is_active_       = false;
  first_iteration_ = false;

  ROS_INFO("[GMPPIController]: deactivated");
}

void GMPPIController::updateInactive(const mrs_msgs::UavState &uav_state, [[maybe_unused]] const std::optional<mrs_msgs::TrackerCommand> &tracker_command) {
  mrs_lib::set_mutexed(mutex_uav_state_, uav_state, uav_state_);

  last_update_time_ = std::chrono::steady_clock::now();

  first_iteration_ = false;
}

GMPPIController::ControlOutput GMPPIController::updateActive(const mrs_msgs::UavState &uav_state, const mrs_msgs::TrackerCommand &tracker_command) {
  if (!is_active_) {
    return {};
  }
  last_control_output_.control_output = {};

  /* ----------------------------------------------------------------------- */
  /* START OF CUSTOM GMPPI CODE -------------------------------------------- */
  /* ----------------------------------------------------------------------- */

  /* Iteration setup -------------------------------------------------------- */

  /* Copy the UAV state and save it to the history in case an image is taken at
   * this moment. */
  mrs_lib::set_mutexed(mutex_uav_state_, uav_state, uav_state_);
  {
    /* When an image arrives, items are deleted from the state history.
     * Therefore this needs to be done with the image data mutex locked.
     */
    std::scoped_lock lock(img_data_mutex_);
    state_history_.push_back(uav_state_);
  }

  last_update_time_ = std::chrono::steady_clock::now();

  /* Determining average speed in order to control lookahead distance ------ */

  const auto &velocities = tracker_command.full_state_prediction.velocity;

  float avg_speed;

  if (velocities.empty()) {

    ROS_WARN_THROTTLE(1.0, "[GMPPIController]: the tracker command carries no full state prediction, using the maximum speed for the lookahead distance");

    avg_speed = 10.0f;

  } else {

    std::vector<float> speeds;
    speeds.reserve(velocities.size());
    for (const auto &v : velocities)
      speeds.push_back(std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z));

    // Indicate high speed.
    if (speeds[0] > 9.8) {
      ROS_WARN_STREAM("Speed is " << speeds[0]);
    }

    avg_speed = std::accumulate(speeds.begin(), speeds.end(), 0.0f) / speeds.size();

    if (isnan(avg_speed))
      ROS_WARN("Average speed is NaN, setting to 10.0m/s to minimize lookahead "
               "distance and promote stability.");

    avg_speed = isnan(avg_speed) ? 10.0f : std::clamp(avg_speed, 1.0f, 10.0f);
  }

  /* Determining array of timestep sizes ----------------------------------- */

  /* In the configuration, there is a list of time step multipliers (n_array).
   * Entries can also be "-1". All of these are replaced with such values that
   * the lookahead distance is satisfied. */
  auto set_ns         = config.noise.n_array;
  int  count_neg_ones = std::count(set_ns.data(), set_ns.data() + set_ns.size(), -1);

  /* Get the sum without considering the negative values. */
  Eigen::Tensor<int, 0, RM> set_ns_sum_not_adj = set_ns.sum();
  int                       set_ns_sum         = set_ns_sum_not_adj() + count_neg_ones;

  /* Limit lookahead such that each rollout step is only 150ms, since any longer
   * cannot be precise */
  float sight_time = fminf(config.lookahead_distance / avg_speed, (set_ns_sum * 10) / 1000.0f + count_neg_ones * 0.15f);

  /* Compute the n-value to be substituted for "-1"s */
  float explore_n_unrounded = ((sight_time - config.dt * set_ns_sum) / (count_neg_ones * config.dt));
  int   explore_n           = std::ceil(explore_n_unrounded);

  /* The equation here is (10 + 100 + 10 * n_exp) * dt = sensor_range / v */
  /* That is: n_exp = (sensor_range / (v * dt) - 110) / 10 */

  /* Replace "-1"s with the explore_n value */
  Eigen::Tensor<int, 1, RM> n_sequence = (set_ns == -1).select(Eigen::Tensor<int, 1, RM>(set_ns.dimensions()).setConstant(explore_n), set_ns);

  /* Move the n sequence to the GPU. */
  _cuda_n_sequence() = n_sequence;
  /* mppi_cuda.mv_n_sequence_to_device(); */

  /* Reference trajectory update ------------------------------------------- */
  update_reference_trajectory(tracker_command.full_state_prediction, n_sequence);

  /* Keep a reference to this, nominal command sequence uses this.*/
  const auto &&ref_trajectory = _cuda_reference_states();

  /* Construct a timeline from the n_sequence ------------------------------ */
  Eigen::Tensor<float, 1, RM> timeline{config.T + 1};

  /* last_update_time_ is already set to the current moment here! */
  timeline(0) = std::chrono::duration_cast<std::chrono::microseconds>(last_update_time_ - start_time_).count() / 1000000.0f;
  for (int i = 1; i <= config.T; i++)
    timeline(i) = timeline(i - 1) + n_sequence(i - 1) * config.dt;

  /* Update nominal command array ------------------------------------------ */
  Eigen::Tensor<float, 2, RM> old_commands = _cuda_nominal_mppi_commands();
  Eigen::Tensor<float, 2, RM> new_commands{config.T, config.nu};

  /* Find which nominal command indexes can be generated from previous nominal
   * commands and which have to be loaded from reference or otherwise
   * initialized. */
  int first_from_ref = 0;

  /* On the first iteration, the entire array must be set from reference. */
  if (first_iteration_) {
    auto s           = mrs_lib::get_mutexed(mutex_uav_state_, uav_state_);
    first_from_ref   = 0;
    first_iteration_ = false;
  } else {
    for (; first_from_ref <= config.T; ++first_from_ref) {
      if (timeline(first_from_ref) > previous_timeline(config.T))
        break;
    }
    first_from_ref = std::min((int)new_commands.dimension(0), first_from_ref);
  }

  for (int i = 0; i < first_from_ref; ++i) {
    /* Point from new timeline. */
    float t_x = timeline(i);

    /* Where can point from timeline be put to keep order of old timeline? */
    auto it       = std::lower_bound(previous_timeline.data(), previous_timeline.data() + previous_timeline.size(), t_x);
    int  next_ref = std::distance(previous_timeline.data(), it);

    if (next_ref >= config.T) {
      first_from_ref = i;
      break;
    }

    float t_0 = previous_timeline(next_ref - 1);
    float t_1 = previous_timeline(next_ref);

    float dt_0 = t_x - t_0;
    float dt_1 = t_1 - t_x;

    new_commands.chip(i, 0) = (dt_0 / (t_1 - t_0)) * old_commands.chip(next_ref, 0) + (dt_1 / (t_1 - t_0)) * old_commands.chip(next_ref - 1, 0);
  }

  int last_from_ref_excl = config.T;

  /* Temporary variable */
  Eigen::Tensor<float, 1, RM> cmd_temp(config.nu);

  /* Setting rest of nominal commands to whatever is specified in configuration
   * file. */
  const auto &i_type = config.nominal_command_init;
  if (i_type == "reference") {
    float force = quad.g * quad.mass;
    for (int i = first_from_ref; i < last_from_ref_excl; ++i) {
      cmd_temp.setValues({force, ref_trajectory(i, 13), ref_trajectory(i, 14), ref_trajectory(i, 15)});
      new_commands.chip(i, 0) = cmd_temp;
    }
  } else if (i_type == "previous" && initial_nominal_cmds_set) {
    for (int i = first_from_ref; i < last_from_ref_excl; ++i)
      new_commands.chip(i, 0) = new_commands.chip(first_from_ref - 1, 0);
  } else {
    for (int i = first_from_ref; i < last_from_ref_excl; ++i) {
      new_commands(i, 0) = quad.g * quad.mass;
      new_commands(i, 1) = 0;
      new_commands(i, 2) = 0;
      new_commands(i, 3) = 0;
    }
  }

  set_nominal_commands(new_commands, 0);

  /* Save current timeline as previous for the next iteration. */
  previous_timeline = timeline;

  /* Computing the control output ------------------------------------------ */

  const mrs_msgs::HwApiAttitudeRateCmd cmd = compute_control();
  last_control_output_.control_output      = cmd;

  /* ----------------------------------------------------------------------- */
  /* END OF CUSTOM GMPPI CODE ---------------------------------------------- */
  /* ----------------------------------------------------------------------- */

  /* Optional parts of control output -------------------------------------- */

  //// it is recommended to fill the optinal parts if you know them

  /* NOTE: this is used for: -----------------------------------------------
   * plotting the orientation in the control_refence topic (optional)
   * checking for attitude control error
   * last_control_output_.desired_orientation = mrs_lib::AttitudeConverter(
   *   drs_params.roll, drs_params.pitch, drs_params.yaw
   * );
   */

  /* IMPORANT --------------------------------------------------------------
   * The acceleration and heading rate in 3D (expressed in the "fcu" frame of
   * reference) that the UAV will actually undergo due to the control action.
   */
  double desired_x_accel = 0;
  double desired_y_accel = 0;
  double desired_z_accel = 0;

  {
    double cmd_force = mrs_lib::quadratic_throttle_model::throttleToForce(common_handlers_->throttle_model, cmd.throttle);

    auto            s               = mrs_lib::get_mutexed(mutex_uav_state_, uav_state_);
    Eigen::Matrix3d des_orientation = mrs_lib::AttitudeConverter(s.pose.orientation);

    Eigen::Vector3d thrust_vector = cmd_force * des_orientation.col(2);

    double world_accel_x = (thrust_vector[0] / uav_mass_);
    double world_accel_y = (thrust_vector[1] / uav_mass_);
    double world_accel_z = (thrust_vector[2] / uav_mass_) - common_handlers_->g;

    // DEBUG("Assumed world acceleration in z coordinate: " << world_accel_z);

    // double world_accel_x = (thrust_vector[0] / common_handlers_->getMass());
    // double world_accel_y = (thrust_vector[1] / common_handlers_->getMass());
    // double world_accel_z = (thrust_vector[2] / common_handlers_->getMass()) -
    // common_handlers_->g;

    geometry_msgs::Vector3Stamped world_accel;

    world_accel.header.stamp    = ros::Time::now();
    world_accel.header.frame_id = uav_state.header.frame_id;
    world_accel.vector.x        = world_accel_x;
    world_accel.vector.y        = world_accel_y;
    world_accel.vector.z        = world_accel_z;

    auto res = common_handlers_->transformer->transformSingle(world_accel, "fcu");

    if (res) {
      desired_x_accel = res.value().vector.x;
      desired_y_accel = res.value().vector.y;
      desired_z_accel = res.value().vector.z;
    }
  }

  last_control_output_.desired_unbiased_acceleration = Eigen::Vector3d(desired_x_accel, desired_y_accel, desired_z_accel);
  last_control_output_.desired_heading_rate          = mrs_lib::AttitudeConverter(uav_state_.pose.orientation).getHeadingRate(cmd.body_rate);

  /* Publish data ---------------------------------------------------------- */

  publish_data();

  /* Fill in diagnostic data ----------------------------------------------- */

  last_control_output_.diagnostics.controller = "GMPPIController";

  /* Finalize -------------------------------------------------------------- */

  /* This is used to limit logging to 1 per second! */
  ctrl_iter += 1;

  return last_control_output_;
}

const mrs_msgs::HwApiAttitudeRateCmd GMPPIController::compute_control() {
  /* Updating the base state ----------------------------------------------- */

  Eigen::Tensor<float, 1, RM> initial_state{config.nx};

  {
    auto        s = mrs_lib::get_mutexed(mutex_uav_state_, uav_state_);
    const auto &p = s.pose.position;
    const auto &v = s.velocity.linear;
    const auto &q = s.pose.orientation;
    const auto &w = s.velocity.angular;

    /* Set base state, will be moved to first rollout state on each GPU thread.
     * That way, only 13 * 4 bytes is transferred, not 13 * K * T * 4. */
    _cuda_base_state().setValues({(float)p.x, (float)p.y, (float)p.z, (float)v.x, (float)v.y, (float)v.z, (float)q.w, (float)q.x, (float)q.y, (float)q.z,
                                  (float)w.x, (float)w.y, (float)w.z});
  }

  /* Compute rollouts and costs on the GPU --------------------------------- */
  mppi_cuda.wait_for_mvs();
  mppi_cuda.generate_rollouts_and_costs(false);
  mppi_cuda.wait_for_mvs();

  /* Combine the new rollouts into a nominal command sequence -------------- */
  update_nominal_commands();
  Eigen::Tensor<float, 1, RM> cmd = _cuda_nominal_mppi_commands().chip(0, 0);

  /* Check throttle, apply command and return ------------------------------ */
  if (cmd(0) <= 0) {
    ROS_WARN_STREAM("Force is <= 0! This will cause NaN throttle / ELAND!");
  }

  mrs_msgs::HwApiAttitudeRateCmd attitude_rate_cmd;
  attitude_rate_cmd.throttle    = mrs_lib::quadratic_throttle_model::forceToThrottle(common_handlers_->throttle_model, cmd(0));
  attitude_rate_cmd.body_rate.x = cmd(1);
  attitude_rate_cmd.body_rate.y = cmd(2);
  attitude_rate_cmd.body_rate.z = cmd(3);

  return attitude_rate_cmd;
}

size_t GMPPIController::set_nominal_commands(const Eigen::Tensor<float, 2, RM> &nominal_commands_new, size_t start_idx) {
  auto   nominal_commands = _cuda_nominal_mppi_commands();
  size_t cuda_var_length  = nominal_commands.dimension(0) - start_idx;
  size_t data_length      = nominal_commands_new.dimension(0);

  if (cuda_var_length <= 0) {
    ROS_ERROR_STREAM("CUDA Nominal commands variable has 0 length...");
    return 0;
  }

  size_t smaller_len = std::min(data_length, cuda_var_length);
  for (size_t i = 0; i < smaller_len; ++i)
    nominal_commands.chip(start_idx + i, 0) = nominal_commands_new.chip(i, 0);
  return smaller_len;
}

void GMPPIController::update_nominal_commands() {
  /* Move all required data from GPU --------------------------------------- */
  auto ro_cmds = _cuda_rollout_commands(); /* (K x T x nu) */
  auto costs   = _cuda_rollout_costs();    /* (K) */
  auto hits    = _cuda_obstacle_hits();    /* (K) */

  /* Check if any rollouts missed obstacles -------------------------------- */
  Eigen::Tensor<uint16_t, 0, RM> hits_sum_t = hits.sum();
  uint16_t                       hits_sum   = hits_sum_t();

  if (hits_sum > config.K * 0.9) {
    ROS_WARN_STREAM("Obstacle hits: " << hits_sum << " of " << config.K << " rollouts.");
  }

  /* Do a weighed average of commands -------------------------------------- */
  Eigen::Tensor<float, 0, RM> beta_t = costs.minimum();
  float                       beta   = beta_t();

  Eigen::Tensor<float, 1, RM> weights = (-(1.0 / config.lambda) * (costs - beta)).exp(); /* (K) */

  Eigen::Tensor<float, 0, RM> eta_t = weights.sum();
  float                       eta   = eta_t();

  Eigen::Tensor<float, 1, RM> omega = (1.0 / eta) * weights; /* (K) */

  Eigen::Tensor<float, 2, RM> nominal_commands(config.T, config.nu);
  nominal_commands.setZero();

  for (int k = 0; k < config.K; ++k) {
    float w = omega(k);
    nominal_commands += ro_cmds.chip(k, 0) * w;
  }

  _cuda_nominal_mppi_commands() = nominal_commands;
}

double GMPPIController::linear_interpolation(const double data1, const double data2, const double t1, const double t2, const double t) {
  return data1 + ((t - t1) / (t2 - t1)) * (data2 - data1);
}

void GMPPIController::hover(const geometry_msgs::Point &p) {
  Eigen::Tensor<float, 1, RM> ref_state(config.nx + 3);

  ref_state.setValues({(float)p.x, (float)p.y, (float)p.z, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

  auto copies = std::array<int, 1>{config.T + 1};
  auto shape  = std::array<int, 2>{config.T + 1, config.nx + 3};

  // https://eigen.tuxfamily.org/dox/unsupported/eigen_tensors.html#title86
  _cuda_reference_states() = ref_state.broadcast(copies).reshape(shape);
}

void GMPPIController::update_reference_trajectory(const mrs_msgs::MpcPredictionFullState &predicted_trajectory, Eigen::Tensor<int, 1, RM> n_sequence) {
  auto reference_trajectory = _cuda_reference_states();

  // Ensure that `predicted_trajectory` is not empty. Every array indexed below
  // is checked, not just `stamps`, so that a malformed message cannot make us
  // read out of bounds.
  const size_t n_samples = predicted_trajectory.stamps.size();

  const bool trajectory_usable = n_samples > 0 && predicted_trajectory.position.size() >= n_samples && predicted_trajectory.velocity.size() >= n_samples &&
                                 predicted_trajectory.acceleration.size() >= n_samples && predicted_trajectory.jerk.size() >= n_samples &&
                                 predicted_trajectory.heading.size() >= n_samples && predicted_trajectory.heading_rate.size() >= n_samples &&
                                 (!(predicted_trajectory.use_orientation && predicted_trajectory.use_attitude_rate) ||
                                  (predicted_trajectory.orientation.size() >= n_samples && predicted_trajectory.attitude_rate.size() >= n_samples));

  if (!trajectory_usable) {
    ROS_WARN("[GMPPIController]: Trajectory predicted by MPC is empty or incomplete!");
    ROS_DEBUG_STREAM("[GMPPIController]: uav_state_\n" << uav_state_);
    ROS_DEBUG_STREAM("[GMPPIController]: predicted_trajectory\n" << predicted_trajectory);

    // Hover at the current location
    const auto &s = mrs_lib::get_mutexed(mutex_uav_state_, uav_state_);
    hover(s.pose.position);
    return;
  }

  int n_sequence_index           = 0;
  int predicted_trajectory_index = 0;
  int reference_trajectory_index = 0;

  const auto &s = mrs_lib::get_mutexed(mutex_uav_state_, uav_state_);
  double      t = s.header.stamp.toSec();
  {
    Eigen::Tensor<float, 1, RM> ref_state(config.nx + 3);

    while (t <= predicted_trajectory.stamps[0].toSec() && reference_trajectory_index <= config.T) {
      // used algorithm described in
      // https://ieeexplore.ieee.org/document/5980409 position
      const auto &p_ref = predicted_trajectory.position[0];
      ref_state(0)      = p_ref.x;
      ref_state(1)      = p_ref.y;
      ref_state(2)      = p_ref.z;

      // velocity
      const auto &v_ref = predicted_trajectory.velocity[0];
      ref_state(3)      = v_ref.x;
      ref_state(4)      = v_ref.y;
      ref_state(5)      = v_ref.z;

      // attitude (rotation quaternion)
      const auto &acc_ref = predicted_trajectory.acceleration[0];

      // acceleration
      Vector<3> acc;
      acc[0]       = acc_ref.x;
      acc[1]       = acc_ref.y;
      acc[2]       = acc_ref.z;
      ref_state(6) = acc_ref.x;
      ref_state(7) = acc_ref.y;
      ref_state(8) = acc_ref.z;

      // Our reference acceleration doesn't have gravity included,
      // but the orientation needs to consider all rotor force,
      // which includes mitigating gravity:
      acc[2] += quad.g;

      /** EXPERIMENTAL:
       * REPLACE HEADING AND HEADING RATE HERE, WHICH CREATES A
       * COMPLETELY DIFFERENT REFERENCE!
       */

      const auto &vel_ref_xy_mag_2 = pow(v_ref.x, 2) + pow(v_ref.y, 2);
      double      fast_ratio       = std::max(0.0, std::min(1.0, vel_ref_xy_mag_2 / pow(config.min_speed_for_heading, 2)));

      /* This disables turning in direction of speed: */
      fast_ratio = 0.0;

      if (predicted_trajectory.use_orientation and predicted_trajectory.use_attitude_rate) {
        // orientation
        ref_state(9)  = predicted_trajectory.orientation[0].w;
        ref_state(10) = predicted_trajectory.orientation[0].x;
        ref_state(11) = predicted_trajectory.orientation[0].y;
        ref_state(12) = predicted_trajectory.orientation[0].z;

        // attitude rate
        ref_state(13) = predicted_trajectory.attitude_rate[0].x;
        ref_state(14) = predicted_trajectory.attitude_rate[0].y;
        ref_state(15) = predicted_trajectory.attitude_rate[0].z;

      } else {
        const double heading_ref = predicted_trajectory.heading[0];
        const double hr_ref      = predicted_trajectory.heading_rate[0];

        double          acc_norm = acc.norm();
        Vector<3>       z_body   = acc.normalized();
        Vector<3>       x_C      = Vector<3>(cos(heading_ref), sin(heading_ref), 0);
        Vector<3>       y_body   = (z_body.cross(x_C)).normalized();
        Vector<3>       x_body   = y_body.cross(z_body);
        Eigen::Matrix3d rotation_matrix;
        rotation_matrix << x_body, y_body, z_body;
        Eigen::Quaternion<double> rotation(rotation_matrix);

        // orientation
        ref_state(9)  = (float)rotation.w();
        ref_state(10) = (float)rotation.x();
        ref_state(11) = (float)rotation.y();
        ref_state(12) = (float)rotation.z();

        const auto &jerk_ref = predicted_trajectory.jerk[0];

        Vector<3> jerk;
        jerk[0] = jerk_ref.x;
        jerk[1] = jerk_ref.y;
        jerk[2] = jerk_ref.z;

        Vector<3> h_omega = (jerk - z_body.dot(jerk) * z_body) / acc_norm;

        // attitude rate
        ref_state(13) = -h_omega.dot(y_body);
        ref_state(14) = h_omega.dot(x_body);
        ref_state(15) = hr_ref * z_body(2);
      }

      reference_trajectory.chip(reference_trajectory_index++, 0) = ref_state;
      t += config.dt * n_sequence[n_sequence_index++];
    }
  }

  // Let's find first suitable index
  // This gives us the first index where the time is greater than desired time
  while (predicted_trajectory.stamps[predicted_trajectory_index].toSec() < t) {
    predicted_trajectory_index++;

    // Check to see if we aren't out of predicted trajectory...
    if (predicted_trajectory_index >= (int)predicted_trajectory.stamps.size()) {
      ROS_WARN("[GMPPIController]: Reference trajectory too old");

      // Hover at the current location
      const auto &s = mrs_lib::get_mutexed(mutex_uav_state_, uav_state_);
      hover(s.pose.position);
      return;
    }
  }

  double t1, t2;

  while (reference_trajectory_index <= config.T && predicted_trajectory_index < (int)predicted_trajectory.stamps.size()) {
    // t1 is the previous predicted trajectory point (still smaller time that
    // desired)
    t1 = predicted_trajectory.stamps[predicted_trajectory_index - 1].toSec();
    // t2 is the current predicted trajectory point (first with larger than
    // desired time)
    t2 = predicted_trajectory.stamps[predicted_trajectory_index].toSec();

    if (t < t2) {
      Eigen::Tensor<float, 1, RM> ref_state(config.nx + 3);

      // used algorithm described in
      // https://ieeexplore.ieee.org/document/5980409 position
      const auto &p1 = predicted_trajectory.position[predicted_trajectory_index - 1];
      const auto &p2 = predicted_trajectory.position[predicted_trajectory_index];
      ref_state(0)   = linear_interpolation(p1.x, p2.x, t1, t2, t);
      ref_state(1)   = linear_interpolation(p1.y, p2.y, t1, t2, t);
      ref_state(2)   = linear_interpolation(p1.z, p2.z, t1, t2, t);

      // velocity
      const auto &v1 = predicted_trajectory.velocity[predicted_trajectory_index - 1];
      const auto &v2 = predicted_trajectory.velocity[predicted_trajectory_index];
      ref_state(3)   = linear_interpolation(v1.x, v2.x, t1, t2, t);
      ref_state(4)   = linear_interpolation(v1.y, v2.y, t1, t2, t);
      ref_state(5)   = linear_interpolation(v1.z, v2.z, t1, t2, t);

      // attitude (rotation quaternion)
      const auto &a1 = predicted_trajectory.acceleration[predicted_trajectory_index - 1];
      const auto &a2 = predicted_trajectory.acceleration[predicted_trajectory_index];
      Vector<3>   interpolated_acceleration;
      interpolated_acceleration[0] = linear_interpolation(a1.x, a2.x, t1, t2, t);
      interpolated_acceleration[1] = linear_interpolation(a1.y, a2.y, t1, t2, t);
      interpolated_acceleration[2] = linear_interpolation(a1.z, a2.z, t1, t2, t);

      ref_state(6) = interpolated_acceleration[0];
      ref_state(7) = interpolated_acceleration[1];
      ref_state(8) = interpolated_acceleration[2];

      // Our reference acceleration doesn't have gravity included,
      // but the orientation needs to consider all rotor force,
      // which includes mitigating gravity:
      interpolated_acceleration[2] += quad.g;

      if (predicted_trajectory.use_orientation and predicted_trajectory.use_attitude_rate) {
        const double slerp_t = std::clamp((t - t1) / (t2 - t1), 0.0, 1.0);

        const Eigen::Quaterniond quat_from(
            predicted_trajectory.orientation[predicted_trajectory_index - 1].w, predicted_trajectory.orientation[predicted_trajectory_index - 1].x,
            predicted_trajectory.orientation[predicted_trajectory_index - 1].y, predicted_trajectory.orientation[predicted_trajectory_index - 1].z);
        const Eigen::Quaterniond quat_to(
            predicted_trajectory.orientation[predicted_trajectory_index].w, predicted_trajectory.orientation[predicted_trajectory_index].x,
            predicted_trajectory.orientation[predicted_trajectory_index].y, predicted_trajectory.orientation[predicted_trajectory_index].z);
        Eigen::Quaterniond interpolated_quat = quat_from.slerp(slerp_t, quat_to);

        ref_state(9)  = (float)interpolated_quat.w();
        ref_state(10) = (float)interpolated_quat.x();
        ref_state(11) = (float)interpolated_quat.y();
        ref_state(12) = (float)interpolated_quat.z();

        // attitude rate
        ref_state(13) = linear_interpolation(predicted_trajectory.attitude_rate[predicted_trajectory_index - 1].x,
                                             predicted_trajectory.attitude_rate[predicted_trajectory_index].x, t1, t2, t);
        ref_state(14) = linear_interpolation(predicted_trajectory.attitude_rate[predicted_trajectory_index - 1].y,
                                             predicted_trajectory.attitude_rate[predicted_trajectory_index].y, t1, t2, t);
        ref_state(15) = linear_interpolation(predicted_trajectory.attitude_rate[predicted_trajectory_index - 1].z,
                                             predicted_trajectory.attitude_rate[predicted_trajectory_index].z, t1, t2, t);

      } else {
        const auto &h1 = predicted_trajectory.heading[predicted_trajectory_index - 1];
        const auto &h2 = predicted_trajectory.heading[predicted_trajectory_index];

        double          interpolated_heading = linear_interpolation(h1, h2, t1, t2, t);
        double          acc_norm             = interpolated_acceleration.norm();
        Vector<3>       z_body               = interpolated_acceleration.normalized();
        Vector<3>       x_C                  = Vector<3>(cos(interpolated_heading), sin(interpolated_heading), 0);
        Vector<3>       y_body               = (z_body.cross(x_C)).normalized();
        Vector<3>       x_body               = y_body.cross(z_body);
        Eigen::Matrix3d rotation_matrix;
        rotation_matrix << x_body, y_body, z_body;
        Eigen::Quaternion<double> rotation(rotation_matrix);

        // orientation
        ref_state(9)  = (float)rotation.w();
        ref_state(10) = (float)rotation.x();
        ref_state(11) = (float)rotation.y();
        ref_state(12) = (float)rotation.z();

        // attitude rate
        const auto &j1  = predicted_trajectory.jerk[predicted_trajectory_index - 1];
        const auto &j2  = predicted_trajectory.jerk[predicted_trajectory_index];
        const auto &hr1 = predicted_trajectory.heading_rate[predicted_trajectory_index - 1];
        const auto &hr2 = predicted_trajectory.heading_rate[predicted_trajectory_index];

        Vector<3> interpolated_jerk;
        interpolated_jerk[0] = linear_interpolation(j1.x, j2.x, t1, t2, t);
        interpolated_jerk[1] = linear_interpolation(j1.y, j2.y, t1, t2, t);
        interpolated_jerk[2] = linear_interpolation(j1.z, j2.z, t1, t2, t);

        double    interpolated_heading_rate = linear_interpolation(hr1, hr2, t1, t2, t);
        Vector<3> h_omega                   = (interpolated_jerk - z_body.dot(interpolated_jerk) * z_body) / acc_norm;

        ref_state(13) = -h_omega.dot(y_body);
        ref_state(14) = h_omega.dot(x_body);
        ref_state(15) = interpolated_heading_rate * z_body(2);
      }

      reference_trajectory.chip(reference_trajectory_index, 0) = ref_state;

      if (reference_trajectory_index == config.T) {
        break;
      }
      t += config.dt * n_sequence[n_sequence_index++];

      reference_trajectory_index++;
    } else {
      predicted_trajectory_index++;
    }
  }

  // check if some of resampled trajectory is not initialized.
  if (predicted_trajectory_index == (int)predicted_trajectory.stamps.size()) {
    for (int index = reference_trajectory_index; index <= config.T; index++) {
      reference_trajectory.chip(index, 0) = reference_trajectory.chip(reference_trajectory_index - 1, 0);
    }
    ROS_WARN("[GMPPIController]: Reference trajectory too short");
  }
}

void GMPPIController::publish_data() {
  auto s        = mrs_lib::get_mutexed(mutex_uav_state_, uav_state_);
  auto frame_id = s.header.frame_id;

  /* Publish nominal trajectory -------------------------------------------- */
  // This is technically the previous nominal trajectory, but
  // at least we don't have to compute it on its own...
  Eigen::Tensor<float, 2, RM> nominal_trajectory = _cuda_rollout_states().chip(0, 0);

  geometry_msgs::PoseArray nominal_trajectory_out;

  nominal_trajectory_out.header.stamp    = ros::Time::now();
  nominal_trajectory_out.header.frame_id = frame_id;

  for (int t = 0; t <= config.T; ++t) {
    geometry_msgs::Pose pose;

    pose.position.x = nominal_trajectory(t, 0);
    pose.position.y = nominal_trajectory(t, 1);
    pose.position.z = nominal_trajectory(t, 2);

    pose.orientation.w = nominal_trajectory(t, 6);
    pose.orientation.x = nominal_trajectory(t, 7);
    pose.orientation.y = nominal_trajectory(t, 8);
    pose.orientation.z = nominal_trajectory(t, 9);

    nominal_trajectory_out.poses.push_back(pose);
  }

  pub_nominal_trajectory_.publish(nominal_trajectory_out);

  /* Publish reference trajectory ------------------------------------------ */
  auto reference_trajectory = _cuda_reference_states();

  visualization_msgs::Marker reference_trajectory_out;

  reference_trajectory_out.header.stamp    = ros::Time::now();
  reference_trajectory_out.header.frame_id = frame_id;

  reference_trajectory_out.ns     = "reference_traj";
  reference_trajectory_out.id     = 0;
  reference_trajectory_out.type   = visualization_msgs::Marker::LINE_STRIP;
  reference_trajectory_out.action = visualization_msgs::Marker::ADD;

  reference_trajectory_out.pose.orientation.x = 0.0;
  reference_trajectory_out.pose.orientation.y = 0.0;
  reference_trajectory_out.pose.orientation.z = 0.0;
  reference_trajectory_out.pose.orientation.w = 1.0;

  reference_trajectory_out.scale.x = 0.1;

  reference_trajectory_out.color.a = 1.0;
  reference_trajectory_out.color.r = 0.0;
  reference_trajectory_out.color.g = 0.9;
  reference_trajectory_out.color.b = 0.9;

  for (int t = 0; t <= config.T; ++t) {
    geometry_msgs::Point point;

    point.x = reference_trajectory(t, 0);
    point.y = reference_trajectory(t, 1);
    point.z = reference_trajectory(t, 2);

    reference_trajectory_out.points.push_back(point);
  }

  pub_reference_trajectory_.publish(reference_trajectory_out);
}

const mrs_msgs::ControllerStatus GMPPIController::getStatus() {
  mrs_msgs::ControllerStatus controller_status;

  controller_status.active = is_active_;

  return controller_status;
}

void GMPPIController::switchOdometrySource([[maybe_unused]] const mrs_msgs::UavState &new_uav_state) {
}

void GMPPIController::resetDisturbanceEstimators(void) {
}

const mrs_msgs::DynamicsConstraintsSrvResponse::ConstPtr
GMPPIController::setConstraints([[maybe_unused]] const mrs_msgs::DynamicsConstraintsSrvRequest::ConstPtr &constraints) {
  if (!is_initialized_) {
    return mrs_msgs::DynamicsConstraintsSrvResponse::ConstPtr(new mrs_msgs::DynamicsConstraintsSrvResponse());
  }

  mrs_lib::set_mutexed(mutex_constraints_, constraints->constraints, constraints_);

  mrs_msgs::DynamicsConstraintsSrvResponse res;
  res.success = true;
  res.message = "constraints updated";

  return mrs_msgs::DynamicsConstraintsSrvResponse::ConstPtr(new mrs_msgs::DynamicsConstraintsSrvResponse(res));
}

void GMPPIController::init_cuda_config_transfer() {
  int &f_x = camera.cam_f_x;
  int &f_y = camera.cam_f_y;
  int &h   = camera.img_height;
  int &w   = camera.img_width;
  _cuda_cam_matrix().setValues({{(float)f_x, 0.0f, (float)(w / 2)}, {0.0f, (float)f_y, (float)(h / 2)}, {0.0f, 0.0f, 1.0f}});
  /* mppi_cuda.mv_cam_matrix_to_device(); */

  /* _cuda_n_sequence() gets set on each run! */
  _cuda_se3_noise()     = config.noise.se3_noise;
  _cuda_mean()          = config.noise.mean;
  _cuda_std_dev()       = config.noise.std_dev;
  _cuda_uniform_bound() = config.noise.uniform_bound;
  _cuda_uniform_p()     = config.noise.uniform_p;

  _cuda_error_vector_p()      = config.cost.error_vector_p;
  _cuda_error_vector_v()      = config.cost.error_vector_v;
  _cuda_error_vector_q()      = config.cost.error_vector_q;
  _cuda_error_vector_w()      = config.cost.error_vector_w;
  _cuda_error_scalar_speed()  = config.cost.error_scalar_speed;
  _cuda_error_vector_p_proj() = config.cost.error_vector_p_proj_on_ref;

  _cuda_allowed_p_diff()      = config.cost.allowed_p_diff;
  _cuda_allowed_v_diff()      = config.cost.allowed_v_diff;
  _cuda_allowed_q_diff()      = config.cost.allowed_q_diff;
  _cuda_allowed_w_diff()      = config.cost.allowed_w_diff;
  _cuda_allowed_speed_diff()  = config.cost.allowed_speed_diff;
  _cuda_allowed_p_proj_diff() = config.cost.allowed_p_proj_on_ref_diff;

  _cuda_error_excess_ang_vel_changes() = config.cost.error_excess_ang_vel_changes;
  _cuda_error_excess_throttle_change() = config.cost.error_excess_throttle_change;

  _cuda_allowed_ang_vel_change_multiple()  = config.cost.allowed_ang_vel_change_multiple;
  _cuda_allowed_throttle_change_multiple() = config.cost.allowed_throttle_change_multiple;

  _cuda_error_obstacle_hit() = config.cost.error_obstacle_hit;
  _cuda_error_heading()      = config.cost.error_heading;
}

/* Callbacks --------------------------------------------------------------- */

void GMPPIController::image_callback(const sensor_msgs::Image::ConstPtr &m) {
  /* Don't process image if controller isn't active or there is no state to
   * associate with the image. */
  if (!is_active_ || state_history_.size() == 0)
    return;

  /* Copy data from message to the CPU-side memory for images. */
  if (camera.img_height * camera.img_width * 2 != m->step * m->height) {
    throw std::runtime_error("Image message size is not correct!");
  }

  memcpy(_cuda_depth_img().data(), m->data.data(), m->step * m->height);

  {
    std::scoped_lock lock(img_data_mutex_);

    /* Find index of the first state which is OLDER than the image. */
    int n = state_history_.size() - 1;
    for (; n >= 0; n--) {
      if (state_history_[n].header.stamp < m->header.stamp)
        break;
    }

    /* Get pose and orientation from the state */
    const auto     &p        = state_history_[n].pose.position;
    const auto     &o_quat   = state_history_[n].pose.orientation;
    Eigen::Matrix3d o_double = mrs_lib::AttitudeConverter(o_quat);
    Eigen::Matrix3f o        = o_double.cast<float>();

    /* Combine the UAV orientation with the camera mounting matrix (extrinsic
     * camera parameters), invert the result (it's then used to transform points
     * from world coordinates to camera coordinates) */
    Eigen::Matrix3f img_time_rot_inv = (o * quad_mount_mat_);
    Eigen::Matrix3f img_time_rot     = img_time_rot_inv.inverse();

    image_stamp = m->header.stamp;

    /* Populate pose and orientation data on the CPU side. */
    /* Magic numbers are offsets of camera from UAV center. */
    _cuda_img_time_translation().setValues({-((float)p.x + 0.08f), -((float)p.y + 0.0175f), -((float)p.z - 0.0907f)});
    _cuda_img_time_rotation().setValues({{img_time_rot(0, 0), img_time_rot(0, 1), img_time_rot(0, 2)},
                                         {img_time_rot(1, 0), img_time_rot(1, 1), img_time_rot(1, 2)},
                                         {img_time_rot(2, 0), img_time_rot(2, 1), img_time_rot(2, 2)}});
    _cuda_img_time_rotation_inv().setValues({{img_time_rot_inv(0, 0), img_time_rot_inv(0, 1), img_time_rot_inv(0, 2)},
                                             {img_time_rot_inv(1, 0), img_time_rot_inv(1, 1), img_time_rot_inv(1, 2)},
                                             {img_time_rot_inv(2, 0), img_time_rot_inv(2, 1), img_time_rot_inv(2, 2)}});

    /* Remove all state history older than the received image. */
    if (n > 0)
      state_history_.erase(state_history_.begin(), state_history_.begin() + n);
  }
}

void GMPPIController::img_thread_func() {
  while (ros::ok()) {
    callback_queue_.callAvailable(ros::WallDuration(0.01));
  }
}

//
} // namespace gmppi_controller

#include <pluginlib/class_list_macros.h>
PLUGINLIB_EXPORT_CLASS(gmppi_controller::GMPPIController, mrs_uav_managers::Controller)
