/* includes //{ */

#include <thread>

#include <ros/package.h>
#include <ros/ros.h>

#include <mrs_uav_managers/controller.h>

#include <mrs_lib/attitude_converter.h>
#include <mrs_lib/mutex.h>
#include <mrs_lib/param_loader.h>

#include <mrs_msgs/FutureTrajectory.h>

#include "config.hpp"
#include "gmppi_cuda.cuh"

#define RM Eigen::RowMajor

//}

namespace gmppi_controller
{
#define CREATE_GETTER_1D(name, s1)                                                                                                                             \
  inline auto _cuda_##name() {                                                                                                                                 \
    return Eigen::TensorMap<Eigen::Tensor<float, 1, RM>>(mppi_cuda.name, (s1));                                                                                \
  }

#define CREATE_GETTER_1D_BOOL(name, s1)                                                                                                                        \
  inline auto _cuda_##name() {                                                                                                                                 \
    return Eigen::TensorMap<Eigen::Tensor<bool, 1, RM>>(mppi_cuda.name, (s1));                                                                                 \
  }

#define CREATE_GETTER_1D_UINT8T(name, s1)                                                                                                                      \
  inline auto _cuda_##name() {                                                                                                                                 \
    return Eigen::TensorMap<Eigen::Tensor<uint8_t, 1, RM>>(mppi_cuda.name, (s1));                                                                              \
  }

#define CREATE_GETTER_1D_UINT16T(name, s1)                                                                                                                     \
  inline auto _cuda_##name() {                                                                                                                                 \
    return Eigen::TensorMap<Eigen::Tensor<uint16_t, 1, RM>>(mppi_cuda.name, (s1));                                                                             \
  }

#define CREATE_GETTER_1D_INT(name, s1)                                                                                                                         \
  inline auto _cuda_##name() {                                                                                                                                 \
    return Eigen::TensorMap<Eigen::Tensor<int, 1, RM>>(mppi_cuda.name, (s1));                                                                                  \
  }

#define CREATE_GETTER_2D(name, s1, s2)                                                                                                                         \
  auto _cuda_##name() {                                                                                                                                        \
    return Eigen::TensorMap<Eigen::Tensor<float, 2, RM>>(mppi_cuda.name, (s1), (s2));                                                                          \
  }

#define CREATE_GETTER_2D_UINT8T(name, s1, s2)                                                                                                                  \
  auto _cuda_##name() {                                                                                                                                        \
    return Eigen::TensorMap<Eigen::Tensor<uint8_t, 2, RM>>(mppi_cuda.name, (s1), (s2));                                                                        \
  }

#define CREATE_GETTER_3D(name, s1, s2, s3)                                                                                                                     \
  inline auto _cuda_##name() {                                                                                                                                 \
    return Eigen::TensorMap<Eigen::Tensor<float, 3, RM>>(mppi_cuda.name, (s1), (s2), (s3));                                                                    \
  }

#define CREATE_GETTER_4D_UINT16T(name, s1, s2, s3, s4)                                                                                                         \
  inline auto _cuda_##name() {                                                                                                                                 \
    return Eigen::TensorMap<Eigen::Tensor<uint16_t, 4, RM>>(mppi_cuda.name, (s1), (s2), (s3), (s4));                                                           \
  }

class GMPPIController : public mrs_uav_managers::Controller {
public:
  ~GMPPIController();

  bool initialize(const ros::NodeHandle &nh, std::shared_ptr<mrs_uav_managers::control_manager::CommonHandlers_t> common_handlers,
                  std::shared_ptr<mrs_uav_managers::control_manager::PrivateHandlers_t> private_handlers);

  bool activate(const ControlOutput &last_control_output);

  void deactivate(void);

  void updateInactive(const mrs_msgs::UavState &uav_state, const std::optional<mrs_msgs::TrackerCommand> &tracker_command);

  ControlOutput updateActive(const mrs_msgs::UavState &uav_state, const mrs_msgs::TrackerCommand &tracker_command);

  void load_yaml_params(mrs_lib::ParamLoader &param_loader);

  const mrs_msgs::ControllerStatus getStatus();

  void switchOdometrySource(const mrs_msgs::UavState &new_uav_state);

  void resetDisturbanceEstimators(void);

  const mrs_msgs::DynamicsConstraintsSrvResponse::ConstPtr setConstraints(const mrs_msgs::DynamicsConstraintsSrvRequest::ConstPtr &cmd);

  /* Custom config loading ------------------------------------------------- */

  MPPIConfigV2   config;
  CameraConfigV2 camera;
  QuadConfig     quad;

  /** Keep track of controller iteration for "n" warm-up and logging */
  size_t ctrl_iter{0};
  /** Keep track of image iteration for logging */
  size_t img_iter{1};

  void load_npy_params(std::string &file_path);

  /* Trajectory/Ctrl data -------------------------------------------------- */

  CREATE_GETTER_1D(base_state, config.nx);

  /* (mppi_config.nx + 3) because they include acceleration as well! */
  CREATE_GETTER_2D(reference_states, config.T + 1, (config.nx + 3));
  CREATE_GETTER_2D(reference_mppi_commands, config.T, config.nu);
  CREATE_GETTER_2D(nominal_mppi_states, config.T + 1, config.nx);
  CREATE_GETTER_2D(nominal_mppi_commands, config.T, config.nu);

  CREATE_GETTER_3D(rollout_states, config.K, config.T + 1, config.nx);
  CREATE_GETTER_3D(rollout_commands, config.K, config.T, config.nu);
  CREATE_GETTER_1D(rollout_costs, config.K);

  CREATE_GETTER_1D(u_min, config.nu);
  CREATE_GETTER_1D(u_max, config.nu);
  CREATE_GETTER_2D(quad_I, 3, 3);
  CREATE_GETTER_2D(quad_I_inv, 3, 3);
  CREATE_GETTER_2D(force_torque_mixer, 4, 4);
  CREATE_GETTER_2D(force_torque_mixer_inv, 4, 4);

  CREATE_GETTER_2D(next_gates, 3, 3);

  CREATE_GETTER_2D_UINT8T(depth_img, camera.img_height, camera.img_width * 2);
  CREATE_GETTER_2D_UINT8T(depth_img_a, camera.img_height, camera.img_width * 2);
  CREATE_GETTER_4D_UINT16T(annotation_positions, 32, config.T, 9, 3);
  CREATE_GETTER_1D_BOOL(new_depth_img, 1);
  CREATE_GETTER_2D(cam_matrix, 3, 3);
  CREATE_GETTER_2D(img_time_rotation, 3, 3);
  CREATE_GETTER_2D(img_time_rotation_inv, 3, 3);
  CREATE_GETTER_1D(img_time_translation, 3);

  /* Cost and noise data --------------------------------------------------- */

  CREATE_GETTER_1D_INT(n_sequence, config.T);
  CREATE_GETTER_1D(se3_noise, 4);

  CREATE_GETTER_3D(mean, 2, config.T, config.nu);
  CREATE_GETTER_3D(std_dev, 2, config.T, config.nu);
  CREATE_GETTER_3D(uniform_bound, 2, config.T, config.nu);
  CREATE_GETTER_3D(uniform_p, 2, config.T, config.nu);

  CREATE_GETTER_2D(error_vector_p, 2, config.T);
  CREATE_GETTER_2D(error_vector_v, 2, config.T);
  CREATE_GETTER_2D(error_vector_q, 2, config.T);
  CREATE_GETTER_2D(error_vector_w, 2, config.T);
  CREATE_GETTER_2D(error_scalar_speed, 2, config.T);
  CREATE_GETTER_2D(error_vector_p_proj, 2, config.T);

  CREATE_GETTER_2D(allowed_p_diff, 2, config.T);
  CREATE_GETTER_2D(allowed_v_diff, 2, config.T);
  CREATE_GETTER_2D(allowed_q_diff, 2, config.T);
  CREATE_GETTER_2D(allowed_w_diff, 2, config.T);
  CREATE_GETTER_2D(allowed_speed_diff, 2, config.T);
  CREATE_GETTER_2D(allowed_p_proj_diff, 2, config.T);

  CREATE_GETTER_2D(error_excess_ang_vel_changes, 2, config.T);
  CREATE_GETTER_2D(error_excess_throttle_change, 2, config.T);

  CREATE_GETTER_2D(allowed_ang_vel_change_multiple, 2, config.T);
  CREATE_GETTER_2D(allowed_throttle_change_multiple, 2, config.T);

  CREATE_GETTER_2D(error_obstacle_hit, 2, config.T);
  CREATE_GETTER_2D(error_heading, 2, config.T);

  CREATE_GETTER_1D_UINT16T(obstacle_hits, config.K);

  ros::NodeHandle nh_;

  bool is_initialized_ = false;
  bool is_active_      = false;
  bool was_active_     = false;

  std::shared_ptr<mrs_uav_managers::control_manager::CommonHandlers_t>  common_handlers_;
  std::shared_ptr<mrs_uav_managers::control_manager::PrivateHandlers_t> private_handlers_;

  /* UAV State ------------------------------------------------------------- */

  mrs_msgs::UavState uav_state_;
  std::mutex         mutex_uav_state_;

  /* dynamic reconfigure server -------------------------------------------- */

  SE3ConfigV2 se3_params_;
  std::mutex  mutex_se3_params_;

  /* constraints ----------------------------------------------------------- */

  mrs_msgs::DynamicsConstraints constraints_;
  std::mutex                    mutex_constraints_;

  /* throttle generation and mass estimation ------------------------------- */

  float uav_mass_;

  /* activation and output ------------------------------------------------- */

  ControlOutput last_control_output_;
  ControlOutput activation_control_output_;

  std::chrono::_V2::steady_clock::time_point last_update_time_;
  std::chrono::_V2::steady_clock::time_point start_time_;

  std::atomic<bool> first_iteration_ = true;
  /* Subscribers & Publishers ---------------------------------------------- */
  ros::Publisher pub_reference_trajectory_;
  ros::Publisher pub_nominal_trajectory_;
  ros::Publisher pub_rollout_trajectories_;
  // ros::Publisher pub_img_annotation_;
  ros::Publisher pub_run_times_;
  ros::Publisher pub_annotation_positions_;

  void publish_data();

  /* MPPI config ----------------------------------------------------------- */

  Eigen::Tensor<float, 1, RM> u_min{4}; // (config.nu)
  Eigen::Tensor<float, 1, RM> u_max{4}; // (config.nu)

  const mrs_msgs::HwApiAttitudeRateCmd compute_control();

  void update_nominal_commands();

  size_t set_nominal_commands(const Eigen::Tensor<float, 2, RM> &nominal_commands_new, size_t start_idx);

  void hover(const geometry_msgs::Point &p);

  void update_reference_trajectory(const mrs_msgs::MpcPredictionFullState &predicted_trajectory, Eigen::Tensor<int, 1, RM> n_sequence);

  double linear_interpolation(const double data1, const double data2, const double t1, const double t2, const double t);

  /* mppi_cuda holds allocated data using CUDA unified memory */
  V2ControllerCuda mppi_cuda;

  /* Storing previous timeline */
  Eigen::Tensor<float, 1, RM> previous_timeline{config.T + 1};

  /* For "previous" initialization of nominal commands - currently unused. */
  bool initial_nominal_cmds_set{false};

  /* Image receiving */
  ros::Subscriber image_sub_;
  ros::Subscriber sub_battery;

  std::thread        img_thread_;
  ros::CallbackQueue callback_queue_;
  void               img_thread_func();
  void               image_callback(const sensor_msgs::Image::ConstPtr &msg);

  ros::Time image_stamp;

  std::mutex img_data_mutex_;

  /* Data required for correct processing of images */
  std::vector<mrs_msgs::UavState> state_history_;

  Eigen::Matrix3f quad_mount_mat_;

  void init_cuda_config_transfer();

  bool loadParameters();
  void setupSystemModelAndCuda();
  void setupPublishersAndSubscribers();
};
} // namespace gmppi_controller
