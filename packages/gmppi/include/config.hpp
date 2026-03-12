#ifndef __CONFIG__
#define __CONFIG__

#include <eigen3/unsupported/Eigen/CXX11/Tensor>

struct SE3ConfigV2
{
  float kpxy;
  float kvxy;
  float krxy;
  float kpz;
  float kvz;
  float krz;
};

struct CameraConfigV2
{
  int   img_width;              /** Depth camera image width. */
  int   img_height;             /** Depth camera image height. */
  int   cam_f_x;                /** Camera "f_x" value. */
  int   cam_f_y;                /** Camera "f_y" value. */
  float assumed_obstacle_depth; /** Units are meters. */
  float obstacle_front_buffer;  /** Units are meters. */
  int   tilt_up_deg;
};

/** The source of this is quad.yaml */
struct QuadConfig
{
  float l;
  float mass;
  float g;
  float ctau;
  float T_min;
  float T_max;

  float dim_x{1.0};
  float dim_y{1.0};
  float dim_z{1.0};

  float omega_max_xy;
  float omega_max_z;

  int rpm_min;
  int rpm_max;

  float drag_x;
  float drag_y;
  float drag_z;

  /** (nu) min/max values for each dimension of control to pass into dynamics */
  Eigen::Tensor<float, 1, Eigen::RowMajor> u_min;
  Eigen::Tensor<float, 1, Eigen::RowMajor> u_max;

  Eigen::Tensor<float, 2, Eigen::RowMajor> I{3, 3};     // Inertia
  Eigen::Tensor<float, 2, Eigen::RowMajor> I_inv{3, 3}; // Inverse
};

struct MPPINoiseConfigV2
{
  /** Timestep multipliers; (T) */
  Eigen::Tensor<int, 1, Eigen::RowMajor> n_array;

  /** Std. dev. for SE(3) params; (4) */
  Eigen::Tensor<float, 1, Eigen::RowMajor> se3_noise;

  /** Mean for MPPI noise; (2 x T x nu)
   *  Where:
   *  - 2 is number of runs
   *  - T is number of timesteps
   *  - nu is number of commands
   *  Note: If mean != 0, a bimodal distribution is used.
   **/
  Eigen::Tensor<float, 3, Eigen::RowMajor> mean;

  /** Std. dev. for MPPI noise (2 x T x nu) */
  Eigen::Tensor<float, 3, Eigen::RowMajor> std_dev;

  /** Uniform distribution bounds for MPPI noise (2 x T x nu) */
  Eigen::Tensor<float, 3, Eigen::RowMajor> uniform_bound;

  /** Probability of using uniform distribution (2 x T x nu) */
  Eigen::Tensor<float, 3, Eigen::RowMajor> uniform_p;
};

struct MPPICostConfigV2
{
  /**
   * Costs for every timestep of both runs for each parameter
   * along with allowed quantities/ratios:
   * All (2 x T)
   **/
  Eigen::Tensor<float, 2, Eigen::RowMajor> error_vector_p;
  Eigen::Tensor<float, 2, Eigen::RowMajor> error_vector_v;
  Eigen::Tensor<float, 2, Eigen::RowMajor> error_vector_q;
  Eigen::Tensor<float, 2, Eigen::RowMajor> error_vector_w;
  Eigen::Tensor<float, 2, Eigen::RowMajor> error_scalar_speed;
  Eigen::Tensor<float, 2, Eigen::RowMajor> error_vector_p_proj_on_ref;
  Eigen::Tensor<float, 2, Eigen::RowMajor> allowed_p_diff;
  Eigen::Tensor<float, 2, Eigen::RowMajor> allowed_v_diff;
  Eigen::Tensor<float, 2, Eigen::RowMajor> allowed_q_diff;
  Eigen::Tensor<float, 2, Eigen::RowMajor> allowed_w_diff;
  Eigen::Tensor<float, 2, Eigen::RowMajor> allowed_speed_diff;
  Eigen::Tensor<float, 2, Eigen::RowMajor> allowed_p_proj_on_ref_diff;
  Eigen::Tensor<float, 2, Eigen::RowMajor> error_excess_ang_vel_changes;
  Eigen::Tensor<float, 2, Eigen::RowMajor> error_excess_throttle_change;
  Eigen::Tensor<float, 2, Eigen::RowMajor> allowed_ang_vel_change_multiple;
  Eigen::Tensor<float, 2, Eigen::RowMajor> allowed_throttle_change_multiple;
  Eigen::Tensor<float, 2, Eigen::RowMajor> error_obstacle_hit;
  Eigen::Tensor<float, 2, Eigen::RowMajor> error_heading;
};

struct MPPIConfigV2
{
  int K;     /** Sampled trajectories */
  int SE3_K; /** of total dedicated to SE(3) */
  int REG_K; /** of total from reference, not nominal */
  int T;     /** Control and prediction horizon */

  float dt;
  int   seed;

  /**
   * What to initialize nominal control with and what to
   * append to nominal control along the way.
   * "hover": (g, 0, 0, 0)
   * "previous": (nom_command[-2]) (initialized with hover)
   * "reference": (T, wx, wy, wz)
   */
  std::string nominal_command_init;

  /**
   * Whether to do a 1 second warm-up period at the start.
   */
  bool warm_up;

  int nx; /** State space dimension */
  int nu; /** Input space dimension */

  /**
   * Whether to run controller twice from a single call.
   * (Second call can be focued on smoothness/precision)
   */
  bool double_run;

  /**
   * How many commands from nominal sequence to average for output.
   */
  int  filter_command_count;
  bool update_nominal_with_avgs;

  /** Model temperature. */
  float lambda;

  /** Determines how long final timesteps of rollout are to make sure the
   * algorithm is as precise as it can be while not looking further than a
   * camera can see. */
  float lookahead_distance;

  /* Minimum speed at which to always turn in direction of current velocity. */
  float min_speed_for_heading;

  /* Deterministic z-axis orienting coefficient for proportional control. */
  float krz_deterministic;

  /* Inter-step smoothing */
  float inter_step_smoothing;

  /* Camera topic */
  std::string camera_topic;

  /** Noise config */
  MPPINoiseConfigV2 noise;
  MPPICostConfigV2  cost;
  SE3ConfigV2       se3;
};

class ConfigV2 {
public:
  ConfigV2();
  ConfigV2(const std::string &exp_path, const std::string &config_folder_path);
  void initialize(const std::string &exp_path, const std::string &config_folder_path);
  void initialize_npy(const std::string &config_folder_path);

  // QuadConfig quad;
  // EnvironmentConfigV2 env;
  // RecordingConfig recording;
  CameraConfigV2 camera;
  // ControllerConfigV2 controller;
  SE3ConfigV2  se3;
  MPPIConfigV2 mppi;

  MPPINoiseConfigV2 noise;
  MPPICostConfigV2  cost;
};

#endif /* __CONFIG__ */
