#ifndef __V2_CUDA__
#define __V2_CUDA__

#include "config.hpp"

// TODO: Make this a config parameter
#define IMG_HISTORY_LENGTH 10
#define IMG_SAVE_PERIOD 5

#define DEC_MVS(type, name)                                                                                                                                    \
  int   name##_size;                                                                                                                                           \
  type *name;                                                                                                                                                  \
  type *name##_device;                                                                                                                                         \
  void  mv_##name##_to_device();                                                                                                                               \
  void  mv_##name##_to_host();

#define DEC_MVS_MAP(type, name)                                                                                                                                \
  int   name##_size;                                                                                                                                           \
  type *name;                                                                                                                                                  \
  type *name##_device;

struct V2CudaConfig
{
  struct ControllerConfigCuda
  {
    float dt;                   /** Discretization timestep [s] */
    float waypoint_tolerance_2; /** Gate completion tolerance squared [m] */
  } ctrl;

  struct MPPIConfigCuda
  {
    int K;     /** Sampled trajectories */
    int SE3_K; /** of which used for SE(3) rollouts */
    int REG_K; /** of total from reference, not nominal */
    int T;     /** Control and prediction horizon */

    int nx; /** State space dimension */
    int nu; /** Input space dimension */

    float min_speed_for_heading;
    float krz_deterministic;

    float inter_step_smoothing;
  } mppi;

  struct SE3ConfigCuda
  {
    float kpxy;
    float kvxy;
    float krxy;
    float kpz;
    float kvz;
    float krz;
  } se3;

  struct QuadConfigCuda
  {
    float l;
    float mass;
    float g;
    float ctau;
    int   rpm_2_min;
    int   rpm_2_max;
    float T_min;
    float T_max;
    float dim_x;
    float dim_y;
    float dim_z;
    float drag_x;
    float drag_y;
    float drag_z;
  } quad;

  struct CameraConfigCuda
  {
    int   img_height;
    int   img_width;
    int   f_x;
    int   f_y;
    int   u_0;
    int   v_0;
    float assumed_obstacle_depth;
    float obstacle_front_buffer;
  } cam;
};

class V2ControllerCuda {
public:
  V2ControllerCuda();
  ~V2ControllerCuda();

  void init(MPPIConfigV2 &config, CameraConfigV2 &camera, QuadConfig &quad, const int thread_id, const SE3ConfigV2 &mppi_config);

  void update_config(const SE3ConfigV2 &mppi_config);

  /**
   * @brief Entry-point to GPU computations.
   *
   * All GPU computations are done at once to hopefully increase performance.
   */
  void generate_rollouts_and_costs(bool second_iter);

  /** See commented V2CudaData for descriptions.. */
  DEC_MVS_MAP(float, base_state);
  DEC_MVS_MAP(float, reference_states);
  DEC_MVS_MAP(float, reference_mppi_commands);
  DEC_MVS_MAP(float, nominal_mppi_states);
  DEC_MVS_MAP(float, nominal_mppi_commands);
  DEC_MVS_MAP(float, rollout_states);
  DEC_MVS_MAP(float, rollout_commands);
  DEC_MVS_MAP(float, rollout_costs);
  DEC_MVS_MAP(float, next_gates);
  DEC_MVS_MAP(float, u_min);
  DEC_MVS_MAP(float, u_max);
  DEC_MVS_MAP(float, quad_I);
  DEC_MVS_MAP(float, quad_I_inv);
  DEC_MVS_MAP(float, force_torque_mixer);
  DEC_MVS_MAP(float, force_torque_mixer_inv);
  DEC_MVS_MAP(uint8_t, depth_img);
  DEC_MVS_MAP(uint8_t, depth_img_a);
  DEC_MVS_MAP(uint16_t, annotation_positions);
  DEC_MVS_MAP(bool, new_depth_img);
  DEC_MVS_MAP(float, cam_matrix);
  DEC_MVS_MAP(float, img_time_rotation);
  DEC_MVS_MAP(float, img_time_rotation_inv);
  DEC_MVS_MAP(float, img_time_translation);
  DEC_MVS_MAP(int, n_sequence);
  DEC_MVS_MAP(float, se3_noise);
  DEC_MVS_MAP(float, mean);
  DEC_MVS_MAP(float, std_dev);
  DEC_MVS_MAP(float, uniform_bound);
  DEC_MVS_MAP(float, uniform_p);
  DEC_MVS_MAP(float, error_vector_p);
  DEC_MVS_MAP(float, error_vector_v);
  DEC_MVS_MAP(float, error_vector_q);
  DEC_MVS_MAP(float, error_vector_w);
  DEC_MVS_MAP(float, error_scalar_speed);
  DEC_MVS_MAP(float, error_vector_p_proj);
  DEC_MVS_MAP(float, allowed_p_diff);
  DEC_MVS_MAP(float, allowed_v_diff);
  DEC_MVS_MAP(float, allowed_q_diff);
  DEC_MVS_MAP(float, allowed_w_diff);
  DEC_MVS_MAP(float, allowed_speed_diff);
  DEC_MVS_MAP(float, allowed_p_proj_diff);
  DEC_MVS_MAP(float, error_excess_ang_vel_changes);
  DEC_MVS_MAP(float, error_excess_throttle_change);
  DEC_MVS_MAP(float, allowed_ang_vel_change_multiple);
  DEC_MVS_MAP(float, allowed_throttle_change_multiple);
  DEC_MVS_MAP(float, error_obstacle_hit);
  DEC_MVS_MAP(float, error_heading);
  DEC_MVS_MAP(uint16_t, obstacle_hits);

  /**
   * This is of type `cudaStream_t`, but nothing from the CUDA kernel can be
   * imported here because this file is imported from code not compiled by the
   * NVCC, so that would break things. So it has to be saved as a void* and
   * cast back as necessary...
   */
  void *mppi_stream;

  /**
   * Second stream for saving images. This needs to be done once every time a
   * new image comes in, so it makes sense for it to run on a separate kernel,
   * but that requires a second stream in order for this to be async.
   */
  void *img_stream;

  /**
   * This is of type `curandState`, but nothing from the CUDA kernel can be
   * imported here because this file is imported from code not compiled by the
   * NVCC, so that would break things. So it has to be saved as a void* and cast
   * back as necessary...
   */
  void *rng_states;

  int next_img_index{0};
  int number_of_imgs{0};
  int rem_til_save{0};

  /** Storing the last valid heading. When the XY projection of velocity goes
   * below some threshold (likely around 0.5 m/s), the heading can no longer be
   * determined from that, so instead, we memorize the last used heading x and y
   * components.
   */

  /** Calls cudaStreamSynchronize on the main stream to wait for all memory
   * transfers to finish. */
  void wait_for_mvs();

  /** Calls cudaStreamSynchronize on the image stream to wait for all memory
   * transfers to finish. */
  void wait_for_mvs_img();

  /** Which thread (experiment) this is - informs which GPU to use. */
  int thread_id;

  V2CudaConfig *conf;
  V2CudaConfig *conf_device;
};

#endif /* __V2_CUDA__ */
