#include "config.hpp"
#include "gmppi_cuda.cuh"

#include <curand_kernel.h>
#include <time.h>
#include <thread>

#define E_CHK(err)                                                                                                                                             \
  {                                                                                                                                                            \
    cudaError_t last_error_found = err;                                                                                                                        \
    if (last_error_found != cudaSuccess)                                                                                                                       \
      fprintf(stderr, "CUDA err: %s\n", cudaGetErrorString(last_error_found));                                                                                 \
  }

#define HOST_ALLOC(ptr, size) E_CHK(cudaHostAlloc(ptr, size, cudaHostAllocDefault))

#define HOST_ALLOC_MAP(ptr, size) E_CHK(cudaHostAlloc(ptr, size, cudaHostAllocMapped))

#define DEVC_ALLOC(ptr, size) E_CHK(cudaMalloc(ptr, size))

#define DEVC_GET_MAP(hostPtr, devcPtrPtr) E_CHK(cudaHostGetDevicePointer(devcPtrPtr, hostPtr, 0))

#define BOTH_ALLOC_MAP(data_field, len)                                                                                                                        \
  {                                                                                                                                                            \
    HOST_ALLOC_MAP((void **)&data_field, len);                                                                                                                 \
    data_field##_size = len;                                                                                                                                   \
    DEVC_GET_MAP((void *)data_field, (void **)&data_field##_device);                                                                                           \
  }

#define BOTH_ALLOC(data_field, len)                                                                                                                            \
  {                                                                                                                                                            \
    HOST_ALLOC((void **)&data_field, len);                                                                                                                     \
    data_field##_size = len;                                                                                                                                   \
    DEVC_ALLOC((void **)&data_field##_device, len);                                                                                                            \
  }

#define BOTH_FREE(data_field)                                                                                                                                  \
  {                                                                                                                                                            \
    cudaFreeHost(data_field);                                                                                                                                  \
    cudaFree(data_field##_device);                                                                                                                             \
  }

#define BOTH_FREE_MAP(data_field)                                                                                                                              \
  {                                                                                                                                                            \
    cudaFreeHost(data_field);                                                                                                                                  \
  }

#define DEF_MVS(type, name)                                                                                                                                    \
  void V2ControllerCuda::mv_##name##_to_device() {                                                                                                             \
    cudaMemcpyAsync((void *)name##_device, (void *)name, name##_size, cudaMemcpyHostToDevice, *(cudaStream_t *)mppi_stream);                                   \
  }                                                                                                                                                            \
  void V2ControllerCuda::mv_##name##_to_host() {                                                                                                               \
    cudaMemcpyAsync((void *)name, (void *)name##_device, name##_size, cudaMemcpyDeviceToHost, *(cudaStream_t *)mppi_stream);                                   \
  }

#define DEF_MVS_IMG(type, name)                                                                                                                                \
  void V2ControllerCuda::mv_##name##_to_device() {                                                                                                             \
    cudaMemcpyAsync((void *)name##_device, (void *)name, name##_size, cudaMemcpyHostToDevice, *(cudaStream_t *)img_stream);                                    \
  }                                                                                                                                                            \
  void V2ControllerCuda::mv_##name##_to_host() {                                                                                                               \
    cudaMemcpyAsync((void *)name, (void *)name##_device, name##_size, cudaMemcpyDeviceToHost, *(cudaStream_t *)img_stream);                                    \
  }

typedef struct
{
  float3 m_row[3];
} Matrix3x3;

inline __device__ int ref_state_at(int t, int index, V2CudaConfig *conf) {
  return t * (conf->mppi.nx + 3) + index;
}

inline __device__ int nom_state_at(int t, int index, V2CudaConfig *conf) {
  return t * conf->mppi.nx + index;
}

inline __device__ int nom_cmd_at(int t, int index, V2CudaConfig *conf) {
  return t * conf->mppi.nu + index;
}

inline __device__ int ro_state_at(int k, int t, int index, V2CudaConfig *conf) {
  return k * (conf->mppi.T + 1) * conf->mppi.nx + t * conf->mppi.nx + index;
}

inline __device__ int annot_at(int k, int t, V2CudaConfig *conf) {
  return k * conf->mppi.T * 9 * 3 + t * 9 * 3;
}

inline __device__ int ro_cmd_at(int k, int t, int index, V2CudaConfig *conf) {
  return k * conf->mppi.T * conf->mppi.nu + t * conf->mppi.nu + index;
}

inline __device__ int noise_param_at(int r, int t, int i, V2CudaConfig *conf) {
  return r * conf->mppi.T * conf->mppi.nu + t * conf->mppi.nu + i;
}

inline __device__ int cost_param_at(int r, int t, V2CudaConfig *conf) {
  return r * conf->mppi.T + t;
}

/** Operators for Quaternions and vectors */

inline __device__ float2 operator+(const float2 &a, const float2 &b) {
  return make_float2(a.x + b.x, a.y + b.y);
}

inline __device__ float2 operator*(const float &a, const float2 &b) {
  return make_float2(a * b.x, a * b.y);
}

inline __device__ float3 operator-(const float3 &a, const float3 &b) {
  return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

inline __device__ float3 operator+(const float3 &a, const float3 &b) {
  return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

inline __device__ float3 operator*(const float &a, const float3 &b) {
  return make_float3(a * b.x, a * b.y, a * b.z);
}

inline __device__ float3 operator/(const float3 &a, const float &b) {
  return make_float3(a.x / b, a.y / b, a.z / b);
}

inline __device__ float4 operator-(const float4 &a, const float4 &b) {
  return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

inline __device__ float4 operator-(const float4 &a, const float &b) {
  return make_float4(a.x + b, a.y + b, a.z + b, a.w + b);
}

inline __device__ float4 operator+(const float4 &a, const float4 &b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

inline __device__ float4 operator+=(const float4 &a, const float4 &b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

inline __device__ float4 operator/(const float4 &a, const float &b) {
  return make_float4(a.x / b, a.y / b, a.z / b, a.w / b);
}

inline __device__ float4 operator*(const float &a, const float4 &b) {
  return make_float4(a * b.x, a * b.y, a * b.z, a * b.w);
}

inline __device__ float3 operator*(const float3 &a, const float3 &b) {
  return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}

inline __device__ float4 operator*(const float4 &a, const float4 &b) {
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

inline __device__ float4 operator>(const float4 &a, const float4 &b) {
  return make_float4(a.x > b.x, a.y > b.y, a.z > b.z, a.w > b.w);
}

inline __device__ float4 operator>(const float4 &a, const float &b) {
  return make_float4(a.x > b, a.y > b, a.z > b, a.w > b);
}

inline __device__ float4 operator-(const float &a, const float4 &b) {
  return make_float4(a - b.x, a - b.y, a - b.z, a - b.w);
}

inline __device__ Matrix3x3 operator-(const Matrix3x3 &a, const Matrix3x3 &b) {
  Matrix3x3 r;
  r.m_row[0] = a.m_row[0] - b.m_row[0];
  r.m_row[1] = a.m_row[1] - b.m_row[1];
  r.m_row[2] = a.m_row[2] - b.m_row[2];
  return r;
}

/** Matrix and vector functions */

inline __device__ float3 mat_vec_mul(const Matrix3x3 &M, const float3 &v) {
  float3 ans;
  ans.x = v.x * M.m_row[0].x + v.y * M.m_row[0].y + v.z * M.m_row[0].z;
  ans.y = v.x * M.m_row[1].x + v.y * M.m_row[1].y + v.z * M.m_row[1].z;
  ans.z = v.x * M.m_row[2].x + v.y * M.m_row[2].y + v.z * M.m_row[2].z;
  return ans;
}

inline __device__ float3 cross_product(const float3 &a, const float3 &b) {
  return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

inline __device__ Matrix3x3 mat_mat_mul(const Matrix3x3 &a, const Matrix3x3 &b) {
  Matrix3x3 r;

  // Compute each row of the result matrix using dot product and column-major
  // form
  r.m_row[0].x = a.m_row[0].x * b.m_row[0].x + a.m_row[0].y * b.m_row[1].x + a.m_row[0].z * b.m_row[2].x;
  r.m_row[0].y = a.m_row[0].x * b.m_row[0].y + a.m_row[0].y * b.m_row[1].y + a.m_row[0].z * b.m_row[2].y;
  r.m_row[0].z = a.m_row[0].x * b.m_row[0].z + a.m_row[0].y * b.m_row[1].z + a.m_row[0].z * b.m_row[2].z;

  r.m_row[1].x = a.m_row[1].x * b.m_row[0].x + a.m_row[1].y * b.m_row[1].x + a.m_row[1].z * b.m_row[2].x;
  r.m_row[1].y = a.m_row[1].x * b.m_row[0].y + a.m_row[1].y * b.m_row[1].y + a.m_row[1].z * b.m_row[2].y;
  r.m_row[1].z = a.m_row[1].x * b.m_row[0].z + a.m_row[1].y * b.m_row[1].z + a.m_row[1].z * b.m_row[2].z;

  r.m_row[2].x = a.m_row[2].x * b.m_row[0].x + a.m_row[2].y * b.m_row[1].x + a.m_row[2].z * b.m_row[2].x;
  r.m_row[2].y = a.m_row[2].x * b.m_row[0].y + a.m_row[2].y * b.m_row[1].y + a.m_row[2].z * b.m_row[2].y;
  r.m_row[2].z = a.m_row[2].x * b.m_row[0].z + a.m_row[2].y * b.m_row[1].z + a.m_row[2].z * b.m_row[2].z;

  return r;
}

inline __device__ Matrix3x3 transpose(Matrix3x3 &mat) {
  Matrix3x3 res;
  res.m_row[0] = make_float3(mat.m_row[0].x, mat.m_row[1].x, mat.m_row[2].x);
  res.m_row[1] = make_float3(mat.m_row[0].y, mat.m_row[1].y, mat.m_row[2].y);
  res.m_row[2] = make_float3(mat.m_row[0].z, mat.m_row[1].z, mat.m_row[2].z);
  return res;
}

inline __device__ float dot_product(const float3 &a, const float3 &b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline __device__ float dot_product(const float4 &a, const float4 &b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

inline __device__ float4 max(const float4 &a, const float &b) {
  return make_float4(fmaxf(a.x, b), fmaxf(a.y, b), fmaxf(a.z, b), fmaxf(a.w, b));
}

inline __device__ float vec_norm(const float3 &vector) {
  return sqrt(dot_product(vector, vector));
}

/** Quaternion functions */

inline __device__ float4 qt_invert(const float4 q) {
  return make_float4(-q.x, -q.y, -q.z, q.w);
}

inline __device__ float4 qt_mul(const float4 a, const float4 b) {
  return make_float4(b.w * a.x + b.x * a.w - b.y * a.z + b.z * a.y, b.w * a.y + b.x * a.z + b.y * a.w - b.z * a.x,
                     b.w * a.z - b.x * a.y + b.y * a.x + b.z * a.w, b.w * a.w - b.x * a.x - b.y * a.y - b.z * a.z);
}

inline __device__ float4 qt_rotate(const float4 q, const float4 vec) {
  return qt_mul(qt_mul(q, vec), qt_invert(q));
}

/** Distance */

inline __device__ float dist_in_3d_sq(float *a, float *b) {
  const float diff_x = a[0] - b[0];
  const float diff_y = a[1] - b[1];
  const float diff_z = a[2] - b[2];
  return fma(diff_x, diff_x, fma(diff_y, diff_y, diff_z * diff_z));
}

inline __device__ float dist_in_3d(float *a, float *b) {
  return sqrt(dist_in_3d_sq(a, b));
}

inline __device__ float dist_in_3d_ignore_z(float *a, float *b) {
  const float diff_x = a[0] - b[0];
  const float diff_y = a[1] - b[1];
  return sqrt(fma(diff_x, diff_x, diff_y * diff_y));
}

inline __device__ float dist_q_approx(float *a, float *b) {
  const float dot_prod = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  return 1 - dot_prod * dot_prod;
}

inline __device__ float dist_q_approx_xy(float *ro_p, float *ref_p) {
  /* Step 1: Get xy-only quaternions (see Quaternion doc in Teams chat...) */
  const float4 ro  = make_float4(ro_p[1], ro_p[2], ro_p[3], ro_p[0]);
  const float4 ref = make_float4(ref_p[1], ref_p[2], ref_p[3], ref_p[0]);
  const float4 err = qt_mul(ro, qt_invert(ref));

  const float4 err_z = make_float4(0.0f, 0.0f, err.z, err.w) / sqrt(fma(err.w, err.w, err.z * err.z));

  const float4 err_xy = make_float4(err_z.w * err.x + err_z.z * err.y,  /* This is x! */
                                    err_z.w * err.y - err_z.z * err.x,  /* This is y! */
                                    err_z.w * err.z - err_z.z * err.w,  /* This is z! */
                                    err_z.w * err.w + err_z.z * err.z); /* This is w! */

  /* w,x,y,z indexes match theory here due to initialization above this
     line! */
  return 2 * acos(err_xy.w);
}

inline __device__ float3 qt_to_b1(const float4 &qt) {
  /* Heading is projection of transformed X axis on original XY plane
   * (normalized). */
  const float3 out = {1.0f - 2.0f * (qt.y * qt.y + qt.z * qt.z), 2.0f * (qt.x * qt.y + qt.w * qt.z), 2.0f * (qt.x * qt.z - qt.w * qt.y)};

  return out;
}

inline __device__ float3 vee_map(const Matrix3x3 &skew) {
  float3 arr = make_float3(-skew.m_row[2].y + skew.m_row[1].z, -skew.m_row[0].z + skew.m_row[2].x, -skew.m_row[1].x + skew.m_row[0].y);
  return arr / 2;
}

inline __device__ float angular_distance_22(const float2 v1, const float2 v2) {
  // Compute dot product
  const float dot_product = v1.x * v2.x + v1.y * v2.y;

  // Compute magnitudes
  const float mag_v1 = sqrtf(v1.x * v1.x + v1.y * v1.y);
  const float mag_v2 = sqrtf(v2.x * v2.x + v2.y * v2.y);

  // Compute cos(theta)
  float cos_theta = dot_product / (mag_v1 * mag_v2);

  // Clamp to avoid precision issues
  cos_theta = fmaxf(-1.0f, fminf(1.0f, cos_theta));

  // Compute sin(theta) using 2D cross product
  const float sin_theta = v1.x * v2.y - v1.y * v2.x;

  // Return signed angle in radians
  return atan2f(sin_theta, cos_theta);
}

inline __device__ float angular_distance_33(const float3 v1, const float3 v2) {
  return angular_distance_22(make_float2(v1.x, v1.y), make_float2(v2.x, v2.y));
}

inline __device__ float angular_distance_32(const float3 v1, const float2 v2) {
  return angular_distance_22(make_float2(v1.x, v1.y), v2);
}

/** Main loop functions */

__device__ void mppi_rollout(float                      *src_cmd,       /* Nominal command to add noise to */
                             float                      *ro_cmd,        /* Output array for rollout cmd */
                             int                         noise,         /* Whether to apply noise */
                             float                       n,             /* dt multiplier (changes noise!) */
                             float4                     &mean,          /* Abs. value of means for bimodal distribution */
                             float4                     &std_dev,       /* Standard deviation of normal dist. used for bimodal */
                             float4                     &uniform_bound, /* Abs. value of bounds used for uniform dist. */
                             float4                     &uniform_p,     /* Probability of using a uniform dist. */
                             curandStatePhilox4_32_10_t *k_state,       /* cuRAND state */
                             V2CudaConfig               *conf)                        /* Configuration pointer */
{
  float        multiplier      = noise * 10.0f / n;
  const float4 use_normal      = curand_uniform4(k_state) > uniform_p;
  const float4 uniform_d       = 2 * (curand_uniform4(k_state) - 0.5) * uniform_bound;
  const float4 use_upper       = curand_uniform4(k_state) > 0.5f;
  const float4 normal_d_center = std_dev * curand_normal4(k_state);
  const float4 normal_d        = normal_d_center + mean;
  const float4 normal_d_neg    = normal_d_center - mean;

  const float4 resulting_noise = multiplier * ((1.0 - use_normal) * uniform_d + use_normal * (use_upper * normal_d + (1 - use_upper) * normal_d_neg));

  ro_cmd[0] = src_cmd[0] + resulting_noise.x;
  ro_cmd[1] = src_cmd[1] + resulting_noise.y;
  ro_cmd[2] = src_cmd[2] + resulting_noise.z;
  ro_cmd[3] = src_cmd[3] + resulting_noise.w;
}

/** SE3 Functions ---------------------------------------------- */

inline __device__ float4 compute_se3_control(float        *rollout_state, /* Input array for state[i] */
                                             float        *ref_state,     /* Input array for ref_state[i] */
                                             float4       &se3_h_prm,     /* [kpxy, kvxy, krxy] */
                                             float4       &se3_v_prm,     /* [kpz, kvz, krz] */
                                             V2CudaConfig *conf)          /* Config pointer */
{
  const float3 x_d = make_float3(ref_state[0], ref_state[1], ref_state[2]);
  const float3 v_d = make_float3(ref_state[3], ref_state[4], ref_state[5]);
  const float3 a_d = make_float3(ref_state[6], ref_state[7], ref_state[8]);
  /** w is the last element, but it is treated as first below, so 9 is at the
   * end... */
  const float4 q_d = make_float4(ref_state[10], ref_state[11], ref_state[12], ref_state[9]);
  const float3 w_d = make_float3(ref_state[13], ref_state[14], ref_state[15]);

  const float3 x = make_float3(rollout_state[0], rollout_state[1], rollout_state[2]);
  const float3 v = make_float3(rollout_state[3], rollout_state[4], rollout_state[5]);
  /** w is the last element, but it is treated as first below, so 6 is at the
   * end... */
  const float4 q = make_float4(rollout_state[7], rollout_state[8], rollout_state[9], rollout_state[6]);

  const float &kpxy = se3_h_prm.x;
  const float &kvxy = se3_h_prm.y;
  const float &krxy = se3_h_prm.z;

  const float &kpz = se3_v_prm.x;
  const float &kvz = se3_v_prm.y;
  const float &krz = se3_v_prm.z;

  const float3 heading_d = qt_to_b1(q_d);
  Matrix3x3    R;
  R.m_row[0]    = make_float3(1.0f - 2.0f * (q.y * q.y + q.z * q.z), 2.0f * (q.x * q.y - q.w * q.z), 2.0f * (q.x * q.z + q.w * q.y));
  R.m_row[1]    = make_float3(2.0f * (q.x * q.y + q.w * q.z), 1.0f - 2.0f * (q.x * q.x + q.z * q.z), 2.0f * (q.y * q.z - q.w * q.x));
  R.m_row[2]    = make_float3(2.0f * (q.x * q.z - q.w * q.y), 2.0f * (q.y * q.z + q.w * q.x), 1.0f - 2.0f * (q.x * q.x + q.y * q.y));
  Matrix3x3 R_T = transpose(R);

  const float3 e_x = x_d - x;
  const float3 e_v = v_d - v;

  const float3 gravity_vector = make_float3(0.0, 0.0, conf->quad.g);

  Matrix3x3 D;
  D.m_row[0] = make_float3(conf->quad.drag_x, 0.0f, 0.0f);
  D.m_row[1] = make_float3(0.0f, conf->quad.drag_y, 0.0f);
  D.m_row[2] = make_float3(0.0f, 0.0f, conf->quad.drag_z);

  const Matrix3x3 RD   = mat_mat_mul(R, D);
  const Matrix3x3 RDRT = mat_mat_mul(RD, R_T);
  const float3    drag = mat_vec_mul(RDRT, v);

  float3 e_3 = make_float3(0.0, 0.0, 1.0);

  float3 force  = make_float3(kpxy, kpxy, kpz) * e_x + make_float3(kvxy, kvxy, kvz) * e_v + conf->quad.mass * (gravity_vector + a_d + drag);
  float  thrust = dot_product(force, mat_vec_mul(R, e_3));

  Matrix3x3 R_d_T;
  R_d_T.m_row[2]      = force / vec_norm(force);
  R_d_T.m_row[1]      = cross_product(R_d_T.m_row[2], heading_d);
  R_d_T.m_row[0]      = cross_product(R_d_T.m_row[1], R_d_T.m_row[2]);
  const Matrix3x3 R_d = transpose(R_d_T);

  const Matrix3x3 tmp0       = mat_mat_mul(R_d_T, R);
  const Matrix3x3 tmp1       = mat_mat_mul(R_T, R_d);
  const Matrix3x3 tmp        = tmp0 - tmp1;
  const float3    e_R        = vee_map(tmp) / 2;
  const float3    gains      = make_float3(krxy, krxy, krz);
  const float3    body_rates = (gains * e_R) + w_d;

  return make_float4(thrust, body_rates.x, body_rates.y, body_rates.z);
}

__device__ float4 se3_rollout(float                      *ro_state,    /* Input array for state[i] */
                              float                      *ref_state,   /* Input array for ref_state[i] */
                              float                       n,           /* dt multiplier (changes noise!) */
                              const float4               &se3_h_noise, /* Noise for horizontal coefficients */
                              const float4               &se3_v_noise, /* Noise for horizontal coefficients */
                              curandStatePhilox4_32_10_t *k_state,     /* cuRAND state */
                              V2CudaConfig               *c)                         /* Config pointer */
{
  /* krxy, krz and their noise are lowered for longer `dt` */
  V2CudaConfig::SE3ConfigCuda s           = c->se3;
  float4                      se3_h_prm   = make_float4(s.kpxy, s.kvxy, s.krxy / n, 0.0f);
  float4                      se3_v_prm   = make_float4(s.kpz, s.kvz, s.krz / n, 0.0f);
  float4                      multipliers = make_float4(1.0f, 1.0f, 1.0f / n, 1.0f / n);

  /* Apply noise to SE3 params and run SE(3) controller */
  se3_h_prm += se3_h_noise * multipliers;
  se3_v_prm += se3_v_noise * multipliers;
  return compute_se3_control(ro_state, ref_state, se3_h_prm, se3_v_prm, c);
}

/** End of SE3 Functions --------------------------------------- */

__device__ Matrix3x3 qt_2_mat(const float4 &qt) {
  const float w = qt.w;
  const float x = qt.x;
  const float y = qt.y;
  const float z = qt.z;

  /* Create a 3x3 rotation matrix */
  Matrix3x3 rot_mat;

  /* Compute the rotation matrix elements */

  rot_mat.m_row[0] = make_float3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y));
  rot_mat.m_row[1] = make_float3(2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x));
  rot_mat.m_row[2] = make_float3(2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y));

  return rot_mat;
}

inline __device__ void dynamics_body_rate_changes(const float *state, const float4 &cmd, float *out, const V2CudaConfig *conf) {
  const float3 vel = make_float3(state[3], state[4], state[5]);

  out[0] = state[3]; /* dp_x = v_x */
  out[1] = state[4]; /* dp_y = v_y */
  out[2] = state[5]; /* dp_z = v_z */

  const float4 q = make_float4(state[7], state[8], state[9], state[6]);
  /**
   * Zero in acc is padded at the end because the end is w and qt_mul (in
   * qt_rotate) treats w as the first index...
   */
  /* cmd.w is the thrust... */
  const float4 acc = make_float4(0.0f, 0.0f, cmd.w / conf->quad.mass, 0.0f);

  /* Taken from https://arxiv.org/pdf/2108.04537 */

  Matrix3x3 R   = qt_2_mat(q);
  Matrix3x3 R_T = transpose(R);

  Matrix3x3 D;
  D.m_row[0] = make_float3(conf->quad.drag_x, 0.0f, 0.0f);
  D.m_row[1] = make_float3(0.0f, conf->quad.drag_y, 0.0f);
  D.m_row[2] = make_float3(0.0f, 0.0f, conf->quad.drag_z);

  Matrix3x3 RD   = mat_mat_mul(R, D);
  Matrix3x3 RDRT = mat_mat_mul(RD, R_T);
  float3    drag = mat_vec_mul(RDRT, vel);

  const float4 dv = qt_rotate(q, acc) - make_float4(0.0f, 0.0f, conf->quad.g, 0.0f) - make_float4(drag.x, drag.y, drag.z, 0.0f);

  out[3] = dv.x;
  out[4] = dv.y;
  out[5] = dv.z;

  /* Same as before, w is treated as being first, but is last here... */
  const float4 ww = make_float4(state[10], state[11], state[12], 0.0);
  const float4 dq = 0.5f * qt_mul(q, ww);

  out[6]  = dq.w;
  out[7]  = dq.x;
  out[8]  = dq.y;
  out[9]  = dq.z;
  out[10] = cmd.x;
  out[11] = cmd.y;
  out[12] = cmd.z;
}

__device__ void step_rk4_body_rates(float        *state,      /* Current state (nx) */
                                    float        *cmd,        /* Current command (nu) */
                                    float        *next_state, /* Output array for next state (nx) */
                                    V2CudaConfig *conf,       /* Config pointer */
                                    float *quad_I, float *quad_I_inv, float *force_torque_mixer, float *force_torque_mixer_inv, float n) {
  /* Dynamic "n" is passed from outside (calculated on CPU) */
  const float dt = conf->ctrl.dt * n;

  const float3 w = make_float3(state[10], state[11], state[12]);

  /** Calculate body torques */

  Matrix3x3 J;
  J.m_row[0] = make_float3(quad_I[0], quad_I[1], quad_I[2]);
  J.m_row[1] = make_float3(quad_I[3], quad_I[4], quad_I[5]);
  J.m_row[2] = make_float3(quad_I[6], quad_I[7], quad_I[8]);

  Matrix3x3 J_inv;
  J_inv.m_row[0] = make_float3(quad_I_inv[0], quad_I_inv[1], quad_I_inv[2]);
  J_inv.m_row[1] = make_float3(quad_I_inv[3], quad_I_inv[4], quad_I_inv[5]);
  J_inv.m_row[2] = make_float3(quad_I_inv[6], quad_I_inv[7], quad_I_inv[8]);

  const float3 wJw = cross_product(w, mat_vec_mul(J, w));
  const float3 dw  = (make_float3(cmd[1], cmd[2], cmd[3]) - w) / dt;
  const float3 tau = mat_vec_mul(J, dw) + wJw;

  /** Calculate single rotor thrusts */

  float *M_i  = force_torque_mixer_inv;
  float  T[4] = {
      M_i[0] * tau.x + M_i[1] * tau.y + M_i[2] * tau.z + M_i[3] * cmd[0],
      M_i[4] * tau.x + M_i[5] * tau.y + M_i[6] * tau.z + M_i[7] * cmd[0],
      M_i[8] * tau.x + M_i[9] * tau.y + M_i[10] * tau.z + M_i[11] * cmd[0],
      M_i[12] * tau.x + M_i[13] * tau.y + M_i[14] * tau.z + M_i[15] * cmd[0],
  };

  /** Clip the single rotor thrusts */

  for (short i = 0; i < 4; ++i) {
    /* T_max and T_min are limits for SQUARES of something... */
    T[i] = fminf(conf->quad.T_max, fmaxf(conf->quad.T_min, T[i]));
  }

  /** Get back the clipped w (for output) and dw for dynamics */

  float *M = force_torque_mixer;

  const float3 tau_clipped = make_float3(M[0] * T[0] + M[1] * T[1] + M[2] * T[2] + M[3] * T[3], M[4] * T[0] + M[5] * T[1] + M[6] * T[2] + M[7] * T[3],
                                         M[8] * T[0] + M[9] * T[1] + M[10] * T[2] + M[11] * T[3]);

  const float3 dw_clipped = mat_vec_mul(J_inv, tau_clipped - wJw);
  // const float3 dw_clipped = dw;
  const float3 w_clipped = w + (dt * dw_clipped);

  /* Thrust is at the end so it's on `.w` */
  const float4 dynamics_cmd = make_float4(dw_clipped.x, dw_clipped.y, dw_clipped.z, cmd[0]);

  float k[13];
  float tmp[13];
  float n_state[13];

  dynamics_body_rate_changes(state, dynamics_cmd, k, conf);
  for (int i = 0; i < 13; ++i) {
    tmp[i]     = fma(0.5f * dt, k[i], state[i]);
    n_state[i] = fma(dt / 6.0f, k[i], state[i]);
  }
  dynamics_body_rate_changes(tmp, dynamics_cmd, k, conf);
  for (int i = 0; i < 13; ++i) {
    tmp[i]     = fma(0.5f * dt, k[i], state[i]);
    n_state[i] = fma(dt / 6.0f, 2 * k[i], n_state[i]);
  }
  dynamics_body_rate_changes(tmp, dynamics_cmd, k, conf);
  for (int i = 0; i < 13; ++i) {
    tmp[i]     = fma(dt, k[i], state[i]);
    n_state[i] = fma(dt / 6.0f, 2 * k[i], n_state[i]);
  }
  dynamics_body_rate_changes(tmp, dynamics_cmd, k, conf);
  for (int i = 0; i < 13; ++i) {
    next_state[i] = fma(dt / 6.0f, k[i], n_state[i]);
  }
}

__device__ bool check_collision_in_single_image(const Matrix3x3 &img_cam_mat, const Matrix3x3 &img_rot_mat, const float3 &img_transl,
                                                const float3 &ro_state_world, const V2CudaConfig *conf, const uint8_t *depth_img, const int t, const int k,
                                                uint8_t *depth_img_a, uint16_t *annotation_position) {
  const float3 ro_state_quad = ro_state_world + img_transl;
  const float3 ro_state_cam  = mat_vec_mul(img_rot_mat, ro_state_quad);

  /* Determine distance to rollout state before projecting. */
  float dist = norm3df(ro_state_cam.x, ro_state_cam.y, ro_state_cam.z);

  /* to use cam_mat, vector must have 1 in z position. */
  const float3 ro_state_cam_norm = ro_state_cam / ro_state_cam.z;

  const float3 px_c_f = mat_vec_mul(img_cam_mat, ro_state_cam_norm);

  int3 px_crds = make_int3(roundf(px_c_f.x), roundf(px_c_f.y), roundf(dist));

  /* Camera in MRS system behaves such that this is needed... */
  px_crds.y = conf->cam.img_height - px_crds.y;
  px_crds.x = conf->cam.img_width - px_crds.x;

  /* If pixel coords are out of image, these are the closest pixel values
  that are not out of image: */
  const int close_crds_x = px_crds.x < 50 ? 50 : px_crds.x >= (conf->cam.img_width - 50) ? (conf->cam.img_width - 50 - 1) : px_crds.x;
  const int close_crds_y = px_crds.y < 0 ? 0 : px_crds.y >= conf->cam.img_height ? (conf->cam.img_height - 1) : px_crds.y;

  const int out_of_image = (int)(close_crds_x != px_crds.x || close_crds_y != px_crds.y);

  const int &im_width              = conf->cam.img_width;
  const int &im_height             = conf->cam.img_height;
  const int &assumed_depth         = conf->cam.assumed_obstacle_depth;
  const int &obstacle_front_buffer = conf->cam.obstacle_front_buffer;

  /* Access the pixel data, being careful to not access data outside of the
   * image array. */
  const uint8_t  right_byte = depth_img[max(min(close_crds_y * im_width * 2 + close_crds_x * 2, conf->cam.img_height * conf->cam.img_width * 2 - 1), 0)];
  const uint8_t  left_byte  = depth_img[max(min(close_crds_y * im_width * 2 + close_crds_x * 2 + 1, conf->cam.img_height * conf->cam.img_width * 2 - 1), 0)];
  const uint16_t left_1     = (uint16_t)left_byte;
  const uint16_t left       = left_1 << 8;
  const uint16_t right      = right_byte;
  const uint16_t d          = left | right;

  float dist_at_px = (float)(d) / 1000.0f;
  /* 0 value means "out of range" */
  const int px_is_black = (int)(dist_at_px < 0.01f);
  dist_at_px += 64.0f * px_is_black;

  // New image annotation - take 31 MPPI rollouts and 1 SE(3) rollout
  if (annotation_position != NULL && (k < 31 || k == conf->mppi.K - 5)) {
    annotation_position[0] = (uint16_t)px_crds.x * (1 - out_of_image);
    annotation_position[1] = (uint16_t)px_crds.y * (1 - out_of_image);
    annotation_position[2] = (uint16_t)(dist * 1000); // dist [mm]
  }

  // Flight above this level is treated as a collision:
  // (was used to ensure UAV flies between obstacles in real-world test)
  const float height_lim = 2000.0f;

  const int something_visible = dist_at_px < 60.0f;
  const int vertical_oob      = ro_state_world.z > height_lim;

  const int collision = (int)((dist_at_px - ro_state_cam.z) < obstacle_front_buffer && (ro_state_cam.z - dist_at_px) < assumed_depth);

  /* !out_of_image ? collision && something_visible : false
  but without any conditions. */
  return (collision && something_visible) || vertical_oob;
}

__device__ void add_to_rollout_cost(float           *ro_cost,   /* Output cost to add to. */
                                    float           *ro_p_s,    /* Previous rollout state. */
                                    float           *ref_p_s,   /* Previous reference state. */
                                    float           *ro_state,  /* Current rollout state. */
                                    float           *ref_state, /* Current reference state. */
                                    float           *ro_n_s,    /* Next rollout state. */
                                    float           *ref_n_s,   /* Next reference state. */
                                    const Matrix3x3 &img_cam_mat, const Matrix3x3 &img_rot_mat, const float3 &img_transl, uint8_t *depth_img,
                                    uint8_t *depth_img_a, uint16_t *annotation_position, V2CudaConfig *conf,
                                    float4 &error_cost_vec, /* [Position, velocity, quaternion, omega] costs. */
                                    float4 &tol_vec,        /* Tolerance for the above. */
                                    float err_cost_speed, float tol_speed, float e_a_vel_ch_cost, float e_thr_ch_cost, float a_vel_ch_tol, float thr_ch_tol,
                                    float e_cost_p_proj, float tol_p_proj, float error_obs, float error_heading, uint16_t *obstacle_hit, int t, int k) {
  float cost = 0;

  const float3 ref_n_vel = make_float3(ref_n_s[3], ref_n_s[4], ref_n_s[5]);
  const float3 ref_vel   = make_float3(ref_state[3], ref_state[4], ref_state[5]);
  const float3 ref_p_vel = make_float3(ref_p_s[3], ref_p_s[4], ref_p_s[5]);

  const float3 ref_acc   = ref_n_vel - ref_vel;
  const float3 ref_p_acc = ref_vel - ref_p_vel;

  const float ref_jerk = norm3df(ref_acc.x - ref_p_acc.x, ref_acc.y - ref_p_acc.y, ref_acc.z - ref_p_acc.z);

  const float3 ro_n_vel = make_float3(ro_n_s[3], ro_n_s[4], ro_n_s[5]);
  const float3 ro_vel   = make_float3(ro_state[3], ro_state[4], ro_state[5]);
  const float3 ro_p_vel = make_float3(ro_p_s[3], ro_p_s[4], ro_p_s[5]);

  const float3 ro_acc      = ro_n_vel - ro_vel;
  const float3 ro_prev_acc = ro_vel - ro_p_vel;

  const float ro_jerk = norm3df(ro_acc.x - ro_prev_acc.x, ro_acc.y - ro_prev_acc.y, ro_acc.z - ro_prev_acc.z);

  cost += e_thr_ch_cost * fmaxf(ro_jerk - ref_jerk * thr_ch_tol, 0.0f);

  /* Excessive abs(speed error) costs --------------------------------------
   */

  const float ref_speed = norm3df(ref_n_vel.x, ref_n_vel.y, ref_n_vel.z);
  const float ro_speed  = norm3df(ro_n_vel.x, ro_n_vel.y, ro_n_vel.z);
  cost += err_cost_speed * fmaxf(fmaxf(ref_speed - ro_speed, 0.0f) - tol_speed, 0.0f);

  /* Excessive norm(vector errors) costs -----------------------------------
   */

  float p_err = dist_in_3d_sq(ro_n_s, ref_n_s);

  /* Additional z-error: */
  /* This makes error on z-axis 8 times a large as it is on others.. */
  const float diff_z = ro_n_s[2] - ref_n_s[2];
  const float z_err  = 7 * diff_z * diff_z;
  p_err += z_err;

  const float v_err = dist_in_3d_sq(&ro_n_s[3], &ref_n_s[3]);

  /* The quaternion error needs to disregard body-z-axis rotation so that it
   * can be used for heading correction. */
  const float q_err = dist_q_approx(&ro_n_s[6], &ref_n_s[9]);
  // const float q_err = dist_q_approx_xy(&ro_n_s[6], &ref_n_s[9]);

  /* Same thing for the angular velocity, disregard body-fixed z-axis. */
  const float w_err = dist_in_3d_ignore_z(&ro_n_s[10], &ref_n_s[13]);

  /* Take max of distance and its square to prevent the controller from
  "giving up" when it gets close. */
  const float4 err_vec = make_float4(sqrt(p_err), sqrt(v_err), q_err, sqrt(w_err));
  cost += dot_product(error_cost_vec, max(err_vec - tol_vec, 0.0f));

  /* Excessive abs(projected position error) costs ------------------------- */

  const float3 &ref_v = ref_n_vel;

  const float3 pos_err = make_float3(ro_n_s[0] - ref_n_s[0], ro_n_s[1] - ref_n_s[1], ro_n_s[2] - ref_n_s[2]);

  const float3 proj_err = dot_product(ref_v, pos_err) / dot_product(ref_v, ref_v) * ref_v;

  const float proj_err_norm = norm3df(proj_err.x, proj_err.y, proj_err.z);

  cost += e_cost_p_proj * fmaxf(proj_err_norm - tol_p_proj, 0.0f);

  /* Obstacle hit costs ---------------------------------------------------- */

  float4      corner_pts[8];
  float4      outer_corner_pts[8];
  const float buffer_scale_1 = 1.5f + (0.7f * (float)t / (float)conf->mppi.T);
  const float buffer_scale_2 = 2.3f + (0.7f * (float)t / (float)conf->mppi.T);

  const float half_dim_x = conf->quad.dim_x / 2.0f * buffer_scale_1;
  const float half_dim_y = conf->quad.dim_y / 2.0f * buffer_scale_1;
  const float half_dim_z = conf->quad.dim_z / 2.0f * buffer_scale_1;

  const float outer_half_dim_x = conf->quad.dim_x / 2.0f * buffer_scale_2;
  const float outer_half_dim_y = conf->quad.dim_y / 2.0f * buffer_scale_2;
  const float outer_half_dim_z = conf->quad.dim_z / 2.0f * buffer_scale_2;

  /* Generate all combinations of { -1, 1 } for x, y, z */
  for (int idx = 0; idx < 8; ++idx) {
    corner_pts[idx] = make_float4((((idx >> 0) & 1) * 2.0f - 1.0f) * half_dim_x, (((idx >> 1) & 1) * 2.0f - 1.0f) * half_dim_y,
                                  (((idx >> 2) & 1) * 2.0f - 1.0f) * half_dim_z, 1.0f);

    outer_corner_pts[idx] = make_float4((((idx >> 0) & 1) * 2.0f - 1.0f) * outer_half_dim_x, (((idx >> 1) & 1) * 2.0f - 1.0f) * outer_half_dim_y,
                                        (((idx >> 2) & 1) * 2.0f - 1.0f) * outer_half_dim_z, 1.0f);
  }

  float4 quad_pos = make_float4(ro_n_s[0], ro_n_s[1], ro_n_s[2], 0.0);
  float4 quad_rot = make_float4(ro_n_s[7], ro_n_s[8], ro_n_s[9], ro_n_s[6]);

  /**
   * Count how many of the projected dots hit the obstacle.
   * This allows prioritizing those rollouts which only "barely" hit
   * obstacles, as they are more likely to be "closer" to rollouts that don't
   * hit anything.
   */
  int hit = 0;

  // Test the center point as well:
  float3 ro_state_world = make_float3(ro_n_s[0], ro_n_s[1], ro_n_s[2]);
  // Give the center point more weight.
  hit += 6 * check_collision_in_single_image(img_cam_mat, img_rot_mat, img_transl, ro_state_world, conf, depth_img, t, k, depth_img_a, annotation_position);

  for (int i = 0; i < 8; ++i) {
    corner_pts[i]       = qt_rotate(quad_rot, corner_pts[i]);
    corner_pts[i]       = corner_pts[i] + quad_pos;
    outer_corner_pts[i] = qt_rotate(quad_rot, outer_corner_pts[i]);
    outer_corner_pts[i] = outer_corner_pts[i] + quad_pos;

    const float3 three_d_point = make_float3(corner_pts[i].x, corner_pts[i].y, corner_pts[i].z);

    const float3 outer_three_d_point = make_float3(outer_corner_pts[i].x, outer_corner_pts[i].y, outer_corner_pts[i].z);

    uint16_t *annotation_pos = annotation_position + (i + 1) * 3;

    /* Don't break early to keep threads synchronized */
    hit += check_collision_in_single_image(img_cam_mat, img_rot_mat, img_transl, three_d_point, conf, depth_img, t, k, depth_img_a, annotation_pos);
    hit += check_collision_in_single_image(img_cam_mat, img_rot_mat, img_transl, outer_three_d_point, conf, depth_img, t, k, depth_img_a, annotation_pos);
  }

  /* "Middle hits" must be same as "all hit" */
  if (hit >= 4)
    hit = 22;

  cost += error_obs * hit * (conf->mppi.T - t);
  *obstacle_hit = *obstacle_hit || (hit != 0);

  /* Add computed cost to the overall rollout cost ------------------------- */

  *ro_cost += cost;
}

/**
 * @brief Entry-point for everything done on the GPU.
 *
 * This includes:
 *   For each timestep (of every rollout in parallel):
 *      - Generating noise
 *      - Adding noise to commands and limiting them
 *      - Generating the state arising from the command
 *      - Finding the cost of the new state
 *
 * All generated data is saved to shared memory.
 */
__global__ void run_mppi_cuda(float *base_state, float *reference_states, float *reference_mppi_commands, float *nominal_mppi_states,
                              float *nominal_mppi_commands, float *rollout_states, float *rollout_commands, float *rollout_costs, float *next_gates,
                              float *u_min, float *u_max, float *quad_I, float *quad_I_inv, float *force_torque_mixer, float *force_torque_mixer_inv,
                              uint8_t *depth_img, uint8_t *depth_img_a, uint16_t *annotation_positions, float *cam_matrix, float *img_time_rotation,
                              float *img_time_rotation_inv, float *img_time_translation, int *n_sequence, float *se3_noise, float *mean, float *std_dev,
                              float *uniform_bound, float *uniform_p, float *error_vector_p, float *error_vector_v, float *error_vector_q,
                              float *error_vector_w, float *error_scalar_speed, float *error_vector_p_proj, float *allowed_p_diff, float *allowed_v_diff,
                              float *allowed_q_diff, float *allowed_w_diff, float *allowed_speed_diff, float *allowed_p_proj_diff,
                              float *error_excess_ang_vel_changes, float *error_excess_throttle_change, float *allowed_ang_vel_change_multiple,
                              float *allowed_throttle_change_multiple, float *error_obstacle_hit, float *error_heading, uint16_t *obstacle_hits,
                              V2CudaConfig               *conf,  /* Config pointer. */
                              curandStatePhilox4_32_10_t *state, /* RNG state. */
                              bool                        r)                            /* Index of iteration. */
{
  const int                   k       = blockIdx.x * blockDim.x + threadIdx.x;
  curandStatePhilox4_32_10_t *k_state = &state[k];

  /* Reset the cost of this rollout. New values get added at each `t` below.
   */
  float *ro_cost = rollout_costs + k;
  *ro_cost       = 0;

  /* Reset obstacle hit indicator */
  uint16_t *ro_obs_hit = obstacle_hits + k;
  *ro_obs_hit          = 0;

  float *ro_states  = rollout_states;
  float *ref_states = reference_states;

  float *ref_n_s   = ref_states + ref_state_at(0, 0, conf);
  float3 ref_n_vel = make_float3(ref_n_s[3], ref_n_s[4], ref_n_s[5]);
  float  ref_speed = norm3df(ref_n_vel.x, ref_n_vel.y, ref_n_vel.z);

  /* Set first rollout state to be base state: */
  float *first_ro_state = ro_states + ro_state_at(k, 0, 0, conf);
  memcpy(first_ro_state, base_state, conf->mppi.nx * sizeof(float));

  /* Specifying the camera matrix here once so it doesn't have to be done many
   * times inside a loop somewhere. */
  Matrix3x3 img_cam_mat;
  img_cam_mat.m_row[0] = make_float3(cam_matrix[0], cam_matrix[1], cam_matrix[2]);
  img_cam_mat.m_row[1] = make_float3(cam_matrix[3], cam_matrix[4], cam_matrix[5]);
  img_cam_mat.m_row[2] = make_float3(cam_matrix[6], cam_matrix[7], cam_matrix[8]);

  const float3 img_transl = make_float3(img_time_translation[0], img_time_translation[1], img_time_translation[2]);

  Matrix3x3 img_rot_mat;
  img_rot_mat.m_row[0] = make_float3(img_time_rotation[0], img_time_rotation[1], img_time_rotation[2]);
  img_rot_mat.m_row[1] = make_float3(img_time_rotation[3], img_time_rotation[4], img_time_rotation[5]);
  img_rot_mat.m_row[2] = make_float3(img_time_rotation[6], img_time_rotation[7], img_time_rotation[8]);

  /* Generate set noise for SE(3) ctrl params for this thread. */
  float       *se3_n       = se3_noise;
  float4       se3_std_dev = make_float4(se3_n[0], se3_n[1], se3_n[2], se3_n[3]);
  const float4 se3_h_noise = curand_normal4(k_state) * se3_std_dev;
  const float4 se3_v_noise = curand_normal4(k_state) * se3_std_dev;

  for (int t = 0; t < conf->mppi.T; ++t) {
    float *ro_cmd        = rollout_commands + ro_cmd_at(k, t, 0, conf);
    float *ro_prev_state = ro_states + ro_state_at(k, max(0, t - 1), 0, conf);
    float *ro_state      = ro_states + ro_state_at(k, t, 0, conf);
    float *ro_next_state = ro_states + ro_state_at(k, t + 1, 0, conf);

    float *ref_prev_state = ref_states + ref_state_at(max(0, t - 1), 0, conf);
    float *ref_state      = ref_states + ref_state_at(t, 0, conf);
    float *ref_next_state = ref_states + ref_state_at(t + 1, 0, conf);

    float *nom_cmd = nominal_mppi_commands + nom_cmd_at(t, 0, conf);
    float *ref_cmd = reference_mppi_commands + nom_cmd_at(t, 0, conf);

    const int annot_k             = k < 31 ? k : 31;
    uint16_t *annotation_position = annotation_positions + annot_at(annot_k, t, conf);

    const float n = (float)n_sequence[t];

    float *m  = mean + noise_param_at(r, t, 0, conf);
    float *sd = std_dev + noise_param_at(r, t, 0, conf);
    float *ub = uniform_bound + noise_param_at(r, t, 0, conf);
    float *up = uniform_p + noise_param_at(r, t, 0, conf);

    float4 means    = make_float4(m[0], m[1], m[2], m[3]);
    float4 std_devs = make_float4(sd[0], sd[1], sd[2], sd[3]);
    float4 uf_bnds  = make_float4(ub[0], ub[1], ub[2], ub[3]);
    float4 uf_ps    = make_float4(up[0], up[1], up[2], up[3]);

    /* SE3_K must be a multiple of 32 to prevent thread divergence. */

    if (k < conf->mppi.K - conf->mppi.SE3_K) {
      mppi_rollout(nom_cmd, ro_cmd, k != 0, n, means, std_devs, uf_bnds, uf_ps, k_state, conf);

      /** Desired heading calculation */

      float4 q_des = make_float4(ref_state[10], ref_state[11], ref_state[12], ref_state[9]);
      /* Ordering is x, y, z, w in make_float4! */
      float4 vec             = make_float4(1, 0, 0, 0);
      float4 heading_q_des   = qt_rotate(q_des, vec);
      float3 desired_heading = make_float3(heading_q_des.x, heading_q_des.y, 0.0f);

      /* Ordering is x, y, z, w in make_float4! */
      float4 q = make_float4(ro_state[7], ro_state[8], ro_state[9], ro_state[6]);
      /* Body-fixed X unit vector in world-coordinates. */
      float4 heading_q = qt_rotate(q, vec);
      /* Projection of heading_q onto world XY plane - heading. */
      float2 heading = make_float2(heading_q.x, heading_q.y);
      heading.x      = heading.x / norm3df(heading.x, heading.y, 0.0f);
      heading.y      = heading.y / norm3df(heading.x, heading.y, 0.0f);

      desired_heading.x = desired_heading.x / norm3df(desired_heading.x, desired_heading.y, 0.0f);
      desired_heading.y = desired_heading.y / norm3df(desired_heading.x, desired_heading.y, 0.0f);

      /* Angle between desired and true heading (for standstill) */
      float angle_diff = angular_distance_32(desired_heading, heading);

      /* We are applying heading commands to body-fixed z-axis (yaw), which is
       * not the same thing. In this case however, we only have the body-fixed
       * z-axis available for control (rest of cotrol is done by MPPI itself).
       * It should also work fine, since yaw rotation always changes heading
       * unless pitch or roll are close to 90 deg... */
      ro_cmd[3] = -conf->mppi.krz_deterministic * angle_diff + ref_state[15];

      /* =================================================================== */
    } else {
      const float4 ro_cmd_f = se3_rollout(ro_state, ref_state, n, se3_h_noise, se3_v_noise, k_state, conf);
      ro_cmd[0]             = ro_cmd_f.x;
      ro_cmd[1]             = ro_cmd_f.y;
      ro_cmd[2]             = ro_cmd_f.z;
      ro_cmd[3]             = ro_cmd_f.w;
    }

    for (short i = 0; i < 4; ++i) {
      ro_cmd[i] = fminf(fmaxf(ro_cmd[i], u_min[i]), u_max[i]);
    }

    step_rk4_body_rates(ro_state, ro_cmd, ro_next_state, conf, quad_I, quad_I_inv, force_torque_mixer, force_torque_mixer_inv, n);

    float  ev_p = error_vector_p[cost_param_at(r, t, conf)];
    float  ev_v = error_vector_v[cost_param_at(r, t, conf)];
    float  ev_q = error_vector_q[cost_param_at(r, t, conf)];
    float  ev_w = error_vector_w[cost_param_at(r, t, conf)];
    float4 ev   = make_float4(ev_p, ev_v, ev_q, ev_w);

    float e_cost_p_proj = error_vector_p_proj[cost_param_at(r, t, conf)];

    float  tol_p = allowed_p_diff[cost_param_at(r, t, conf)];
    float  tol_v = allowed_v_diff[cost_param_at(r, t, conf)];
    float  tol_q = allowed_q_diff[cost_param_at(r, t, conf)];
    float  tol_w = allowed_q_diff[cost_param_at(r, t, conf)];
    float4 tolv  = make_float4(tol_p, tol_v, tol_q, tol_w);

    float tol_p_proj = allowed_p_proj_diff[cost_param_at(r, t, conf)];

    float err_cost_speed = error_scalar_speed[cost_param_at(r, t, conf)];
    float tol_speed      = allowed_speed_diff[cost_param_at(r, t, conf)];

    float error_excess_ang_vel_changes_val = error_excess_ang_vel_changes[cost_param_at(r, t, conf)];
    float error_excess_throttle_change_val = error_excess_throttle_change[cost_param_at(r, t, conf)];

    float allowed_ang_vel_change_multiple_val  = allowed_ang_vel_change_multiple[cost_param_at(r, t, conf)];
    float allowed_throttle_change_multiple_val = allowed_throttle_change_multiple[cost_param_at(r, t, conf)];

    float obs               = error_obstacle_hit[cost_param_at(r, t, conf)];
    float error_heading_val = error_heading[cost_param_at(r, t, conf)];

    add_to_rollout_cost(ro_cost, ro_prev_state, ref_prev_state, ro_state, ref_state, ro_next_state, ref_next_state, img_cam_mat, img_rot_mat, img_transl,
                        depth_img, depth_img_a, annotation_position, conf, ev, tolv, err_cost_speed, tol_speed, error_excess_ang_vel_changes_val,
                        error_excess_throttle_change_val, allowed_ang_vel_change_multiple_val, allowed_throttle_change_multiple_val, e_cost_p_proj, tol_p_proj,
                        obs, error_heading_val, ro_obs_hit, t, k);
  }
}

/**
 * Second kernel to add costs for changes.
 */
__global__ void add_change_costs(float *reference_states, float *rollout_states, float *rollout_costs, V2CudaConfig *conf) /* Config pointer. */
{
  const int k = blockIdx.x * blockDim.x + threadIdx.x;

  /* Get pointer to rollout cost. */
  float *ro_cost = rollout_costs + k;

  for (int t = 0; t < conf->mppi.T; ++t) {
    /* Get current rollout state */
    const float *ro_state = rollout_states + ro_state_at(k, t, 0, conf);

    /* Nominal state is the rollout at index k=0 */
    const float *nom_state = rollout_states + ro_state_at(0, t, 0, conf);

    /* Position is at indexes 0,1,2 of the above two: */
    const float3 ro_pos  = make_float3(ro_state[0], ro_state[1], ro_state[2]);
    const float3 nom_pos = make_float3(nom_state[0], nom_state[1], nom_state[2]);

    const float difToNom = norm3df(ro_pos.x - nom_pos.x, ro_pos.y - nom_pos.y, ro_pos.z - nom_pos.z);

    /* Stops after one half... */
    const float t_ramp = fmaxf((float)((conf->mppi.T / 2) - t) / (float)(conf->mppi.T / 2), 0.0f);

    /* The further the rollout is from reference, the smoother the change has to
     * be. */
    *ro_cost += conf->mppi.inter_step_smoothing * difToNom * t_ramp;
  }
}

/**
 * @brief Initializing the CUDA RNG (cuRAND).
 */
__global__ void init_curand_state_kernel_v2(curandStatePhilox4_32_10_t *state, unsigned long long seed) {
  /* Initialize the cuRAND state for this thread */
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  curand_init(seed + k, k, 0, &state[k]);
}

V2ControllerCuda::V2ControllerCuda() {
}

void V2ControllerCuda::init(MPPIConfigV2 &config, CameraConfigV2 &camera, QuadConfig &quad, const int thread_id, const SE3ConfigV2 &mppi_config) {
  this->thread_id = thread_id;
  /**
   * NOTICE: If there is a crash seemingly coming from here,
   * restarting the nvidia kernel solves that!
   * Run the following commands:
   *  -> sudo rmmod nvidia_uvm
   *  -> sudo modprobe nvidia_uvm
   */

  int num_devices;
  E_CHK(cudaGetDeviceCount(&num_devices));
  int current_device;
  E_CHK(cudaGetDevice(&current_device));
  if (current_device != thread_id % num_devices)
    E_CHK(cudaSetDevice(thread_id % num_devices));

  E_CHK(cudaGetDevice(&current_device));
  if (current_device != thread_id % num_devices) {
    throw std::runtime_error("INCORRECT GPU FOR THREAD CONFIGURED!");
  }

  /* Configuration setup --------------------------------------------------- */

  /* Create the stream under which kernels here will be launched. This allows
   * running multiple simulations in a single process. */

  mppi_stream                        = malloc(sizeof(cudaStream_t));
  cudaStream_t *mppi_stream_pt_typed = (cudaStream_t *)mppi_stream;
  cudaStreamCreate(mppi_stream_pt_typed);

  /* Create the separate image saving stream to enable that process to happen
   * in parallel with the main simulation run. */

  img_stream                        = malloc(sizeof(cudaStream_t));
  cudaStream_t *img_stream_pt_typed = (cudaStream_t *)img_stream;
  cudaStreamCreate(img_stream_pt_typed);

  HOST_ALLOC(&conf, sizeof(V2CudaConfig));
  DEVC_ALLOC(&conf_device, sizeof(V2CudaConfig));

  conf->ctrl.dt                   = config.dt;
  float wt                        = 0.5;
  conf->ctrl.waypoint_tolerance_2 = wt * wt;

  conf->mppi.K                     = config.K;
  conf->mppi.SE3_K                 = config.SE3_K;
  conf->mppi.REG_K                 = config.REG_K;
  conf->mppi.T                     = config.T;
  conf->mppi.nx                    = config.nx;
  conf->mppi.nu                    = config.nu;
  conf->mppi.min_speed_for_heading = config.min_speed_for_heading;
  conf->mppi.krz_deterministic     = config.krz_deterministic;

  conf->se3.kpxy = mppi_config.kpxy;
  conf->se3.kvxy = mppi_config.kvxy;
  conf->se3.krxy = mppi_config.krxy;
  conf->se3.kpz  = mppi_config.kpz;
  conf->se3.kvz  = mppi_config.kvz;
  conf->se3.krz  = mppi_config.krz;

  conf->quad.l         = quad.l;
  conf->quad.mass      = quad.mass;
  conf->quad.g         = quad.g;
  conf->quad.rpm_2_max = quad.rpm_max * quad.rpm_max;
  conf->quad.rpm_2_min = quad.rpm_max * quad.rpm_min;
  conf->quad.ctau      = quad.ctau;
  conf->quad.T_min     = quad.T_min;
  conf->quad.T_max     = quad.T_max;
  conf->quad.dim_x     = quad.dim_x;
  conf->quad.dim_y     = quad.dim_y;
  conf->quad.dim_z     = quad.dim_z;
  conf->quad.drag_x    = quad.drag_x;
  conf->quad.drag_y    = quad.drag_y;
  conf->quad.drag_z    = quad.drag_z;

  conf->mppi.inter_step_smoothing = config.inter_step_smoothing;

  conf->cam.img_height             = camera.img_height;
  conf->cam.img_width              = camera.img_width;
  conf->cam.u_0                    = camera.img_height / 2;
  conf->cam.v_0                    = camera.img_width / 2;
  conf->cam.f_x                    = camera.cam_f_x;
  conf->cam.f_y                    = camera.cam_f_y;
  conf->cam.assumed_obstacle_depth = camera.assumed_obstacle_depth;
  conf->cam.obstacle_front_buffer  = camera.obstacle_front_buffer;

  cudaMemcpyAsync(conf_device, conf, sizeof(V2CudaConfig), cudaMemcpyHostToDevice, *mppi_stream_pt_typed);

  const int &T     = conf->mppi.T;
  const int &K     = conf->mppi.K;
  const int &SE3_K = conf->mppi.SE3_K;
  const int &nx    = conf->mppi.nx;
  const int &nu    = conf->mppi.nu;
  const int &ih    = conf->cam.img_height;
  const int &iw    = conf->cam.img_width;

  /* Memory allocation ----------------------------------------------------- */

  BOTH_ALLOC_MAP(base_state, nx * sizeof(float));

  /** (.. + 3) because acceleration is included! */
  BOTH_ALLOC_MAP(reference_states, (T + 1) * (nx + 3) * sizeof(float));
  BOTH_ALLOC_MAP(reference_mppi_commands, (T + 1) * (nx + 3) * sizeof(float));
  BOTH_ALLOC_MAP(nominal_mppi_states, (T + 1) * nx * sizeof(float));
  BOTH_ALLOC_MAP(nominal_mppi_commands, T * nu * sizeof(float));

  BOTH_ALLOC_MAP(rollout_states, K * (T + 1) * nx * sizeof(float));
  BOTH_ALLOC_MAP(rollout_commands, K * T * nu * sizeof(float));
  BOTH_ALLOC_MAP(rollout_costs, K * sizeof(float));

  BOTH_ALLOC_MAP(next_gates, 3 * 3 * sizeof(float));

  BOTH_ALLOC_MAP(u_min, nu * sizeof(float));
  BOTH_ALLOC_MAP(u_max, nu * sizeof(float));
  BOTH_ALLOC_MAP(quad_I, 3 * 3 * sizeof(float));
  BOTH_ALLOC_MAP(quad_I_inv, 3 * 3 * sizeof(float));

  BOTH_ALLOC_MAP(force_torque_mixer, 4 * 4 * sizeof(float));
  BOTH_ALLOC_MAP(force_torque_mixer_inv, 4 * 4 * sizeof(float));

  BOTH_ALLOC_MAP(depth_img, ih * iw * 2 * sizeof(uint8_t));
  BOTH_ALLOC_MAP(depth_img_a, ih * iw * 2 * sizeof(uint8_t));
  BOTH_ALLOC_MAP(annotation_positions, 32 * T * 9 * 3 * sizeof(uint16_t));
  BOTH_ALLOC_MAP(new_depth_img, 1);
  BOTH_ALLOC_MAP(cam_matrix, 3 * 3 * sizeof(float));
  BOTH_ALLOC_MAP(img_time_rotation, 3 * 3 * sizeof(float));
  BOTH_ALLOC_MAP(img_time_rotation_inv, 3 * 3 * sizeof(float));
  BOTH_ALLOC_MAP(img_time_translation, 3 * sizeof(float));

  BOTH_ALLOC_MAP(n_sequence, T * sizeof(int));
  BOTH_ALLOC_MAP(se3_noise, 4 * sizeof(float));

  BOTH_ALLOC_MAP(mean, 2 * T * nu * sizeof(float));
  BOTH_ALLOC_MAP(std_dev, 2 * T * nu * sizeof(float));
  BOTH_ALLOC_MAP(uniform_bound, 2 * T * nu * sizeof(float));
  BOTH_ALLOC_MAP(uniform_p, 2 * T * nu * sizeof(float));

  BOTH_ALLOC_MAP(error_vector_p, 2 * T * sizeof(float));
  BOTH_ALLOC_MAP(error_vector_v, 2 * T * sizeof(float));
  BOTH_ALLOC_MAP(error_vector_q, 2 * T * sizeof(float));
  BOTH_ALLOC_MAP(error_vector_w, 2 * T * sizeof(float));
  BOTH_ALLOC_MAP(error_scalar_speed, 2 * T * sizeof(float));
  BOTH_ALLOC_MAP(error_vector_p_proj, 2 * T * sizeof(float));

  BOTH_ALLOC_MAP(allowed_p_diff, 2 * T * sizeof(float));
  BOTH_ALLOC_MAP(allowed_v_diff, 2 * T * sizeof(float));
  BOTH_ALLOC_MAP(allowed_q_diff, 2 * T * sizeof(float));
  BOTH_ALLOC_MAP(allowed_w_diff, 2 * T * sizeof(float));
  BOTH_ALLOC_MAP(allowed_speed_diff, 2 * T * sizeof(float));
  BOTH_ALLOC_MAP(allowed_p_proj_diff, 2 * T * sizeof(float));

  BOTH_ALLOC_MAP(error_excess_ang_vel_changes, 2 * T * sizeof(float));
  BOTH_ALLOC_MAP(error_excess_throttle_change, 2 * T * sizeof(float));

  BOTH_ALLOC_MAP(allowed_ang_vel_change_multiple, 2 * T * sizeof(float));
  BOTH_ALLOC_MAP(allowed_throttle_change_multiple, 2 * T * sizeof(float));

  BOTH_ALLOC_MAP(error_obstacle_hit, 2 * T * sizeof(float));
  BOTH_ALLOC_MAP(error_heading, 2 * T * sizeof(float));

  BOTH_ALLOC_MAP(obstacle_hits, K * sizeof(uint16_t));

  /** Initializing the RNG */

  E_CHK(cudaGetLastError());
  E_CHK(cudaStreamSynchronize(*mppi_stream_pt_typed));

  curandStatePhilox4_32_10_t **typed_rng_states = (curandStatePhilox4_32_10_t **)(&rng_states);
  E_CHK(cudaMalloc<curandStatePhilox4_32_10_t>(typed_rng_states, K * sizeof(curandStatePhilox4_32_10_t)));

  unsigned long long seed = static_cast<unsigned long long>(config.seed == -1 ? time(nullptr) : config.seed);

  init_curand_state_kernel_v2<<<32, K / 32, 0, *mppi_stream_pt_typed>>>(*typed_rng_states, seed);

  E_CHK(cudaGetLastError());
  E_CHK(cudaStreamSynchronize(*mppi_stream_pt_typed));
}

V2ControllerCuda::~V2ControllerCuda() {
  cudaStream_t *cuda_stream_pt_typed = (cudaStream_t *)mppi_stream;
  cudaStreamDestroy(*cuda_stream_pt_typed);
  free(mppi_stream);

  BOTH_FREE_MAP(base_state);

  BOTH_FREE_MAP(reference_states);
  BOTH_FREE_MAP(reference_mppi_commands);
  BOTH_FREE_MAP(nominal_mppi_states);
  BOTH_FREE_MAP(nominal_mppi_commands);

  BOTH_FREE_MAP(rollout_states);
  BOTH_FREE_MAP(rollout_commands);
  BOTH_FREE_MAP(rollout_costs);

  BOTH_FREE_MAP(next_gates);

  BOTH_FREE_MAP(u_min);
  BOTH_FREE_MAP(u_max);
  BOTH_FREE_MAP(quad_I);
  BOTH_FREE_MAP(quad_I_inv);
  BOTH_FREE_MAP(force_torque_mixer);
  BOTH_FREE_MAP(force_torque_mixer_inv);

  BOTH_FREE_MAP(depth_img);
  BOTH_FREE_MAP(depth_img_a);
  BOTH_FREE_MAP(new_depth_img);
  BOTH_FREE_MAP(annotation_positions);

  BOTH_FREE_MAP(cam_matrix);
  BOTH_FREE_MAP(img_time_rotation);
  BOTH_FREE_MAP(img_time_rotation_inv);
  BOTH_FREE_MAP(img_time_translation);

  cudaFree(&rng_states);

  BOTH_FREE_MAP(n_sequence);
  BOTH_FREE_MAP(se3_noise);

  BOTH_FREE_MAP(mean);
  BOTH_FREE_MAP(std_dev);
  BOTH_FREE_MAP(uniform_bound);
  BOTH_FREE_MAP(uniform_p);

  BOTH_FREE_MAP(error_vector_p);
  BOTH_FREE_MAP(error_vector_v);
  BOTH_FREE_MAP(error_vector_q);
  BOTH_FREE_MAP(error_vector_w);
  BOTH_FREE_MAP(error_scalar_speed);
  BOTH_FREE_MAP(error_vector_p_proj);

  BOTH_FREE_MAP(allowed_p_diff);
  BOTH_FREE_MAP(allowed_v_diff);
  BOTH_FREE_MAP(allowed_q_diff);
  BOTH_FREE_MAP(allowed_w_diff);
  BOTH_FREE_MAP(allowed_speed_diff);
  BOTH_FREE_MAP(allowed_p_proj_diff);

  BOTH_FREE_MAP(error_excess_ang_vel_changes);
  BOTH_FREE_MAP(error_excess_throttle_change);

  BOTH_FREE_MAP(allowed_ang_vel_change_multiple);
  BOTH_FREE_MAP(allowed_throttle_change_multiple);

  BOTH_FREE_MAP(error_obstacle_hit);
  BOTH_FREE_MAP(error_heading);

  BOTH_FREE_MAP(obstacle_hits);

  cudaFreeHost(&conf);
  cudaFree(&conf_device);
}

void V2ControllerCuda::generate_rollouts_and_costs(bool second_iter) {
  /**
   * Use the stream created for this thread/class/experiment.
   */
  cudaStream_t *mppi_stream_pt_typed = (cudaStream_t *)mppi_stream;

  /** Wait for all data moving to finish before the kernels are launched. */
  E_CHK(cudaGetLastError());
  E_CHK(cudaStreamSynchronize(*mppi_stream_pt_typed));

  /**
   * Call the main CUDA function and pass over all the required data.
   * All GPU MPPI functionality is implemented here.
   */
  /* The main kernel is launched with a set number of threads per block
   * (equal to warp size), but a variable number of blocks.*/
  run_mppi_cuda<<<conf->mppi.K / 32, 32, 0, *mppi_stream_pt_typed>>>(
      base_state_device, reference_states_device, reference_mppi_commands_device, nominal_mppi_states_device, nominal_mppi_commands_device,
      rollout_states_device, rollout_commands_device, rollout_costs_device, next_gates_device, u_min_device, u_max_device, quad_I_device, quad_I_inv_device,
      force_torque_mixer_device, force_torque_mixer_inv_device, depth_img_device, depth_img_a_device, annotation_positions_device, cam_matrix_device,
      img_time_rotation_device, img_time_rotation_inv_device, img_time_translation_device, n_sequence_device, se3_noise_device, mean_device, std_dev_device,
      uniform_bound_device, uniform_p_device, error_vector_p_device, error_vector_v_device, error_vector_q_device, error_vector_w_device,
      error_scalar_speed_device, error_vector_p_proj_device, allowed_p_diff_device, allowed_v_diff_device, allowed_q_diff_device, allowed_w_diff_device,
      allowed_speed_diff_device, allowed_p_proj_diff_device, error_excess_ang_vel_changes_device, error_excess_throttle_change_device,
      allowed_ang_vel_change_multiple_device, allowed_throttle_change_multiple_device, error_obstacle_hit_device, error_heading_device, obstacle_hits_device,
      conf_device, (curandStatePhilox4_32_10_t *)rng_states, second_iter);

  /* Second kernel for costs of changes to previous nominal trajectory. */
  add_change_costs<<<conf->mppi.K / 32, 32, 0, *mppi_stream_pt_typed>>>(reference_states_device, rollout_states_device, rollout_costs_device, conf_device);

  /** Check for errors, synchronize */
  E_CHK(cudaGetLastError());
  E_CHK(cudaStreamSynchronize(*mppi_stream_pt_typed));
}

void V2ControllerCuda::wait_for_mvs() {
  /* cudaStream_t* cuda_stream_pt_typed = (cudaStream_t*)mppi_stream; */
  /* cudaStreamSynchronize(*cuda_stream_pt_typed); */
  cudaDeviceSynchronize();
}

void V2ControllerCuda::wait_for_mvs_img() {
  cudaStream_t *img_stream_pt_typed = (cudaStream_t *)img_stream;
  cudaStreamSynchronize(*img_stream_pt_typed);
}
