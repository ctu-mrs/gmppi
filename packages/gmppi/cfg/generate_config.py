# =============================================================================
# ================================ Description ================================

# This file generates a config for the GMPPI algorithm.

# It sets up the cost weights and saves them into an .npy/.npz file.
# It also sets up the rest of the parameters and creates a config.yaml file.

# Python >=3.11 is required for this to work!

# You do not need to run this file, it's here as a showcase for what's
# inside the .npz file.

# ================================ Description ================================
# =============================================================================

from dataclasses import dataclass
import os
import sys
import numpy as np

from packages.gmppi.cfg.generate_config_base import (
    Camera_Base,
    Quad_Base,
    Controller_Base,
    SE3_Base,
    MPPI_Base,
    MPPINoise,
    MPPICostFunction,
    create_yaml_file,
    create_npz_file,
)

# =============================================================================
# ========================== YAML Conf. file contents =========================


@dataclass
class Camera(Camera_Base):
    img_height: int = 720
    img_width: int = 1280
    cam_f: int = 924
    # This is used to construct the camera K matrix like so:
    # cam_f    0     img_width / 2
    # 0      cam_f   img_height / 2
    # 0        0          1
    assumed_obstacle_depth: float = 2.0  # [1.0 meter]
    obstacle_front_buffer: float = 0.3  # Meters
    max_depth_range: float = 13.0  # Not used
    tilt_up_deg: int = 22 # Replaced by command line argument


@dataclass
class Quad(Quad_Base):
    # Quad dimensions (from a300 config or jinja?)
    quad_dim_x: float = 0.350
    quad_dim_y: float = 0.350
    quad_dim_z: float = 0.215

    omega_max_xy: float = 10.0
    omega_max_z: float = 2.0

    # RPM limits taken from a300 config file
    rpm_min: int = 3200
    rpm_max: int = 21400

    # Air drag along body-fixed axes (taken from a300 jinja file):
    drag_x: float = 0.28
    drag_y: float = 0.35
    drag_z: float = 0.70


@dataclass
class Controller(Controller_Base):
    dt: float = 0.01
    seed: int = 42


@dataclass
class SE3(SE3_Base):
    kpxy: float = 6.0
    kpz: float = 15.0
    kvxy: float = 4.0
    kvz: float = 8.0
    krxy: float = 5.0
    krz: float = 5.0


@dataclass
class MPPI(MPPI_Base):
    K: int = 768
    SE3_K: int = 32
    REG_K: int = 0
    T: int = 30
    lam: float = 13.5

    lookahead_distance: float = 13.0

    warm_up: bool = False

    nx: int = 13
    nu: int = 4

    min_speed_for_heading: float = 0.8
    krz_deterministic: float = 2.0

    double_run: bool = False
    filter_command_count: int = 0
    update_nominal_with_avgs: bool = False


# ========================== YAML Conf. file contents =========================
# =============================================================================


if __name__ == "__main__":

    import pathlib

    exp_dir = (
        str(pathlib.Path(__file__).resolve().parent.absolute())
    )

    mppi = MPPI()

    tilt_up_deg = sys.argv[-1]
    if len(sys.argv) < 2:
        print("You forgot to specify the camera tilt!")

    create_yaml_file(
        cam=Camera(tilt_up_deg=int(sys.argv[-1])),
        quad=Quad(),
        ctrl=Controller(),
        se3=SE3(),
        mppi=mppi,
        cfg_file_folder_path=exp_dir,
    )

    # =============================================================================
    # ========================== NPZ Config file contents =========================

    # Configuration of 'n' values. This is for T=30:
    # '-1' === Exploration - as long as needs be to achieve 10m lookahead.
    n_array = np.array(
        [
            1,
            1,
            1,
            1,
            1,
            10,
            10,
            10,
            10,
            10,
            10,
            10,
            10,
            10,
            10,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
        ]
    )

    se3_noise = np.array([2.0, 1.5, 1.75, 0.0])

    mean = np.zeros([2, mppi.T, mppi.nu])

    std_dev_1 = np.array([0.5, 0.05, 0.05, 0.3])
    std_dev_1_1 = np.array([2.0, 0.55, 0.35, 0.3])
    std_dev_2 = np.array([2.0, 0.65, 0.35, 1.5])
    std_dev_3 = np.array([1.5, 0.25, 0.25, 0.75])

    std_dev_r1 = np.concatenate(
        [
            np.repeat([std_dev_1], [5], axis=0),
            np.repeat([std_dev_1_1], [5], axis=0),
            np.repeat([std_dev_2], [5], axis=0),
            np.repeat([std_dev_3], [15], axis=0),
        ]
    )
    std_dev = np.repeat([std_dev_r1], [2], axis=0)
    std_dev[1, 10:, :] = 0

    uniform_bound = np.ones([2, mppi.T, mppi.nu])

    uniform_p = np.zeros([2, mppi.T, mppi.nu])

    noise = MPPINoise(
        n_array=n_array.astype(np.int32),
        se3_noise=se3_noise.astype(np.float32),
        std_dev=std_dev.astype(np.float32),
        mean=mean.astype(np.float32),
        uniform_bound=uniform_bound.astype(np.float32),
        uniform_p=uniform_p.astype(np.float32),
    )

    err_vec_p_1 = np.repeat([4.5], [10])
    err_vec_p_2 = np.repeat([1.5], [20])
    err_vec_p_r1 = np.concatenate([err_vec_p_1, err_vec_p_2])
    err_vec_p = np.repeat([err_vec_p_r1], [2], axis=0)

    err_vec_v_1 = np.repeat([0.035], [15])
    err_vec_v_2 = np.repeat([0.085], [5])
    err_vec_v_3 = np.repeat([0.135], [5])
    err_vec_v_4 = np.repeat([0.185], [5])
    err_vec_v_r1 = np.concatenate([err_vec_v_1, err_vec_v_2, err_vec_v_3, err_vec_v_4])
    err_vec_v = np.repeat([err_vec_v_r1], [2], axis=0)

    err_vec_q_1 = np.repeat([0.6], [5])
    err_vec_q_2 = np.repeat([0.2], [5])
    err_vec_q_3 = np.repeat([0.1], [5])
    err_vec_q_4 = np.repeat([0.05], [15])
    err_vec_q_r1 = np.concatenate([err_vec_q_1, err_vec_q_2, err_vec_q_3, err_vec_q_4])
    err_vec_q = np.repeat([err_vec_q_r1], [2], axis=0)

    err_vec_w_1 = np.repeat([0.3], [5])
    err_vec_w_2 = np.repeat([0.1], [5])
    err_vec_w_3 = np.repeat([0.05], [5])
    err_vec_w_4 = np.repeat([0.025], [15])
    err_vec_w_r1 = np.concatenate([err_vec_w_1, err_vec_w_2, err_vec_w_3, err_vec_w_4])
    err_vec_w = np.repeat([err_vec_w_r1], [2], axis=0)
    
    err_vec_p_proj_1 = np.repeat([1.5], [15])
    err_vec_p_proj_2 = np.repeat([3.0], [15])
    err_vec_p_proj_r1 = np.concatenate([err_vec_p_proj_1, err_vec_p_proj_2])
    err_vec_p_proj = np.repeat([err_vec_p_proj_r1], [2], axis=0)

    obs = np.ones([2, mppi.T]) * 1000.0
    stab = np.ones([2, mppi.T]) * 0.06

    stab_vec_1 = np.repeat([0.12], [5])
    stab_vec_2 = np.repeat([0.08], [5])
    stab_vec_3 = np.repeat([0.04], [5])
    stab_vec_4 = np.repeat([0.01], [15])
    stab_vec_r1 = np.concatenate([stab_vec_1, stab_vec_2, stab_vec_3, stab_vec_4])
    stab_vec = np.repeat([stab_vec_r1], [2], axis=0)

    err_vec_p[1, 10:] = 0
    err_vec_v[1, 10:] = 0
    err_vec_q[1, 10:] = 0
    err_vec_w[1, 10:] = 0

    stab[1, 10:] = 0
    obs[1, 10:] = 0

    # ========================== NPZ Config file contents =========================
    # =============================================================================

    cost = MPPICostFunction(
        error_vector_p=err_vec_p.astype(np.float32),
        error_vector_v=err_vec_v.astype(np.float32),
        error_vector_q=err_vec_q.astype(np.float32),
        error_vector_w=err_vec_w.astype(np.float32),
        error_scalar_speed=np.zeros([2, mppi.T]).astype(np.float32),
        error_vector_p_proj_on_ref=err_vec_p_proj.astype(np.float32),
        allowed_p_diff=np.zeros([2, mppi.T]).astype(np.float32),
        allowed_v_diff=np.zeros([2, mppi.T]).astype(np.float32),
        allowed_q_diff=np.zeros([2, mppi.T]).astype(np.float32),
        allowed_w_diff=np.zeros([2, mppi.T]).astype(np.float32),
        allowed_speed_diff=np.zeros([2, mppi.T]).astype(np.float32),
        allowed_p_proj_on_ref_diff=np.zeros([2, mppi.T]).astype(np.float32),
        error_excess_ang_vel_changes=stab_vec.astype(np.float32),
        error_excess_throttle_change=stab_vec.astype(np.float32),
        allowed_ang_vel_change_multiple=(np.ones([2, mppi.T]) * 1.4).astype(np.float32),
        allowed_throttle_change_multiple=(np.ones([2, mppi.T]) * 1.4).astype(
            np.float32
        ),
        error_heading=np.zeros([2, mppi.T]).astype(np.float32),
        error_obstacle_hit=obs.astype(np.float32),
    )

    create_npz_file(cost=cost, noise=noise, npz_file_folder_path=exp_dir)
