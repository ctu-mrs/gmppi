import configparser
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Literal, Protocol, TypeVar
from enum import StrEnum
import numpy as np
import numpy.typing as npt
import yaml

# =============================================================================
# ================================ Description ================================

# This file provides functions to generate a config for
# the MPPI algorithm (V2).
# In this version of the algorithm, a linear classifier is used to grade
# rollouts, which means there are a lot of weights.

# See a sample experiment for usage.

# Python 3.11 is required for this to work!

# ================================ Description ================================
# =============================================================================

# =============================================================================
# ===================== Typing for multidimensional arrays ====================

DType = TypeVar("DType", bound=np.generic)


class ArrayND(Protocol[DType]):
    def __getitem__(self, index) -> np.generic: ...
    @property
    def ndim(self) -> int: ...


# Define type aliases for specific dimensionalities
class Array1D(npt.NDArray[DType]):
    @property
    def ndim(self) -> Literal[1]: ...


class Array2D(npt.NDArray[DType]):
    @property
    def ndim(self) -> Literal[2]: ...


class Array3D(npt.NDArray[DType]):
    @property
    def ndim(self) -> Literal[3]: ...


# ===================== Typing for multidimensional arrays ====================
# =============================================================================

# =============================================================================
# ========================= Config file data classes ==========================


@dataclass
class Camera_Base:
    img_height: int
    img_width: int
    cam_f: int
    assumed_obstacle_depth: float
    obstacle_front_buffer: float
    tilt_up_deg: int

@dataclass
class Quad_Base:
    quad_dim_x: float
    quad_dim_y: float
    quad_dim_z: float

    omega_max_xy: float
    omega_max_z: float

    rpm_min: int
    rpm_max: int

    drag_x: float
    drag_y: float
    drag_z: float


@dataclass
class Controller_Base:
    dt: float
    seed: int


@dataclass
class SE3_Base:
    kpxy: float
    kpz: float
    kvxy: float
    kvz: float
    krxy: float
    krz: float


@dataclass
class MPPI_Base:
    K: int
    SE3_K: int
    REG_K: int
    T: int
    lam: float

    lookahead_distance: float

    warm_up: bool

    nx: int
    nu: int

    min_speed_for_heading: float
    krz_deterministic: float

    double_run: bool
    filter_command_count: int
    update_nominal_with_avgs: bool


# ========================= Config file data classes ==========================
# =============================================================================

# =============================================================================
# =========================== Noise and cost params ===========================


@dataclass
class MPPINoise:
    # Noise parameters:
    # - for each of Thrust, wx, wy, wz
    # - for each timestep:
    #   - distribution type, parameters
    #   - (uniform, one peak, two peaks - where peaks if not in center, std. dev...)
    # Approx. T * (type, 4 * params) * 4 = T * 5 * 4 = approx. 150 = approx. 600
    # 4 numbers for SE3

    # Technically a normal distribution is just a bimodal normal
    # distribution with u1=u2=-u1=0. In fact, allowing to change
    # the mean should automatically mean we assume the distribution
    # is bimodal. That means both normal and bimodal distributions
    # can be described by just two numbers (u1, where u2=-u1) and sigma
    # (same for both parts of distribution...)
    # Uniform distribution would have to have edge points (one number o1
    # and o2=-o1)
    # Add in a probability of selecting the uniform model and you have a
    # full on combination...

    # To generate bimodal normal distribution: X ~ Alt(0.5), use that
    # to determine if you are generating Y ~ N(u1,s) or Y ~ N(n2=-n1,s)

    # NOTE: ORDER HERE IS IMPORTANT FOR READING .npy file later!

    # TODO: Document somewhere: -1 in n_array means "as long as needed for
    # exploration".

    # 'n's are shared between runs...

    # (T)
    n_array: Array1D[np.int32]

    # ([kx, kv, krxy, krz] = 4)
    se3_noise: Array1D[np.float32]

    # (2 x T x nu)
    mean: Array3D[np.float32]
    # (2 x T x nu)
    std_dev: Array3D[np.float32]

    # (2 x T x nu)
    uniform_bound: Array3D[np.float32]
    # (2 x T x nu)
    uniform_p: Array3D[np.float32]


@dataclass
class MPPICostFunction:
    # Cost parameters:
    # - for each timestep:
    #   - params:
    #   p_vector_dist, v_vector_dist, quaternion_dist, w_vector_dist
    #   magnitude_of_velocity_dist
    #   obstacles
    #   excess_jerk_magnitude -> DIFFERENTIAL FLATNESS
    #   excess_angular_jerk_magniture -> DIFFERENTIAL FLATNESS
    #   allowed_jerk_mutliple - NOT PART OF LINEAR CLASSIFIER WEIGHTS...
    #   allowed_angular_jerk_mutliple - NOT PART OF LINEAR CLASSIFIER WEIGHTS...
    # Approx. T * 10 = approx. 300

    # NOTE: If each cost gets applied to each rollout exactly ones, we can
    # normalize them by having them all add up to one! That way the relative
    # magnitudes will matter and it will be more readable! CAREFUL, that is not
    # entirely true... although the multiplicative effect can easily be balanced
    # by setting a different lambda!

    # HEADING HEADING HEADING HEADING HEADING!!!!!!
    # TODO: How do we fix heading into rotational error?
    # Remember that we want to deviate off of the trajectory heading when
    # deviating off of the trajectory position...

    # TODO: Verify that what is below is the right way to do
    # excess jerk & ang. jerk:
    # TODO: Also change the allowed multiples if changing
    # the jerk representations!

    # NOTE: ORDER HERE IS IMPORTANT FOR READING .npy file later!

    # All (2 x T)
    error_vector_p: Array2D[np.float32]
    error_vector_v: Array2D[np.float32]
    error_vector_q: Array2D[np.float32]
    error_vector_w: Array2D[np.float32]
    error_scalar_speed: Array2D[np.float32]
    error_vector_p_proj_on_ref: Array2D[np.float32]

    # All (2 x T)
    allowed_p_diff: Array2D[np.float32]
    allowed_v_diff: Array2D[np.float32]
    allowed_q_diff: Array2D[np.float32]
    allowed_w_diff: Array2D[np.float32]
    allowed_speed_diff: Array2D[np.float32]
    allowed_p_proj_on_ref_diff: Array2D[np.float32]

    # (2 x T)
    error_excess_ang_vel_changes: Array2D[np.float32]
    # (2 x T)
    error_excess_throttle_change: Array2D[np.float32]

    # (2 x T)
    allowed_ang_vel_change_multiple: Array2D[np.float32]
    # (2 x T)
    allowed_throttle_change_multiple: Array2D[np.float32]

    # (2 x T)
    error_heading: Array2D[np.float32]
    # (2 x T)
    error_obstacle_hit: Array2D[np.float32]


# =========================== Noise and cost params ===========================
# =============================================================================

# =============================================================================
# ======================= Utilities for creating files ========================

def create_yaml_file(
    cam: Camera_Base,
    quad: Quad_Base,
    ctrl: Controller_Base,
    se3: SE3_Base,
    mppi: MPPI_Base,
    cfg_file_folder_path: str,
):
    # Convert objects to dictionaries
    config = {
        **cam.__dict__,
        **quad.__dict__,
        **ctrl.__dict__,
        **se3.__dict__,
        **mppi.__dict__
    }
    
    # Handle 'lambda' renaming
    if "lam" in mppi.__dict__:
        config["lambda"] = mppi.lam
        del config["lam"]

    # Create the folder if it doesn't exist
    Path(cfg_file_folder_path).mkdir(parents=True, exist_ok=True)

    # Write the YAML file
    with open(os.path.join(cfg_file_folder_path, "config.yaml"), "w") as yamlfile:
        yaml.dump(config, yamlfile, default_flow_style=False, sort_keys=False)


def create_npz_file(
    cost: MPPICostFunction, noise: MPPINoise, npz_file_folder_path: str
):
    # Saving to file:

    Path(npz_file_folder_path).mkdir(parents=True, exist_ok=True)

    np.savez(
        os.path.join(npz_file_folder_path, "config.npz"),
        n_array=noise.n_array,
        se3_noise=noise.se3_noise,
        mean=noise.mean,
        std_dev=noise.std_dev,
        uniform_bound=noise.uniform_bound,
        uniform_p=noise.uniform_p,
        error_vector_p=cost.error_vector_p,
        error_vector_v=cost.error_vector_v,
        error_vector_q=cost.error_vector_q,
        error_vector_w=cost.error_vector_w,
        error_scalar_speed=cost.error_scalar_speed,
        error_vector_p_proj_on_ref=cost.error_vector_p_proj_on_ref,
        allowed_p_diff=cost.allowed_p_diff,
        allowed_v_diff=cost.allowed_v_diff,
        allowed_q_diff=cost.allowed_q_diff,
        allowed_w_diff=cost.allowed_w_diff,
        allowed_speed_diff=cost.allowed_speed_diff,
        allowed_p_proj_on_ref_diff=cost.allowed_p_proj_on_ref_diff,
        error_excess_ang_vel_changes=cost.error_excess_ang_vel_changes,
        error_excess_throttle_change=cost.error_excess_throttle_change,
        allowed_ang_vel_change_multiple=cost.allowed_ang_vel_change_multiple,
        allowed_throttle_change_multiple=cost.allowed_throttle_change_multiple,
        error_heading=cost.error_heading,
        error_obstacle_hit=cost.error_obstacle_hit,
    )


# ======================= Utilities for creating files ========================
# =============================================================================
