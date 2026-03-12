import math
import numpy as np

### ===================== README =====================
# This is just a helper script for calculating the
# required camera intrinsics for the controller
### ==================================================


def fov_to_intrinsics(h_fov_deg, v_fov_deg, width, height):
    # Convert degrees to radians
    h_fov_rad = math.radians(h_fov_deg)
    v_fov_rad = math.radians(v_fov_deg)

    # Compute focal lengths in pixels
    f_x = (width / 2) / math.tan(h_fov_rad / 2)
    f_y = (height / 2) / math.tan(v_fov_rad / 2)

    # Principal point assumed at image center
    c_x = width / 2
    c_y = height / 2

    # Construct the intrinsic matrix K
    K = np.array([
        [f_x,   0,   c_x],
        [  0,  f_y,  c_y],
        [  0,   0,    1 ]
    ])

    return K

# Example usage
if __name__ == "__main__":
    h_fov = 87  # degrees
    v_fov = 58  # degrees
    width = 848
    height = 480

    K_matrix = fov_to_intrinsics(h_fov, v_fov, width, height)
    print("Intrinsic Matrix (K):")
    print(K_matrix)

