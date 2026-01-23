# Utils package - reusable library functions and classes
#
# This module contains core utilities for motion processing:
# - quaternion: Quaternion math operations (PyTorch and NumPy)
# - skeleton: Skeleton class for forward kinematics
# - motion_process: Motion feature extraction from BVH files

from utils.quaternion import (
    qinv, qinv_np, qnormalize, qnormalize_np,
    qmul, qmul_np, qrot, qrot_np,
    qeuler, qeuler_np, qfix_np,
    euler2quat, euler2quat_np,
    quaternion_to_matrix, quaternion_to_matrix_np,
    quaternion_to_cont6d, quaternion_to_cont6d_np,
    cont6d_to_matrix, cont6d_to_matrix_np,
    cont6d_to_quaternion,
    qbetween, qbetween_np,
    qslerp, qpow, lerp,
)
from utils.skeleton import Skeleton
