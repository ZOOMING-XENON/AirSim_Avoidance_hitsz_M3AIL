import numpy as np
from scipy.spatial.transform import Rotation as R

def euler_to_matrix(angles, order='ZYX'):
    assert len(order) == len(angles) <= 3, "len(order) == len(angles) <= 3"
    def Rx(theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.array([
            [1, 0,  0],
            [0, c, -s],
            [0, s,  c]
        ])

    def Ry(theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.array([
            [ c, 0, s],
            [ 0, 1, 0],
            [-s, 0, c]
        ])

    def Rz(theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.array([
            [c, -s, 0],
            [s,  c, 0],
            [0,  0, 1]
        ])
    axis_map = {
        'X': Rx,
        'Y': Ry,
        'Z': Rz
    }

    R_total = np.eye(3)
    for axis, theta in zip(reversed(order), reversed(angles)):
        print(axis, theta)
        R_axis = axis_map[axis](theta)
        R_total = R_axis @ R_total

    return R_total

print(euler_to_matrix([10,20,30], "ZYX")) # 内旋 Rx * Ry * Rz
from scipy.spatial.transform import Rotation as R

print(R.from_euler("xyz", [30,20,10]).as_matrix()) # 大写是内旋，小写是外旋