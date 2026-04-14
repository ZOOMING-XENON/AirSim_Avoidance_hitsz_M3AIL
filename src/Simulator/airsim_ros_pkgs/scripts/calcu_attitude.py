from scipy.spatial.transform import Rotation as R

def calculate_attitude_from_euler(roll, pitch, yaw):
    rotation = R.from_euler('XYZ', [roll, pitch, yaw], degrees=True) # 内旋 x * y * z
    quaternion = rotation.as_quat()
    return quaternion

print("Quaternion from Euler angles (roll, pitch, yaw):")
roll = 10.0 
pitch = 0.0 
yaw = 0.0
quaternion = calculate_attitude_from_euler(roll, pitch, yaw)
print(f"w={quaternion[3]}, x={quaternion[0]}, y={quaternion[1]}, z={quaternion[2]}")