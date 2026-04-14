import rospy
import numpy as np
from quadrotor_msgs.msg import PositionCommand
from nav_msgs.msg import Odometry
import traj_utils


odom_topic = '/airsim_node/drone_1/odom_local_ros'
cmd_topic = '/position_cmd'

pos_start = [10, 20, 20]
vel_start = [0, 0, 0]
acc_start = [0, 0, 0]

pos_end = [100, 0, 20]
vel_end = [0, 0, 0]
acc_end = [0, 0, 0]
Tf = 5.0  # Total time for the trajectory
is_init = False
# Initialize the Poly5Solver with the start and end conditions

def odom_callback(data):
    """Callback function for odometry data."""
    global pos_start, vel_start, acc_start, is_init
    pos_start = [data.pose.pose.position.x,
                 data.pose.pose.position.y,
                 data.pose.pose.position.z]
    vel_start = [data.twist.twist.linear.x,
                 data.twist.twist.linear.y,
                 data.twist.twist.linear.z]
    acc_start = [0,0,0]
    is_init = True

if __name__ == "__main__":
    rospy.init_node('trajectory_controller', anonymous=False)
    cmd_pub = rospy.Publisher(cmd_topic, PositionCommand, queue_size=10)
    odom_sub = rospy.Subscriber(odom_topic, Odometry, odom_callback, queue_size=10)
    while not is_init and not rospy.is_shutdown():
        rospy.loginfo("Waiting for initial odometry data...")
        rospy.sleep(0.1)
    print("Initial position:", pos_start)
    print("Initial velocity:", vel_start)
    print("Initial acceleration:", acc_start)
    poly5_solver = traj_utils.Poly5Solver(pos0=pos_start,
                                        vel0=vel_start,
                                        acc0=acc_start,
                                        pos1=pos_end,
                                        vel1=vel_end,
                                        acc1=acc_end,
                                        Tf=Tf)
    rate = rospy.Rate(10)
    time_start = rospy.Time.now().to_sec()
    while not rospy.is_shutdown():
        time_stamp = rospy.Time.now().to_sec()
        duration = time_stamp - time_start
        if duration <= Tf:      
            pos = poly5_solver.get_position(duration)
            vel = poly5_solver.get_velocity(duration)
            acc = poly5_solver.get_acceleration(duration)
            
            cmd = PositionCommand()
            cmd.position.x = pos[0]
            cmd.position.y = pos[1]
            cmd.position.z = pos[2]
            cmd.velocity.x = vel[0]
            cmd.velocity.y = vel[1]
            cmd.velocity.z = vel[2]
            cmd.acceleration.x = acc[0]
            cmd.acceleration.y = acc[1]
            cmd.acceleration.z = acc[2]
            cmd.yaw = 0
            cmd_pub.publish(cmd)
        else:
            rospy.loginfo("Trajectory completed.")
            break