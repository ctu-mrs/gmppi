import rosbag
import sys
import random
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib as mpl
from mpl_toolkits.axes_grid1 import make_axes_locatable

from std_msgs.msg import Int32, String
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovariance
from geometry_msgs.msg import PoseArray

SHOW_FIGURE = True
SAVE_FIGURE = False
SAVE_TO_FIGURE = "uav_position.svg"
TYPE = "2D"

ROSBAG_LOCATION = "/home/michal/cvut/mrs/uav-system/mppi/src/mppi_controller/scripts/"
ROSBAG_FILE = "se3_line.bag"

uav_name = "/uav53/"
bag = None

try:
    bag = rosbag.Bag(ROSBAG_LOCATION + ROSBAG_FILE)

except rosbag.bag.ROSBagUnindexedException:
    print("rosbag is not indexed")
    sys.exit()

tracker_cmd_topic = "control_manager/tracker_cmd"
uav_state_topic = "estimation_manager/uav_state"
diagnostics_topic = "control_manager/diagnostics"

topics_to_read = [uav_name + tracker_cmd_topic, uav_name + uav_state_topic, uav_name + diagnostics_topic]

start_stamp = bag.get_start_time()
readTopicsNums = dict.fromkeys(topics_to_read, 0)


pos_real = [np.zeros(shape=(bag.get_message_count(uav_name + uav_state_topic), 4)) for _ in range(3)]
pos_des = [np.zeros(shape=(bag.get_message_count(uav_name + tracker_cmd_topic), 4)) for _ in range(3)]

active_controller = "MPPIController"
active_controller_id = 0

max_active_objects = 0
max_active_object_index = 0

for topic, msg, t in bag.read_messages(topics=topics_to_read):

    if topic == uav_name + diagnostics_topic:
        active_controller = msg.active_controller
        if active_controller == "MPPIController":
            active_controller_id = 0
        elif active_controller == "MpcController":
            active_controller_id = 1
        elif active_controller == "Se3Controller":
            active_controller_id = 2

    if topic == uav_name + uav_state_topic:
        pos_real[active_controller_id][readTopicsNums[topic], 0] = int(str(msg.header.stamp))
        pos_real[active_controller_id][readTopicsNums[topic], 1] = msg.pose.position.x
        pos_real[active_controller_id][readTopicsNums[topic], 2] = msg.pose.position.y
        pos_real[active_controller_id][readTopicsNums[topic], 3] = msg.pose.position.z

    if topic == uav_name + tracker_cmd_topic:
        pos_des[active_controller_id][readTopicsNums[topic], 0] = int(str(msg.header.stamp))
        pos_des[active_controller_id][readTopicsNums[topic], 1] = msg.position.x
        pos_des[active_controller_id][readTopicsNums[topic], 2] = msg.position.y
        pos_des[active_controller_id][readTopicsNums[topic], 3] = msg.position.z

    readTopicsNums[topic] += 1

bag.close()

figsize = (8, 4)
fig = plt.figure(num=None, figsize=figsize, dpi=120, facecolor="w", edgecolor="k")

if TYPE == "2D":
    ax = fig.add_subplot(111)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

    plt.plot(pos_des[0][:, 1], pos_des[0][:, 2], lw=1.5, label="Tracker CMD")
    plt.plot(pos_real[0][:, 1], pos_real[0][:, 2], lw=1.5, label="Odometry UAV")

if TYPE == "3D":
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")

    ax.set_zlim([4.50, 5.50])

    plt.plot(pos_des[0][:, 1], pos_des[0][:, 2], pos_des[0][:, 3], lw=1.5, label="Tracker CMD")
    plt.plot(pos_real[0][:, 1], pos_real[0][:, 2], pos_real[0][:, 3], lw=1.5, label="Odometry UAV")

# plt.plot(static_object_pos_real[:, 1], static_object_pos_real[:, 2], static_object_pos_real[:, 3],'or',lw = 1.5,label="static objects")


if SAVE_FIGURE:
    plt.savefig(SAVE_TO_FIGURE, bbox_inches="tight")

if SHOW_FIGURE:
    plt.show()
