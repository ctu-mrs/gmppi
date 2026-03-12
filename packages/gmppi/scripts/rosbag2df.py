"""
Loads data from ROSBAG_FILE, which contains topics

- control_manager/tracker_cmd
- estimation_manager/uav_state
- control_manager/diagnostics
  
From the topics, we parse the following data and convert to pandas dataframes

- control_manager/tracker_cmd
    - timestamp
    - desired position (px_des, py_des, pz_des)

    ```
                    px_des    py_des  pz_des
    time                                    
    122233000000 -7.378342  5.341016     5.0
    122245000000 -7.444268  5.391642     5.0
    122253000000 -7.508800  5.441219     5.0
    122263000000 -7.573356  5.490840     5.0
    122279000000 -7.641787  5.543475     5.0
    ```

- estimation_manager/uav_state
    - timestamp
    - estimated state [(px, py, pz), (vx, vy, vz), (ax, ay, az)]

    ```
                        px        py        pz        vx        vy        vz        ax        ay        az
    time                                                                                                  
    122505000000 -7.887876  5.678291  5.051345 -6.402440  4.584818 -0.224433  0.283857  0.372481  0.631562
    122515000000 -7.979921  5.753048  5.049132 -6.487707  4.679036 -0.218164  0.368218  0.386924  0.610814
    122525000000 -8.030968  5.785195  5.047012 -6.400246  4.608342 -0.178615  0.461505  0.400181  0.593732
    122548000000 -8.127502  5.854348  5.043242 -6.334358  4.571930 -0.221950  0.600979  0.417457  0.554251
    122548000000 -8.127502  5.854348  5.043242 -6.334358  4.571930 -0.221950  0.600979  0.417457  0.554251
    ```
"""

import rosbag
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib as mpl

ROSBAG_LOCATION = sys.argv[1]
ROSBAG_FILE = sys.argv[2]
OUT_FILE = sys.argv[3]

uav_name = "/uav53/"
bag = None

try:
    bag = rosbag.Bag(ROSBAG_LOCATION + "/" + ROSBAG_FILE)

except rosbag.bag.ROSBagUnindexedException:
    print("rosbag is not indexed")
    sys.exit()

tracker_cmd_topic = "control_manager/tracker_cmd"
uav_state_topic = "estimation_manager/uav_state"
diagnostics_topic = "control_manager/diagnostics"

topics_to_read = [uav_name + tracker_cmd_topic, uav_name + uav_state_topic, uav_name + diagnostics_topic]

start_stamp = bag.get_start_time()
readTopicsNums = dict.fromkeys(topics_to_read, 0)

# t, pos, vel, acc
pos_real = np.zeros(shape=(bag.get_message_count(uav_name + uav_state_topic), 10))
pos_des = np.zeros(shape=(bag.get_message_count(uav_name + tracker_cmd_topic), 4))

active_controller = ""

for topic, msg, t in bag.read_messages(topics=topics_to_read):

    if topic == uav_name + diagnostics_topic:
        active_controller = msg.active_controller

    if active_controller == "MPPIController":
        if topic == uav_name + uav_state_topic:
            pos_real[readTopicsNums[topic], 0] = int(str(msg.header.stamp))
            pos_real[readTopicsNums[topic], 1] = msg.pose.position.x
            pos_real[readTopicsNums[topic], 2] = msg.pose.position.y
            pos_real[readTopicsNums[topic], 3] = msg.pose.position.z
            pos_real[readTopicsNums[topic], 4] = msg.velocity.linear.x
            pos_real[readTopicsNums[topic], 5] = msg.velocity.linear.y
            pos_real[readTopicsNums[topic], 6] = msg.velocity.linear.z
            pos_real[readTopicsNums[topic], 7] = msg.acceleration.linear.x
            pos_real[readTopicsNums[topic], 8] = msg.acceleration.linear.y
            pos_real[readTopicsNums[topic], 9] = msg.acceleration.linear.z

        if topic == uav_name + tracker_cmd_topic:
            pos_des[readTopicsNums[topic], 0] = int(str(msg.header.stamp))
            pos_des[readTopicsNums[topic], 1] = msg.position.x
            pos_des[readTopicsNums[topic], 2] = msg.position.y
            pos_des[readTopicsNums[topic], 3] = msg.position.z

        readTopicsNums[topic] += 1

bag.close()

# Convert data to dataframes

# Estimated uav state from estimation_manager/uav_state
pos_real = pd.DataFrame(pos_real, columns=["time", "px", "py", "pz", "vx", "vy", "vz", "ax", "ay", "az"])
pos_real["time"] = pos_real["time"].astype(int)
pos_real.drop_duplicates(["time"], inplace=True)
pos_real.set_index("time", inplace=True, verify_integrity=True)
##
print(pos_real.head())
#                      px        py        pz        vx        vy        vz        ax        ay        az
#  time                                                                                                  
#  122505000000 -7.887876  5.678291  5.051345 -6.402440  4.584818 -0.224433  0.283857  0.372481  0.631562
#  122515000000 -7.979921  5.753048  5.049132 -6.487707  4.679036 -0.218164  0.368218  0.386924  0.610814
#  122525000000 -8.030968  5.785195  5.047012 -6.400246  4.608342 -0.178615  0.461505  0.400181  0.593732
#  122548000000 -8.127502  5.854348  5.043242 -6.334358  4.571930 -0.221950  0.600979  0.417457  0.554251
#  122548000000 -8.127502  5.854348  5.043242 -6.334358  4.571930 -0.221950  0.600979  0.417457  0.554251
##


# Desired state from control_manager/tracker_cmd
pos_des = pd.DataFrame(pos_des, columns=["time", "px_des", "py_des", "pz_des"])
pos_des["time"] = pos_des["time"].astype(int)
pos_des.drop_duplicates(["time"], inplace=True)
pos_des.set_index("time", inplace=True, verify_integrity=True)

##
print(pos_des.head())
#                 px_des    py_des  pz_des
# time                                    
# 122233000000 -7.378342  5.341016     5.0
# 122245000000 -7.444268  5.391642     5.0
# 122253000000 -7.508800  5.441219     5.0
# 122263000000 -7.573356  5.490840     5.0
# 122279000000 -7.641787  5.543475     5.0
##

# Find common range of indices
# start_time = min
start_time = max(pos_real.index[0], pos_des.index[0])
final_time = min(pos_real.index[-1], pos_des.index[-1])

pos_des = pos_des.loc[start_time : final_time]
pos_real = pos_real.loc[start_time : final_time]

# The indices need not to have the same framerate, use outer join (union of indices)
# and then interpolate
data = pos_real.join(pos_des, on="time", how="outer")
data.interpolate(method="index", inplace=True)
data.to_csv(OUT_FILE)
