#!/usr/bin/env python3

import sys
import math
import os
import subprocess
import rospy
from mrs_msgs.msg import UavState

def main():
    if len(sys.argv) != 4:
        print("Usage: ./fly_to.py <X> <Y> <Z>")
        sys.exit(1)

    try:
        target_x = float(sys.argv[1])
        target_y = float(sys.argv[2])
        target_z = float(sys.argv[3])
    except ValueError:
        print("Invalid coordinates provided.")
        sys.exit(1)

    rospy.init_node('fly_to_script', anonymous=True)

    uav_name = os.environ.get('UAV_NAME', 'uav56')
    topic = f"/{uav_name}/estimation_manager/uav_state"

    print(f"Waiting for UAV state on {topic}...")
    try:
        msg = rospy.wait_for_message(topic, UavState, timeout=5.0)
    except rospy.ROSException:
        print("Failed to obtain the current UAV state.")
        sys.exit(1)

    current_x = msg.pose.position.x
    current_y = msg.pose.position.y
    current_z = msg.pose.position.z

    print(f"Current position: X={current_x:.2f}, Y={current_y:.2f}, Z={current_z:.2f}")
    
    diff_x = target_x - current_x
    diff_y = target_y - current_y
    
    heading = math.atan2(diff_y, diff_x)
    print(f"Calculated required heading: {heading:.2f} rad")

    print("Turning UAV...")
    cmd_turn = ["rosservice", "call", f"/{uav_name}/control_manager/goto", f"goal: [{current_x}, {current_y}, {current_z}, {heading}]"]
    subprocess.run(cmd_turn, check=False)
    
    print("Waiting for turn to complete (3 seconds)...")
    rospy.sleep(3.0)
    
    print(f"Going to desired location: X={target_x}, Y={target_y}, Z={target_z}")
    cmd_go = ["rosservice", "call", f"/{uav_name}/control_manager/goto", f"goal: [{target_x}, {target_y}, {target_z}, {heading}]"]
    subprocess.run(cmd_go, check=False)

if __name__ == '__main__':
    main()
