#!/usr/bin/env python3
import rospy
import xml.etree.ElementTree as ET
import sys
import os
from visualization_msgs.msg import Marker, MarkerArray

def get_trees_from_world(file_path):
    tree_coords = []
    
    if not os.path.exists(file_path):
        rospy.logerr(f"World file not found at: {file_path}")
        return []

    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
    except Exception as e:
        rospy.logerr(f"Could not parse world file: {e}")
        return []

    # Find all models containing 'tree' in the name
    for model in root.findall(".//model"):
        name = model.get('name', '')
        if 'tree' in name.lower():
            pose = model.find('pose')
            if pose is not None:
                # Pose format: "x y z roll pitch yaw"
                parts = pose.text.strip().split()
                try:
                    x = float(parts[0])
                    y = float(parts[1])
                    tree_coords.append((x, y))
                except (ValueError, IndexError):
                    pass
    return tree_coords

def publish_markers():
    rospy.init_node('tree_marker_publisher', anonymous=True)
    
    # Get parameters from launch file
    world_file_path = rospy.get_param('~world_file', '')
    frame_id = rospy.get_param('~frame_id', 'world')

    if not world_file_path:
        rospy.logerr("No world_file parameter provided!")
        return

    rospy.loginfo(f"Loading trees from: {world_file_path}")
    trees = get_trees_from_world(world_file_path)
    rospy.loginfo(f"Found {len(trees)} trees.")

    pub = rospy.Publisher('trees_visualization_marker_array', MarkerArray, queue_size=10, latch=True)
    
    marker_array = MarkerArray()
    
    # Dimensions based on your SDF file:
    # Trunk: height 4m, radius 0.25m, center at Z=2.0
    # Canopy: radius 1.5m, center at Z=5.2
    
    for i, (tx, ty) in enumerate(trees):
        
        # --- 1. TRUNK ---
        marker_trunk = Marker()
        marker_trunk.header.frame_id = frame_id
        marker_trunk.header.stamp = rospy.Time.now()
        marker_trunk.ns = "tree_trunks"
        marker_trunk.id = i
        marker_trunk.type = Marker.CYLINDER
        marker_trunk.action = Marker.ADD
        
        # Position (Center of cylinder)
        marker_trunk.pose.position.x = tx
        marker_trunk.pose.position.y = ty
        marker_trunk.pose.position.z = 2.0  # Center of trunk
        
        marker_trunk.pose.orientation.w = 1.0
        
        # Scale for CYLINDER is: x=diameter, y=diameter, z=height
        marker_trunk.scale.x = 0.5  # Diameter (2 * 0.25)
        marker_trunk.scale.y = 0.5
        marker_trunk.scale.z = 4.0  # Height

        # Color (Brown)
        marker_trunk.color.r = 0.55
        marker_trunk.color.g = 0.27
        marker_trunk.color.b = 0.07
        marker_trunk.color.a = 1.0

        marker_array.markers.append(marker_trunk)

        # --- 2. CANOPY ---
        marker_canopy = Marker()
        marker_canopy.header.frame_id = frame_id
        marker_canopy.header.stamp = rospy.Time.now()
        marker_canopy.ns = "tree_canopies"
        marker_canopy.id = i
        marker_canopy.type = Marker.SPHERE
        marker_canopy.action = Marker.ADD
        
        # Position (Center of sphere)
        marker_canopy.pose.position.x = tx
        marker_canopy.pose.position.y = ty
        marker_canopy.pose.position.z = 5.2  # Height of canopy center
        
        marker_canopy.pose.orientation.w = 1.0
        
        # Scale for SPHERE: x, y, z are diameters in axes
        marker_canopy.scale.x = 3.0  # Diameter (2 * 1.5)
        marker_canopy.scale.y = 3.0
        marker_canopy.scale.z = 3.0

        # Color (Forest Green)
        marker_canopy.color.r = 0.13
        marker_canopy.color.g = 0.55
        marker_canopy.color.b = 0.13
        marker_canopy.color.a = 0.9

        marker_array.markers.append(marker_canopy)

    rate = rospy.Rate(0.5) # Publish every 2 seconds
    while not rospy.is_shutdown():
        # Update timestamp for RViz
        now = rospy.Time.now()
        for m in marker_array.markers:
            m.header.stamp = now
        
        pub.publish(marker_array)
        rate.sleep()

if __name__ == '__main__':
    try:
        publish_markers()
    except rospy.ROSInterruptException:
        pass
