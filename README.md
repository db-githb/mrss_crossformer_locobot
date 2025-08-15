# MRSS Challenge (LoCoBot)
This is the code used for MRSS-2025 challenge.

## Install CrossFormer
Follow the instruction and install:

https://github.com/montrealrobotics/crossformer

(good luck setting up the environment)

## Install ROS Image Processor
```
sudo apt install ros-humble-image-publisher
```

**Terminal A**
```
ros2 launch interbotix_xslocobot_moveit xslocobot_moveit.launch.py robot_model:=locobot_wx200 base_type:=kobuki hardware_type:=fake
```

**Terminal B**
```
ros2 run image_publisher image_publisher_node /path/to/picture.jpg --ros-args -r image_raw:=/camera/color/image_raw
```

**Terminal C** - Run Program
```
python3 crossformer_policy_node.py --ros-args   -r /joint_states:=/locobot/joint_states   -p crossformer_ingest.camera_topic:=/camera/color/image_raw   -p crossformer_ingest.arm_joint_names:="['waist','shoulder','elbow','wrist_angle','wrist_rotate']"   -p crossformer_ingest.max_js_age_sec:=2.0

```