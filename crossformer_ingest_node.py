#!/usr/bin/env python3
# crossformer_ingest_node.py
#
# Minimal ROS 2 node that ingests:
#  - RGB camera frames (sensor_msgs/Image)
#  - Joint states (sensor_msgs/JointState)
# and produces a CrossFormer-ready observation dict in a timer callback.
#
# It does NOT execute motion; it only prepares inputs for a model step.

import time
import threading
from typing import List, Optional, Dict, Any

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from cv_bridge import CvBridge
import numpy as np
import cv2
from collections import deque
from threading import Lock




class CrossFormerIngest(Node):
    def __init__(self):
        super().__init__("crossformer_ingest")

        # ---- Parameters (set via ROS params or CLI) ----
        self.declare_parameter("camera_topic", "/camera/color/image_raw")
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter(
            "arm_joint_names",
            ["waist", "shoulder", "elbow", "wrist_angle", "wrist_rotate"],
        )
        self.declare_parameter(
            "instruction",
            "Pick up the croissant and place it in the bowl.",
        )
        self.declare_parameter("obs_rate_hz", 10.0)        # how often to assemble obs
        self.declare_parameter("obs_verbose", True)        # print shapes on each obs
        self.declare_parameter("max_image_age_sec", 0.25)  # freshness window
        self.declare_parameter("max_js_age_sec", 0.25)

        self.declare_parameter("resize_hw", [224, 224])   # H,W
        self.declare_parameter("history_T", 5)
        H, W = self.get_parameter("resize_hw").get_parameter_value().integer_array_value
        self.resize_hw = (int(H), int(W))
        self.T = int(self.get_parameter("history_T").get_parameter_value().integer_value)
        self._img_hist  = deque(maxlen=self.T)
        self._prop_hist = deque(maxlen=self.T)

        self.camera_topic = self.get_parameter("camera_topic").get_parameter_value().string_value
        self.joint_states_topic = self.get_parameter("joint_states_topic").get_parameter_value().string_value
        self.arm_joint_names: List[str] = [
            str(x) for x in self.get_parameter("arm_joint_names").get_parameter_value().string_array_value
        ]
        self.instruction: str = self.get_parameter("instruction").get_parameter_value().string_value
        self.obs_rate_hz = float(self.get_parameter("obs_rate_hz").get_parameter_value().double_value)
        self.obs_verbose = bool(self.get_parameter("obs_verbose").get_parameter_value().bool_value)
        self.max_image_age = float(self.get_parameter("max_image_age_sec").get_parameter_value().double_value)
        self.max_js_age = float(self.get_parameter("max_js_age_sec").get_parameter_value().double_value)

        # Buffers + lock
        self._prop_hist = deque(maxlen=self.T)   # will store (DOF,) float32
        self._last_js_t = 0.0
        self._lock = Lock()

        qos_img = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # RELIABLE QoS for joint states (your /locobot/joint_states is RELIABLE @~50 Hz)
        qos_js = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=50,
        )

        self.bridge = CvBridge()
        self._lock = threading.Lock()

        self._last_img_rgb: Optional[np.ndarray] = None
        self._last_img_t: float = 0.0
        self._last_js_map: Dict[str, float] = {}
        self._last_js_t: float = 0.0

        # Subscriptions (ONE per topic, with matching QoS)
        self.create_subscription(Image,      self.camera_topic,       self._on_image, qos_img)
        self.create_subscription(JointState, self.joint_states_topic, self._on_joint_state,    qos_js)

        # ---- (Optional) publisher to announce readiness / state ----
        self.status_pub = self.create_publisher(String, "~/status", 10)

        # ---- Control timer: assemble obs at fixed rate ----
        period = 1.0 / max(1e-6, self.obs_rate_hz)
        self.timer = self.create_timer(period, self._on_timer)

        self.get_logger().info(
            f"[CrossFormerIngest] Subscribed to:\n"
            f"  camera: {self.camera_topic}\n"
            f"  joint_states: {self.joint_states_topic}\n"
            f"Arm joints (order): {self.arm_joint_names}\n"
            f"Instruction: \"{self.instruction}\"\n"
            f"Obs rate: {self.obs_rate_hz} Hz"
        )

    # ---------- Callbacks ----------
    def _on_image(self, msg: Image):
        
        try:
            # Convert ROS Image (BGR) → RGB numpy (H, W, 3), uint8
            img_bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            img_rgb = img_bgr[..., ::-1]
            if self.resize_hw[0] and self.resize_hw[1]:
                img_rgb = cv2.resize(img_rgb, (self.resize_hw[1], self.resize_hw[0]), interpolation=cv2.INTER_AREA)
            with self._lock:
                self._img_hist.append(img_rgb.astype(np.uint8))
                self._last_img_t = time.time()
        except Exception as e:
            self.get_logger().warn(f"cv_bridge conversion failed: {e}")
            return

        with self._lock:
            self._last_img_rgb = img_rgb
            self._last_img_t = time.time()

    def _on_joint_state(self, msg: JointState):
        m: Dict[str, float] = {}
        # robust to length mismatch between name/position arrays
        n = min(len(msg.name), len(msg.position))
        for i in range(n):
            m[msg.name[i]] = float(msg.position[i])

        with self._lock:
            self._last_js_map = m
            self._last_js_t = time.time()

    # ---------- Timer: assemble CrossFormer observation ----------
    def _on_timer(self):
        now = time.time()
        with self._lock:
            img = self._last_img_rgb
            t_img = self._last_img_t
            js_map = self._last_js_map.copy()
            t_js = self._last_js_t

        # Freshness checks
        if img is None or (now - t_img) > self.max_image_age:
            self._publish_status("waiting_for_image")
            return
        if not js_map or (now - t_js) > self.max_js_age:
            self._publish_status("waiting_for_joint_states")
            return

        # Reorder joint vector to the specified arm order (fill 0.0 if missing)
        proprio = np.array([js_map.get(n, 0.0) for n in self.arm_joint_names], dtype=np.float32)

        # ---- Build temporal stacks (T frames) from history ----
        frames = list(self._img_hist)          # each (H,W,3) uint8
        L = len(frames)
        if L == 0:
            self._publish_status("waiting_for_image")
            return

        if L < self.T:
            # left-pad with the earliest frame; mask False for the padded slots
            pad = [frames[0]] * (self.T - L)
            frames = pad + frames
            mask = [False] * (self.T - L) + [True] * L
        else:
            frames = frames[-self.T:]
            mask = [True] * self.T

        img_seq = np.stack(frames, axis=0)                       # (T,H,W,3)
        prop_seq = np.repeat(proprio[None, :], self.T, axis=0)   # (T,DOF)

        obs = {
            "image_primary": img_seq[None, ...].astype(np.uint8),       # (1,T,H,W,3)
            "proprio":       prop_seq[None, ...].astype(np.float32),    # (1,T,DOF)
            "timestep_pad_mask": np.array([mask], dtype=bool),          # (1,T)
            "language_instruction": [self.instruction],                 # keep as a list[str]
            "pad_mask_dict": {},
        }

        if self.obs_verbose:
            self.get_logger().info(
                f"Obs ready | image_primary: {obs['image_primary'].shape} uint8 | "
                f"proprio: {obs['proprio'].shape} | mask: {obs['timestep_pad_mask'].tolist()} | "
                f"instruction: '{self.instruction}'"
            )
        self._publish_status("obs_ready")
        self._latest_obs = obs  # stash for the policy

    def get_latest_obs(self) -> Optional[Dict[str, Any]]:
        """Accessor you can call from your CrossFormer control node."""
        return getattr(self, "_latest_obs", None)

    def _publish_status(self, state: str):
        msg = String()
        msg.data = state
        self.status_pub.publish(msg)


def main():
    rclpy.init()
    node = CrossFormerIngest()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
