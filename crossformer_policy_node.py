#!/usr/bin/env python3
# crossformer_policy_node.py
#
# Runs CrossFormer to produce the "next action" from the latest observation.
# - Composes CrossFormerIngest in-process (no cross-node IPC needed)
# - Loads pretrained CrossFormer (JAX)
# - Calls model.sample_actions(obs, rng=...)
# - Publishes the action to /crossformer/action as std_msgs/Float32MultiArray
#
# NOTE: This node does *not* execute the action on the robot. It's the policy head only.

import time
from typing import Optional, Dict, Any

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import Float32MultiArray, String

import numpy as np

# Reuse your ingest class directly
from crossformer_ingest_node import CrossFormerIngest
from typing import List

# CrossFormer (JAX)
# Make sure you've installed the package & JAX as discussed earlier.
from crossformer.model.crossformer_model import CrossFormerModel
import jax
import jax.numpy as jnp
from transformers import AutoTokenizer


def to_jax_numeric(x):
    if isinstance(x, np.ndarray) and x.dtype != object:
        return jnp.asarray(x)
    return x

def _get_example_batch(model):
    ex = getattr(model, "example_batch", None)
    if ex is None and hasattr(model, "get_example_batch"):
        ex = model.get_example_batch()
    return ex

class CrossFormerPolicy(Node):
    def __init__(self, ingest: CrossFormerIngest):
        super().__init__("crossformer_policy")
        self.ingest = ingest

        # -------- Parameters --------
        self.declare_parameter("action_topic", "/crossformer/action")
        self.declare_parameter("policy_rate_hz", 10.0)          # call model at ~10 Hz
        self.declare_parameter("action_dim", 7)                  # [dx,dy,dz,drx,dry,drz,gripper]
        self.declare_parameter("log_actions", True)
        self.declare_parameter("policy_head", "single_arm")

        self.action_topic: str = self.get_parameter("action_topic").get_parameter_value().string_value
        self.policy_rate_hz: float = float(self.get_parameter("policy_rate_hz").get_parameter_value().double_value)
        self.action_dim: int = int(self.get_parameter("action_dim").get_parameter_value().integer_value)
        self.log_actions: bool = bool(self.get_parameter("log_actions").get_parameter_value().bool_value)
        self.policy_head: str = self.get_parameter("policy_head").get_parameter_value().string_value

        # -------- Publisher --------
        qos_cmd = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.pub_action = self.create_publisher(Float32MultiArray, self.action_topic, qos_cmd)
        self.status_pub = self.create_publisher(String, "~/status", 10)

        # -------- Load model --------
        t0 = time.time()
        self.get_logger().info("Loading CrossFormer pretrained checkpoint…")
        # You can swap this URI for a local path/checkpoint if needed.
        self.model = CrossFormerModel.load_pretrained("hf://rail-berkeley/crossformer")
        #self.model = CrossFormerModel.load_pretrained("models/crossformer")

        self.rng = jax.random.PRNGKey(0)
        self.get_logger().info(f"CrossFormer loaded in {time.time() - t0:.2f}s")

        # Optional: print model IO spec once
        try:
            spec_text = self.model.get_pretty_spec()
            self.get_logger().info("Model spec:\n" + spec_text)
        except Exception as e:
            self.get_logger().warn(f"Could not print spec (ok to ignore): {e}")

        # -------- Control timer --------
        period = 1.0 / max(1e-6, self.policy_rate_hz)
        self.timer = self.create_timer(period, self._policy_step)

        self.get_logger().info(
            f"[CrossFormerPolicy] Publishing actions to {self.action_topic} at {self.policy_rate_hz:.1f} Hz"
        )

    def _policy_step(self):
        obs_src = self.ingest.get_latest_obs()
        if obs_src is None:
            self._publish_status("waiting_for_obs"); return

        # Window length (CrossFormer uses up to 5)
        T = min(getattr(self.ingest, "T", 5), 5)

        # ---- Image -> (1, T, 224, 224, 3) uint8 ----
        if "image_primary" not in obs_src or obs_src["image_primary"] is None:
            self._publish_status("waiting_for_image"); return

        img = obs_src["image_primary"]
        if img.ndim == 3:                        # (H,W,3)
            img = img[None, None, ...]           # (1,1,H,W,3)
            img = np.repeat(img, T, axis=1)      # (1,T,H,W,3)
        elif img.ndim == 4:                      # (B,H,W,3)
            img = img[:, None, ...]              # (B,1,H,W,3) -> assume B=1
            img = np.repeat(img, T, axis=1)      # (1,T,H,W,3)
        # resize per frame if needed
        if img.shape[-3:-1] != (224, 224):
            import cv2
            out = np.empty((img.shape[0], img.shape[1], 224, 224, 3), dtype=np.uint8)
            for t in range(img.shape[1]):
                out[0, t] = cv2.resize(img[0, t], (224, 224), interpolation=cv2.INTER_AREA)
            img = out
        img = img.astype(np.uint8)

        # Full-valid mask when the window is filled
        timestep_pad_mask = np.full((1, img.shape[1]), True, dtype=bool)

        # ---- EXACT observation dict (single-arm) ----
        observation = {
            "image_primary": img,                 # (1,T,224,224,3) uint8
            "timestep_pad_mask": timestep_pad_mask,  # (1,T) bool
        }

        # ---- Tasks (language) ----
        # Pull instruction string (do NOT pass raw strings to JAX)
        instr = None
        if "language_instruction" in obs_src and isinstance(obs_src["language_instruction"], str):
            instr = obs_src["language_instruction"]
        else:
            try:
                if not self.has_parameter("instruction"):
                    self.declare_parameter("instruction", "Pick up the croissant and place it in the bowl.")
                instr = self.get_parameter("instruction").get_parameter_value().string_value
            except Exception:
                instr = "Pick up the croissant and place it in the bowl."
        task = self.model.create_tasks(texts=[instr])  # numeric under the hood

        # ---- Call model (matches example) ----
        unnorm = self.model.dataset_statistics["bridge_dataset"]["action"]
        self.rng, subkey = jax.random.split(self.rng)
        actions = self.model.sample_actions(
            observation,
            task,
            head_name="single_arm",
            unnormalization_statistics=unnorm,
            rng=subkey,
        )

        # actions: [batch, action_chunk, action_dim]; take the first chunk
        a = np.asarray(actions)[0, 0].astype(np.float32)  # shape (D,)

        # ---- Publish as flat Float32MultiArray ----
        from std_msgs.msg import Float32MultiArray
        self.pub_action.publish(Float32MultiArray(data=a.ravel().tolist()))
        self._publish_status("action_ready")

    def _publish_status(self, state: str):
        s = String()
        s.data = state
        self.status_pub.publish(s)


def main():
    rclpy.init()

    # Compose ingest + policy in the same process so policy can call ingest.get_latest_obs()
    ingest = CrossFormerIngest()
    policy = CrossFormerPolicy(ingest)

    executor = MultiThreadedExecutor()
    executor.add_node(ingest)
    executor.add_node(policy)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        try: executor.shutdown()
        except: pass
        for n in (policy, ingest):
            try: n.destroy_node()
            except: pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except: pass



if __name__ == "__main__":
    main()
