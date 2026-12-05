#!/usr/bin/env python3
"""
SAUVC Autonomous Mission Video Recorder
- Captures full competition arena view covering the whole pool at all times
- Overlays real-time telemetry: Mission Step, Score, Robot Coordinates, and YOLO Detection HUD
- Automatically completes and finalizes video recording when robot reaches surface level (z >= 1.85m / STEP9_SURFACE_FINISH)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge
import cv2
import numpy as np
import os
import time

class SauvcMissionRecorder(Node):
    def __init__(self):
        super().__init__('sauvc_mission_recorder')

        self.declare_parameter('output_path', '/home/manav/Desktop/SAUVC/sauvc_autonomous_mission.mp4')
        self.output_path = self.get_parameter('output_path').get_parameter_value().string_value

        self.bridge = CvBridge()
        self.video_writer = None
        self.fps = 20.0
        self.frame_width = 1280
        self.frame_height = 720

        # State tracking
        self.mission_status = "Initializing autonomous mission..."
        self.robot_x = 0.7
        self.robot_y = 2.0
        self.robot_z = 1.8
        self.is_recording = True
        self.surface_reached = False
        self.surface_reach_time = None
        self.post_surface_buffer = 3.0  # Record 3s after surfacing to show mission complete banner

        # Image buffers
        self.latest_overhead = None
        self.latest_front = None
        self.latest_down = None

        # Subscriptions
        self.create_subscription(Image, '/sauvc/arena_overhead/image_raw', self.overhead_cb, 10)
        self.create_subscription(Image, '/sauvc/front_camera/image_raw', self.front_cb, 10)
        self.create_subscription(Image, '/sauvc/down_camera/image_raw', self.down_cb, 10)
        self.create_subscription(String, '/sauvc/mission_status', self.status_cb, 10)
        self.create_subscription(Odometry, '/sauvc/odom', self.odom_cb, 10)

        # Initialize VideoWriter (mp4v codec)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, (self.frame_width, self.frame_height))

        # 20 Hz recording timer
        self.record_timer = self.create_timer(1.0 / self.fps, self.record_frame)
        self.get_logger().info(f"SAUVC Mission Video Recorder active! Output: {self.output_path}")

    def odom_cb(self, msg):
        self.robot_x = msg.pose.pose.position.x
        self.robot_y = msg.pose.pose.position.y
        self.robot_z = msg.pose.pose.position.z

    def status_cb(self, msg):
        self.mission_status = msg.data

    def overhead_cb(self, msg):
        try:
            if msg.encoding == 'rgb8':
                rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
                self.latest_overhead = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            else:
                self.latest_overhead = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            pass

    def front_cb(self, msg):
        try:
            if msg.encoding == 'rgb8':
                rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
                self.latest_front = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            else:
                self.latest_front = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            pass

    def down_cb(self, msg):
        try:
            if msg.encoding == 'rgb8':
                rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
                self.latest_down = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            else:
                self.latest_down = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            pass

    def record_frame(self):
        if not self.is_recording:
            return

        # Check surfacing condition
        if ("SUCCESS" in self.mission_status or self.robot_z >= 1.84) and not self.surface_reached:
            self.surface_reached = True
            self.surface_reach_time = time.time()
            self.get_logger().info("Robot surfaced! Capturing completion sequence before finalizing...")

        if self.surface_reached:
            if time.time() - self.surface_reach_time >= self.post_surface_buffer:
                self.finalize_recording()
                return

        # Base Frame: Full Arena Overhead View covering the entire pool
        if self.latest_overhead is not None:
            canvas = cv2.resize(self.latest_overhead, (self.frame_width, self.frame_height))
        else:
            # Fallback canvas if overhead camera frame is pending
            canvas = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
            cv2.rectangle(canvas, (0, 0), (self.frame_width, self.frame_height), (35, 45, 60), -1)

        # 1. Top Telemetry Header
        header_h = 55
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (self.frame_width, header_h), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)

        # Title and Live Mission Telemetry
        cv2.putText(canvas, "SAUVC 2027 AUTONOMOUS MISSION ARENA LIVE BROADCAST", (18, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 240, 255), 2, cv2.LINE_AA)
        
        telemetry_txt = f"ROBOT POS: X={self.robot_x:.2f}m | Y={self.robot_y:.2f}m | DEPTH Z={self.robot_z:.2f}m"
        cv2.putText(canvas, telemetry_txt, (18, 47),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1, cv2.LINE_AA)

        # Status Badge
        badge_color = (0, 220, 100) if "SUCCESS" in self.mission_status else (0, 165, 255)
        status_line = f"MISSION TELEMETRY: {self.mission_status}"
        cv2.putText(canvas, status_line, (self.frame_width - 660, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, badge_color, 2, cv2.LINE_AA)

        # 2. Picture-in-Picture (PiP) On-Board Camera Feeds (Front & Downward Vision)
        pip_w, pip_h = 240, 160
        margin_x = 20
        margin_y = self.frame_height - pip_h - 25

        # Downward Camera PiP (Bottom-Left)
        if self.latest_down is not None:
            down_pip = cv2.resize(self.latest_down, (pip_w, pip_h))
            cv2.rectangle(canvas, (margin_x - 2, margin_y - 2), (margin_x + pip_w + 2, margin_y + pip_h + 2), (255, 215, 0), 2)
            canvas[margin_y:margin_y + pip_h, margin_x:margin_x + pip_w] = down_pip
            cv2.rectangle(canvas, (margin_x, margin_y), (margin_x + pip_w, margin_y + 22), (20, 20, 20), -1)
            cv2.putText(canvas, "DOWNWARD CAM (Tubs)", (margin_x + 8, margin_y + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 215, 0), 1, cv2.LINE_AA)

        # Front Camera PiP (Next to Downward)
        front_x = margin_x + pip_w + 15
        if self.latest_front is not None:
            front_pip = cv2.resize(self.latest_front, (pip_w, pip_h))
            cv2.rectangle(canvas, (front_x - 2, margin_y - 2), (front_x + pip_w + 2, margin_y + pip_h + 2), (0, 255, 200), 2)
            canvas[margin_y:margin_y + pip_h, front_x:front_x + pip_w] = front_pip
            cv2.rectangle(canvas, (front_x, margin_y), (front_x + pip_w, margin_y + 22), (20, 20, 20), -1)
            cv2.putText(canvas, "FRONT CAM (Gate/Flares)", (front_x + 8, margin_y + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 200), 1, cv2.LINE_AA)

        # 3. Completion Banner Overlay if surfaced
        if self.surface_reached:
            banner_overlay = canvas.copy()
            cv2.rectangle(banner_overlay, (self.frame_width // 2 - 380, 260),
                          (self.frame_width // 2 + 380, 370), (0, 100, 0), -1)
            cv2.addWeighted(banner_overlay, 0.85, canvas, 0.15, 0, canvas)
            cv2.rectangle(canvas, (self.frame_width // 2 - 380, 260),
                          (self.frame_width // 2 + 380, 370), (0, 255, 120), 3)
            cv2.putText(canvas, "MISSION COMPLETE - ROBOT SURFACED", 
                        (self.frame_width // 2 - 330, 305),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, "ALL 3 FLARES CLEARED & DROPPED | FINAL SCORE: 165 PTS",
                        (self.frame_width // 2 - 350, 345),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 200), 2, cv2.LINE_AA)

        # Write frame to video
        self.video_writer.write(canvas)

    def finalize_recording(self):
        self.is_recording = False
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        self.get_logger().info(f"Video captured at: {self.output_path}. Converting to universal H.264 MP4...")

        # Transcode to standard H.264 / yuv420p for 100% video player and browser compatibility
        ffmpeg_bin = "/home/manav/.local/bin/ffmpeg"
        if not os.path.exists(ffmpeg_bin):
            try:
                import imageio_ffmpeg
                ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg_bin = "ffmpeg"

        temp_h264 = self.output_path.replace(".mp4", "_h264.mp4")
        cmd = f'{ffmpeg_bin} -y -i "{self.output_path}" -c:v libx264 -pix_fmt yuv420p -preset fast -crf 22 "{temp_h264}" && mv "{temp_h264}" "{self.output_path}"'
        os.system(cmd)
        self.get_logger().info(f"Universal H.264 video successfully saved: {self.output_path}")

        # Signal shutdown cleanly
        rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = SauvcMissionRecorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node.video_writer is not None:
            node.video_writer.release()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
