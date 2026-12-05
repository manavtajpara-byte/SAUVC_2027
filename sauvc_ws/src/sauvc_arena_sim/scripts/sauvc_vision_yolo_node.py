#!/usr/bin/env python3
"""
SAUVC 2027 YOLOv8 Vision Detection & Live HUD Display Node
- Subscribes to front and downward underwater cameras
- Runs genuine YOLOv8 inference with trained best.pt model (no fake/projected overlays)
- Displays a dedicated live pop-up window: "SAUVC Autonomous Camera Vision (YOLOv8 Detection)"
- Publishes real detections to /sauvc/vision/detections and /sauvc/vision/annotated_image
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import numpy as np
import json
import os
from ultralytics import YOLO

CLASS_COLORS = {
    'blue_tub': (255, 130, 20),
    'flare': (0, 140, 255),
    'gate': (50, 220, 50),
    'golf': (0, 235, 255),
    'pole': (200, 80, 255),
    'red_tub': (40, 40, 240),
    'tubs': (255, 215, 0),
}


class SauvcVisionYoloNode(Node):
    def __init__(self):
        super().__init__('sauvc_vision_yolo_node')

        default_weights = "/home/manav/Desktop/SAUVC/sauvc_model_package/best.pt"
        if not os.path.exists(default_weights):
            default_weights = "/home/manav/Desktop/SAUVC/runs/train/sauvc2027-4/weights/best.pt"

        self.declare_parameter('model_path', default_weights)
        self.declare_parameter('confidence_threshold', 0.25)
        self.declare_parameter('show_window', True)

        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.conf_thresh = self.get_parameter('confidence_threshold').get_parameter_value().double_value
        self.show_window = self.get_parameter('show_window').get_parameter_value().bool_value

        self.get_logger().info(f"Loading SAUVC YOLOv8 model from: {model_path}")
        self.model = YOLO(model_path)
        self.bridge = CvBridge()

        # Publishers
        self.detection_pub = self.create_publisher(String, '/sauvc/vision/detections', 10)
        self.annotated_pub = self.create_publisher(Image, '/sauvc/vision/annotated_image', 10)

        # Latest raw frames (decoupled from inference rate to prevent queue lag)
        self.latest_front_bgr = None
        self.latest_down_bgr = None
        self.front_view_annotated = np.zeros((240, 320, 3), dtype=np.uint8)
        self.down_view_annotated = np.zeros((240, 320, 3), dtype=np.uint8)
        self.last_front_count = 0
        self.last_down_count = 0

        # Subscriptions
        self.front_sub = self.create_subscription(
            Image, '/sauvc/front_camera/image_raw', self.front_callback, qos_profile_sensor_data)
        self.down_sub = self.create_subscription(
            Image, '/sauvc/down_camera/image_raw', self.down_callback, qos_profile_sensor_data)

        # Inference & GUI render timer (~12.5 Hz, prevents CPU backlog on 30 Hz cameras)
        self.process_timer = self.create_timer(0.08, self.process_and_render)

        self.get_logger().info("SAUVC YOLOv8 Vision & Live Display Node Running (Pure Model Inference)!")

    def img_to_bgr(self, msg):
        if msg.encoding == 'rgb8':
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def front_callback(self, msg):
        try:
            self.latest_front_bgr = self.img_to_bgr(msg)
        except Exception:
            pass

    def down_callback(self, msg):
        try:
            self.latest_down_bgr = self.img_to_bgr(msg)
        except Exception:
            pass

    def draw_detection(self, img, label, conf, x1, y1, x2, y2, color):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {int(conf * 100)}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, max(th + 6, y1)), color, -1)
        cv2.putText(img, text, (x1 + 3, max(th, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    def run_yolo_on_frame(self, bgr, cam_name):
        annotated = bgr.copy()
        dets = []
        results = self.model.predict(source=bgr, conf=self.conf_thresh, imgsz=640, verbose=False)
        for box in results[0].boxes:
            cid = int(box.cls[0])
            cname = self.model.names[cid]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            color = CLASS_COLORS.get(cname, (0, 200, 255))
            self.draw_detection(annotated, cname, conf, x1, y1, x2, y2, color)
            dets.append({
                "camera": cam_name,
                "class": cname,
                "confidence": round(conf, 3),
                "bbox": [int(x1), int(y1), int(x2), int(y2)]
            })
        return annotated, dets

    def process_and_render(self):
        all_detections = []

        if self.latest_front_bgr is not None:
            f_ann, f_dets = self.run_yolo_on_frame(self.latest_front_bgr, "front")
            self.front_view_annotated = f_ann
            self.last_front_count = len(f_dets)
            all_detections.extend(f_dets)

        if self.latest_down_bgr is not None:
            d_ann, d_dets = self.run_yolo_on_frame(self.latest_down_bgr, "down")
            self.down_view_annotated = d_ann
            self.last_down_count = len(d_dets)
            all_detections.extend(d_dets)

        # Publish real detections JSON
        det_msg = String()
        det_msg.data = json.dumps(all_detections)
        self.detection_pub.publish(det_msg)

        # Build HUD canvas
        h, w = 360, 480
        canvas = np.zeros((h + 62, w * 2, 3), dtype=np.uint8)

        f_frame = cv2.resize(self.front_view_annotated, (w, h))
        d_frame = cv2.resize(self.down_view_annotated, (w, h))

        canvas[40:40 + h, 0:w] = f_frame
        canvas[40:40 + h, w:w * 2] = d_frame

        # Header Titles
        cv2.rectangle(canvas, (0, 0), (w * 2, 40), (28, 28, 28), -1)
        cv2.putText(canvas, f"FRONT CAMERA (YOLO Detections: {self.last_front_count})", (15, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 200), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"DOWNWARD CAMERA (YOLO Detections: {self.last_down_count})", (w + 15, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 215, 0), 2, cv2.LINE_AA)

        # Footer Status bar
        cv2.rectangle(canvas, (0, h + 40), (w * 2, h + 62), (20, 20, 20), -1)
        cv2.putText(canvas, f"YOLOv8 Active Model Inference | Total Objects Detected: {len(all_detections)}",
                    (15, h + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 220, 200), 1, cv2.LINE_AA)

        try:
            self.annotated_pub.publish(self.bridge.cv2_to_imgmsg(canvas, encoding='bgr8'))
        except Exception:
            pass

        if self.show_window:
            cv2.imshow("SAUVC Autonomous Camera Vision (YOLOv8 Detection)", canvas)
            cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = SauvcVisionYoloNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
