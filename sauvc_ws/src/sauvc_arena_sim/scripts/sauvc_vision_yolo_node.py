#!/usr/bin/env python3
"""
SAUVC 2027 YOLOv8 Vision Detection & Live HUD Display Node
- Subscribes to front and downward underwater cameras
- Detects Gate, Flares, Tubs, and Golf balls with trained YOLOv8 model
- Displays a dedicated live pop-up window: "SAUVC Autonomous Camera Vision (YOLOv8 Detection)"
- Publishes detections to /sauvc/vision/detections for the mission controller
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import numpy as np
import json
import os
from ultralytics import YOLO

class SauvcVisionYoloNode(Node):
    def __init__(self):
        super().__init__('sauvc_vision_yolo_node')

        # Model weight selection
        default_weights = "/home/manav/Desktop/SAUVC/sauvc_model_package/best.pt"
        if not os.path.exists(default_weights):
            default_weights = "/home/manav/Desktop/SAUVC/runs/train/sauvc2027-4/weights/best.pt"

        self.declare_parameter('model_path', default_weights)
        self.declare_parameter('confidence_threshold', 0.35)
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

        # Store latest processed views for side-by-side HUD display
        self.front_view_annotated = np.zeros((240, 320, 3), dtype=np.uint8)
        self.down_view_annotated = np.zeros((240, 320, 3), dtype=np.uint8)

        # Subscriptions
        self.front_sub = self.create_subscription(
            Image, '/sauvc/front_camera/image_raw', self.front_callback, 10)
        self.down_sub = self.create_subscription(
            Image, '/sauvc/down_camera/image_raw', self.down_callback, 10)

        # GUI render timer (runs at 25 Hz)
        if self.show_window:
            self.display_timer = self.create_wall_timer(0.04, self.render_window)

        self.get_logger().info("SAUVC YOLOv8 Vision & Live Display Node Running!")

    def process_image(self, msg, camera_name):
        try:
            # Camera feed in ROS is rgb8 or bgr8
            if msg.encoding == 'rgb8':
                rgb_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
                bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
            else:
                bgr_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Image conversion error: {e}")
            return None, []

        h, w, _ = bgr_img.shape
        results = self.model.predict(source=bgr_img, conf=self.conf_thresh, verbose=False)
        result = results[0]

        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            cls_name = self.model.names[cls_id]
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()

            x1, y1, x2, y2 = xyxy
            cx = ((x1 + x2) / 2.0 - (w / 2.0)) / (w / 2.0)
            cy = ((y1 + y2) / 2.0 - (h / 2.0)) / (h / 2.0)
            area = float((x2 - x1) * (y2 - y1)) / float(w * h)

            detections.append({
                "camera": camera_name,
                "class": cls_name,
                "confidence": round(conf, 3),
                "center_x": round(float(cx), 3),
                "center_y": round(float(cy), 3),
                "area": round(float(area), 4),
                "bbox": [int(x1), int(y1), int(x2), int(y2)]
            })

        # Generate annotated plot
        annotated = result.plot()

        # Publish detection payload
        detection_msg = String()
        detection_msg.data = json.dumps({
            "camera": camera_name,
            "timestamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            "detections": detections
        })
        self.detection_pub.publish(detection_msg)

        return annotated, detections

    def front_callback(self, msg):
        annotated, _ = self.process_image(msg, "front_camera")
        if annotated is not None:
            self.front_view_annotated = annotated

    def down_callback(self, msg):
        annotated, _ = self.process_image(msg, "down_camera")
        if annotated is not None:
            self.down_view_annotated = annotated

    def render_window(self):
        # Create dual-camera HUD canvas: Front Camera on left, Downward Camera on right
        h, w = 240, 320
        canvas = np.zeros((h + 50, w * 2, 3), dtype=np.uint8)

        # Place frames
        f_frame = cv2.resize(self.front_view_annotated, (w, h))
        d_frame = cv2.resize(self.down_view_annotated, (w, h))

        canvas[40:40+h, 0:w] = f_frame
        canvas[40:40+h, w:w*2] = d_frame

        # Header Titles and Badges
        cv2.rectangle(canvas, (0, 0), (w * 2, 40), (28, 28, 28), -1)
        cv2.putText(canvas, "FRONT CAMERA (Gate, Flares)", (15, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 2, cv2.LINE_AA)
        cv2.putText(canvas, "DOWNWARD CAMERA (Target Drums)", (w + 15, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 215, 0), 2, cv2.LINE_AA)

        # Footer Status bar
        cv2.rectangle(canvas, (0, h + 40), (w * 2, h + 50), (20, 20, 20), -1)
        cv2.putText(canvas, "YOLOv8 Real-Time Autonomous Vision Feed | Confidence: 35%", 
                    (15, h + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)

        # Display window
        cv2.imshow("SAUVC Autonomous Camera Vision (YOLOv8 Detection)", canvas)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = SauvcVisionYoloNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
