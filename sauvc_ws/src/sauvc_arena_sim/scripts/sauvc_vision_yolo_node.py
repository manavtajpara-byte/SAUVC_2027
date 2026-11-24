#!/usr/bin/env python3
"""
SAUVC 2027 YOLOv8 Vision Detection Node
Subscribes to:
  - /sauvc/front_camera/image_raw (Front underwater camera for Gate, Flares, Obstacles)
  - /sauvc/down_camera/image_raw (Downward underwater camera for Tubs, Golf balls)

Publishes to:
  - /sauvc/vision/detections (String JSON with detected classes, confidences, and normalized bounding box centers)
  - /sauvc/vision/annotated_image (Annotated image for RViz / debug viewer)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import json
import os
from ultralytics import YOLO

class SauvcVisionYoloNode(Node):
    def __init__(self):
        super().__init__('sauvc_vision_yolo_node')

        # Declare model path parameter with fallback to trained weights
        default_weights = "/home/manav/Desktop/SAUVC/sauvc_model_package/best.pt"
        if not os.path.exists(default_weights):
            default_weights = "/home/manav/Desktop/SAUVC/runs/train/sauvc2027-4/weights/best.pt"

        self.declare_parameter('model_path', default_weights)
        self.declare_parameter('confidence_threshold', 0.40)
        self.declare_parameter('enable_debug_image', True)

        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.conf_thresh = self.get_parameter('confidence_threshold').get_parameter_value().double_value
        self.publish_debug_img = self.get_parameter('enable_debug_image').get_parameter_value().bool_value

        self.get_logger().info(f"Loading SAUVC YOLOv8 model from: {model_path}")
        self.model = YOLO(model_path)
        self.bridge = CvBridge()

        # Detection Publisher
        self.detection_pub = self.create_publisher(String, '/sauvc/vision/detections', 10)
        if self.publish_debug_img:
            self.debug_img_pub = self.create_publisher(Image, '/sauvc/vision/annotated_image', 10)

        # Camera subscribers (Front camera and Downward camera)
        self.front_cam_sub = self.create_subscription(
            Image,
            '/sauvc/front_camera/image_raw',
            self.front_camera_callback,
            10
        )
        self.down_cam_sub = self.create_subscription(
            Image,
            '/sauvc/down_camera/image_raw',
            self.down_camera_callback,
            10
        )

        self.frame_count = 0
        self.get_logger().info("SAUVC YOLOv8 Autonomous Vision Node Ready & Running!")

    def process_frame(self, msg, camera_name):
        self.frame_count += 1
        # Process every 2nd frame to keep latency minimal (<15ms) on CPU/embedded
        if self.frame_count % 2 != 0:
            return

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"CvBridge conversion error: {e}")
            return

        h, w, _ = cv_image.shape

        # Run inference
        results = self.model.predict(source=cv_image, conf=self.conf_thresh, verbose=False)
        result = results[0]

        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            cls_name = self.model.names[cls_id]
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()

            x1, y1, x2, y2 = xyxy
            # Normalized centroid [-1.0, 1.0]
            cx = ((x1 + x2) / 2.0 - (w / 2.0)) / (w / 2.0)
            cy = ((y1 + y2) / 2.0 - (h / 2.0)) / (h / 2.0)
            area = float((x2 - x1) * (y2 - y1)) / float(w * h)

            detections.append({
                "camera": camera_name,
                "class": cls_name,
                "confidence": round(conf, 3),
                "center_x": round(float(cx), 3),
                "center_y": round(float(cy), 3),
                "area": round(float(area), 4)
            })

        # Publish detection payload
        detection_msg = String()
        detection_msg.data = json.dumps({
            "camera": camera_name,
            "timestamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            "detections": detections
        })
        self.detection_pub.publish(detection_msg)

        # Publish debug visualization
        if self.publish_debug_img and self.debug_img_pub.get_subscription_count() > 0:
            annotated_frame = result.plot()
            out_msg = self.bridge.cv2_to_imgmsg(annotated_frame, encoding='bgr8')
            out_msg.header = msg.header
            self.debug_img_pub.publish(out_msg)

    def front_camera_callback(self, msg):
        self.process_frame(msg, "front_camera")

    def down_camera_callback(self, msg):
        self.process_frame(msg, "down_camera")

def main(args=None):
    rclpy.init(args=args)
    node = SauvcVisionYoloNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
