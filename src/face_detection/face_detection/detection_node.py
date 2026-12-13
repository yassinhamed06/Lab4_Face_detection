import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from vision_interfaces.msg import BBox, BBoxArray
import cv2


class DetectionNode(Node):

    def __init__(self):
        super().__init__('detection_node')

        cv2.setNumThreads(1)

        self.bridge = CvBridge()

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT
        )

        self.face_cascade = cv2.CascadeClassifier(
            '/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml'
        )

        if self.face_cascade.empty():
            raise RuntimeError('Cannot load face cascade')

        self.subscription = self.create_subscription(
            Image, '/image_raw', self.detect_faces, qos
        )

        self.image_publisher = self.create_publisher(
            Image, '/image_with_detection', qos
        )

        self.detection_publisher = self.create_publisher(
            BBoxArray, '/raw_detection', 1
        )

    def detect_faces(self, msg):
        frame = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding='bgr8'
        )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(30, 30)
        )

        detections = BBoxArray()

        for x, y, w, h in faces:
            box = BBox()

            box.x = float(x)
            box.y = float(y)
            box.w = float(w)
            box.h = float(h)

            detections.boxes.append(box)

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        output = self.bridge.cv2_to_imgmsg(
            frame, encoding='bgr8'
        )

        output.header = msg.header

        self.image_publisher.publish(output)
        self.detection_publisher.publish(detections)


def main(args=None):
    rclpy.init(args=args)
    node = None

    try:
        node = DetectionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
