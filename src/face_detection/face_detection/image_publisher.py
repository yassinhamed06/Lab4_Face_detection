import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2


class ImagePublisher(Node):

    def __init__(self):
        super().__init__('image_publisher')

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT
        )

        self.publisher = self.create_publisher(
            Image, '/image_raw', qos
        )

        self.bridge = CvBridge()
        self.cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError('Webcam unavailable')

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.timer = self.create_timer(
            0.1, self.publish_frame
        )

    def publish_frame(self):
        ret, frame = self.cap.read()

        if ret:
            frame = cv2.resize(
                frame, (320, 240),
                interpolation=cv2.INTER_AREA
            )

            msg = self.bridge.cv2_to_imgmsg(
                frame, encoding='bgr8'
            )

            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'camera'

            self.publisher.publish(msg)

    def destroy_node(self):
        self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None

    try:
        node = ImagePublisher()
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
