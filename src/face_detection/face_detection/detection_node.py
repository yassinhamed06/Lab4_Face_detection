import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from vision_interfaces.msg import BBox, BBoxArray
import cv2
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation


class DetectionNode(Node):

    def __init__(self):
        super().__init__('detection_node')

        cv2.setNumThreads(1)

        self.bridge = CvBridge()

        self.facemark = cv2.face.createFacemarkLBF()
        self.declare_parameter('model_path', 'models/lbfmodel.yaml')
        model_path = self.get_parameter('model_path').value
        self.facemark.loadModel(str(Path(model_path).resolve()))

        self.model_points = np.array([
            (0.0, 0.0, 0.0),
            (0.0, 63.6, -12.5),
            (-43.3, -32.7, -26.0),
            (43.3, -32.7, -26.0),
            (-28.9, 28.9, -24.1),
            (28.9, 28.9, -24.1)
        ], dtype=np.float64) / 1000.0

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

        height, width = frame.shape[:2]

        camera_matrix = np.array([
            [width, 0, width / 2],
            [0, width, height / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        distortion = np.zeros((4, 1))

        landmarks = None

        if len(faces) > 0:
            try:
                success, points = self.facemark.fit(gray, faces)
                if success:
                    landmarks = points
            except cv2.error as e:
                print(e, flush=True)

        for i, (x, y, w, h) in enumerate(faces):
            box = BBox()

            box.x = float(x)
            box.y = float(y)
            box.w = float(w)
            box.h = float(h)

            box.pose_valid = False

            if landmarks is not None:
                points = landmarks[i].reshape(-1, 2)

                image_points = points[
                    [30, 8, 36, 45, 48, 54]
                ].astype(np.float64)

                success, rvec, tvec = cv2.solvePnP(
                    self.model_points,
                    image_points,
                    camera_matrix,
                    distortion,
                    flags=cv2.SOLVEPNP_SQPNP
                )

                if success and tvec[2, 0] > 0:
                    matrix, _ = cv2.Rodrigues(rvec)
                    q = Rotation.from_matrix(matrix).as_quat()

                    box.pose.position.x = float(tvec[0, 0])
                    box.pose.position.y = float(tvec[1, 0])
                    box.pose.position.z = float(tvec[2, 0])

                    box.pose.orientation.x = float(q[0])
                    box.pose.orientation.y = float(q[1])
                    box.pose.orientation.z = float(q[2])
                    box.pose.orientation.w = float(q[3])

                    box.pose_valid = True

                    cv2.drawFrameAxes(
                        frame, camera_matrix, distortion,
                        rvec, tvec, 0.05
                    )

                    cv2.putText(
                        frame,
                        f'Z: {tvec[2, 0]:.2f} m',
                        (x, max(15, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 255, 255), 1
                    )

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
