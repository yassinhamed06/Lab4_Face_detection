Lab 4 - Face Detection using ROS 2

About the project

In this lab, we used ROS 2 and OpenCV to detect faces in real time using a laptop webcam. When a face is detected, a green box appears around it, and its coordinates are published to a separate ROS 2 topic.

Requirements

* Ubuntu 22.04
* ROS 2 Humble
* Python 3
* OpenCV
* cv_bridge
* rqt_image_view
* Webcam

Install the required dependencies:

sudo apt install python3-opencv opencv-data ros-humble-cv-bridge ros-humble-rqt-image-view python3-colcon-common-extensions

How it works

The project consists of two packages:

* face_detection: Contains the image publisher and face detection nodes.
* vision_interfaces: Contains the custom bounding box messages.

The first node captures images from the webcam. The second node receives these images, detects faces using OpenCV Haar Cascade, and publishes the processed images along with the bounding box coordinates.

Building the project

Open a terminal in the project folder and run:

source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash

Running the project

Open four terminals inside the project folder and run the following in each terminal:

source /opt/ros/humble/setup.bash
source install/setup.bash

Terminal 1: Start the webcam.

ros2 run face_detection image_publisher

Terminal 2: Start face detection.

ros2 run face_detection detection_node

Terminal 3: View the camera output.

ros2 run rqt_image_view rqt_image_view

Select /image_with_detection from the topic menu.

Terminal 4: Display the detected face coordinates.

ros2 topic echo /raw_detection

Topics used

Topic	Description
/image_raw	Original webcam images
/image_with_detection	Images with green bounding boxes
/raw_detection	Detected face coordinates

Each bounding box contains four values: x, y, w and h, representing its position, width and height in pixels.

Results

At first, the camera output had noticeable lag. We reduced the image resolution to 320 × 240, adjusted the publishing rate and changed the image QoS settings.

After these changes, the system was running at a stable rate of around 10 FPS, and the face detection became much smoother.

Bonus - 3D Pose Estimation

After getting face detection to work, we added a feature to estimate the position and orientation of the face in 3D.

We used facial landmarks and OpenCV’s solvePnP function to estimate how far the face is from the camera and how the head is rotated.

The three colored axes show the head orientation, while the distance is displayed above the green box.

The position and orientation are also published through the /raw_detection topic.

To install the additional dependencies:

sudo apt install python3-numpy python3-scipy

The landmark model is included in the models folder. Make sure to run the detection node from the repository root.

Since we used a regular laptop webcam without calibration, the distance is an approximate value.
