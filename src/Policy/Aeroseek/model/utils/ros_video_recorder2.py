#!/usr/bin/env python3
import rospy
from subprocess import Popen, PIPE
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import numpy as np


class RosVideoRecorder:
    def __init__(self, topic, output, fps=15, stream=False) -> None:
        self.bridge = CvBridge()
        self.image_sub = rospy.Subscriber(topic, Image, self.callback_image, queue_size=1)
        self.stream = stream
        self.p = None
        self.fps = int(fps)
        self.output = output
        self.encoding = None
        self.frame_size = None

    def callback_image(self, data: Image):
        # 自动检测图像编码
        if self.encoding is None:
            enc = data.encoding.lower()
            if enc in ["mono8", "bgr8", "16uc1"]:
                self.encoding = enc
                rospy.loginfo(f"Detected {enc} encoding")
            else:
                rospy.logwarn(f"Unsupported encoding {data.encoding}, fallback to bgr8")
                self.encoding = "bgr8"

        # 转换图像
        if self.encoding == "16uc1":
            cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding="passthrough")  # uint16
            # 压缩成8位（这里直接右移8位，也可以归一化到0~255）
            cv_image = (cv_image >> 8).astype(np.uint8)
            h, w = cv_image.shape
            pix_fmt = "gray"
        elif self.encoding == "mono8":
            cv_image = self.bridge.imgmsg_to_cv2(data, "mono8")
            h, w = cv_image.shape
            pix_fmt = "gray"
        else:  # bgr8
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
            h, w, _ = cv_image.shape
            pix_fmt = "bgr24"

        # 初始化 ffmpeg
        if self.p is None:
            command = [
                "/usr/bin/ffmpeg",
                "-y",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-s", f"{w}x{h}",
                "-pix_fmt", pix_fmt,
                "-r", f"{self.fps}",
                "-i", "-",
                "-s", f"{w//2*2}x{h//2*2}",
                "-an",
                "-loglevel", "error",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
            ]
            self.p = Popen(command + [self.output], stdin=PIPE)
            rospy.loginfo(f"FFmpeg started, recording {w}x{h}@{self.fps} to {self.output}")

        # 写入帧
        self.p.stdin.write(cv_image.tobytes())

    def close(self):
        self.image_sub.unregister()
        if self.p is not None:
            try:
                self.p.stdin.close()
                self.p.wait()
            except Exception:
                pass
            rospy.loginfo(f"Video saved to {self.output}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("topic")
    parser.add_argument("output")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--stream", default=False, action="store_true")
    args = parser.parse_args()

    rospy.init_node("recorder", anonymous=True)
    r = RosVideoRecorder(args.topic, args.output, fps=args.fps, stream=args.stream)

    try:
        rospy.spin()
    except KeyboardInterrupt:
        pass
    finally:
        r.close()

# python src/Policy/Aeroseek/model/utils/ros_video_recorder2.py /camera/infra1/image_rect_raw out.mp4 --fps 30