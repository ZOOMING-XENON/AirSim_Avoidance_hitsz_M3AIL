#!/usr/bin/env python3
import rospy
from subprocess import Popen, PIPE
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class RosVideoRecorder:
    def __init__(self, topic, output, fps=15, stream=False) -> None:
        self.bridge = CvBridge()
        self.image_sub = rospy.Subscriber(topic, Image, self.callback_image, queue_size=1)
        self.stream = stream
        self.p = None
        self.fps = int(fps)
        self.output = output
        self.encoding = None  # "mono8" or "bgr8"
        self.frame_size = None

    def callback_image(self, data: Image):
        # 自动检测图像编码
        if self.encoding is None:
            if data.encoding.lower() == "mono8":
                self.encoding = "mono8"
                rospy.loginfo("Detected mono8 encoding")
            else:
                self.encoding = "bgr8"
                rospy.loginfo("Detected bgr8 encoding")

        # 转换图像
        cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding=self.encoding)

        if self.encoding == "mono8":
            h, w = cv_image.shape
        else:  # bgr8
            h, w, _ = cv_image.shape

        # 初始化 ffmpeg
        if self.p is None:
            if self.encoding == "mono8":
                pix_fmt = "gray"
            else:  # bgr8
                pix_fmt = "bgr24"

            command = [
                "/usr/bin/ffmpeg",
                "-y",  # 覆盖文件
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
                "-pix_fmt", "yuv420p",  # 兼容性最好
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

# python src/Policy/Aeroseek/model/utils/ros_video_recorder.py /camera/infra1/image_rect_raw out.mp4 --fps 30
# python src/Policy/Aeroseek/model/utils/ros_video_recorder.py /camera/infra1/image_rect_raw out.mp4 --fps 30