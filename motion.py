import cv2

class MotionDetector:
    def __init__(self):
        self.prev_frame = None

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_frame is None:
            self.prev_frame = gray
            return False

        diff = cv2.absdiff(self.prev_frame, gray)
        self.prev_frame = gray

        if diff.sum() > 1000000:
            return True

        return False