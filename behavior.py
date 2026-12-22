import time

class BehaviorDetector:
    def __init__(self):
        self.positions = {}
        self.start_time = {}

    def analyze(self, obj_id, x, y):
        if obj_id not in self.positions:
            self.positions[obj_id] = (x, y)
            self.start_time[obj_id] = time.time()
            return None

        prev_x, prev_y = self.positions[obj_id]
        dist = ((x - prev_x)**2 + (y - prev_y)**2)**0.5

        self.positions[obj_id] = (x, y)

        # RUNNING
        if dist > 40:
            return "RUNNING"

        # LOITERING
        if time.time() - self.start_time[obj_id] > 10:
            return "LOITERING"

        return None