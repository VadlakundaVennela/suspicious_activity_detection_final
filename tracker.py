class Tracker:
    def __init__(self):
        self.id_count = 0

    def update(self, detections):
        objects = []
        for box in detections:
            x1, y1, x2, y2 = box
            objects.append([x1, y1, x2, y2, self.id_count])
            self.id_count += 1
        return objects