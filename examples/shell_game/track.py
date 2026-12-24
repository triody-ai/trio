"""Identity from pixels alone. No access to the renderer, move list or future frames."""

import cv2
import numpy as np


class Tracker:
    def __init__(self, image):
        r, g, b = cv2.split(image)
        count, _, boxes, _ = cv2.connectedComponentsWithStats(((r > 130) & (g < 110) & (b < 115)).astype("uint8"))
        cups = sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, area in boxes[1:count] if area > 80)
        if not cups:
            raise ValueError("start on raised red cups")
        self.slots = np.array([x + w / 2 for x, _, w, _ in cups])
        self.xy = None
        x, y, w, h = cups[0]
        self.delta = (w // 2, round(0.24 * h))
        self.template = np.ascontiguousarray(r[y : y + round(0.50 * h), x : x + w])
        self.radius = round(0.71 * w)

    def seed(self, slot):
        self.xy = np.array([self.slots[slot - 1], self.delta[1]])

    def step(self, image):
        if self.xy is None:
            return None
        corr = cv2.matchTemplate(image[:, :, 0], self.template, cv2.TM_CCOEFF_NORMED)
        points = []
        for _ in self.slots:
            _, _, _, (x, y) = cv2.minMaxLoc(corr)
            points.append((x + self.delta[0], y + self.delta[1]))
            cv2.circle(corr, (x, y), self.radius, -2, -1)
        d = ((np.array(points) - self.xy) ** 2).sum(axis=1)
        self.xy = np.array(points[np.argmin(d)])
        return int(np.argmin(abs(self.slots - self.xy[0]))) + 1

    def overlay(self, image):
        from PIL import ImageDraw

        x, y = self.xy.tolist()
        r = round(self.radius * 0.58)
        out = image.copy()
        ImageDraw.Draw(out).ellipse((x - r, y - r, x + r, y + r), fill="#28ff72", outline="#044822", width=2)
        return out
