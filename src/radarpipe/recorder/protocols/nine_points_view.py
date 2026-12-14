"""The 3 x 3 picture of the radar positions of Protocol B1 (Qt; painted only, nothing to click)."""
from __future__ import annotations

from PyQt5 import QtCore, QtGui, QtWidgets

from radarpipe.recorder.protocols import nine_points


def caption(t: dict, point: str) -> str:
    """'P5 · X = 50.0 cm · Y = 0 cm (centre)': where the radar stands for a position."""
    x, y = nine_points.POINTS[point]
    side = t["b1_sides"][0 if y < 0 else 2 if y > 0 else 1]
    return t["b1_point"].format(point=point, x=f"{x:.1f}", y="0" if y == 0 else f"{y:+g}".replace("-", "−"), side=side)


class PointGrid(QtWidgets.QWidget):
    """Protocol B1: the 3 x 3 radar positions seen from above, the radar at the top and the person below,
    as on the floor marks (rows X = 47.5 / 50 / 52.5 cm, columns Y = -5 / 0 / +5 cm). Red: the position of
    the radar step that comes now; grey: recorded; white: still to record. Painted only, nothing to click."""
    BACK, GUIDE, NOW, DONE, TODO = "#17232c", "#3b4b57", "#e5484d", "#7c8790", "#f4f4f2"

    def __init__(self, t: dict, width: int, height: int):
        super().__init__()
        self.t, self.now, self.done = t, "", set()
        self.setFixedSize(width, height)

    def show_points(self, now: str, done: set) -> None:
        if (now, done) != (self.now, self.done):
            self.now, self.done = now, set(done)
            self.update()

    def paintEvent(self, _event) -> None:
        t, w, h = self.t, self.width(), self.height()
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        font = p.font()

        def write(x, y, width, height, words, size, colour, bold=False, align=QtCore.Qt.AlignCenter):
            font.setPixelSize(max(9, int(size)))
            font.setBold(bold)
            p.setFont(font)
            p.setPen(QtGui.QColor(colour))
            p.drawText(QtCore.QRectF(x, y, width, height), int(align), words)

        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(self.BACK))
        p.drawRoundedRect(QtCore.QRectF(0, 0, w, h), 10, 10)
        write(0, 0.03 * h, w, 0.1 * h, caption(t, self.now) if self.now else t["b1_last"], 0.052 * h,
              self.NOW if self.now else "white", True)
        left, right, top, bottom = 0.2 * w, 0.96 * w, 0.33 * h, 0.87 * h
        cw, rh = (right - left) / 3, (bottom - top) / 3
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor("#2c3a45"))
        p.drawRoundedRect(QtCore.QRectF(left + 1.1 * cw, 0.15 * h, 0.8 * cw, 0.08 * h), 4, 4)
        write(left + 1.1 * cw, 0.15 * h, 0.8 * cw, 0.08 * h, t["b1_radar"], 0.04 * h, "white", True)
        for i, side in enumerate(t["b1_sides"]):
            write(left + i * cw, 0.25 * h, cw, 0.07 * h, f"{side} {('−5', '0', '+5')[i]}", 0.04 * h, "#aab4bc")
        guide = QtGui.QPen(QtGui.QColor(self.GUIDE), 1.2, QtCore.Qt.DashLine)
        p.setPen(guide)
        for k in range(3):
            p.drawLine(QtCore.QPointF(left + 0.5 * cw, top + (k + 0.5) * rh), QtCore.QPointF(left + 2.5 * cw, top + (k + 0.5) * rh))
            p.drawLine(QtCore.QPointF(left + (k + 0.5) * cw, top + 0.5 * rh), QtCore.QPointF(left + (k + 0.5) * cw, top + 2.5 * rh))
        radius = 0.3 * min(cw, rh)
        for number, (point, (x, y)) in enumerate(nine_points.POINTS.items()):
            row, column = divmod(number, 3)
            if column == 0:
                write(0, top + row * rh, left - 0.02 * w, rh, f"X = {x:.1f}", 0.042 * h, "#aab4bc",
                      align=QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            centre = QtCore.QPointF(left + (column + 0.5) * cw, top + (row + 0.5) * rh)
            fill = self.NOW if point == self.now else self.DONE if point in self.done else self.TODO
            if point == self.now:                            # a ring around the one to record: seen from across the room
                p.setPen(QtGui.QPen(QtGui.QColor(self.NOW), 3))
                p.setBrush(QtCore.Qt.NoBrush)
                p.drawEllipse(centre, radius * 1.35, radius * 1.35)
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(fill))
            p.drawEllipse(centre, radius, radius)
            write(centre.x() - radius, centre.y() - radius, 2 * radius, 2 * radius, point[1:], radius * 0.95,
                  self.BACK if fill == self.TODO else "white", True)
        write(0, 0.9 * h, w, 0.08 * h, t["b1_legend"], 0.036 * h, "#aab4bc")
        p.end()
