import json
import math
import os
import random

import cv2
import numpy as np
from shapely.geometry import Point
from shapely.geometry import Polygon


class ZyUtils:
    @staticmethod
    def format_rtsp(address, port, user, password, channel=1):
        """
        格式化rtsp地址
        :param address: 地址
        :param port: 端口
        :param user: 账号
        :param password: 密码
        :param channel: 通道号，默认为1
        :return:
        """
        return f"rtsp://{user}:{password}@{address}:{port}/h264/ch{channel}/main/av_stream"

    @staticmethod
    def load_json_config(file_path):
        if os.path.exists(file_path):
            file = open(file_path, 'r')
            jsonStr = file.read()
            file.close()
            obj = json.loads(jsonStr)
            return obj
        else:
            return None

    @staticmethod
    def get_angle(p1, p2, p3):

        d12 = math.sqrt((p2["x"] - p1["x"]) ** 2 + (p2["y"] - p1["y"]) ** 2)
        d23 = math.sqrt((p3["x"] - p2["x"]) ** 2 + (p3["y"] - p2["y"]) ** 2)
        d13 = math.sqrt((p3["x"] - p1["x"]) ** 2 + (p3["y"] - p1["y"]) ** 2)
        cos_angle = (d12 ** 2 + d23 ** 2 - d13 ** 2) / (2 * d12 * d23)
        return math.degrees(math.acos(cos_angle))

    @staticmethod
    def hex_to_bgr(hex_color):
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return b, g, r

    @staticmethod
    def random_bgr_color():
        r = random.randint(0, 255)
        g = random.randint(0, 255)
        b = random.randint(0, 255)
        return b, g, r

    @staticmethod
    def check_polygon_overlap(points_0, points_1):
        poly_0 = Polygon(points_0)
        poly_1 = Polygon(points_1)
        return poly_0.intersects(poly_1)

    @staticmethod
    def check_polygon_center_overlap(points_0, cx, cy):
        poly_0 = Polygon(points_0)
        return poly_0.contains(Point(cx, cy))

    @staticmethod
    def points_to_tuple(points):
        if points and len(points) > 0:
            tmp = []
            for point in points:
                tmp.append(tuple(point))
            return tmp
        return None

    @staticmethod
    def get_vertex_coordinates(cx, cy, w, h):
        # 右上角
        rt_x = int(cx - w / 2)
        rt_y = int(cy - h / 2)
        # 左上角
        lt_x = int(cx + w / 2)
        lt_y = int(cy - h / 2)
        # 右下角
        rb_x = int(cx - w / 2)
        rb_y = int(cy + h / 2)
        # 左下角
        lb_x = int(cx + w / 2)
        lb_y = int(cy + h / 2)
        return [[lt_x, lt_y], [rt_x, rt_y], [rb_x, rb_y], [lb_x, lb_y]]

    @staticmethod
    def check_object_is_in_area(points, obj):
        if points is None or len(points) == 0:
            return True
        if obj is None or len(obj) == 0:
            return False
        pt0 = ZyUtils.points_to_tuple(points)
        pt1 = ZyUtils.points_to_tuple(ZyUtils.get_vertex_coordinates(obj.get('x'), obj.get('y'), obj.get('w'), obj.get('h')))
        return ZyUtils.check_polygon_overlap(pt0, pt1)

    @staticmethod
    def check_object_center_is_in_area(points, obj):
        if points is None or len(points) == 0:
            return True
        if obj is None or len(obj) == 0:
            return False
        pt0 = ZyUtils.points_to_tuple(points)
        return ZyUtils.check_polygon_center_overlap(pt0, obj.get('x'), obj.get('y'))

    @staticmethod
    def search(sets, express):
        if sets and len(sets) > 0:
            tmp = []
            for obj in sets:
                if express(obj):
                    tmp.append(obj)
            return tmp
        return []

    @staticmethod
    #画检测框的虚线
    def draw_dashed_line(img, pt1, pt2, color, thickness, gap):
        dist = ((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2) ** 0.5
        points = []
        for i in np.arange(0, dist, gap):
            r = i / dist
            x = int((pt1[0] * (1 - r) + pt2[0] * r) + 0.5)
            y = int((pt1[1] * (1 - r) + pt2[1] * r) + 0.5)
            points.append((x, y))

        for i in range(len(points) - 1):
            s = points[i]
            e = points[i + 1]
            if i % 2 == 0:
                cv2.line(img, s, e, color, thickness)
        return img


# a=(5,2)
# A=a[0]
# print(A)






