import cv2
from ZyUtils import ZyUtils
from loguru import logger
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from PIL import Image

def plot_image(img, obj_list, colors_dict):
    """
    绘制目标信息
    """

    # 字体
    fontFace = cv2.FONT_HERSHEY_COMPLEX_SMALL
    # 字号
    fontScale = 1
    # 粗细
    thickness = 1
    # 并行绘制目标信息
    if obj_list and len(obj_list) > 0:
        #创建一个线程池来并行执行多个任务
        with ThreadPoolExecutor() as executor:
            #submit：返回一个 Future 对象，用来检查任务是否完成、获取结果等，submit接收可调用对象（函数/方法）
            future_to_obj = {executor.submit(draw_obj, img, obj, fontFace, fontScale, thickness, colors_dict): obj for obj in obj_list}
            #as_completed作为一个生成器， 会按完成的顺序返回这些 Future 对象
            for future in as_completed(future_to_obj):
                obj = future_to_obj[future]
                #更新为修改后的图像
                img = future.result()

    return img


def create_button_grid(button_state_results):
    """
    根据按钮检测结果创建网格列表
    """
    if not button_state_results:
        return []

    # 找出最大的行和列来确定网格尺寸
    max_row = 0
    max_col = 0
    for button in button_state_results:
        max_row = max(max_row, button['grid_pos'][0])
        max_col = max(max_col, button['grid_pos'][1])

    # 创建动态大小的网格，全部初始化为 '0'（空）
    grid = [['0' for _ in range(max_col)] for _ in range(max_row)]

    # 填充网格数据
    for button in button_state_results:
        row = button['grid_pos'][0] - 1  # 转换为0-based索引
        col = button['grid_pos'][1] - 1  # 转换为0-based索引

        # 根据按钮状态设置网格值
        state = button['name'].lower()  # 转换为小写以防大小写不一致
        if state == 'open':
            grid_value = '1'
        elif state == 'close':
            grid_value = '2'
        else:
            grid_value = '0'  # 空或其他状态

        # 确保行列在有效范围内后更新网格
        if 0 <= row < len(grid) and 0 <= col < len(grid[0]):
            grid[row][col] = grid_value

    # 将网格转换为字符串列表格式
    grid_strings = [''.join(row) for row in grid]

    return grid_strings


def draw_obj(img, obj, fontFace, fontScale, thickness, colors_dict):
    if img is not None:
        try:
            x0 = max(0, min(img.shape[1], int(obj.get('x') - obj.get("w") / 2)))
            y0 = max(0, min(img.shape[0], int(obj.get('y') - obj.get("h") / 2)))
            x1 = max(0, min(img.shape[1], int(obj.get('x') + obj.get("w") / 2)))
            y1 = max(0, min(img.shape[0], int(obj.get('y') + obj.get("h") / 2)))

            color = colors_dict.get(obj.get('name'))
            color = ZyUtils.hex_to_bgr(color[1:])
            obj["color"] = color


            # 绘制边界信息
            c_img = img[y0:y1, x0:x1].copy()
            c_img[:, :] = color
            img[y0:y1, x0:x1] = cv2.addWeighted(img[y0:y1, x0:x1], 0.8, c_img, 0.2, 0)
            img = ZyUtils.draw_dashed_line(img, (x0, y0), (x0, y1), color=color, thickness=thickness, gap=10)
            img = ZyUtils.draw_dashed_line(img, (x0, y0), (x1, y0), color=color, thickness=thickness, gap=10)
            img = ZyUtils.draw_dashed_line(img, (x1, y0), (x1, y1), color=color, thickness=thickness, gap=10)
            img = ZyUtils.draw_dashed_line(img, (x0, y1), (x1, y1), color=color, thickness=thickness, gap=10)
            # 画矩形框4个角
            # 左上（徽标）
            pt = [x0 - 5, y0 - 5]
            img = cv2.line(img, (pt[0], pt[1]), (pt[0] + 10, pt[1]), color=color, thickness=2)
            img = cv2.line(img, (pt[0], pt[1]), (pt[0], pt[1] + 10), color=color, thickness=2)
            # 左下（徽标）
            pt = [x0 - 5, y1 + 5]
            img = cv2.line(img, (pt[0], pt[1]), (pt[0] + 10, pt[1]), color=color, thickness=2)
            img = cv2.line(img, (pt[0], pt[1]), (pt[0], pt[1] - 10), color=color, thickness=2)
            # 右下（徽标）
            pt = [x1 + 5, y1 + 5]
            img = cv2.line(img, (pt[0], pt[1]), (pt[0] - 10, pt[1]), color=color, thickness=2)
            img = cv2.line(img, (pt[0], pt[1]), (pt[0], pt[1] - 10), color=color, thickness=2)
            # 右上（徽标）
            pt = [x1 + 5, y0 - 5]
            img = cv2.line(img, (pt[0], pt[1]), (pt[0] - 10, pt[1]), color=color, thickness=2)
            img = cv2.line(img, (pt[0], pt[1]), (pt[0], pt[1] + 10), color=color, thickness=2)
            # 绘制文本信息
            txt = f"{obj.get('name')}"

            # 计算文本的宽和高
            size, baseLine = cv2.getTextSize(txt, fontFace=fontFace, fontScale=fontScale, thickness=thickness)
            top_left = (x0 + 2, y0 + 2)
            bottom_right = (top_left[0] + size[0] + 10, top_left[1] + size[1] + 10)
            cv2.rectangle(img, top_left, bottom_right, thickness=-1, color=color)
            cv2.putText(img, txt, (x0 + 6, int(y0 + size[1] + 4)), color=(0, 0, 0), fontFace=fontFace, fontScale=fontScale,
                        thickness=thickness)
            # cv2.imshow('img',img)
            # cv2.waitKey(0)
            return img

        except Exception as ex:
            logger.critical(ex)
            raise ex

def sort_buttons(button_data, y_tolerance=20):
    rows = []
    for button in button_data:
        y = button['y']
        matched = False
        for row in rows:
            # 如果当前按钮的 y 值与某行的 y 值差异在容忍范围内，则归为同一行
            if abs(row[0]['y'] - y) <= y_tolerance:
                row.append(button)
                matched = True
                break
        if not matched:
            rows.append([button])

    rows.sort(key=lambda row: row[0]['y'])

    for row in rows:
        row.sort(key=lambda button: button['x'])

    result = []
    for row_idx, row in enumerate(rows, start=1):
        for col_idx, button in enumerate(row, start=1):
            result.append({
                **button,
                "grid_pos": (row_idx, col_idx)  # 添加行列坐标
            })

    return result

def save_to_file(text, filename='results.txt'):
    with open(filename, 'a') as f:
        f.write(json.dumps(text) + '\n')




def detect_target_regions(self, image):
    """检测图片中的目标区域"""
    if self.model is None:
        raise ValueError("模型未加载，请先调用load_model()")

    # 使用YOLO进行预测
    results = self.model.predict(
        source=image,
        imgsz=640,
        conf=0.2,
        iou=0.7,
        augment=False,
        rect=True,
        device=0,
        verbose=False
    )

    target_boxes = []

    for result in results:
        if result.boxes:
            for box in result.boxes:
                conf = box.conf.item()
                cls = int(box.cls.item())
                name = self.class_names[cls] if self.class_names else str(cls)

                # 只处理目标类别
                if name in self.target_classes:
                    # 获取边界框坐标 (x1, y1, x2, y2)
                    bbox = box.xyxy[0].tolist()
                    x1, y1, x2, y2 = map(int, bbox)

                    target_boxes.append({
                        "bbox": (x1, y1, x2, y2),
                        "confidence": conf,
                        "class_name": name
                    })

    return target_boxes