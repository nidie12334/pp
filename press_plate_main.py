import cv2,time
import os
from ultralytics import YOLO
from detect_fun import plot_image,sort_buttons,save_to_file,create_button_grid
import random
import config

class press_plate_detection:
    def __init__(self,
                 folder_path,
                 output_folder,
                 model,
                 save_path,
                 width:int=640,
                 height:int=480,
                 imgsz:int=640,
                 conf:float=0.2,
                 iou:float=0.7,
                 device:int=0,
                 y_tolerance=50,
                 rules=["200000000", "200200000"]
                 ):
        '''
        folder_path #数据输入路径
        output_folder #图片结果输出路径（图片检测结果）
        model #模型加载路径
        save_path #报告结果检测路径（txt格式文本结果）
        width:int=640 #设置图片处理宽高
        height:int=480,
        '''
        self.folder_path = folder_path
        self.output_folder = output_folder
        self.model = model
        self.save_path = save_path
        self.width = width
        self.height = height
        self.colcor_name = None
        self.button_detect_flag = False
        self.imgsz=imgsz
        self.conf=conf
        self.iou=iou
        self.device=device
        self.y_tolerance=y_tolerance
        self.rules=rules
        self.match_results=None

    def random_color(self):
        return "#{:06x}".format(random.randint(0, 0xFFFFFF))

    def start(self):
        os.makedirs(self.output_folder, exist_ok=True)
        if os.path.exists(self.folder_path):
            img_num=0
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}

            for file_name in os.listdir(self.folder_path):
                file_ext = os.path.splitext(file_name)[1].lower()
                if file_ext not in image_extensions:
                    print(f"跳过非图片文件: {file_name}")
                    continue
                file_path = os.path.join(self.folder_path, file_name)
                video_image = cv2.imread(file_path)
                if video_image is not None:
                    video_image = cv2.resize(video_image, (self.width, self.height))
                results = model.predict(
                    source=video_image,
                    imgsz=self.imgsz,
                    conf=self.conf,
                    iou=self.iou,
                    augment=False,
                    rect=True,
                    device=self.device,
                    verbose=False
                )
                self.colcor_name=results[0].names
                colors_dict = {category: self.random_color() for category in self.colcor_name.values()}
                obj_list = []
                if results is not None:
                    for result in results:
                        if result.boxes:
                            # 循环当前帧所用结果
                            # 获取检测结果
                            for box in result.boxes:
                                conf = box.conf.item()
                                pos = box.xywh[0].tolist()
                                # target = int(box.id.item()) if box.is_track else 0
                                cls = int(box.cls.item())
                                name = result.names[cls]
                                x = int(pos[0])
                                y = int(pos[1])
                                w = int(pos[2])
                                h = int(pos[3])

                                obj = {
                                    "cls": cls,
                                    "name": name,
                                    "conf": round(conf, 2),
                                    "x": x, "y": y, "w": w, "h": h,
                                }

                                obj_list.append(obj)

                video_image = plot_image(video_image, obj_list, colors_dict)
                output_path = os.path.join(self.output_folder, file_name)
                cv2.imwrite(output_path, video_image)

                for obj in obj_list:
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    save_to_file(obj)

                try:
                    img_num += 1
                    button_state_results = sort_buttons(obj_list, 50)

                    for button in button_state_results:
                        print(
                            f"第{img_num}张照片检测结果：位置(row={button['grid_pos'][0]}, col={button['grid_pos'][1]})的状态为:{button['name']}\n")

                        if video_image is not None:
                            # 在图像上绘制结果
                            font = cv2.FONT_HERSHEY_SIMPLEX
                            text = f"press_plant"
                            text_size = cv2.getTextSize(text, font, 0.8, 2)[0]

                            # 绘制半透明背景
                            text_x, text_y = 10, 30
                            overlay = video_image.copy()
                            cv2.rectangle(overlay, (text_x, text_y - text_size[1] - 10),
                                          (text_x + text_size[0] + 20, text_y + 10),
                                          (0, 0, 0), -1)
                            video_image = cv2.addWeighted(overlay, 0.6, video_image, 0.4, 0)

                            # 绘制文本
                            cv2.putText(video_image, text, (text_x + 10, text_y),
                                        font, 0.8, (255, 255, 255), 2)

                            # 保存结果图像
                            output_path = os.path.join(self.output_folder, file_name)
                            cv2.imwrite(output_path, video_image)
                        else:
                            print(f"{file_name}: 未能正确识别")

                    if button_state_results:
                        grid_result = create_button_grid(button_state_results)
                        formatted_result = str(grid_result).replace("'", '"')
                        print(f"第{img_num}张照片网格状态: {formatted_result}")
                        if self.rules == grid_result:
                            print(f'检测结果{formatted_result}与规则库{self.rules}一致')
                            self.match_results = True
                        else:
                            print(f'检测结果{formatted_result}与规则库{self.rules}不一致')
                            self.match_results = False

                except ValueError as e:
                    print(f"{file_name}: {str(e)}")
                    # 保存未检测到结果的原始图像
                    output_path = os.path.join(self.output_folder, file_name)
                    cv2.imwrite(output_path, video_image)


if __name__ == "__main__":
    # 数据输入路径
    folder_path = config.folder_path
    # 图片结果输出路径（图片检测结果）
    output_folder = config.output_folder
    # 模型加载路径
    model = YOLO(config.model)  # 预训练的 YOLOv8n 模型
    # 报告结果检测路径（txt格式文本结果）
    save_path = config.save_path
    # 设置图片处理宽高
    width = config.width
    height = config.height
    imgsz = config.imgsz
    conf = config.conf
    iou = config.iou
    device = config.device
    y_tolerance = config.y_tolerance

    Button_detection = press_plate_detection(
        folder_path=folder_path,
        output_folder=output_folder,
        model=model,
        save_path=save_path,
        width=width,
        height=height,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        y_tolerance=y_tolerance
                                        )
    Button_detection.start()
