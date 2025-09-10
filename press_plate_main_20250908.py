import cv2,time
import os
from ultralytics import YOLO
from detect_fun import plot_image,sort_buttons,save_to_file,create_button_grid
import random
import config
import torch
from datetime import datetime
import base64

class press_plate_detection:
    def __init__(self,
                 folder_path,
                 output_folder,
                 model,
                 save_path,
                 imgsz:int=640,
                 conf:float=0.2,
                 iou:float=0.7,
                 device:int=0,
                 y_tolerance=50,
                 rules=None,
                 ):
        '''
        folder_path #数据输入路径
        output_folder #图片结果输出路径（图片检测结果）
        model #模型加载路径
        save_path #报告结果检测路径（txt格式文本结果）
        colcor_name #不同类别设置不同颜色框
        imgsz #进入模型的图片尺寸
        conf #模型置信度阈值
        iou  #交并比阈值
        device #设备GPU or CPU
        y_tolerance #上下浮动阈值，判定为同一行
        rules #规则库传入内容
        match_results #bool 检测结果与规则库内容是否一致，一致则为True，反之False
        '''
        self.folder_path = folder_path
        self.output_folder = output_folder
        self.model = model
        self.save_path = save_path
        self.colcor_name = None
        self.imgsz=imgsz
        self.conf=conf
        self.iou=iou
        self.device=device if (torch.cuda.is_available()) else "cpu"
        self.y_tolerance=y_tolerance
        self.match_results=None
        self.results_dict = {}
        self.message = None

        if rules is None:
            self.rules = [ "100000000","100100000","111011111","000000000" ]
        else:
            self.rules = rules

    def random_color(self):
        return "#{:06x}".format(random.randint(0, 0xFFFFFF))

    def start(self):
        os.makedirs(self.output_folder, exist_ok=True)
        if os.path.exists(self.folder_path):
            img_num=0
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
            video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.m4v'}

            for file_name in os.listdir(self.folder_path):
                file_ext = os.path.splitext(file_name)[1].lower()
                file_path = os.path.join(self.folder_path, file_name)
                if file_ext in image_extensions:
                    img_num += 1
                    self._process_image(file_path, file_name, img_num)
                elif file_ext in video_extensions:
                    self._process_video(file_path,file_name+'results')
                else:
                    print(f"不支持的文件格式: {file_name}")
                    self.message = f'NG_Unsupported File Format'

    def _process_image(self, file_path, file_name, img_num):
        """处理图片文件"""
        video_image = cv2.imread(file_path)
        if video_image is None:
            print(f"无法读取图像: {file_name}")
            self.message = f'NG_No image'
            return

        # video_image = cv2.resize(video_image, (self.imgsz, self.imgsz))

        # YOLO预测
        results = self.model.predict(
            source=video_image,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            augment=False,
            rect=True,
            device=self.device,
            verbose=False
        )

        # 处理检测结果
        self._process_detection_results(results, video_image, file_name, img_num, is_video=False)

    def _process_video(self, video_path,original_file_name):
        """处理视频文件"""
        video_capture = cv2.VideoCapture(video_path)
        if not video_capture.isOpened():
            print(f"无法打开视频: {video_path}")
            self.message = f'NG_No video'
            return

        fps = int(video_capture.get(cv2.CAP_PROP_FPS))
        width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))

        # 创建视频输出路径
        video_name = os.path.splitext(original_file_name)[0]
        output_video_path = os.path.join(self.output_folder, f"{video_name}_detected.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        frame_count = 0
        while True:
            ret, frame = video_capture.read()
            if not ret:
                break
            frame_count += 1
            # YOLO预测
            results = self.model.predict(
                source=frame,
                imgsz=self.imgsz,
                conf=self.conf,
                iou=self.iou,
                augment=False,
                rect=True,
                device=self.device,
                verbose=False
            )

            # 处理检测结果
            processed_frame = self._process_detection_results(
                results, frame, f"{video_name}_frame_{frame_count}", frame_count, is_video=True
            )
            if processed_frame is not None:
                processed_frame = cv2.resize(processed_frame, (width, height))
            out.write(processed_frame)

        video_capture.release()
        out.release()
        print(f"视频处理完成，保存至: {output_video_path}")
        cv2.destroyAllWindows()

    def _process_detection_results(self, results, image, file_name, frame_num, is_video=False):
        """检测结果处理逻辑"""
        if not results or not results[0]:
            print(f"{file_name}: 未检测到任何目标")
            self.message = f'NG_No targets detected'
            return

        self.colcor_name = results[0].names
        colors_dict = {category: self.random_color() for category in self.colcor_name.values()}
        obj_list = []

        # 解析检测结果
        for result in results:
            if result.boxes:
                for box in result.boxes:
                    conf = box.conf.item()
                    pos = box.xywh[0].tolist()
                    cls = int(box.cls.item())
                    name = result.names[cls]
                    x, y, w, h = map(int, pos)

                    obj_list.append({
                        "cls": cls,
                        "name": name,
                        "conf": round(conf, 2),
                        "x": x, "y": y, "w": w, "h": h,
                    })

        # 绘制检测结果
        result_image = plot_image(image, obj_list, colors_dict)

        # 保存结果图像
        output_path = os.path.join(self.output_folder, f"{file_name}.jpg")
        cv2.imwrite(output_path, result_image)

        # 保存检测数据到文件
        # for obj in obj_list:
        #     os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
            # save_to_file(obj)

        # 按钮检测和网格处理
        try:
            button_state_results = sort_buttons(obj_list, 50)

            for button in button_state_results:
                print(
                    f"第{frame_num}帧检测结果：位置(row={button['grid_pos'][0]}, col={button['grid_pos'][1]})的状态为:{button['name']}\n")

            # 在图像上绘制文本
            if image is not None:
                font = cv2.FONT_HERSHEY_SIMPLEX
                text = "result"
                text_size = cv2.getTextSize(text, font, 0.8, 2)[0]

                # 绘制半透明背景
                text_x, text_y = 10, 30
                overlay = image.copy()
                cv2.rectangle(overlay, (text_x, text_y - text_size[1] - 10),
                              (text_x + text_size[0] + 20, text_y + 10),
                              (0, 0, 0), -1)
                image = cv2.addWeighted(overlay, 0.6, image, 0.4, 0)

                # 绘制文本
                cv2.putText(image, text, (text_x + 10, text_y),
                            font, 0.8, (255, 255, 255), 2)

            # 网格结果比较
            if button_state_results:
                grid_result = create_button_grid(button_state_results)
                formatted_result = str(grid_result).replace("'", '"')
                print(f"第{frame_num}帧网格状态: {formatted_result}")

                if self.rules == grid_result:
                    print(f'检测结果{formatted_result}与规则库{self.rules}一致')
                    self.match_results = True
                    self.message = 'OK_{“Detection successful”}'

                elif len(self.rules) != len(grid_result):
                    self.match_results = False
                    self.message = f'NG_The detection result is inconsistent with the number of rows of pressure plates in the rule library'

                else:
                    print(f'检测结果{formatted_result}与规则库{self.rules}不一致')
                    self.match_results = False
                    self.message = f'NG_The detection result is inconsistent with the status of the rule library pressure plate'

        except ValueError as e:
            print(f"{file_name}: {str(e)}")
            # 保存错误状态的图像
            cv2.imwrite(output_path, image)
        if not is_video:
            output_path = os.path.join(self.output_folder, f"{file_name}.jpg")
            cv2.imwrite(output_path, result_image)
            print(f"图片保存至: {output_path}")

        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        success, encoded_image = cv2.imencode('.jpg', result_image)
        if success:
            # 将字节转换为 base64 字符串
            image_base64 = base64.b64encode(encoded_image).decode('utf-8')
        self.results_dict={'status':self.match_results,
                           'timestamp':current_time,
                           'scene':'press_plate',
                           'message':self.message,
                           'task': {"task": "press_plate", "match": self.match_results},
                           'image_base64': image_base64
                           }
        save_to_file(self.results_dict)

        return result_image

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
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        y_tolerance=y_tolerance
                                    )
    Button_detection.start()
