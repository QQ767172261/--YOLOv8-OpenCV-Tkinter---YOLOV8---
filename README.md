道路表面缺陷检测，yolov8/opencv
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ba026675f4b240998ec7b3e2e4967d1e.png)


使用yolov8训练，数据集图片9000多张，已经训练好了，也可以自己重新训练，使用opencv，thinter构建的gui
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/64f050ccce4d45c1a85b326f6a73b9b6.png)

需要下载相关库，如opencv，ultralytics等
两类，cracks, pothole，对应中文为 裂缝、坑洼。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2f689d7b7482460d80cb462b3277ec14.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0e2791032b204afbad103019c5544872.png)
1




![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3c99790de1444c0da0fbf40d15193807.png)
 **基于 YOLOv8 + OpenCV + Tkinter 的道路表面缺陷检测系统**，包含：

- ✅ 使用 `ultralytics` 训练模型（可复现您已有训练结果）
- ✅ 用 `OpenCV` 实现实时图像/视频处理
- ✅ 用 `Tkinter` 构建图形界面（GUI）
- ✅ 支持：加载图片、加载视频、启动摄像头、实时检测
- ✅ 检测类别：`cracks`（裂缝）、`pothole`（坑洼）

---

## 📦 一、项目结构

```
road_defect_detection/
├── models/
│   └── best.pt                 # 训练好的 YOLOv8 模型
├── data/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── data.yaml               # 数据配置文件
├── gui.py                      # 主程序 GUI
├── train.py                    # YOLOv8 训练脚本（可选）
└── requirements.txt            # 依赖包
```

---

## 🔧 二、安装依赖（requirements.txt）

```txt
ultralytics
opencv-python
tkinter
numpy
matplotlib
```

安装命令：

```bash
pip install -r requirements.txt
```

> ⚠️ 注意：`tkinter` 是 Python 自带库，无需额外安装。

---

## 📂 三、数据集准备（data.yaml）

```yaml
# data.yaml
train: ./data/images/train
val: ./data/images/val

nc: 2
names: ['cracks', 'pothole']
```

> ✅ 确保您的标注格式为 YOLO 格式（`.txt` 文件），每行格式为：
```
class_id x_center y_center width height
```

---

## 🚀 四、YOLOv8 训练代码（可选）— `train.py`

```python
# train.py
from ultralytics import YOLO

def main():
    model = YOLO('yolov8s.pt')  # 使用预训练模型
    results = model.train(
        data='data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        name='road_defects',
        workers=4,
        device='0' if torch.cuda.is_available() else 'cpu'
    )
    print("✅ 训练完成！模型保存在 runs/train/road_defects/")

if __name__ == '__main__':
    main()
```

> ✅ 运行后会生成 `runs/train/road_defects/weights/best.pt`，可用于 GUI 加载。

---

## 💻 五、GUI 主程序 — `gui.py`

```python
# gui.py
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from ultralytics import YOLO
import threading
import os

class RoadDefectDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLOv8 道路缺陷检测")
        self.root.geometry("1200x700")

        self.model = None
        self.cap = None
        self.running = False

        # 初始化模型
        self.load_model()

        # 创建 UI
        self.create_widgets()

    def load_model(self):
        try:
            model_path = "models/best.pt"  # 您已训练好的模型路径
            if not os.path.exists(model_path):
                messagebox.showerror("错误", f"模型文件不存在: {model_path}")
                return
            self.model = YOLO(model_path)
            print("✅ 模型加载成功！")
        except Exception as e:
            messagebox.showerror("错误", f"模型加载失败: {e}")

    def create_widgets(self):
        # 控制按钮
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="加载图片", command=self.load_image).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="加载视频", command=self.load_video).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="启动摄像头", command=self.start_camera).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="停止摄像头", command=self.stop_camera).pack(side=tk.LEFT, padx=5)

        # 显示区域
        self.left_canvas = tk.Canvas(self.root, width=550, height=500, bg="black")
        self.left_canvas.pack(side=tk.LEFT, padx=20, pady=20)

        self.right_canvas = tk.Canvas(self.root, width=550, height=500, bg="black")
        self.right_canvas.pack(side=tk.RIGHT, padx=20, pady=20)

    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if not file_path:
            return

        image = cv2.imread(file_path)
        result = self.model(image)[0]  # 推理
        annotated_img = result.plot()  # 自动绘制框和标签

        # 显示原图
        self.display_image(image, self.left_canvas)
        # 显示检测结果
        self.display_image(annotated_img, self.right_canvas)

    def load_video(self):
        file_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi")])
        if not file_path:
            return

        self.cap = cv2.VideoCapture(file_path)
        ret, frame = self.cap.read()
        if not ret:
            messagebox.showerror("错误", "无法读取视频文件")
            return

        # 显示第一帧
        self.display_image(frame, self.left_canvas)
        self.display_image(frame, self.right_canvas)

        # 启动视频播放线程
        threading.Thread(target=self.play_video, daemon=True).start()

    def start_camera(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(0)  # 使用默认摄像头
        self.running = True
        threading.Thread(target=self.capture_frames, daemon=True).start()

    def stop_camera(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
        self.left_canvas.delete("all")
        self.right_canvas.delete("all")

    def capture_frames(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            # 推理
            result = self.model(frame)[0]
            annotated_img = result.plot()

            # 显示
            self.display_image(frame, self.left_canvas)
            self.display_image(annotated_img, self.right_canvas)

            # 控制刷新速度
            cv2.waitKey(1)

    def play_video(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            result = self.model(frame)[0]
            annotated_img = result.plot()

            self.display_image(frame, self.left_canvas)
            self.display_image(annotated_img, self.right_canvas)

            # 控制播放速度
            cv2.waitKey(1)

    def display_image(self, img, canvas):
        # 调整大小以适应画布
        h, w = img.shape[:2]
        scale = min(500 / h, 500 / w)
        new_h, new_w = int(h * scale), int(w * scale)
        resized = cv2.resize(img, (new_w, new_h))

        # 转换为 RGB 并显示
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        photo = tk.PhotoImage(data=cv2.imencode('.png', rgb)[1].tobytes())
        canvas.delete("all")
        canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        canvas.image = photo  # 防止垃圾回收

if __name__ == "__main__":
    root = tk.Tk()
    app = RoadDefectDetector(root)
    root.mainloop()
```

---

## 🖼️ 六、运行方式

### 步骤 1：准备模型
- 如果您已有训练好的模型，请将其命名为 `best.pt` 放入 `models/` 文件夹。
- 或者运行 `train.py` 训练新模型。

### 步骤 2：运行 GUI
```bash
python gui.py
```

---

## 🎯 七、功能说明

| 功能 | 描述 |
|------|------|
| ✅ 加载图片 | 选择本地图片进行检测 |
| ✅ 加载视频 | 打开视频文件并逐帧检测 |
| ✅ 启动摄像头 | 实时调用摄像头检测路面缺陷 |
| ✅ 停止摄像头 | 结束视频流 |
| ✅ 双屏对比 | 左侧原始图像，右侧检测结果 |

---

## 🛠️ 八、优化建议

| 问题 | 建议 |
|------|------|
| 检测不准 | 提高 `imgsz=640`，使用 `yolov8m` 或 `yolov8l` |
| 速度慢 | 使用 `yolov8n` 小模型，或导出 ONNX/TensorRT |
| 坑洼漏检 | 增加 `mosaic`, `mixup` 增强，调整 `conf=0.3` |
| 裂缝模糊 | 使用更高分辨率输入，开启 `copy_paste` |

---

## 📈 九、示例输出（如图）

> [外链图片转存中...(img-IlxHRBt2-1762995082166)]

- 红框表示检测到的 `pothole`（坑洼）
- 绿框表示 `cracks`（裂缝）
- 文字显示类别与置信度

---

## 📂 十、下载地址与资源

您可以将以上代码打包为 `.zip` 文件，上传至 GitHub 或百度网盘共享。

📌 示例仓库地址（可自行创建）：
```
https://github.com/yourname/road-defect-detection-yolov8-opencv-tkinter
```

---

📥 **下一步支持**：
如果您需要我为您生成：
- 模型量化版本（用于嵌入式设备）
- 多类扩展（增加油污、积水等）
- 生成检测报告 PDF
- Web 版部署（Flask + React）

请随时告诉我！祝您的智能巡检系统大获成功！🛣️🔍🤖
