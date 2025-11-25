# 导包
from ultralytics import YOLO
import cv2

# 加载模型
model = YOLO("weights/yolo11n-pose.pt")

# 预测
results = model('assets/pexels-ketchumcommunity-1464235.jpg', save=True)  # 括号里面是图片地址

# 获取绘制了边界框的图像
annotated_image = results[0].plot()  # results[0].plot() 返回带有检测框的图像（NumPy 数组）

# 显示图像
cv2.imshow('YOLO Detect Result', annotated_image)  # 显示带有检测框的图像

# 按下任意键关闭窗口
cv2.waitKey(0)
cv2.destroyAllWindows()  # 关闭所有窗口