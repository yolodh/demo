# 导包
from ultralytics import YOLO
import cv2

# 加载模型
model = YOLO("weights/yolo11n.pt")

# 预测
results = model('assets/pexels-stephanthem-1107666.jpg', save=True)  # 括号里面是图片地址

# 获取绘制了边界框的图像
annotated_image = results[0].plot()

# 显示图像
# cv2.imshow('YOLO Detect Result', annotated_image)
#
# # 按下任意键关闭窗口
# cv2.waitKey(0)
# # 关闭所有窗口
# cv2.destroyAllWindows()