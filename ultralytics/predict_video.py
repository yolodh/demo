from ultralytics import YOLO
import cv2

# 1、加载YOLO模型（YOLOv5或YOLOv8的权重文件）
model = YOLO("yolov8n.pt")  # 使用YOLOv8的小模型。你也可以替换成YOLOv5的权重，如 "yolov5s.pt"

# 2、输入视频文件路径
file_name = '7255101-sd_426_226_30fps.mp4'
video_path = 'assets/video/' + file_name

# 3、使用OpenCV读取视频
cap = cv2.VideoCapture(video_path)

# 4、获取视频的帧率和尺寸
fps = cap.get(cv2.CAP_PROP_FPS)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 5、定义视频输出路径，保存检测结果
output_video_path = 'runs/output_video/' + file_name

# 设置视频编码方式（例如 mp4v 用于 .mp4 格式）
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

while cap.isOpened():
    # 6、读取每一帧
    ret, frame = cap.read()
    if not ret:
        # 7、如果没有读取到帧，退出循环
        break

    # 8、使用YOLO模型进行推理
    results = model(frame)  # 推理每一帧

    # 9、获取检测结果，并绘制边界框和标签
    annotated_frame = results[0].plot()

    # 10、调整视频帧大小以适应窗口
    resized_frame = cv2.resize(annotated_frame, (450, 800))

    # 11、将处理后的帧写入到输出视频
    out.write(resized_frame)

    # 12、实时显示结果（可在10处设置窗口大小）
    cv2.imshow('YOLO Detection', resized_frame)

    # 13、按 'q' 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 14、释放资源
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"检测结果已保存至: {output_video_path}")