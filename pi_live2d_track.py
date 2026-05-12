#用于树莓派
# -*- coding: utf-8 -*-
import base64
import cv2
import mediapipe as mp
import json
import asyncio
import websockets
import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import time
import os
import sys
import subprocess

# --- 导入你自己的模型 ---
# 【注意】这里请改成你树莓派上实际的绝对路径！例如 /home/pi/live2d/...
# sys.path.append("/home/pi/你的路径/pytorch_emoji_practice")
from emoji_model import FaceNeuro
from hsemotion.facial_emotions import HSEmotionRecognizer

# --- 1. 初始化深度学习模型 ---
# 树莓派大概率只能用 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ 当前使用的计算设备: {device}")

# 加载 PyTorch 模型
model = FaceNeuro().to(device)
model_path = os.path.join(os.path.dirname(__file__), "face_model_148.pth")
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# 初始化 hsemotion 模型
fer_model = HSEmotionRecognizer(model_name='enet_b0_8_best_vgaf')

# 定义预处理
predict_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

EMOTION_CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# --- 2. 深度学习情绪识别函数 ---
def get_pytorch_emotion(frame, landmarks):
    h, w, _ = frame.shape
    x_coords = [lm.x for lm in landmarks]
    y_coords = [lm.y for lm in landmarks]
    x_min, x_max = int(min(x_coords) * w), int(max(x_coords) * w)
    y_min, y_max = int(min(y_coords) * h), int(max(y_coords) * h)
    
    padding = 20
    face_img = frame[max(0, y_min-padding):min(h, y_max+padding), 
                     max(0, x_min-padding):min(w, x_max+padding)]
    if face_img.size == 0: return "Neutral"

    pil_img = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
    input_tensor = predict_transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(input_tensor)
        idx = outputs.argmax(1).item()
    return EMOTION_CLASSES[idx]

def get_hsemotion_emotion(frame, landmarks):
    h, w, _ = frame.shape
    x_coords = [lm.x for lm in landmarks]
    y_coords = [lm.y for lm in landmarks]
    
    x_min, x_max = int(min(x_coords) * w), int(max(x_coords) * w)
    y_min, y_max = int(min(y_coords) * h), int(max(y_coords) * h)
    
    # 抠图
    face_img = frame[max(0, y_min):min(h, y_max), max(0, x_min):min(w, x_max)]
    if face_img.size == 0: return "Neutral"

    emotion, score = fer_model.predict_emotions(face_img, logits=False)
    return emotion.capitalize()

# --- 3. 初始化 Mediapipe & 平滑逻辑 ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1, 
    refine_landmarks=True, 
    min_detection_confidence=0.5, 
    min_tracking_confidence=0.5
)

prev_data = {
    "ParamAngleX": 0, "ParamAngleY": 0, "ParamAngleZ": 0, 
    "ParamMouthOpenY": 0, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0
}
ALPHA = 0.25 

def get_smooth(key, val, min_val, max_val):
    clamped = max(min(val, max_val), min_val)
    prev_data[key] = prev_data[key] + ALPHA * (clamped - prev_data[key])
    return prev_data[key]

last_print_time = 0
def detect_emotion(land):
    global last_print_time
    face_h = abs(land[10].y - land[152].y)
    if face_h <= 0: return "Normal"
    dist_l, dist_r = abs(land[159].y - land[145].y), abs(land[386].y - land[374].y)
    avg_eye_open = ((dist_l - 0.012) / (0.025 - 0.012) + (dist_r - 0.012) / (0.025 - 0.012)) / 2
    mh_score = int(abs(land[13].y - land[14].y) / face_h * 1000)
    mw_score = int(abs(land[61].x - land[291].x) / face_h * 1000)
    corner_score = int(((land[61].y + land[291].y) / 2 - land[0].y) / face_h * 1000)

    if avg_eye_open < 0.3: res = "Sleeping"
    elif avg_eye_open > 0.7 and mh_score > 50: res = "Surprise"
    elif mw_score > 250 and corner_score < 15: res = "Happy"
    elif corner_score > 45: res = "Sad"
    else: res = "Normal"

    curr = time.time()
    if curr - last_print_time > 0.5:
        print(f"\r[模式: {current_algo}] 表情: {res} | 眼睛: {avg_eye_open:.2f}", end="")
        last_print_time = curr
    return res


# --- 4. WebSocket 核心逻辑 ---
current_algo = "mediapipe" 

async def track_face(websocket):
    global current_algo
    print("✅ 电脑前端已连接")
    
    # --- 接收客户端切模式的消息 ---
    async def listen_to_client():
        global current_algo
        try:
            async for message in websocket:
                data = json.loads(message)
                if data.get("type") == "change_mode":
                    current_algo = data.get("value")
                    print(f"\n🔄 算法切换为: {current_algo}")
        except: pass

    asyncio.create_task(listen_to_client())

    # --- 树莓派 CSI 摄像头调用逻辑 ---
    cmd = [
        'rpicam-vid', '-t', '0', '--width', '640', '--height', '480', 
        '--codec', 'yuv420', '--nopreview', '--flush', '-o', '-'
    ]
    
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except:
        proc = subprocess.Popen(['libcamera-vid'] + cmd[1:], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    frame_size = 640 * 480 * 3 // 2

    try:
        while True:
            # 1. 读取 CSI 视频流
            raw_frame = proc.stdout.read(frame_size)
            if not raw_frame or len(raw_frame) != frame_size:
                await asyncio.sleep(0.01)
                continue

            # 2. 转换 YUV -> BGR -> RGB，并镜像
            yuv = np.frombuffer(raw_frame, dtype=np.uint8).reshape((720, 640))
            bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
            bgr = cv2.flip(bgr, 1) # 镜像画面
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            # 3. Mediapipe 追踪
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                land = results.multi_face_landmarks[0].landmark
                
                # --- 核心修改：三路切换逻辑 ---
                if current_algo == "affectnet":
                    current_emotion = get_hsemotion_emotion(bgr, land)
                elif current_algo == "pytorch":
                    current_emotion = get_pytorch_emotion(bgr, land)
                else:
                    current_emotion = detect_emotion(land)

                # --- 计算 Live2D 参数 ---
                raw_x = (land[1].x - 0.5) * 100 
                raw_y = (land[1].y - 0.5) * -100 
                raw_z = (land[159].y - land[386].y) * 600
                raw_mouth = (abs(land[13].y - land[14].y) - 0.005) / (0.04 - 0.005) 
                raw_eye_l = (abs(land[159].y - land[145].y) - 0.012) / (0.025 - 0.012)
                raw_eye_r = (abs(land[386].y - land[374].y) - 0.012) / (0.025 - 0.012)
                
                val_y = get_smooth("ParamAngleY", raw_y, -30, 30)
                
                payload = {
                    "ParamAngleX": get_smooth("ParamAngleX", raw_x, -30, 30),
                    "ParamAngleY": val_y,
                    "ParamAngleZ": get_smooth("ParamAngleZ", raw_z, -30, 30),
                    "ParamEyeBallY": val_y / 30.0,
                    "ParamMouthOpenY": get_smooth("ParamMouthOpenY", raw_mouth, 0, 1.0),
                    "ParamEyeLOpen": get_smooth("ParamEyeLOpen", raw_eye_l, 0, 1.0),
                    "ParamEyeROpen": get_smooth("ParamEyeROpen", raw_eye_r, 0, 1.0),
                    "emotion": current_emotion 
                }
                
                # --- 发送 Base64 图片 (针对树莓派性能优化) ---
                # 注意: 树莓派不要放大到 1920x1500，会卡死！这里缩小到 320x240 足够网页预览了
                small_img = cv2.resize(bgr, (320, 240))
                _, buffer = cv2.imencode('.jpg', small_img, [cv2.IMWRITE_JPEG_QUALITY, 30])
                payload["face_img"] = base64.b64encode(buffer).decode('utf-8')
                
                await websocket.send(json.dumps(payload))

            await asyncio.sleep(0.01)

    except Exception as e:
        print(f"❌ 运行报错: {e}")
    finally:
        proc.terminate() # 释放摄像头管道

async def main():
    print("🚀 树莓派后端启动在 ws://0.0.0.0:8765")
    async with websockets.serve(track_face, "0.0.0.0", 8765):
        await asyncio.Future()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 服务器已停止")