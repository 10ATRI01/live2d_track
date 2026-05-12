import base64 # 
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


# sys.path.append(r"E:\live2d_track\pytorch_emoji_practice")
from emoji_model import FaceNeuro

#导入 hsemotion
from hsemotion.facial_emotions import HSEmotionRecognizer

# 初始化所有模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


#加载 PyTorch 模型
model = FaceNeuro().to(device)

model_path = os.path.join(os.path.dirname(__file__), "face_model_148.pth")
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# 初始化 hsemotion 模型
fer_model = HSEmotionRecognizer(model_name='enet_b0_8_best_vgaf')

#定义预处理和工具
predict_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),#类型转换，维度转置，归一化像素值
    transforms.Normalize((0.5,), (0.5,))#传参为一个元组
])

EMOTION_CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]



# fer2013模型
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
    input_tensor = predict_transform(pil_img).unsqueeze(0).to(device)#维度变化，一次只处理一张图
    with torch.no_grad():
        outputs = model(input_tensor)
        idx = outputs.argmax(1).item()
    return EMOTION_CLASSES[idx]

#新增的 AffectNet
def get_hsemotion_emotion(frame, landmarks):
    h, w, _ = frame.shape
    x_coords = [lm.x for lm in landmarks]
    y_coords = [lm.y for lm in landmarks]
    
    x_min, x_max = int(min(x_coords) * w), int(max(x_coords) * w)
    y_min, y_max = int(min(y_coords) * h), int(max(y_coords) * h)
    
    # 抠图
    face_img = frame[max(0, y_min):min(h, y_max), max(0, x_min):min(w, x_max)]
    if face_img.size == 0: return "Neutral"

    #直接接受 OpenCV 图像
    emotion, score = fer_model.predict_emotions(face_img, logits=False)
    return emotion.capitalize()

# 初始化 Mediapipe & 平滑逻辑
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)

prev_data = {"ParamAngleX": 0, "ParamAngleY": 0, "ParamAngleZ": 0, "ParamMouthOpenY": 0, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0}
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

# 核心逻辑函数
current_algo = "mediapipe" 

async def track_face(websocket):
    global current_algo
    print("✅ 客户端已连接")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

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

    try:
        while cap.isOpened():
            
            success, image = cap.read()
            if not success: break
            
            image = cv2.flip(image, 1)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_image)

            if results.multi_face_landmarks:
                land = results.multi_face_landmarks[0].landmark
                
                # --- 核心修改：三路切换逻辑 ---
                if current_algo == "affectnet":
                    current_emotion = get_hsemotion_emotion(image, land)
                elif current_algo == "pytorch":
                    current_emotion = get_pytorch_emotion(image, land)
                else:
                    current_emotion = detect_emotion(land)

                # 计算 Live2D 参数 (保持原逻辑)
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
               # 1. 缩小图片并压缩质量（200像素宽，质量30），不然数据太大网页会卡
                small_img = cv2.resize(image, (1920, 1500))
                _, buffer = cv2.imencode('.jpg', small_img, [cv2.IMWRITE_JPEG_QUALITY, 30])
                # 2. 转成 Base64 字符串塞进 payload
                payload["face_img"] = base64.b64encode(buffer).decode('utf-8')
                
                await websocket.send(json.dumps(payload))

            if cv2.waitKey(1) & 0xFF == 27: break
            await asyncio.sleep(0.01)
    finally:
        cap.release()

async def main():
    print("🚀 服务器启动在 ws://0.0.0.0:8765")
    async with websockets.serve(track_face, "0.0.0.0", 8765):
        await asyncio.Future()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n服务器已停止")

