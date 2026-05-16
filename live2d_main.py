import base64
import cv2
import mediapipe as mp
import json
import asyncio
import websockets
import torch
import numpy as np
import os
from collections import deque
from hsemotion import facial_emotions
from hsemotion.facial_emotions import HSEmotionRecognizer
import time
# ==========================================
# 1. AffectNet 引擎配置与本地加载补丁
# ==========================================
# 强制指定本地模型路径（防止 404 错误）
# 注意：如果在 Windows 上跑，请把这行改成你电脑上文件存放的绝对路径，例如 "C:/models/enet_b0_8_best_vgaf.pt"
LOCAL_MODEL_PATH = "C:/Users/31795/.hsemotion/enet_b0_8_best_vgaf.pt"
facial_emotions.get_model_path = lambda x: LOCAL_MODEL_PATH
last_time = time.time()
frame_times = [] # 用于计算平均值
# 树莓派 5 兼容性补丁 (关闭 mmap, 强制映射到 CPU, 关闭安全警告)
_orig_load = torch.load
torch.load = lambda *args, **kwargs: _orig_load(
    *args, **kwargs, map_location='cpu', weights_only=False, mmap=False
)

# 初始化高精度 AffectNet 模型
try:
    fer_model = HSEmotionRecognizer(model_name='enet_b0_8_best_vgaf')
    print("✅ AffectNet 引擎已启动")
except Exception as e:
    print(f"❌ 模型加载失败，请确认文件路径：{LOCAL_MODEL_PATH}")
    exit()

# 将 AffectNet 的 8 类映射为 FER2013 的 7 类
MAP_AFFECTNET_TO_FER2013 = {
    "Neutral": "Neutral",
    "Happiness": "Happy",
    "Sadness": "Sad",
    "Surprise": "Surprise",
    "Fear": "Fear",
    "Disgust": "Disgust",
    "Anger": "Angry",
    "Contempt": "Neutral"  # 第8类映射为中性
}

# ==========================================
# 2. MediaPipe 初始化与平滑队列
# ==========================================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=False)

emotion_history = deque(maxlen=5) # 长度为5的平滑缓冲池
frame_count = 0                   # 帧计数器，用于跳帧提速

# ==========================================
# 3. 核心识别函数组
# ==========================================
def get_mediapipe_emotion(land):
    """(1) MediaPipe 纯几何识别：速度极快，抓大表情"""
    face_h = abs(land[10].y - land[152].y)
    if face_h <= 0: return "Unknown"
    
    dist_l, dist_r = abs(land[159].y - land[145].y), abs(land[386].y - land[374].y)
    avg_eye_open = ((dist_l - 0.012) / (0.025 - 0.012) + (dist_r - 0.012) / (0.025 - 0.012)) / 2
    mh_score = int(abs(land[13].y - land[14].y) / face_h * 1000)
    mw_score = int(abs(land[61].x - land[291].x) / face_h * 1000)
    corner_score = int(((land[61].y + land[291].y) / 2 - land[0].y) / face_h * 1000)

    # 实时调参仪表盘 (单行刷新)
    print(f"\r[调试] 眼张:{avg_eye_open:.2f} | 嘴高:{mh_score:3d} | 嘴宽:{mw_score:3d} | 嘴角:{corner_score:3d}   ", end="", flush=True)

    # 判断逻辑 (阈值你可以根据上面的打印结果自己改)
    if avg_eye_open > 0.7 and mh_score > 50: 
        return "Surprise"
    elif mw_score > 230 and corner_score < 31: 
        return "Happy"
    elif corner_score > 50: 
        return "Sad"
    
    return "Unknown"

def get_pytorch_emotion(frame, landmarks):
    """(2) 深度神经网络识别：调用 AffectNet 引擎，输出 FER2013 标签"""
    h, w, _ = frame.shape
    x_coords = [lm.x for lm in landmarks]
    y_coords = [lm.y for lm in landmarks]
    x_min, x_max = int(min(x_coords) * w), int(max(x_coords) * w)
    y_min, y_max = int(min(y_coords) * h), int(max(y_coords) * h)
    
    padding = 20
    face_img = frame[max(0, y_min-padding):min(h, y_max+padding), 
                     max(0, x_min-padding):min(w, x_max+padding)]
                     
    if face_img.size == 0: return "Neutral"

    # 直接输入 OpenCV 图像，库会自动预处理并推理
    raw_emotion, score = fer_model.predict_emotions(face_img, logits=False)
    
    # 执行标签映射
    return MAP_AFFECTNET_TO_FER2013.get(raw_emotion, "Neutral")

# ==========================================
# 4. WebSocket 主循环端
# ==========================================
current_algo = "hybrid" # 默认混合模式
current_emotion = "Neutral"

async def track_face(websocket):
    global current_algo, frame_count, current_emotion
    print("\n✅ 网页前端已连接！")
    
    cap = cv2.VideoCapture(0)
    # 采用高清晰度 640x480
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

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
            start_read = time.time()
            success, image = cap.read()
            if not success: break
            current_time = time.time()
            frame_latency = (current_time - last_time) * 1000 # 换算成毫秒(ms)
            last_time = current_time     
            print(f"\r当前帧间隔: {frame_latency:.2f} ms | 理论FPS: {1000/frame_latency:.1f}", end="")       
            frame_count += 1
            image = cv2.flip(image, 1)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 每一帧都跑 MediaPipe
            results = face_mesh.process(rgb_image)

            if results.multi_face_landmarks:
                land = results.multi_face_landmarks[0].landmark
                
                # --- 算法分配逻辑 ---
                if current_algo == "pytorch":
                    # 纯深度学习模式 (可能会卡)
                    raw_emotion = get_pytorch_emotion(image, land)
                    emotion_history.append(raw_emotion)
                    
                elif current_algo == "mediapipe":
                    # 纯几何模式 (极快，但只能认出大表情)
                    res = get_mediapipe_emotion(land)
                    raw_emotion = res if res != "Unknown" else "Neutral"
                    emotion_history.append(raw_emotion)
                    
                elif current_algo == "hybrid":
                    # 混合级联模式：性能与精度的黄金比例
                    mp_res = get_mediapipe_emotion(land)
                    if mp_res != "Unknown":
                        raw_emotion = mp_res
                        emotion_history.append(raw_emotion)
                    else:
                        # 没大表情时，每 5 帧才跑一次耗时的 CNN
                        if frame_count % 5 == 0:
                            raw_emotion = get_pytorch_emotion(image, land)
                            emotion_history.append(raw_emotion)
                            
                # 滑动窗口平滑：取最近 5 帧的众数
                if len(emotion_history) > 0:
                    current_emotion = max(set(emotion_history), key=emotion_history.count)

            # --- 压缩图像并通过 WebSocket 发送 ---
            # 质量 70 是清晰度与延迟的完美平衡点
            _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 70])
            
            payload = {
                "emotion": current_emotion,
                "face_img": base64.b64encode(buffer).decode('utf-8')
            }
            await websocket.send(json.dumps(payload))
            
            # 防阻塞，让出 CPU
            await asyncio.sleep(0.01) 
    finally:
        cap.release()

async def main():
    print("🚀 混合级联视频流引擎已启动于 ws://0.0.0.0:8765")
    async with websockets.serve(track_face, "0.0.0.0", 8765):
        await asyncio.Future()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n服务器已停止")