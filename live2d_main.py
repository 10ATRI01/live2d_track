import cv2
import mediapipe as mp
import json
import asyncio
import websockets
import math

# 1. 初始化 Mediapipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True, # 必须为 True 才能获取眼球点
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

async def track_face(websocket):
    print("✅ Web前端已连接！开始传输数据...")
    cap = cv2.VideoCapture(0) # 如果报错，试着把 0 改成 1

    try:
        while cap.isOpened():
            success, image = cap.read()
            if not success: break

            # 图像预处理
            image = cv2.flip(image, 1) # 镜像转换，人往左动模型也往左
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_image)

            if results.multi_face_landmarks:
                land = results.multi_face_landmarks[0].landmark
                
                # --- 计算 Live2D 参数 (映射到 0 到 1 或 -30 到 30) ---
                
                # 1. 张嘴程度 (Mouth Open)
                # 核心点：13(上唇内侧), 14(下唇内侧)
                mouth_dist = abs(land[13].y - land[14].y)
                mouth_open = min(max(mouth_dist * 10, 0), 1.0) # 简单映射

                # 2. 眨眼 (Eye Blink)
                # 左眼：159, 145  右眼：386, 374
                eye_l_dist = abs(land[159].y - land[145].y)
                eye_r_dist = abs(land[386].y - land[374].y)
                # 正常睁眼大约 0.015-0.02，闭眼小于 0.005
                eye_l = 1.0 if eye_l_dist > 0.01 else 0.0
                eye_r = 1.0 if eye_r_dist > 0.01 else 0.0

                # 3. 头部转动 (Head Rotation)
                # 鼻尖点是 1，用它的坐标偏移来估算
                # Angle X (左右转): -30 到 30
                angle_x = (land[1].x - 0.5) * 60 
                # Angle Y (上下抬头): -30 到 30
                angle_y = (land[1].y - 0.5) * -60 

                # 4. 数据打包
                payload = {
                    "ParamMouthOpenY": mouth_open,
                    "ParamEyeOpenL": eye_l,
                    "ParamEyeOpenR": eye_r,
                    "ParamAngleX": angle_x,
                    "ParamAngleY": angle_y,
                }

                # 发送数据
                await websocket.send(json.dumps(payload))

            # 窗口显示 (调试用)
            cv2.imshow('Live2D Tracker Backend', image)
            if cv2.waitKey(1) & 0xFF == 27: break
            
            await asyncio.sleep(0.01) # 释放一下CPU

    finally:
        cap.release()
        cv2.destroyAllWindows()

async def main():
    print("🚀 WebSocket 服务端已启动: ws://localhost:8765")
    async with websockets.serve(track_face, "localhost", 8765):
        await asyncio.Future() # 永久运行

if __name__ == "__main__":
    asyncio.run(main())