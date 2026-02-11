import cv2
import mediapipe as mp
import json
import asyncio
import websockets
import math


print("test111111111111111111111111111111111111111111111111")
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
    # 尝试序号 0, 1, 2。如果是 Action4，请确保它在相机屏幕上显示为“Webcam”
    cap = cv2.VideoCapture(0) 

    try:
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("❌ 警告：无法从摄像头获取画面，请检查连接或序号")
                break

            # 预处理
            image = cv2.flip(image, 1)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_image)

            # --- 核心诊断：不管有没有脸，都打印一行状态 ---
            if not results.multi_face_landmarks:
                # 这一行如果一直在刷，说明摄像头有画面，但 Mediapipe 没认出这是张脸
                print("☁️ [状态] 摄像头正常，但未检测到人脸... 请离近点或调亮灯光", end="\r")
            else:
                land = results.multi_face_landmarks[0].landmark
                
                # 计算数据... (保持你之前的逻辑)
                angle_x = (land[1].x - 0.5) * 250 
                angle_y = (land[1].y - 0.5) * -250 
                
                # 只要识别到脸，这里就会疯狂刷屏
                print(f"🎯 [锁定人脸] X: {angle_x:>5.1f} | Y: {angle_y:>5.1f}        ", end="\r")

                payload = {
                    "ParamAngleX": max(min(angle_x, 30), -30),
                    "ParamAngleY": max(min(angle_y, 30), -30),
                    "ParamMouthOpenY": min(max(abs(land[13].y - land[14].y) * 20, 0), 1.0),
                    "ParamEyeLOpen": 1.0 if abs(land[159].y - land[145].y) > 0.015 else 0.0,
                    "ParamEyeROpen": 1.0 if abs(land[386].y - land[374].y) > 0.015 else 0.0,
                }
                await websocket.send(json.dumps(payload))

            # --- 强制弹出窗口！ ---
            # 如果没有这个窗口，你根本不知道摄像头拍到的是什么（可能是黑屏，或者是你的膝盖）
            cv2.imshow('Mediapipe Debug Window', image)
            
            # 按 ESC 退出
            if cv2.waitKey(1) & 0xFF == 27: break
            await asyncio.sleep(0.01)

    except Exception as e:
        print(f"\n❌ 运行错误: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

async def main():
    print("🚀 WebSocket 服务端已启动: ws://localhost:8765")
    async with websockets.serve(track_face, "localhost", 8765):
        await asyncio.Future() # 永久运行

if __name__ == "__main__":
    asyncio.run(main())