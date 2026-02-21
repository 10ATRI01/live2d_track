import cv2
import mediapipe as mp
import json
import asyncio
import websockets

# --- 初始化 Mediapipe ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- 全局平滑变量 ---
prev_data = {
    "ParamAngleX": 0, "ParamAngleY": 0, "ParamAngleZ": 0,
    "ParamMouthOpenY": 0, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0
}
ALPHA = 0.25 

# 平滑处理函数
def get_smooth(key, val, min_val, max_val):
    clamped = max(min(val, max_val), min_val)
    prev_data[key] = prev_data[key] + ALPHA * (clamped - prev_data[key])
    return prev_data[key]

# --- 核心逻辑函数 (必须是 async def) ---
async def track_face(websocket):
    print("✅ 客户端已连接")
    cap = cv2.VideoCapture(0) # 如果打不开，尝试换成 1
    
    try:
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                break

            image = cv2.flip(image, 1)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_image)

            if results.multi_face_landmarks:
                land = results.multi_face_landmarks[0].landmark
                
                # 计算原始值
                raw_x = (land[1].x - 0.5) * 100 
                raw_y = (land[1].y - 0.5) * -100 
                raw_z = (land[159].y - land[386].y) * 600
                
                mouth_dist = abs(land[13].y - land[14].y)
                raw_mouth = (mouth_dist - 0.005) / (0.04 - 0.005) 

                dist_l = abs(land[159].y - land[145].y)
                dist_r = abs(land[386].y - land[374].y)
                raw_eye_l = (dist_l - 0.012) / (0.025 - 0.012)
                raw_eye_r = (dist_r - 0.012) / (0.025 - 0.012)

                val_y = get_smooth("ParamAngleY", raw_y, -30, 30)
                # 生成平滑后的 Payload
                payload = {
                    "ParamAngleX":      get_smooth("ParamAngleX", raw_x, -30, 30),
                    "ParamAngleY":      get_smooth("ParamAngleY", raw_y, -30, 30),
                    "ParamAngleZ":      get_smooth("ParamAngleZ", raw_z, -30, 30),
                    "ParamEyeBallY": val_y / 30.0,     # 眼珠跟着看（增加灵动性）
                    "ParamBodyAngleY": val_y * 0.8,    # 身体也跟着大幅度动（视觉翻倍的关键！）
                    "ParamMouthOpenY":  get_smooth("ParamMouthOpenY", raw_mouth, 0, 1.0),
                    "ParamEyeLOpen":    get_smooth("ParamEyeLOpen", raw_eye_l, 0, 1.0),
                    "ParamEyeROpen":    get_smooth("ParamEyeROpen", raw_eye_r, 0, 1.0),
                }

                # --- 关键：这里的 await 必须在 async def 内 ---
                await websocket.send(json.dumps(payload))
                
               # \r 回到行首，:>5.1f 保证数字占位固定，防止抖动
            print(f"🎯 头部 X:{payload['ParamAngleX']:>5.1f} Y:{payload['ParamAngleY']:>5.1f} | 👀 眼睛 L:{payload['ParamEyeLOpen']:>4.2f} R:{payload['ParamEyeROpen']:>4.2f}    ", end="\r")
            cv2.imshow('Mediapipe Debug', image)
            if cv2.waitKey(1) & 0xFF == 27: break
            
            # 这里的 await 也是必须的，用来给系统让出执行权
            await asyncio.sleep(0.01)

    except Exception as e:
        print(f"\n❌ 出错: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

# --- 启动 WebSocket 服务器 ---
async def main():
    print("🚀 服务器启动在 ws://0.0.0.0:8765")
    async with websockets.serve(track_face, "0.0.0.0", 8765):
        await asyncio.Future()  # 保持运行

if __name__ == "__main__":
    asyncio.run(main())