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

def get_smooth(key, val, min_val, max_val):
    clamped = max(min(val, max_val), min_val)
    prev_data[key] = prev_data[key] + ALPHA * (clamped - prev_data[key])
    return prev_data[key]

# --- 新增：基于几何特征的表情识别 ---
# 新增一个全局计数器（放在函数外部）
print_counter = 0

import time

# 定义全局变量记录上次打印时间
last_print_time = 0

import time

last_print_time = 0

def detect_emotion(land):
    global last_print_time
    face_h = abs(land[10].y - land[152].y)
    if face_h <= 0: return "Normal"

    # --- 1. 使用与 Live2D 相同的归一化逻辑 ---
    # 计算左右眼原始距离
    dist_l = abs(land[159].y - land[145].y)
    dist_r = abs(land[386].y - land[374].y)
    
    # 模拟你发给渲染库的计算方式 (映射到 0.0 ~ 1.0)
    # 这里的 0.012 和 0.025 是你代码里的缩放基准
    eye_l_norm = (dist_l - 0.012) / (0.025 - 0.012)
    eye_r_norm = (dist_r - 0.012) / (0.025 - 0.012)
    
    # 取两眼平均值作为判定依据
    avg_eye_open = (eye_l_norm + eye_r_norm) / 2

    # --- 2. 其他特征点（保持整数 Score 方便观察） ---
    mh_score = int(abs(land[13].y - land[14].y) / face_h * 1000)
    mw_score = int(abs(land[61].x - land[291].x) / face_h * 1000)
    corner_score = int(((land[61].y + land[291].y) / 2 - land[0].y) / face_h * 1000)

    # --- 3. 判定逻辑 (根据你的要求：小于 0.3 一律睡觉) ---
    if avg_eye_open < 0.3:
        res = "Sleeping"
    elif avg_eye_open > 0.7 and mh_score > 50:
        res = "Surprise"
    elif mw_score > 250 and corner_score < 15:
        res = "Happy"
    elif corner_score > 45:
        res = "Sad"
    else:
        res = "Normal"

    # --- 4. 调试打印 (0.5秒一次，不刷屏) ---
    curr = time.time()
    if curr - last_print_time > 0.5:
        # 清晰展示归一化后的眼睛值，让你对比 Live2D
        print(f"\n[调试面板] 眼睛张开度(0-1): {avg_eye_open:.2f} | 结果: {res}")
        print(f"原始数据 -> 嘴高:{mh_score} 嘴宽:{mw_score} 嘴角:{corner_score}")
        last_print_time = curr

    return res
# --- 核心逻辑函数 ---
async def track_face(websocket):
    print("✅ 客户端已连接")
    # 树莓派5建议尝试 0，如果报错换成 -1
    cap = cv2.VideoCapture(0)
    
    # 降低分辨率以提升树莓派运行速度
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

    try:
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                break

            image = cv2.flip(image, 1)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_image)

            payload = {}

            if results.multi_face_landmarks:
                land = results.multi_face_landmarks[0].landmark
                
                # 计算表情文字
                current_emotion = detect_emotion(land)

                # 计算 Live2D 参数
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
                
                payload = {
                    "ParamAngleX":      get_smooth("ParamAngleX", raw_x, -30, 30),
                    "ParamAngleY":      val_y,
                    "ParamAngleZ":      get_smooth("ParamAngleZ", raw_z, -30, 30),
                    "ParamEyeBallY":    val_y / 30.0,
                    "ParamMouthOpenY":  get_smooth("ParamMouthOpenY", raw_mouth, 0, 1.0),
                    "ParamEyeLOpen":    get_smooth("ParamEyeLOpen", raw_eye_l, 0, 1.0),
                    "ParamEyeROpen":    get_smooth("ParamEyeROpen", raw_eye_r, 0, 1.0),
                    "emotion":          current_emotion # 发送给前端显示
                }

                await websocket.send(json.dumps(payload))
                
                # 终端实时预览
                # print(f"🎯 表情: {current_emotion:<15} | X:{payload['ParamAngleX']:>5.1f} Y:{payload['ParamAngleY']:>5.1f}", end="\r")

            # 在树莓派上建议注释掉下面两行，以节省 CPU
            # cv2.imshow('Mediapipe Debug', image)
            if cv2.waitKey(1) & 0xFF == 27: break
            
            await asyncio.sleep(0.01)

    except Exception as e:
        print(f"\n❌ 出错: {e}")
    finally:
        print("\n释放资源...")
        cap.release()
        cv2.destroyAllWindows()

# --- 启动 WebSocket 服务器 ---
async def main():
    print("🚀 服务器启动在 ws://0.0.0.0:8765")
    async with websockets.serve(track_face, "0.0.0.0", 8765):
        await asyncio.Future()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n服务器已停止")