import sys
import numpy as np

print("--- 环境检查 ---")
print(f"Python 路径: {sys.executable}")
print(f"Numpy 版本: {np.__version__}")

try:
    import mediapipe as mp
    print("1. Mediapipe 基础包导入成功")
    
    # 尝试直接从底层路径导入
    from mediapipe.python.solutions import face_mesh as mp_face_mesh
    print("2. Mediapipe FaceMesh 模块导入成功")
    
    # 尝试初始化一次
    test = mp_face_mesh.FaceMesh(static_image_mode=True)
    print("3. Mediapipe 引擎启动成功")
    
except Exception as e:
    print(f"❌ 错误详情: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()