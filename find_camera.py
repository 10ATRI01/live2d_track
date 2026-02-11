import cv2

def test_cameras():
    # 尝试从 0 扫到 5，看看哪个是 Action 4
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) # 使用 DSHOW 模式更适合外接设备
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                cv2.imshow(f"Camera Index {i}", frame)
                print(f"序号 {i} 运行正常，请查看窗口画面是不是 Action 4")
            cap.release()
        else:
            print(f"序号 {i} 未开启")
    
    print("按任意键退出...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_cameras()
