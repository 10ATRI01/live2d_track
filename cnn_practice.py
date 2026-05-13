import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from PIL import Image
import torchvision.transforms as transforms

# 1. 初始化 TensorBoard
writer = SummaryWriter('runs/pool_demo')

# 2. 读取图片 (建议用一张人脸图)
img_path = './photo/ginka.jpg' 
try:
    img = Image.open(img_path).convert('RGB')
except FileNotFoundError:
    print("找不到图片，请检查路径")
    exit()

# 转为 Tensor: [3, H, W]
transform = transforms.ToTensor()
img_tensor = transform(img)
img_batch = img_tensor.unsqueeze(0) # 增加 Batch 维度: [1, 3, H, W]

# 3. 定义最大池化层
# kernel_size=3: 窗口大小 3x3
# ceil_mode=False: 不够 3x3 的边缘直接舍弃
# 注意：在 PyTorch 中，MaxPool 的 stride(步长) 默认等于 kernel_size
# 也就是说，窗口每跳一下就是 3 个像素，这样图片长宽都会缩小到原来的 1/3
max_pool = nn.MaxPool2d(kernel_size=10, ceil_mode=False)

# 4. 执行池化
output = max_pool(img_batch)

# 5. 打印尺寸变化 (这在毕设里很重要)
print(f"原图尺寸: {img_batch.shape}")
print(f"池化后尺寸: {output.shape}")

# 6. 写入 TensorBoard
writer.add_image('1. Original Image', img_tensor, 0)
# 注意：池化后的图片分辨率变低了，TensorBoard 会把它拉伸显示，你会看到明显的像素块
writer.add_image('2. After MaxPool (10*10)', output.squeeze(0), 0)

writer.close()
print("✅ 完成！请运行: tensorboard --logdir=runs/pool_demo")