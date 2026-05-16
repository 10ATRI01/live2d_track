import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
from PIL import Image

# 1. 初始化 TensorBoard
writer = SummaryWriter('runs/relu_demo')

# 2. 读取图片并进行一个简单的卷积（产生正负值）
img_path = './photo/ginka.jpg' 
img = Image.open(img_path).convert('L')
img_tensor = transforms.ToTensor()(img).unsqueeze(0)

# 定义一个边缘检测卷积核（会产生负数，因为核里有 -1, -2）
kernel = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
# 卷积后的原始输出 (未激活)
raw_features = torch.nn.functional.conv2d(img_tensor, kernel, padding=1)

# ==========================================
# 3. 定义 ReLU 非线性激活层
# ==========================================
# nn.ReLU(inplace=False)
# 如果设为 True，会直接修改输入内存，省内存（树莓派 5 推荐），但这里为了对比设为 False
relu_layer = nn.ReLU()

# 执行激活
activated_features = relu_layer(raw_features)

# ==========================================
# 4. 写入 TensorBoard 进行对比
# ==========================================
# 为了显示清晰，我们对未激活的图做归一化（包含负值的部分会变暗）
raw_show = (raw_features - raw_features.min()) / (raw_features.max() - raw_features.min())

writer.add_image('1. Raw Convolution (Contains Negative)', raw_show.squeeze(0), 0)
writer.add_image('2. After ReLU (Negative Zeros Out)', activated_features.squeeze(0), 0)

# 另外，我们画一下 ReLU 的函数曲线图给论文用
for x in range(-100, 101):
    input_val = torch.tensor([float(x)/10])
    output_val = relu_layer(input_val)
    writer.add_scalar('ReLU_Function_Curve', output_val, x)

writer.close()
print("✅ 完成！请运行: tensorboard --logdir=runs/relu_demo")