import numpy as np
import torch
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from scipy.ndimage import zoom
from PIL import Image

#
from PIL import Image
import torchvision.transforms as transforms
import torch

from models.model import DGMAANet #DGMAANet(3,2)
#/data0/cloud_mask/HRC_WHU/input/barren_11_a.png
# 输入图像路径 "/data0/rs_cd/GoogleBuilding_png/test/A/test10_1_1.png"

#parser.add_argument('--model_dir', default='./epochs/'+args.dataset_name+'/'+str(args.para1)+'_'+str(args.para2)+'/'+'netCD_epoch_best.pth', type=str, help='model save path')
dataset_name = 'GoogleBuilding'
para1 = '0.0001'
para2 = '1e-06'
model_dir = './epochs/'+dataset_name+'/'+(para1)+'_'+(para2)+'/'+'netCD_epoch_best.pth'

input_image_path  = "/data0/rs_cd/GoogleBuilding_png/train/A/test13_0_1.png"
input_image_path2 = "/data0/rs_cd/GoogleBuilding_png/train/B/test12_1_4.png"
# 图像预处理：调整大小和转为Tensor
transform = transforms.Compose([
    transforms.Resize((512, 512)),  # 调整大小到 512x512
    transforms.ToTensor()           # 转为 Tensor 并归一化到 [0, 1]
])
# 打开并处理图像
input_image_pil = Image.open(input_image_path).convert("RGB")  # 转换为 3 通道 RGB 图像
input_image_pil2 = Image.open(input_image_path2).convert("RGB")  # 转换为 3 通道 RGB 图像

input_image_tensor  = transform(input_image_pil).unsqueeze(0)  # 添加批处理维度 (1, 3, 512, 512)
input_image_tensor2 = transform(input_image_pil2).unsqueeze(0)  # 添加批处理维度 (1, 3, 512, 512)
print(f"Processed input tensor shape: {input_image_tensor.shape}")

model = CDNet = CDNet = DGMAANet(3,2)
netCD = model
netCD.load_state_dict(torch.load(model_dir))
netCD.eval()


# 模拟模型输出: 假设输入图像为 (1, 3, 512, 512)
input_image = input_image_tensor
input_image2 = input_image_tensor2
model_output = model(input_image,input_image2)[-1].detach()
model_output = model_output  # 模型输出模拟
print("model_output.shape",model_output.shape)
# 提取嵌入数据 (移除 batch 维度)
embedding = model_output[0].numpy()  # 形状: (256, 32, 32)

# 将 (256, 32, 32) 展平为 (1024, 256)
flattened = embedding.reshape(embedding.shape[0], -1).T  # 形状: (1024, 256)

# PCA降维到3维
pca = PCA(n_components=3)
embedding_pca = pca.fit_transform(flattened)  # 形状: (1024, 3)

# 重新调整到 (32, 32, 3)
embedding_pca_image = embedding_pca.T.reshape(3, 16, 16).transpose(1, 2, 0)  # (32, 32, 3)

# 插值到输入分辨率 (512x512)
upsampled_embedding = zoom(embedding_pca_image, (512/16, 512/16, 1), order=5)  # (512, 512, 3)

# 归一化嵌入图像 (到 0-255 范围)
normalized_embedding = (upsampled_embedding - upsampled_embedding.min()) / (upsampled_embedding.max() - upsampled_embedding.min())
normalized_embedding = (normalized_embedding * 255).astype(np.uint8)

# 处理输入图像 (归一化到 0-1 范围)
input_image_np = input_image[0].numpy().transpose(1, 2, 0)  # 转为 (512, 512, 3)
input_image_normalized = (input_image_np - input_image_np.min()) / (input_image_np.max() - input_image_np.min())

# 混合输入图像和嵌入 (透明度控制)
alpha = 0.85  # 嵌入图像的透明度
combined_image = (1 - alpha) * input_image_normalized + alpha * (normalized_embedding / 255.0)

# 保存混合图像
combined_image_uint8 = (combined_image * 255).astype(np.uint8)  # 转回 0-255 范围
output_path = "./notrain_embedding_visualization.png"
Image.fromarray(combined_image_uint8).save(output_path)


