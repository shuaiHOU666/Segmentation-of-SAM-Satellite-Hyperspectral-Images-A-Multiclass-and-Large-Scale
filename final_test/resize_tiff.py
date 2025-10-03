import tifffile
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os

# 定义目标尺寸
h, w = 1050, 1219

# 读取 TIFF 文件
img = tifffile.imread('./data/cut_2.tif')[ :, :,:108]

# 检查数据形状 (bands, height, width)
print("原始图像形状:", img.shape)  # (108, H, W)

# 创建保存结果的文件夹
output_dir = './output'
os.makedirs(output_dir, exist_ok=True)

im_tiff = []
for i in range(img.shape[2]):
    # 获取单个波段
    im = img[:,:,i]  # 形状为 (H, W)

    # 调整尺寸到目标大小
    im_resized = Image.fromarray(im).resize((w, h), Image.Resampling.LANCZOS)
    im_resized = np.array(im_resized)

    im_tiff.append(im_resized)

    # # 可视化每个波段
    # plt.figure(figsize=(10, 8))
    # plt.imshow(im_resized, cmap='viridis')
    # plt.colorbar()
    # plt.title(f'Band {i + 1} - Resized to {h}x{w}')
    # plt.show()
    # # plt.savefig(f'{output_dir}/band_{i + 1:03d}.png', dpi=150, bbox_inches='tight')
    # # plt.close()

    print(f"处理波段 {i + 1}: 原始形状 {im.shape} -> 调整后形状 {im_resized.shape}")


# 转换为numpy数组
im_tiff_array = np.array(im_tiff)
import pdb;pdb.set_trace()
print(im_tiff_array.shape)
print(f"最终数组形状: {im_tiff_array.shape}")  # (1050, 1219,108)

# 保存调整后的数据
# 保存为多页TIFF
tifffile.imwrite(f'{output_dir}/resized_bands.tif', im_tiff_array)
print(f"已保存多页TIFF: {output_dir}/resized_bands.tif")

# # 保存为numpy文件
# np.save(f'{output_dir}/resized_bands.npy', im_tiff_array)
# print(f"已保存numpy文件: {output_dir}/resized_bands.npy")