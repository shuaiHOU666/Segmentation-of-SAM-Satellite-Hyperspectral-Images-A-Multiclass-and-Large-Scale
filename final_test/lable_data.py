import tifffile
import matplotlib.pyplot as plt
import numpy as np

# 读取 TIFF 文件
img = tifffile.imread('./data/GF5B_AHSI_E118.7_N37.2_20241216_017424_L10000708001_VN.tif')

# 检查数据形状 (bands, height, width)
print("图像形状:", img.shape)  # (130, H, W)
from sklearn.decomposition import PCA

# 重塑数据为 (H*W, 130)
h, w = img.shape[1], img.shape[2]
data_2d = img.reshape(img.shape[0], -1).T  # 形状: (H*W, 130)

# PCA 降维到 3 个主成分
pca = PCA(n_components=8)
pca_result = pca.fit_transform(data_2d)
pca_image = pca_result.reshape(h, w, 3)  # 形状: (H, W, 3)

# 归一化并显示
pca_image = (pca_image - pca_image.min()) / (pca_image.max() - pca_image.min())
plt.figure(figsize=(10, 10))
plt.imshow(pca_image)
plt.title('PCA (First 3 Components)')
plt.show()