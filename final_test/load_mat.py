import scipy.io as sio
import tifffile
import numpy as np

path1 = './data/GF5B_AHSI_E118.7_N37.2_20241216_017424_L10000708001_VN.mat'
path2 = './data/GF5B_AHSI_E118.7_N37.2_20241216_017424_L10000708001_VN.tif'

# 正确读取 .mat 文件
mat_data = sio.loadmat(path1)
tiff_data = tifffile.imread(path2)

# 查看 .mat 文件内容
print("=== MAT 文件内容 ===")
print(f"MAT 文件中的变量: {list(mat_data.keys())}")

# 通常 .mat 文件中的主要数据存储在特定变量名中
for key in mat_data.keys():
    if not key.startswith('__'):  # 跳过系统变量
        data = mat_data[key]
        print(f"\n变量 '{key}' 的类型: {type(data)}")
        if isinstance(data, np.ndarray):
            print(f"数组形状: {data.shape}")
            print(f"数据类型: {data.dtype}")
            print(f"数据范围: [{data.min():.4f}, {data.max():.4f}]")

print("\n=== TIFF 文件内容 ===")
print(f"TIFF 数据类型: {type(tiff_data)}")
print(f"TIFF 数组形状: {tiff_data.shape}")
print(f"TIFF 数据类型: {tiff_data.dtype}")
print(f"TIFF 数据范围: [{tiff_data.min():.4f}, {tiff_data.max():.4f}]")

# 如果两者都是数组，比较它们的相似性
if isinstance(tiff_data, np.ndarray) and any(
        isinstance(mat_data[key], np.ndarray) for key in mat_data if not key.startswith('__')):
    mat_array = None
    for key in mat_data.keys():
        if not key.startswith('__') and isinstance(mat_data[key], np.ndarray):
            mat_array = mat_data[key]
            break

    if mat_array is not None and mat_array.shape == tiff_data.shape:
        print(f"\n=== 数据一致性检查 ===")
        print(f"形状是否一致: {mat_array.shape == tiff_data.shape}")
        # 可以选择比较部分数据
        print(f"平均值差异: {abs(mat_array.mean() - tiff_data.mean()):.6f}")