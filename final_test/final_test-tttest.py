import numpy as np
import scipy.io as sio
import torch
from sklearn import preprocessing
from SamMapperMix import SamMapperMix
import matplotlib.pyplot as plt
from PIL import Image
from tifffile import tifffile

# Device configuration
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Load data
data_mat = tifffile.imread('../pythonProject/cut_2.tif') # (2106, 2009, 150)

# Model parameters
chunk_height = 1024
chunk_width = 1024
chunk_bands = 330
class_count = 7

# Initialize model
model = SamMapperMix(
    chunk_height, 
    chunk_width, 
    chunk_bands, 
    class_count,
    3,  # stage_num
    1,  # mix_block_num
    4,  # msc_head_num
    4,  # msa_head_num
    1.0/3.0,  # channel_ratio
    144  # superpixel_scale
).to(device)

model.load_state_dict(torch.load('model/ZY_HHK_2021_best_model.pt'))
model.eval()

def preprocess(chunk):
    """Preprocess the input chunk"""
    h, w, b = chunk.shape
    chunk = np.reshape(chunk, (h*w, b))
    chunk = preprocessing.StandardScaler().fit_transform(chunk)
    return np.reshape(chunk, (h, w, b))

full_data = preprocess(data_mat)

def create_weight_map(h, w, fade_ratio=0.25):
    """
    Create weight map with higher weights in center and lower weights at edges
    """
    weight = np.ones((h, w), dtype=np.float32)
    
    # Calculate fade size
    fade_h = max(1, int(h * fade_ratio))
    fade_w = max(1, int(w * fade_ratio))
    
    # Apply gradient weights at edges
    for i in range(fade_h):
        factor = (i + 1) / fade_h
        weight[i, :] *= factor
        weight[-(i+1), :] *= factor
    
    for j in range(fade_w):
        factor = (j + 1) / fade_w
        weight[:, j] *= factor
        weight[:, -(j+1)] *= factor
    
    return weight

def visualize_input_output(input_tensor, pred_prob, chunk_idx):
    """
    可视化输入和输出数据
    """
    # 可视化输入 - 对第三个维度求平均
    input_mean = np.mean(input_tensor.cpu().numpy(), axis=2)
    
    # 可视化输出 - 取概率最大的类别
    output_pred = np.argmax(pred_prob, axis=2) + 1
    
    # 创建可视化图像
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 输入可视化
    im1 = axes[0].imshow(input_mean, cmap='viridis')
    axes[0].set_title(f'Input Tensor (Mean of Channels) - Chunk {chunk_idx}')
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    
    # 输出可视化
    im2 = axes[1].imshow(output_pred, cmap='tab10', vmin=1, vmax=class_count)
    axes[1].set_title(f'Prediction Probabilities - Chunk {chunk_idx}')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(f'chunk_{chunk_idx}_visualization—pth50.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Chunk {chunk_idx} visualization saved as chunk_{chunk_idx}_visualization.png")

def chunk_and_predict_improved(full_data, chunk_h, chunk_w, chunk_b, overlap_ratio=0.3):
    """
    Improved chunked prediction with overlap strategy to reduce boundary artifacts
    """
    full_h, full_w, full_b = full_data.shape
    
    print(f"Processing image of size: {full_h} x {full_w} x {full_b}")
    print(f"Using chunk size: {chunk_h} x {chunk_w} x {chunk_b}")
    print(f"Overlap ratio: {overlap_ratio}")
    
    # Calculate overlap size
    overlap_h = int(chunk_h * overlap_ratio)
    overlap_w = int(chunk_w * overlap_ratio)
    
    # Calculate step size
    step_h = chunk_h - overlap_h
    step_w = chunk_w - overlap_w
    
    # Calculate number of steps
    h_steps = int(np.ceil((full_h - overlap_h) / step_h)) if full_h > chunk_h else 1
    w_steps = int(np.ceil((full_w - overlap_w) / step_w)) if full_w > chunk_w else 1
    
    print(f"Number of chunks: {h_steps} x {w_steps} = {h_steps * w_steps}")
    
    # Initialize result arrays for probability accumulation
    full_pred_prob = np.zeros((class_count, full_h, full_w), dtype=np.float32)
    weight_map = np.zeros((full_h, full_w), dtype=np.float32)
    
    chunk_count = 0
    total_chunks = h_steps * w_steps
    
    for i in range(h_steps):
        for j in range(w_steps):
            chunk_count += 1
            
            # Calculate current chunk position
            h_start = i * step_h
            h_end = min(h_start + chunk_h, full_h)
            w_start = j * step_w
            w_end = min(w_start + chunk_w, full_w)
            
            # Calculate actual chunk size
            actual_h = h_end - h_start
            actual_w = w_end - w_start
            
            print(f"处理分块 [{i+1}/{h_steps}, {j+1}/{w_steps}] | "
                  f"位置: [{h_start}:{h_end}, {w_start}:{w_end}] | "
                  f"实际大小: {actual_h} x {actual_w}")
            
            # Extract data chunk
            chunk = full_data[h_start:h_end, w_start:w_end, :chunk_b].copy()
            
            # Handle boundary cases (padding if necessary)
            if chunk.shape[0] < chunk_h or chunk.shape[1] < chunk_w:
                pad_h = chunk_h - chunk.shape[0]
                pad_w = chunk_w - chunk.shape[1]
                chunk = np.pad(
                    chunk,
                    pad_width=((0, pad_h), (0, pad_w), (0, 0)),
                    mode='reflect'
                )
            
            # Preprocess
            processed = chunk
            
            # Convert to tensor
            input_tensor = torch.from_numpy(processed.astype(np.float32)).to(device)
            
            # Prediction
            with torch.no_grad():
                output, _ = model(input_tensor)
                
                # Convert to probabilities using softmax
                pred_prob = torch.softmax(output.view(-1, class_count), dim=1)
                pred_prob = pred_prob.view(input_tensor.shape[0], input_tensor.shape[1], class_count)
                pred_prob_np = pred_prob.cpu().numpy()
                
                # 可视化当前分块的输入和输出
                visualize_input_output(input_tensor, pred_prob_np, chunk_count)
                
                # Crop back to actual size (remove padding)
                pred_prob_np = pred_prob_np[:actual_h, :actual_w, :]
                
                # Create weight map for current chunk
                chunk_weight = create_weight_map(actual_h, actual_w, fade_ratio=0.25)
                
                # Accumulate predictions with weights
                for c in range(class_count):
                    full_pred_prob[c, h_start:h_end, w_start:w_end] += pred_prob_np[:, :, c] * chunk_weight
                
                # Accumulate weights
                weight_map[h_start:h_end, w_start:w_end] += chunk_weight
    
    print("Finalizing predictions...")
    
    # Normalize by accumulated weights
    weight_map[weight_map == 0] = 1  # Avoid division by zero
    for c in range(class_count):
        full_pred_prob[c] = full_pred_prob[c] / weight_map
    
    # Convert probabilities to class labels
    final_pred = np.argmax(full_pred_prob, axis=0) + 1  # +1 because classes start from 1
    
    # 可视化最终结果
    visualize_final_results(full_data, final_pred, class_count)
    
    print("Prediction completed!")
    return final_pred

def visualize_final_results(full_data, final_pred, class_count):
    """
    可视化最终的全图结果
    """
    # 创建输入数据的可视化（对通道维度求平均）
    input_mean = np.mean(full_data, axis=2)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 输入可视化
    im1 = axes[0].imshow(input_mean, cmap='viridis')
    axes[0].set_title('Full Input Image (Mean of Channels)')
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    
    # 输出可视化
    im2 = axes[1].imshow(final_pred, cmap='tab10', vmin=1, vmax=class_count)
    axes[1].set_title('Final Prediction Map')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig('prediction.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Final visualization saved as final_full_visualization.png")

# Execute improved chunked prediction
full_prediction = chunk_and_predict_improved(
    full_data, 
    chunk_h=chunk_height,
    chunk_w=chunk_width,
    chunk_b=chunk_bands,
    overlap_ratio=0.3
)

# Save results
sio.savemat('prediction.mat', {'prediction': full_prediction})

# Save as PNG
def save_as_png(prediction, filename="prediction.png"):
    if prediction.max() > 0:
        img_data = (prediction * (255 / prediction.max())).astype(np.uint8)
    else:
        img_data = prediction.astype(np.uint8)
    Image.fromarray(img_data).save(filename)
    print(f"PNG图像已保存: {filename}")

save_as_png(full_prediction, "prediction.png")

# Save as TIFF
tifffile.imwrite('full_prediction.tiff', full_prediction)

plt.figure(figsize=(12, 10))
plt.imshow(full_prediction, cmap='tab10', vmin=1, vmax=class_count)
plt.colorbar()
plt.title("Improved Prediction Map")
plt.savefig("prediction.png", dpi=300, bbox_inches='tight')
plt.show()