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
data_mat = tifffile.imread('./original_final.tif') # (2106, 2009, 150)


# Model parameters
chunk_height = 1024
chunk_width = 1024
chunk_bands = 308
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

# ({dataset_name}_mode")
# dataset_name = "HHSJZ_25-9-5_1500_7"
dataset_name = "9-26"
for i in range(5,101,5):
    print(i)
    model.load_state_dict(torch.load(f'./model/{dataset_name}_model_{i}.pt'))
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

    def chunk_and_predict_improved(full_data, chunk_h, chunk_w, chunk_b, overlap_ratio=0.3):
        """
        Improved chunked prediction with overlap strategy to reduce boundary artifacts
        """
        full_data = full_data.transpose(1,2,0) # 如果输入是（b,w,h）的话
        full_h, full_w, full_b = full_data.shape

        print(f"Processing image of size: {full_h} x {full_w} x {full_b}")
        print(f"Using chunk size: {chunk_h} x {chunk_w} x {chunk_b}")
        print(f"Overlap ratio: {overlap_ratio}")
        
        # import pdb;pdb.set_trace()
        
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
        # full_pred_prob = np.zeros((class_count, full_h, full_w), dtype=np.float32)
        full_pred_prob = np.zeros((full_h, full_w), dtype=np.float32)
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
                    # 
                    # pred_prob = torch.softmax(output.view(-1, class_count), dim=1)
                    
                    souput = torch.softmax(output, dim=1)
                    pred_prob = torch.argmax(souput, dim=1).view(input_tensor.shape[0], input_tensor.shape[1])
                    # print(
                    # pred_prob = pred_prob.view(input_tensor.shape[0], input_tensor.shape[1], class_count)
                    pred_prob = pred_prob.cpu().numpy()
                    print(np.unique(pred_prob))

                    # Crop back to actual size (remove padding)
                    pred_prob = pred_prob[:actual_h, :actual_w]
                    # import pdb;pdb.set_trace()
                    
                    # # Create weight map for current chunk
                    # chunk_weight = create_weight_map(actual_h, actual_w, fade_ratio=0.25)

#                     # Accumulate predictions with weights
#                     for c in range(class_count):
                        
#                         full_pred_prob[c, h_start:h_end, w_start:w_end] += pred_prob[:, :, c] * chunk_weight

#                     # Accumulate weights
#                     weight_map[h_start:h_end, w_start:w_end] += chunk_weight
                    
                    
                    full_pred_prob[h_start:h_end, w_start:w_end] = pred_prob[:, :]  #* chunk_weight
                    # # Accumulate weights
                    # weight_map[h_start:h_end, w_start:w_end] += chunk_weight
                        

        print("Finalizing predictions...")

        # Normalize by accumulated weights
        # weight_map[weight_map == 0] = 1  # Avoid division by zero
        # for c in range(class_count):
        #     full_pred_prob[c] = full_pred_prob[c] / weight_map

        # Convert probabilities to class labels
        final_pred = full_pred_prob
        # np.argmax(full_pred_prob, axis=0)  # +1 because classes start from 1

        print("Prediction completed!")
        return final_pred

    # Execute improved chunked prediction
    full_prediction = chunk_and_predict_improved(
        full_data, 
        chunk_h=chunk_height,  # 1050
        chunk_w=chunk_width,   # 1219
        chunk_b=chunk_bands,   # 308 
        overlap_ratio=0.3      # 30% overlap between chunks
    )

    # Save results
    sio.savemat(f'{dataset_name}_improved_full_prediction.mat', {'prediction': full_prediction})

    # Save as PNG - 保持你原来的函数
    def save_as_png(prediction, filename="prediction.png"):
        if prediction.max() > 0:
            img_data = (prediction * (255 / prediction.max())).astype(np.uint8)
        else:
            img_data = prediction.astype(np.uint8)
        Image.fromarray(img_data).save(filename)
        print(f"PNG图像已保存: {filename}")

    save_as_png(full_prediction, f"{dataset_name}_improved_prediction{i}.png")

    # full_prediction #save as tiff , output 
    tifffile.imwrite(f'{dataset_name}_full_prediction{i}.tiff', full_prediction)

    plt.figure(figsize=(12, 10))

    n_clusters=7

    from matplotlib.colors import ListedColormap
    # 创建自定义颜色映射（6种颜色）
    jet_colors = plt.cm.jet(np.linspace(0, 1, n_clusters))
    jet_cmap = ListedColormap(jet_colors)
    im = plt.imshow(full_prediction, cmap=jet_cmap)
    # 添加颜色条
    cbar = plt.colorbar(im, ticks=range(n_clusters))
    # cbar.set_label('类别', fontsize=12)
    plt.title("Improved Prediction Map")
    # 添加网格（可选）
    plt.grid(False)
    # 调整布局
    plt.tight_layout()
    plt.savefig(f"{dataset_name}_improved_prediction_plot{i}.png", dpi=300, bbox_inches='tight')
