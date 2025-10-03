# coding=utf-8
from time import perf_counter as clock
import numpy as np
import scipy.io as sio
from sklearn import preprocessing
import torch
import cv2
import argparse
import os
import gc
import matplotlib.pyplot as plt
from tifffile import tifffile

import SamMapperMix
from utils_loss import get_Samples_GT, GT_To_One_Hot, evaluate_performance, compute_loss, Draw_Classification_Map

def visualize_model_outputs(net_input, output, train_samples_gt_onehot, class_count=7):
    """
    可视化模型输入、输出和真实标签
    
    参数:
    net_input: torch.Tensor, 形状为 [H, W, C] 或 [H, W]
    output: torch.Tensor, 形状为 [H*W, class_count]
    train_samples_gt_onehot: torch.Tensor, 形状为 [H*W, class_count]
    class_count: int, 类别数量
    """
    # 获取输入数据的形状信息
    if len(net_input.shape) == 3:
        H, W, C = net_input.shape
        # 计算输入数据的均值 (H, W, C) -> (H, W)
        input_mean = net_input.mean(dim=2).cpu().numpy()
    else:
        H, W = net_input.shape
        input_mean = net_input.cpu().numpy()
        C = 1
    
    # 计算预测结果
    pred_prob = torch.softmax(output, dim=1)
    pred_labels = torch.argmax(pred_prob, dim=1)
    
    gt_labels = torch.argmax(torch.softmax(train_samples_gt_onehot, dim=1), dim=1)
    
    # 重塑为2D图像格式 (H, W)
    pred_map = pred_labels.view(H, W).cpu().numpy()
    gt_map = gt_labels.view(H, W).cpu().numpy()
    
    # 创建可视化
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 输入数据（灰度图）
    im1 = axes[0, 0].imshow(input_mean, cmap='gray', aspect='auto')
    axes[0, 0].set_title(f'Input Data ({H}x{W}x{C})\nMean across {C} channels')
    axes[0, 0].set_xlabel('Width')
    axes[0, 0].set_ylabel('Height')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # 2. 预测标签（viridis色彩映射）
    im2 = axes[0, 1].imshow(pred_map, cmap='viridis', aspect='auto', 
                           vmin=0, vmax=class_count-1)
    axes[0, 1].set_title('Predicted Labels\n(0 to {})'.format(class_count-1))
    axes[0, 1].set_xlabel('Width')
    axes[0, 1].set_ylabel('Height')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # 3. 真实标签（viridis色彩映射）
    im3 = axes[1, 0].imshow(gt_map, cmap='viridis', aspect='auto', 
                           vmin=0, vmax=class_count-1)
    axes[1, 0].set_title('Ground Truth Labels\n(0 to {})'.format(class_count-1))
    axes[1, 0].set_xlabel('Width')
    axes[1, 0].set_ylabel('Height')
    plt.colorbar(im3, ax=axes[1, 0])
    
    # 4. 差异图（显示预测与真实标签的差异）
    diff_map = np.where(pred_map != gt_map, 1, 0)
    im4 = axes[1, 1].imshow(diff_map, cmap='Reds', aspect='auto')
    axes[1, 1].set_title('Prediction Errors\n(Red=Error)')
    axes[1, 1].set_xlabel('Width')
    axes[1, 1].set_ylabel('Height')
    plt.colorbar(im4, ax=axes[1, 1])
    
    plt.tight_layout()
    
    # 计算准确率和统计信息
    accuracy = (pred_map == gt_map).mean() * 100
    total_pixels = H * W
    
    print("=" * 60)
    print("MODEL OUTPUT VISUALIZATION SUMMARY")
    print("=" * 60)
    print(f"Input shape: {net_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Ground truth shape: {train_samples_gt_onehot.shape}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Total pixels: {total_pixels}")
    print(f"Prediction probability range: [{pred_prob.min().item():.6f}, {pred_prob.max().item():.6f}]")
    
    # 显示每个类别的统计信息
    print("\nClass distribution in predictions:")
    unique_pred, counts_pred = np.unique(pred_map, return_counts=True)
    for cls, count in zip(unique_pred, counts_pred):
        percentage = count / total_pixels * 100
        print(f"  Class {int(cls)}: {count:>8} pixels ({percentage:6.2f}%)")
    
    print("\nClass distribution in ground truth:")
    unique_gt, counts_gt = np.unique(gt_map, return_counts=True)
    for cls, count in zip(unique_gt, counts_gt):
        percentage = count / total_pixels * 100
        print(f"  Class {int(cls)}: {count:>8} pixels ({percentage:6.2f}%)")
    
    # 显示错误统计
    error_count = np.sum(diff_map)
    print(f"\nError statistics:")
    print(f"  Total errors: {error_count} pixels ({error_count/total_pixels*100:.2f}%)")
    
    return fig, accuracy

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 分块参数
BLOCK_SIZE = 512  # 分块大小
OVERLAP = 64      # 重叠区域大小

# def process_image_in_blocks(data, gt, net, device, block_size=512, overlap=64):
#     """
#     分块处理大图像
#     """
#     height, width, bands = data.shape
#     output_blocks = []
#     # data and gt is all [2504 x 2273 x 330] , but need chunck and input is : 1024 x 1024 x 330 
#     # 计算分块数量
#     num_blocks_h = (height + block_size - 1) // block_size
#     num_blocks_w = (width + block_size - 1) // block_size
    
#     print(f"将图像分块处理: {num_blocks_h}×{num_blocks_w} 个块, 每块大小: {block_size}×{block_size}")
    
#     for i in range(num_blocks_h):
#         row_blocks = []
#         for j in range(num_blocks_w):
#             # 计算当前块的起始和结束位置（考虑重叠）
#             start_h = max(0, i * block_size - overlap)
#             end_h = min(height, (i + 1) * block_size + overlap)
#             start_w = max(0, j * block_size - overlap)
#             end_w = min(width, (j + 1) * block_size + overlap)
            
#             # 提取当前块
#             block_data = data[start_h:end_h, start_w:end_w, :]
#             block_gt = gt[start_h:end_h, start_w:end_w]
            
#             print(f"处理块 ({i},{j}): {block_data.shape}")
            
#             # 处理当前块
#             with torch.no_grad():
#                 block_data_norm = block_data 
#                 #preprocess_block(block_data)
                
#                 block_input = torch.from_numpy(block_data_norm.astype(np.float32)).to(device)
                
#                 # 网络推理
#                 # there is a fault : 
#                 output, _ = net(block_input)
                
#                 # 提取中心区域（去除重叠部分）
#                 output_center = extract_center_region(output, block_size, overlap, 
#                                                      start_h, end_h, start_w, end_w, height, width)
                
#                 row_blocks.append(output_center.cpu())
            
#             # 清理内存
#             torch.cuda.empty_cache()
#             gc.collect()
        
#         # 拼接一行块
#         if row_blocks:
#             row_blocks = torch.cat(row_blocks, dim=2)
#             output_blocks.append(row_blocks)
    
#     # 拼接所有块
#     if output_blocks:
#         final_output = torch.cat(output_blocks, dim=1)
#         return final_output
    
#     return None

def process_image_in_blocks(data, gt, net, device, block_size=1024, overlap=64):
    """
    分块处理大图像
    """
    height, width, bands = data.shape
    output_blocks = []
    
    # 计算分块数量
    num_blocks_h = (height + block_size - 1) // block_size
    num_blocks_w = (width + block_size - 1) // block_size
    
    print(f"将图像分块处理: {num_blocks_h}×{num_blocks_w} 个块, 每块大小: {block_size}×{block_size}")
    
    for i in range(num_blocks_h):
        row_blocks = []
        for j in range(num_blocks_w):
            # 计算当前块的起始和结束位置（考虑重叠）
            start_h = max(0, i * block_size - overlap)
            end_h = min(height, (i + 1) * block_size + overlap)
            start_w = max(0, j * block_size - overlap)
            end_w = min(width, (j + 1) * block_size + overlap)
            
            # 提取当前块
            block_data = data[start_h:end_h, start_w:end_w, :]
            
            print(f"处理块 ({i},{j}): {block_data.shape}")
            
            # 处理当前块
            with torch.no_grad():
                block_data_norm = preprocess_block(block_data)
                
                # 调整维度顺序为 [bands, height, width]
                block_input = torch.from_numpy(block_data_norm.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
                
                # 网络推理
                output, _ = net(block_input)
                
                # 提取中心区域（去除重叠部分）
                output_center = extract_center_region(output, block_size, overlap, 
                                                     start_h, end_h, start_w, end_w, height, width)
                
                row_blocks.append(output_center.cpu())
            
            # 清理内存
            torch.cuda.empty_cache()
            gc.collect()
        
        # 拼接一行块
        if row_blocks:
            row_blocks = torch.cat(row_blocks, dim=3)  # 沿宽度维度拼接
            output_blocks.append(row_blocks)
    
    # 拼接所有块
    if output_blocks:
        final_output = torch.cat(output_blocks, dim=2)  # 沿高度维度拼接
        return final_output
    
    return None

def preprocess_block(block_data):
    """预处理单个块的数据"""
    h, w, b = block_data.shape
    # 归一化
    block_data_flat = np.reshape(block_data, [h * w, b])
    scaler = preprocessing.StandardScaler()
    block_data_norm = scaler.fit_transform(block_data_flat)
    block_data_norm = np.reshape(block_data_norm, [h, w, b])
    return block_data_norm

def extract_center_region(output, block_size, overlap, start_h, end_h, start_w, end_w, total_h, total_w):
    """
    从输出块中提取中心区域（去除重叠部分）
    """
    h, w = output.shape[2], output.shape[3]
    
    # 计算有效区域
    valid_start_h = overlap if start_h > 0 else 0
    valid_end_h = h - overlap if end_h < total_h else h
    valid_start_w = overlap if start_w > 0 else 0
    valid_end_w = w - overlap if end_w < total_w else w
    
    # 提取中心区域
    center_region = output[:, :, valid_start_h:valid_end_h, valid_start_w:valid_end_w]
    
    return center_region

# 主代码
model_folder = 'model'
result_folder = 'results'

if not os.path.exists(model_folder):
    os.makedirs(model_folder)

if not os.path.exists(result_folder):
    os.makedirs(result_folder)

for (FLAG, curr_train_ratio, stage_num, mix_block_num, msc_head_num, msa_head_num, channel_ratio, superpixel_scale) in \
    [(5,30, 3,1,4,4, 1.0/3.0,144)]:

    print("参数:", FLAG, curr_train_ratio, stage_num, mix_block_num, msc_head_num, msa_head_num, channel_ratio, superpixel_scale)

    torch.cuda.empty_cache()
    gc.collect()
    
    OA_ALL = []; AA_ALL = []; KPP_ALL = []; AVG_ALL = []; Train_Time_ALL = []; Test_Time_ALL = []
    
    if curr_train_ratio < 1:
        samples_type = 'ratio' 
    else:
        samples_type = 'same_num'
    
    Seed_List = [111]  # 先用一个种子测试
    
    if FLAG == 5:
        data = tifffile.imread('./original_final.tif')
        # import pdb;pdb.set_trace()
        data = np.transpose(data, (1, 2, 0))
        gt = tifffile.imread('./label_final_2.tif')
        print(np.unique(gt))
        class_count = 7
        learning_rate = 5e-4
        max_epoch = 800  # 进一步减少epoch数量
        dataset_name = "9-26"

    print(f"数据形状: {data.shape}, GT形状: {gt.shape}, 唯一值: {np.unique(gt)}")

    # 只使用一小部分数据训练（例如中心区域）
    # 为了节省内存，使用数据的子集进行训练
    train_subset_size = 1024  # 训练使用的子集大小
    center_h = data.shape[0] // 2
    center_w = data.shape[1] // 2
    train_data_subset = data[center_h-train_subset_size//2:center_h+train_subset_size//2, 
                            center_w-train_subset_size//2:center_w+train_subset_size//2, :]
    train_gt_subset = gt[center_h-train_subset_size//2:center_h+train_subset_size//2, 
                        center_w-train_subset_size//2:center_w+train_subset_size//2]

    for curr_seed in Seed_List:
        torch.cuda.empty_cache()
        gc.collect()
        
        print(samples_type)
        
        
        # 使用子集进行训练
        train_samples_gt=train_gt_subset
        
        # , test_samples_gt = get_Samples_GT(curr_seed, train_gt_subset, class_count,curr_train_ratio, 1, samples_type)
        
        # print(np.unique(train_gt_subset),np.unique(train_samples_gt),np.unique(test_samples_gt))
        # import pdb;pdb.set_trace()
        
        m, n, d = train_data_subset.shape  
        height, width, bands = train_data_subset.shape  
        
        # 数据预处理（使用子集）
        train_data_flat = np.reshape(train_data_subset, [height * width, bands])
        scaler = preprocessing.StandardScaler()
        train_data_norm = scaler.fit_transform(train_data_flat)
        train_data_norm = np.reshape(train_data_norm, [height, width, bands])
        
        
        # 转换为onehot和mask
        
        
        train_samples_gt_onehot = GT_To_One_Hot(train_samples_gt, class_count)
        
        train_samples_gt_onehot = np.reshape(train_samples_gt_onehot, [-1, class_count]).astype(int)
        # train_samples_gt,train_samples_gt_onehot ; 
        # import pdb;pdb.set_trace()
        #train_samples_gt
        train_label_mask = np.zeros([m * n, class_count])
        temp_ones = np.ones([class_count])
        # import pdb;pdb.set_trace()
        train_samples_gt_flat = np.reshape(train_samples_gt, [m * n])
        for i in range(m * n):
            if train_samples_gt_flat[i] != 0:
                train_label_mask[i] = temp_ones

        # 转换为tensor
        train_samples_gt = torch.from_numpy(train_samples_gt.astype(np.float32)).to(device)
        train_samples_gt_onehot = torch.from_numpy(train_samples_gt_onehot.astype(np.float32)).to(device)
        print(train_samples_gt_onehot.unique())
        train_label_mask = torch.from_numpy(train_label_mask.astype(np.float32)).to(device)
        print(train_label_mask.unique())
        net_input = torch.from_numpy(train_data_norm.astype(np.float32)).to(device)

        # 创建网络（输入尺寸使用子集尺寸）
        net = SamMapperMix.SamMapperMix(height, width, bands, class_count, stage_num, 
                                      mix_block_num, msc_head_num, msa_head_num, 
                                      channel_ratio, superpixel_scale) 
        # net.load_state_dict(torch.load(f'./model/HHSJZ_25-9-22_2_model_100.pt'))
        # net.eval()
        
        net.to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
        
        
        # 训练网络（使用子集）
        net.train()
        tic1 = clock()
        
        for i in range(max_epoch + 1):
            optimizer.zero_grad()
            
            output, vis = net(net_input)
            
            # net_input： （1024，1024，330） -》3 mean -> (1024,1024)
            #(Pdb) output.shape torch.Size([1048576, 7]) ; argmax ->softmax -> (1024,1024) unique=(0-6)
            #(Pdb)train_samples_gt_onehot.shape torch.Size([1048576, 7]); argmax ->softmax -> (1024,1024) unique=(0-6)
            # data into gray ; and label (output/gt ) into viridis
            # import pdb;pdb.set_trace()
            # pred_prob = torch.softmax(output.view(-1, class_count), dim=1)
            # net_input,output,train_samples_gt_onehot
             
            loss = compute_loss(output, train_samples_gt_onehot, train_label_mask) #, m, n
            
            # real_label_ori = torch.argmax(torch.softmax(real_labels, dim=1), dim=1);
            # gt_labels = torch.argmax(torch.softmax(train_samples_gt_onehot, dim=1), dim=1);
            output_labels = torch.argmax(torch.softmax(output, dim=1), dim=1);
            
            print(output_labels.unique())
            
            # predict_labels = torch.argmax(torch.softmax(predict, dim=1), dim=1);
            # plt.imshow(predict_labels.view(1024,1024).cpu().numpy());plt.savefig('tetetetetest222.png');
            
            # predict
           
            
            print(loss)
            loss.backward()
            optimizer.step()
            
            if i >= 5 and i % 5 == 0:
                print(f"Epoch {i}: loss = {loss.item():.5f}")
                # 保存模型
                torch.save(net.state_dict(), f"model/{dataset_name}_model_{i}.pt")
                # 调用可视化函数
                fig, accuracy = visualize_model_outputs(
                    net_input, 
                    output, 
                    train_samples_gt_onehot,
                    class_count=class_count
                )

                plt.savefig(f"train_visualize/{dataset_name}_train_data_{i}.png", dpi=300, bbox_inches='tight')
            
            if i % 10 == 0:
                torch.cuda.empty_cache()
                gc.collect()
        
        toc1 = clock()
        training_time = toc1 - tic1
        print(f"训练完成, 时间: {training_time:.2f}s")
        
        
        
#         # 使用分块处理整个大图像进行测试
#         print("开始分块处理整个图像...")
#         net.eval()
        
#         # 对整个数据进行归一化
#         data_flat = np.reshape(data, [data.shape[0] * data.shape[1], bands])
#         data_norm = scaler.transform(data_flat)  # 使用训练时的scaler
#         data_norm = np.reshape(data_norm, data.shape)
        
#         # 分块处理
#         tic2 = clock()
#         final_output = process_image_in_blocks(data_norm, gt, net, device, BLOCK_SIZE, OVERLAP)
#         toc2 = clock()
        
#         if final_output is not None:
#             # 评估性能
#             test_samples_gt_tensor = torch.from_numpy(gt.astype(np.float32)).to(device)
#             testOA, OA_ALL, AA_ALL, KPP_ALL, AVG_ALL = evaluate_performance(
#                 '', OA_ALL, AA_ALL, KPP_ALL, AVG_ALL, final_output.to(device), 
#                 test_samples_gt_tensor, None, data.shape[0], data.shape[1], 
#                 class_count, gt, require_AA_KPP=True, printFlag=False
#             )
            
#             print(f"测试OA: {testOA}")
            
#             # 保存结果
#             classification_map = torch.argmax(final_output, 1).reshape([data.shape[0], data.shape[1]]).numpy() + 1
#             sio.savemat(f"results/{dataset_name}SamMapperMix_pred_mat_{testOA}.mat", 
#                        {"pred_mat": classification_map})
#             Draw_Classification_Map(torch.from_numpy(classification_map), 
#                                    f"results/{dataset_name}{testOA}")
        
#         testing_time = toc2 - tic2
#         print(f"测试时间: {testing_time:.2f}s")
        
#         # 清理
#         torch.cuda.empty_cache()
#         gc.collect()
#         del net

print("处理完成！")