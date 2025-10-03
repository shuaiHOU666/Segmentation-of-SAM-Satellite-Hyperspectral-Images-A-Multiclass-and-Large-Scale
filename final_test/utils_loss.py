import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import spectral as spy
from sklearn import metrics
from scipy.spatial.distance import pdist, squareform
from scipy.interpolate import RegularGridInterpolator
from sklearn.decomposition import PCA
import random
import math
import scipy.io as sio
import cv2

import torch.nn.functional as F
from torch.autograd import Variable


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def init_grid(n_spixels_expc, w, h):
    # n_spixels >= n_spixels_expc

    nw_spixels = math.ceil(math.sqrt(w*n_spixels_expc/h))
    nh_spixels = math.ceil(math.sqrt(h*n_spixels_expc/w))
    n_spixels = nw_spixels*nh_spixels   # Actual number of spixels

    if n_spixels > w*h:
        raise ValueError("Superpixels must be fewer than pixels!")
        
    w_spixel, h_spixel = (w+nw_spixels-1) // nw_spixels, (h+nh_spixels-1) // nh_spixels
    rw, rh = w_spixel*nw_spixels-w, h_spixel*nh_spixels-h

    if (rh/2 + h_spixel) < 0 or (rw/2 + w_spixel) < 0 or (rh/2-h_spixel) > 0 or (rw/2-w_spixel) > 0:
        raise ValueError("The expected number of superpixels does not fit the image size!")

    y = np.array([-1, *np.arange((h_spixel-1)/2, h+rh, h_spixel), h+rh])-rh/2
    x = np.array([-1, *np.arange((w_spixel-1)/2, w+rw, w_spixel), w+rw])-rw/2

    s = np.arange(n_spixels).reshape(nh_spixels, nw_spixels).astype(np.int32)
    s = np.pad(s, ((1,1),(1,1)), 'edge')
    f = RegularGridInterpolator((y, x), s, method='nearest')

    pts = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    pts = np.stack(pts, axis=-1)
    init_idx_map = f(pts).astype(np.int32)
    
    return init_idx_map, n_spixels, nw_spixels, nh_spixels


def preprocess_gt(gt, target_h, target_w):
    """
    预处理GT：调整尺寸至与新图像匹配
    Args:
        gt: 原始GT（2D数组，类别标签）
        target_h: 新图像的高度（H_new）
        target_w: 新图像的宽度（W_new）
    Returns:
        gt_resized: 调整尺寸后的GT
    """
    # 确保GT是二维数组（H, W）
    if len(gt.shape) != 2:
        raise ValueError("GT必须是二维数组（高度，宽度）")

    # 使用最近邻插值调整尺寸（避免类别标签变为非整数）
    gt_resized = cv2.resize(
        gt,
        (target_w, target_h),  # OpenCV的resize参数是（宽度，高度）
        interpolation=cv2.INTER_NEAREST
    )
    return gt_resized
class FeatureConverter:
    def __init__(self, eta_pos=2, gamma_clr=0.1):
        super().__init__()
        self.eta_pos = eta_pos
        self.gamma_clr = gamma_clr

    def __call__(self, feats, nw_spixels, nh_spixels):
        # Do not require grad
        b, c, h, w = feats.size()

        pos_scale = self.eta_pos*max(nw_spixels/w, nh_spixels/h)   
        coords = torch.stack(torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device)), 0)
        coords = coords[None].repeat(feats.shape[0], 1, 1, 1).float()
        # print(pos_scale)
        feats = torch.cat([feats, pos_scale*coords], 1)#(1,202,145,145)
        # feats.requires_grad = True
        return feats
def Draw_Classification_Map(label, name: str, scale: float = 4.0, dpi: int = 400):
    '''
    get classification map with distinct colors, then save to given path
    :param label: classification label, 2D
    :param name: saving path and file's name
    :param scale: scale of image. If equals to 1, then saving-size is just the label-size
    :param dpi: default is OK
    :return: null
    '''
    # 高对比度的离散颜色映射
    distinct_colors = [
        '#FF0000',  # 红色 - 明亮
        '#00FF00',  # 绿色 - 明亮  
        '#0000FF',  # 蓝色 - 明亮
        '#FFFF00',  # 黄色 - 明亮
        '#FF00FF',  # 洋红色 - 明亮
        '#00FFFF',  # 青色 - 明亮
        '#FF8C00',  # 深橙色 - 明亮
        '#8A2BE2',  # 蓝紫色 - 明亮
        '#228B22',  # 森林绿 - 明亮
        '#FF1493',  # 深粉色 - 明亮
        '#1E90FF',  # 道奇蓝 - 明亮
        '#FFD700',  # 金色 - 明亮
        '#8B0000',  # 深红色 - 明亮
        '#2E8B57',  # 海绿色 - 明亮
        '#6A5ACD',  # 板岩蓝 - 明亮
        '#FF69B4'   # 热粉色 - 明亮
    ]
    
    # 获取唯一的类别标签（排除背景0）
    unique_labels = np.unique(label)
    unique_labels = unique_labels[unique_labels != 0]  # 排除背景
    
    num_classes = len(unique_labels)
    
    # 创建颜色映射
    colors = distinct_colors[:num_classes]
    cmap = ListedColormap(colors)
    
    # 创建映射：类别值 -> 颜色索引
    label_mapped = np.zeros_like(label, dtype=np.float32)
    for idx, class_val in enumerate(unique_labels):
        label_mapped[label == class_val] = idx + 1  # 从1开始索引
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 显示分类图
    im = ax.imshow(label_mapped, cmap=cmap, interpolation='nearest', vmin=0.5, vmax=num_classes+0.5)
    
    # 移除坐标轴
    ax.set_axis_off()
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, ticks=range(1, num_classes + 1))
    cbar.set_ticklabels([f'Class {int(cls)}' for cls in unique_labels])
    
    # 设置图像尺寸
    fig.set_size_inches(label.shape[1] * scale / dpi, label.shape[0] * scale / dpi)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图像
    plt.gca().xaxis.set_major_locator(plt.NullLocator())
    plt.gca().yaxis.set_major_locator(plt.NullLocator())
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    
    # 保存为PNG
    plt.savefig(name + '.png', format='png', 
                bbox_inches='tight', pad_inches=0, 
                dpi=dpi, transparent=False)
    
    # 也保存一个高质量的PDF版本
    plt.savefig(name + '.pdf', format='pdf', 
                bbox_inches='tight', pad_inches=0)
    
    plt.close(fig)  # 关闭图形释放内存
    print(f"彩色分类图已保存: {name}.png (包含 {num_classes} 个类别)")

# 如果您想要更简单的版本（不带颜色条，只有图例）：
def Draw_Classification_Map_Legend(label, name: str, scale: float = 4.0, dpi: int = 400):
    '''
    带图例的彩色分类图
    '''
    # 高对比度的离散颜色
    distinct_colors = [
        '#FF0000', '#00FF00', '#0000FF', '#FFFF00', '#FF00FF', '#00FFFF',
        '#FF8C00', '#8A2BE2', '#228B22', '#FF1493', '#1E90FF', '#FFD700',
        '#8B0000', '#2E8B57', '#6A5ACD', '#FF69B4'
    ]
    
    # 获取唯一的类别标签
    unique_labels = np.unique(label)
    unique_labels = unique_labels[unique_labels != 0]
    num_classes = len(unique_labels)
    
    # 创建颜色映射
    colors = distinct_colors[:num_classes]
    cmap = ListedColormap(colors)
    
    # 映射类别值
    label_mapped = np.zeros_like(label, dtype=np.float32)
    for idx, class_val in enumerate(unique_labels):
        label_mapped[label == class_val] = idx + 1
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 显示图像
    im = ax.imshow(label_mapped, cmap=cmap, interpolation='nearest', vmin=0.5, vmax=num_classes+0.5)
    
    # 移除坐标轴
    ax.set_axis_off()
    
    # 创建图例
    legend_patches = []
    for idx, class_val in enumerate(unique_labels):
        legend_patches.append(mpatches.Patch(color=colors[idx], label=f'Class {int(class_val)}'))
    
    # 添加图例
    ax.legend(handles=legend_patches, 
              bbox_to_anchor=(1.05, 1), 
              loc='upper left', 
              borderaxespad=0.,
              fontsize=10,
              frameon=True,
              fancybox=True,
              shadow=True)
    
    # 设置图像尺寸
    fig.set_size_inches(label.shape[1] * scale / dpi, label.shape[0] * scale / dpi)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图像
    plt.savefig(name + '_with_legend.png', format='png', 
                bbox_inches='tight', pad_inches=0.1, 
                dpi=dpi, transparent=False)
    
    plt.close(fig)
    print(f"带图例的彩色分类图已保存: {name}_with_legend.png")
    
    

# def Draw_Classification_Map(label, name: str, scale: float = 4.0, dpi: int = 400):
#     '''
#     get classification map , then save to given path
#     :param label: classification label, 2D
#     :param name: saving path and file's name
#     :param scale: scale of image. If equals to 1, then saving-size is just the label-size
#     :param dpi: default is OK
#     :return: null
#     '''
#     fig, ax = plt.subplots()
#     numlabel = np.array(label)
#     v = spy.imshow(classes=numlabel.astype(np.int16), fignum=fig.number)
#     ax.set_axis_off()
#     ax.xaxis.set_visible(False)
#     ax.yaxis.set_visible(False)
#     fig.set_size_inches(label.shape[1] * scale / dpi, label.shape[0] * scale / dpi)
#     foo_fig = plt.gcf()  # 'get current figure'
#     plt.gca().xaxis.set_major_locator(plt.NullLocator())
#     plt.gca().yaxis.set_major_locator(plt.NullLocator())
#     plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
#     foo_fig.savefig(name + '.png', format='png', transparent=True, dpi=dpi, pad_inches=0)
#     pass

# def Draw_Classification_Map(label, name: str, scale: float = 4.0, dpi: int = 400):
#     '''
#     get classification map , then save to given path with distinct color map
#     :param label: classification label, 2D
#     :param name: saving path and file's name
#     :param scale: scale of image. If equals to 1, then saving-size is just the label-size
#     :param dpi: default is OK
#     :return: null
#     '''
#     # 创建高对比度的颜色映射
#     distinct_colors = [
#         '#FF0000',  # 红色 - 明亮
#         '#00FF00',  # 绿色 - 明亮  
#         '#0000FF',  # 蓝色 - 明亮
#         '#FFFF00',  # 黄色 - 明亮
#         '#FF00FF',  # 洋红色 - 明亮
#         '#00FFFF',  # 青色 - 明亮
#         '#FFA500',  # 橙色 - 明亮
#         '#800080',  # 紫色
#         '#008000',  # 深绿色
#         '#000080',  # 深蓝色
#         '#808000',  # 橄榄色
#         '#800000',  # 栗色
#         '#008080',  # 凫蓝色
#         '#FF4500',  # 橙红色
#         '#DA70D6',  # 兰花紫
#         '#32CD32',  # 酸橙绿
#     ]
    
#     # 根据类别数量调整颜色
#     num_classes = len(np.unique(label)) - 1 if 0 in label else len(np.unique(label))
#     colors = distinct_colors[:num_classes]
    
#     # 创建自定义颜色映射
#     cmap = ListedColormap(colors)
    
#     fig, ax = plt.subplots(figsize=(10, 8))
    
#     # 显示分类图
#     im = ax.imshow(label, cmap=cmap, interpolation='nearest')
    
#     # 移除坐标轴
#     ax.set_axis_off()
#     ax.xaxis.set_visible(False)
#     ax.yaxis.set_visible(False)
    
#     # 添加图例（可选）
#     if num_classes <= 15:  # 如果类别不多，添加图例
#         patches = []
#         class_values = np.unique(label)
#         class_values = class_values[class_values != 0]  # 排除背景
        
#         for i, class_val in enumerate(class_values):
#             patches.append(mpatches.Patch(color=colors[i], label=f'Class {class_val}'))
        
#         # 将图例放在图外
#         plt.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    
#     # 设置图像尺寸
#     fig.set_size_inches(label.shape[1] * scale / dpi, label.shape[0] * scale / dpi)
    
#     # 调整布局
#     plt.tight_layout()
    
#     # 保存图像
#     foo_fig = plt.gcf()
#     plt.gca().xaxis.set_major_locator(plt.NullLocator())
#     plt.gca().yaxis.set_major_locator(plt.NullLocator())
#     plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    
#     # 保存为PNG
#     foo_fig.savefig(name + '.png', format='png', 
#                    bbox_inches='tight', pad_inches=0, 
#                    dpi=dpi, transparent=False)
    
#     # 也保存一个高质量的PDF版本
#     foo_fig.savefig(name + '.pdf', format='pdf', 
#                    bbox_inches='tight', pad_inches=0)
    
#     plt.close(fig)  # 关闭图形释放内存
#     print(f"分类图已保存: {name}.png")
    

def applyPCA(X, n_components=3):
    # newX = np.reshape(X, (-1, X.shape[2]))
    pca = PCA(n_components=n_components, whiten=True)
    newX = pca.fit_transform(X)
    # newX = np.reshape(newX, (X.shape[0], X.shape[1], n_components))
    return newX

######### related to Main.py #########
# OA_ALL = []
# AA_ALL = []
# KPP_ALL = []
# AVG_ALL = []

def evaluate_performance(path, OA_ALL, AA_ALL, KPP_ALL, AVG_ALL, network_output,train_samples_gt,train_samples_gt_onehot, m, n, class_count, Test_GT, require_AA_KPP=False,printFlag=True):
    zeros = torch.zeros([m * n]).to(device).float()
    if False==require_AA_KPP:
        with torch.no_grad():
            available_label_idx=(train_samples_gt!=0).float()#有效标签的坐标,用于排除背景
            available_label_count=available_label_idx.sum()#有效标签的个数
            correct_prediction =torch.where(torch.argmax(network_output, 1) ==torch.argmax(train_samples_gt_onehot, 1),available_label_idx,zeros).sum()
            OA= correct_prediction.cpu()/available_label_count
            
            return OA
    else:
        with torch.no_grad():
            #计算OA
            available_label_idx=(train_samples_gt!=0).float()#有效标签的坐标,用于排除背景
            available_label_count=available_label_idx.sum()#有效标签的个数
            correct_prediction =torch.where(torch.argmax(network_output, 1) ==torch.argmax(train_samples_gt_onehot, 1),available_label_idx,zeros).sum()
            OA= correct_prediction.cpu()/available_label_count
            OA=OA.cpu().numpy()
            
            # 计算AA
            zero_vector = np.zeros([class_count])
            output_data=network_output.cpu().numpy()
            train_samples_gt=train_samples_gt.cpu().numpy()
            train_samples_gt_onehot=train_samples_gt_onehot.cpu().numpy()
            
            output_data = np.reshape(output_data, [m * n, class_count])
            idx = np.argmax(output_data, axis=-1)
            for z in range(output_data.shape[0]):
                if ~(zero_vector == output_data[z]).all():
                    idx[z] += 1
            
            count_perclass = np.zeros([class_count])
            correct_perclass = np.zeros([class_count])
            for x in range(len(train_samples_gt)):
                if train_samples_gt[x] != 0:
                    count_perclass[int(train_samples_gt[x] - 1)] += 1
                    if train_samples_gt[x] == idx[x]:
                        correct_perclass[int(train_samples_gt[x] - 1)] += 1
            test_AC_list = correct_perclass / count_perclass
            test_AA = np.average(test_AC_list)

            # 计算KPP
            test_pre_label_list = []
            test_real_label_list = []
            output_data = np.reshape(output_data, [m * n, class_count])
            idx = np.argmax(output_data, axis=-1)
            idx = np.reshape(idx, [m, n])
            for ii in range(m):
                for jj in range(n):
                    if Test_GT[ii][jj] != 0:
                        test_pre_label_list.append(idx[ii][jj] + 1)
                        test_real_label_list.append(Test_GT[ii][jj])
            test_pre_label_list = np.array(test_pre_label_list)
            test_real_label_list = np.array(test_real_label_list)
            kappa = metrics.cohen_kappa_score(test_pre_label_list.astype(np.int16),
                                              test_real_label_list.astype(np.int16))
            test_kpp = kappa

            # 输出
            if printFlag:
                print("test OA=", OA, "AA=", test_AA, 'kpp=', test_kpp)
                print('acc per class:')
                print(test_AC_list)

            OA_ALL.append(OA)
            AA_ALL.append(test_AA)
            KPP_ALL.append(test_kpp)
            AVG_ALL.append(test_AC_list)

            # save
            f = open(path, 'a+')
            str_results = "\nOA=" + str(OA) \
                          + "\nAA=" + str(test_AA) \
                          + '\nkpp=' + str(test_kpp) \
                          + '\nacc per class:' + str(test_AC_list) + "\n"
            f.write(str_results)
            f.close()
           
            return OA,OA_ALL,AA_ALL,KPP_ALL,AVG_ALL

def GT_To_One_Hot(gt, class_count):
    '''
    Convet Gt to one-hot labels
    :param gt: 2D
    :param class_count:
    :return:
    '''
    GT_One_Hot = []  # 转化为one-hot形式的标签
    [height, width]=gt.shape
    for i in range(height):
        for j in range(width):
            temp = np.zeros(class_count, dtype=np.float32)
            if gt[i, j] != 0:
                temp[int(gt[i, j]) - 1] = 1
            GT_One_Hot.append(temp)
    GT_One_Hot = np.reshape(GT_One_Hot, [height, width, class_count])
    return GT_One_Hot


# def compute_loss(predict: torch.Tensor, reallabel_onehot: torch.Tensor, reallabel_mask: torch.Tensor, m, n):
#     # import pdb;pdb.set_trace()
#     real_labels = reallabel_onehot
#     we = -torch.mul(real_labels,torch.log(predict+1e-15))
#     we = torch.mul(we, reallabel_mask)

#     we2 = torch.sum(real_labels, 0)  
#     we2 = 1. / (we2 + 1)  
#     we2 = torch.unsqueeze(we2, 0)
#     we2 = we2.repeat([m * n, 1])
#     we = torch.mul(we, we2)
#     pool_cross_entropy = torch.sum(we)
#     return pool_cross_entropy


# def compute_loss(predict: torch.Tensor, reallabel_onehot: torch.Tensor, reallabel_mask: torch.Tensor):
#     real_labels = reallabel_onehot #[N,16]
#     we = -torch.mul(real_labels,torch.log(predict))
#     we = torch.mul(we, reallabel_mask)
#     pool_cross_entropy = torch.sum(we)
#     return pool_cross_entropy          

class WeightedDiceLossWithMask(torch.nn.Module):
    def __init__(self, class_num, device, smooth=1.):
        super(WeightedDiceLossWithMask, self).__init__()
        self.class_num = class_num
        self.smooth = smooth
        self.device = device

    def forward(self, pred, target_onehot, target_mask):
        """
        Args:
            pred: 预测张量 [H*w , c] 经过softmax
            target_onehot: one-hot编码的真实标签 [H*w , c]
            target_mask: 掩码张量 [B, H, W] 或 [H*w , c]
        """
        # 确保pred是概率形式（如果还没有softmax）
        if pred.shape[1] == self.class_num:
            pred = F.softmax(pred, dim=1)
        
        # 获取权重
        weights = self.get_weight(target_onehot, target_mask)
        
        # 应用mask到预测和真实标签
        # 扩展mask维度以匹配channel维度 [B, H, W] -> [B, 1, H, W] -> [B, C, H, W]
        mask_expanded =target_mask
        pred_masked = pred * mask_expanded
        target_masked = target_onehot * mask_expanded
        
        total_loss = 0
        valid_classes = 0
        
        for class_idx in range(self.class_num):
            class_true = target_masked[:, class_idx]  # [B, H, W]
            class_pred = pred_masked[:, class_idx]    # [B, H, W]
            
            # 只计算有有效像素的类别
            if torch.sum(class_true) > 0 or torch.sum(class_pred) > 0:
                # 计算加权Dice系数
                intersection = torch.sum(weights[class_idx] * (class_true * class_pred))
                union = torch.sum(weights[class_idx] * class_true) + torch.sum(weights[class_idx] * class_pred)
                
                # 避免除零
                if union > 0:
                    dice_loss = 1 - (2.0 * intersection + self.smooth) / (union + self.smooth)
                    total_loss += dice_loss
                    valid_classes += 1
        
        # 如果所有类别都没有有效像素，返回0损失
        if valid_classes == 0:
            return torch.tensor(0.0, device=self.device)
        
        return total_loss / valid_classes

    def get_weight(self, target_onehot, target_mask):
        # 计算每个类别的权重（基于频率的逆），考虑mask
        cls_counts = torch.zeros(self.class_num, device=self.device)
        
        # 统计每个类别的有效像素数量（考虑mask）
        # import pdb;pdb.set_trace()
        for class_idx in range(self.class_num):
            # 只统计mask区域内的像素
            class_pixels = target_onehot[:, class_idx] * target_mask[:, class_idx]
            cls_counts[class_idx] = torch.sum(class_pixels)
        
        # 计算权重（避免除零）
        denominator = torch.where(cls_counts != 0, cls_counts.float(), torch.tensor(1e10, device=self.device))
        alpha = 1.0 / denominator
        alpha_norm = alpha / (alpha.sum() + 1e-10)  # 避免除零
        
        return alpha_norm

# 替换原有的compute_loss函数
def compute_loss(predict: torch.Tensor, reallabel_onehot: torch.Tensor, reallabel_mask: torch.Tensor):
    """
    替换原有的交叉熵损失为加权Dice损失
    
    Args:
        predict: 预测张量 [B, C, H, W] (未经过softmax)
        reallabel_onehot: one-hot真实标签 [B, C, H, W]
        reallabel_mask: 掩码 [B, H, W]
    """
    # 确定类别数
    class_num = reallabel_onehot.shape[1]
    device = predict.device
    #import pdb;pdb.set_trace()
    # 创建Dice损失实例
    dice_loss = WeightedDiceLossWithMask(class_num=class_num, device=device)
    
    # 计算损失
    loss = dice_loss(predict, reallabel_onehot, reallabel_mask)
    
    return loss


def get_Samples_GT(seed: int, gt: np.array, class_count: int, train_ratio,val_ratio, samples_type: str = 'ratio', ):
    # step2:随机10%数据作为训练样本。方式：给出训练数据与测试数据的GT
    random.seed(seed)
    [height, width] = gt.shape
    gt_reshape = np.reshape(gt, [-1])
    train_rand_idx = []
    val_rand_idx = []
    if samples_type == 'ratio':
        train_number_per_class=[]
        for i in range(class_count):
            idx = np.where(gt_reshape == i + 1)[-1]
            samplesCount = len(idx)
            rand_list = [i for i in range(samplesCount)]  # 用于随机的列表
            
            rand_idx = random.sample(rand_list,
                                     np.ceil(samplesCount * train_ratio).astype('int32')+\
                                     np.ceil(samplesCount*val_ratio).astype('int32'))  # 随机数数量 四舍五入(改为上取整)
            train_number_per_class.append(np.ceil(samplesCount * train_ratio).astype('int32'))
            rand_real_idx_per_class = idx[rand_idx]
            train_rand_idx.append(rand_real_idx_per_class)
        train_rand_idx = np.array(train_rand_idx)
        train_data_index = []
        val_data_index = []
        for c in range(train_rand_idx.shape[0]):
            a = list(train_rand_idx[c])
            train_data_index=train_data_index+a[:train_number_per_class[c]]
            val_data_index=val_data_index+a[train_number_per_class[c]:]
        
        ##将测试集（所有样本，包括训练样本）也转化为特定形式
        train_data_index = set(train_data_index)
        val_data_index=set(val_data_index)
        all_data_index = [i for i in range(len(gt_reshape))]
        all_data_index = set(all_data_index)
        
        # 背景像元的标签
        test_data_index = all_data_index - train_data_index - val_data_index
        
        # 将训练集 验证集 测试集 整理
        test_data_index = list(test_data_index)
        train_data_index = list(train_data_index)
        val_data_index = list(val_data_index)
    
#     if samples_type == 'same_num':
#         # if int(train_ratio) == 0 or int(val_ratio) == 0:
#         #     print("ERROR: The number of samples for train. or val. is equal to 0.")
#         #     exit(-1)
#         for i in range(class_count):  #7
#             idx = np.where(gt_reshape == i + 1)[-1] #gt_reshape.shape(5691592,)
#             samplesCount = len(idx)
#             real_train_samples_per_class = int(train_ratio) # 每类相同数量样本,则训练比例为每类样本数量 30 
#             # real_val_samples_per_class = int(val_ratio) # 每类相同数量样本,则训练比例为每类样本数量
            
            
            
#             rand_list = [i for i in range(samplesCount)]  # 用于随机的列表
#             if real_train_samples_per_class >= samplesCount: # 30 》= 2031392
#                 real_train_samples_per_class = 15 #samplesCount-1
#             #     real_val_samples_per_class=1
#             # else: real_val_samples_per_class= real_val_samples_per_class if (real_val_samples_per_class+real_train_samples_per_class)<=samplesCount else samplesCount-real_train_samples_per_class
#             # rand_idx = random.sample(rand_list,
#             #                          real_train_samples_per_class+real_val_samples_per_class)  # 随机数数量 四舍五入(改为上取整)
#             # import pdb;pdb.set_trace()
#             # import pdb;pdb.set_trace()
#             rand_idx = random.sample(rand_list,real_train_samples_per_class)
#             rand_real_idx_per_class_train = idx[rand_idx[0:real_train_samples_per_class]]
#             train_rand_idx.append(rand_real_idx_per_class_train)
#             # if real_val_samples_per_class>0:
#             #     rand_real_idx_per_class_val = idx[rand_idx[-real_val_samples_per_class:]]
#             #     val_rand_idx.append(rand_real_idx_per_class_val)

    if samples_type == 'same_num':
        for i in range(class_count):
            idx = np.where(gt_reshape == i + 1)[-1]
            samplesCount = len(idx)
            real_train_samples_per_class = int(train_ratio)  # 30

            # 处理样本数量不足的情况
            if samplesCount == 0:
                print(f"警告: 类别 {i+1} 没有样本，跳过")
                continue

            # 确保训练样本数量合理
            if real_train_samples_per_class > samplesCount:
                real_train_samples_per_class = max(1, samplesCount - 1)  # 至少留1个样本用于测试
                print(f"警告: 类别 {i+1} 样本不足! 需要 {train_ratio} 个，但只有 {samplesCount} 个可用，调整为 {real_train_samples_per_class} 个")

            rand_list = [i for i in range(samplesCount)]

            # 安全地抽取样本
            try:
                rand_idx = random.sample(rand_list, real_train_samples_per_class)
                rand_real_idx_per_class_train = idx[rand_idx]
                train_rand_idx.append(rand_real_idx_per_class_train)
            except ValueError as e:
                print(f"错误: 类别 {i+1}, 需要 {real_train_samples_per_class} 个样本，但只有 {samplesCount} 个可用")
                print(f"随机列表长度: {len(rand_list)}")
                raise e
                
        train_rand_idx = np.array(train_rand_idx)
        # val_rand_idx = np.array(val_rand_idx)
        train_data_index = []
        for c in range(train_rand_idx.shape[0]):
            a = train_rand_idx[c]
            for j in range(a.shape[0]):
                train_data_index.append(a[j])
        train_data_index = np.array(train_data_index)

        # val_data_index = []
        # for c in range(val_rand_idx.shape[0]):
        #     a = val_rand_idx[c]
        #     for j in range(a.shape[0]):
        #         val_data_index.append(a[j])
        # val_data_index = np.array(val_data_index)
        
        
        train_data_index = set(train_data_index)
        # val_data_index = set(val_data_index)
        
        all_data_index = [i for i in range(len(gt_reshape))]
        all_data_index = set(all_data_index)
        
        # 背景像元的标签
        test_data_index = all_data_index - train_data_index# - val_data_index
        
        # 将训练集 验证集 测试集 整理
        test_data_index = list(test_data_index)
        train_data_index = list(train_data_index)
        # val_data_index = list(val_data_index)
    
    # 获取训练样本的标签图
    train_samples_gt = np.zeros(gt_reshape.shape)
    for i in range(len(train_data_index)):
        train_samples_gt[train_data_index[i]] = gt_reshape[train_data_index[i]]
        pass
    
    # 获取测试样本的标签图
    test_samples_gt = np.zeros(gt_reshape.shape)
    for i in range(len(test_data_index)):
        test_samples_gt[test_data_index[i]] = gt_reshape[test_data_index[i]]
        pass
    
    # # 获取验证集样本的标签图
    # val_samples_gt = np.zeros(gt_reshape.shape)
    # for i in range(len(val_data_index)):
    #     val_samples_gt[val_data_index[i]] = gt_reshape[val_data_index[i]]
    #     pass
    
    train_samples_gt = np.reshape(train_samples_gt, [height, width])
    test_samples_gt = np.reshape(test_samples_gt, [height, width])
    # val_sampless_gt = np.reshape(val_samples_gt, [height, width])

    if samples_type == 'disjoint':
        print("disjoint sample selection strategy！！！")
        train_samples_gt = sio.loadmat('/home/hewei/tmp/PSFormer/data/hu_wocloud_tr.mat')['tr']
        test_samples_gt = sio.loadmat('/home/hewei/tmp/PSFormer/data/hu_wocloud_te.mat')['te']

    return train_samples_gt, test_samples_gt #, test_samples_gt

