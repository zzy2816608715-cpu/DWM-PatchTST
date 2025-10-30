import torch
from torch import nn
import torch.nn.functional as F # 导入 functional 模块
from .PatchTST_layers import positional_encoding
import math # 导入 math 模块

class MultiScalePatching(nn.Module):
    def __init__(self, c_in: int, context_window: int, l_patch_sizes: list, stride: int, d_model: int,
                 pe: str, learn_pe: bool, dropout: float,
                 # --- DWM 新增参数 ---
                 num_stat_features: int = 2 # 例如，使用均值和标准差作为统计特征
                 # --- 结束新增参数 ---
                 ):
        """
        实现动态加权多尺度分块 (DWM-Patching)。

        参数:
        c_in (int): 输入通道数 (即 nvars)。
        context_window (int): 输入序列长度 (seq_len)。
        l_patch_sizes (list): 包含不同 Patch 长度的列表。
        stride (int): Patch 之间的步长。
        d_model (int): Transformer 模型的维度。
        pe (str): 位置编码类型 ('zeros', 'sincos', 'learnable')。
        learn_pe (bool): 是否学习位置编码。
        dropout (float): Dropout 比率。
        num_stat_features (int): 每个尺度提取的统计特征数量，用于权重网络。
        """
        super().__init__()
        self.c_in = c_in
        self.context_window = context_window
        self.l_patch_sizes = l_patch_sizes
        self.num_scales = len(l_patch_sizes) # 尺度的数量 k
        self.stride = stride
        self.d_model = d_model
        self.num_stat_features = num_stat_features

        # 为每个尺度创建 Patch 嵌入器
        self.patch_embedders = nn.ModuleList()
        for patch_len in self.l_patch_sizes:
            self.patch_embedders.append(nn.Linear(patch_len, d_model))

        # 计算每个尺度的 Patch 数量并创建位置编码
        self.l_patch_nums = []
        self.W_pos_list = nn.ParameterList()
        min_patch_num = float('inf') # 记录最小的 Patch 数量，用于对齐
        for patch_len in self.l_patch_sizes:
            # 精确计算 patch_num
            patch_num = int((context_window - patch_len) / stride + 1)
            # 如果之后使用 padding='end'，需要像单尺度代码那样调整 patch_num += 1
            self.l_patch_nums.append(patch_num)
            min_patch_num = min(min_patch_num, patch_num) # 更新最小值
            W_pos, current_learn_pe = positional_encoding(pe, learn_pe, patch_num, d_model) # 注意 positional_encoding 返回两个值
            # 将位置编码注册为可学习参数或缓冲区
            self.W_pos_list.append(nn.Parameter(W_pos, requires_grad=current_learn_pe)) # 使用返回的 learn_pe 状态

        # --- DWM 相关初始化 ---
        # 确定对齐后的目标 Patch 数量 (例如，使用最小值)
        if min_patch_num == float('inf'):
             raise ValueError("无法确定最小 Patch 数量，请检查 l_patch_sizes 和 context_window 设置。")
        self.target_patch_num = min_patch_num

        # 定义权重网络
        weight_network_input_dim = self.num_scales * num_stat_features # 输入维度 = 尺度数 * 每个尺度的统计特征数
        # 示例：一个简单的两层 MLP
        self.weight_network = nn.Sequential(
            nn.Linear(weight_network_input_dim, weight_network_input_dim * 2), # 隐藏层
            nn.ReLU(),
            nn.Linear(weight_network_input_dim * 2, self.num_scales) # 输出层，输出维度等于尺度数量
        )
        # --- 结束 DWM 相关初始化 ---

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播函数。

        参数:
        x (torch.Tensor): 输入张量，形状为 [bs, nvars, seq_len]。

        返回:
        torch.Tensor: 融合后的 Patch 表示，形状为 [bs, nvars, target_patch_num, d_model]。
        """
        # x 输入形状: [bs, nvars, seq_len] (bs=批次大小, nvars=变量数, seq_len=序列长度)
        bs, nvars, seq_len = x.shape

        all_scale_features_aligned = [] # 用于存储对齐后的各尺度特征
        stat_features_list = []      # 用于存储各尺度的统计特征

        for i, patch_len in enumerate(self.l_patch_sizes):
            # 使用 unfold 创建 Patches
            # 注意：如果使用了 padding，unfold 操作需要小心处理。这里为简单起见，假设没有 padding。
            current_patch_num = int((seq_len - patch_len) / self.stride + 1) # 再次计算确保准确
            if current_patch_num <= 0:
                 raise ValueError(f"Patch length {patch_len} is too large for sequence length {seq_len} with stride {self.stride}, resulting in 0 patches.")
            if current_patch_num != self.l_patch_nums[i]:
                # 如果实际序列长度与初始化时不同（可能发生在推理或测试阶段），需要处理
                print(f"警告: 前向传播中计算得到的 patch_num {current_patch_num} 与初始化时的 {self.l_patch_nums[i]} (patch_len={patch_len}) 不符。这可能发生在变长输入或测试阶段。")
                # 策略：如果需要处理变长，可能需要动态调整 W_pos 或使用插值等方法处理位置编码。
                # 当前实现假设训练和测试的 context_window 是一致的。

            patches = x.unfold(dimension=-1, size=patch_len, step=self.stride) # 输出形状: [bs, nvars, patch_num, patch_len]

            # --- DWM: 提取统计特征 ---
            # 沿着 patch_len 维度计算均值和标准差
            patch_mean = torch.mean(patches, dim=-1) # [bs, nvars, patch_num]
            # 添加 eps 防止 std 为 0 导致 NaN
            patch_std = torch.sqrt(torch.var(patches, dim=-1, unbiased=False) + 1e-5) # [bs, nvars, patch_num]
            # 沿着 patch_num 维度聚合统计量 (例如取均值)
            stat_mean = torch.mean(patch_mean, dim=-1) # [bs, nvars]
            stat_std = torch.mean(patch_std, dim=-1)   # [bs, nvars]
            # 组合当前尺度的统计特征并存储
            # 使用 clone().detach() 以防影响反向传播图（如果不需要统计特征参与梯度计算）
            # scale_stats = torch.stack([stat_mean.clone().detach(), stat_std.clone().detach()], dim=-1) # [bs, nvars, num_stat_features]
            # 如果希望统计特征也能指导权重网络学习，则不 detach
            scale_stats = torch.stack([stat_mean, stat_std], dim=-1) # [bs, nvars, num_stat_features]
            stat_features_list.append(scale_stats)
            # --- 结束 DWM ---

            # 嵌入 Patches
            patch_embedder = self.patch_embedders[i]
            embedded_patches = patch_embedder(patches) # [bs, nvars, patch_num, d_model]

            # 添加位置编码
            pos_encoding = self.W_pos_list[i]
            # 检查 patch 数量是否与位置编码长度一致，如果不一致则调整
            if embedded_patches.shape[2] != pos_encoding.shape[0]:
                 # 简单截断/填充位置编码以匹配当前的 patch 数量
                 if embedded_patches.shape[2] < pos_encoding.shape[0]:
                     pos_encoding_adjusted = pos_encoding[:embedded_patches.shape[2], :]
                 else: # embedded_patches.shape[2] > pos_encoding.shape[0]
                     padding_size = embedded_patches.shape[2] - pos_encoding.shape[0]
                     # 使用 0 填充，或者复制最后一个位置编码等策略
                     padding_tensor = torch.zeros(padding_size, self.d_model, device=pos_encoding.device, dtype=pos_encoding.dtype)
                     pos_encoding_adjusted = torch.cat([pos_encoding, padding_tensor], dim=0)
                 patches_with_pos = embedded_patches + pos_encoding_adjusted # [bs, nvars, patch_num, d_model]
            else:
                 patches_with_pos = embedded_patches + pos_encoding # [bs, nvars, patch_num, d_model]


            # --- DWM: 对齐特征 ---
            # 调整维度以适应插值函数: [bs * nvars, d_model, patch_num]
            patches_permuted = patches_with_pos.reshape(-1, current_patch_num, self.d_model).permute(0, 2, 1)
            # 使用线性插值调整到 target_patch_num
            # 检查 target_patch_num 是否有效
            if self.target_patch_num <= 0:
                 raise ValueError(f"目标 Patch 数量 target_patch_num ({self.target_patch_num}) 必须为正。")
            aligned_patches = F.interpolate(patches_permuted, size=self.target_patch_num, mode='linear', align_corners=False)
            # 调整回原始维度顺序并 reshape: [bs, nvars, target_patch_num, d_model]
            aligned_patches = aligned_patches.permute(0, 2, 1).reshape(bs, nvars, self.target_patch_num, self.d_model)
            # --- 结束 DWM ---

            all_scale_features_aligned.append(aligned_patches) # 存储对齐后的特征


        # --- DWM: 计算权重 ---
        # 拼接所有尺度的统计特征: [bs, nvars, num_scales * num_stat_features]
        # 确保 stat_features_list 不为空
        if not stat_features_list:
             raise ValueError("stat_features_list 为空，无法计算权重。")
        concatenated_stats = torch.cat(stat_features_list, dim=-1)
        # Reshape 以适应权重网络输入: [(bs * nvars), num_scales * num_stat_features]
        stats_reshaped = concatenated_stats.reshape(-1, concatenated_stats.shape[-1])
        # 通过权重网络获取原始权重
        raw_weights = self.weight_network(stats_reshaped) # 输出形状: [(bs * nvars), num_scales]
        # 应用 Softmax 进行归一化，并调整形状以便广播: [bs, nvars, num_scales, 1, 1]
        weights = F.softmax(raw_weights, dim=-1).reshape(bs, nvars, self.num_scales, 1, 1)
        # --- 结束 DWM ---

        # --- DWM: 加权融合 ---
        # 将对齐后的各尺度特征堆叠起来（增加一个维度）: [bs, nvars, num_scales, target_patch_num, d_model]
        # 确保 all_scale_features_aligned 不为空
        if not all_scale_features_aligned:
             raise ValueError("all_scale_features_aligned 为空，无法进行融合。")
        stacked_features = torch.stack(all_scale_features_aligned, dim=2)
        # 执行加权求和: [bs, nvars, target_patch_num, d_model]
        # 利用广播机制：stacked_features * weights 会自动扩展 weights 的最后两个维度
        fused_patches = torch.sum(stacked_features * weights, dim=2)
        # --- 结束 DWM ---

        # 对最终融合后的表示应用 dropout
        return self.dropout(fused_patches) # 输出形状: [bs, nvars, target_patch_num, d_model]