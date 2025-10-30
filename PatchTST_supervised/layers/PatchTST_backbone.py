import torch
from torch import nn
# 确保从正确的相对路径导入 MultiScalePatching
from .MultiScalePatching import MultiScalePatching
from .PatchTST_layers import TSTiEncoder, positional_encoding
from .RevIN import RevIN
import math # 导入 math

# PatchTST_head 保持不变
class PatchTST_head(nn.Module):
    def __init__(self, c_in, nf, target_window, head_dropout=0):
        super().__init__()
        # self.flatten = nn.Flatten(start_dim=-2) # 原始实现可能依赖于 nvars 在内层维度
        # 修改 flatten 以适应 [bs * nvars, patch_num, d_model] 的输入
        self.flatten = nn.Flatten(start_dim=1) # 从 patch_num 维度开始展平
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs * nvars, patch_num, d_model]
        # x = x.permute(0, 2, 1) # 不需要先 permute
        x = self.flatten(x) # 展平成 [bs * nvars, patch_num * d_model]
        x = self.linear(x) # 线性层输出 [bs * nvars, target_window]
        x = self.dropout(x)
        return x

class PatchTST_backbone(nn.Module):
    def __init__(self, c_in: int, context_window: int, target_window: int, patch_len: int, stride: int,
                 n_layers: int = 3, d_model=128, n_heads=16, d_ff: int = 256, norm: str = 'BatchNorm',
                 attn_dropout: float = 0., dropout: float = 0., act: str = "gelu", res_attention: bool = True,
                 pre_norm: bool = False, store_attn: bool = False, pe: str = 'zeros', learn_pe: bool = True,
                 head_dropout=0, padding_patch=None, revin=True, affine=True, subtract_last=False, **kwargs):
        """
        PatchTST 主干网络，支持单尺度和动态加权多尺度分块 (DWM-Patching)。

        参数:
        c_in (int): 输入通道数 (nvars)。
        context_window (int): 输入序列长度 (seq_len)。
        target_window (int): 输出序列长度 (pred_len)。
        patch_len (int): 单尺度模式下的 Patch 长度 (如果使用多尺度则忽略)。
        stride (int): Patch 之间的步长。
        n_layers (int): Transformer 编码器层数。
        d_model (int): 模型维度。
        n_heads (int): 多头注意力头数。
        d_ff (int): 前馈网络中间层维度。
        norm (str): 归一化类型 ('BatchNorm', 'LayerNorm')。
        attn_dropout (float): 注意力 dropout。
        dropout (float): 其他部分的 dropout。
        act (str): 激活函数 ('relu', 'gelu')。
        res_attention (bool): 是否使用残差注意力。
        pre_norm (bool): 是否在子层前进行归一化。
        store_attn (bool): 是否存储注意力权重。
        pe (str): 位置编码类型。
        learn_pe (bool): 是否学习位置编码。
        head_dropout (float): 预测头 dropout。
        padding_patch (str, optional): Patch 填充方式 (None 或 'end')。
        revin (bool): 是否使用 RevIN。
        affine (bool): RevIN 是否使用仿射变换。
        subtract_last (bool): RevIN 是否减去最后一个时间步的值。
        **kwargs: 额外参数，特别是 'l_patch_size' (list): 用于 DWM 的多尺度 Patch 长度列表。
        """
        super().__init__()

        # RevIN 层
        self.revin = revin
        if self.revin:
             # RevIN 需要知道特征/通道的数量 (c_in 或 nvars)
             self.revin_layer = RevIN(c_in, affine=affine, subtract_last=subtract_last)

        # 检查是否启用多尺度模式
        l_patch_sizes = kwargs.get('l_patch_size', None)
        # 使用更严格的检查，确保 l_patch_sizes 是包含至少一个元素的列表
        self.is_multi_scale = isinstance(l_patch_sizes, list) and len(l_patch_sizes) > 0

        if self.is_multi_scale:
            print(f"启用 DWM-Patching，尺度: {l_patch_sizes}")
            # 初始化动态加权多尺度分块模块
            # 注意传递 kwargs 中的 num_stat_features (如果用户指定了)
            num_stat_features = kwargs.get('num_stat_features', 2) # 默认使用 2 个统计特征
            self.patching = MultiScalePatching(c_in=c_in, l_patch_sizes=l_patch_sizes, stride=stride, d_model=d_model,
                                               context_window=context_window, pe=pe, learn_pe=learn_pe, dropout=dropout,
                                               num_stat_features=num_stat_features
                                               )
            # 获取对齐后的 Patch 数量
            patch_num = self.patching.target_patch_num
        else:
            print(f"启用单尺度 Patching，patch_len: {patch_len}, stride: {stride}")
            # --- 原始单尺度逻辑 ---
            self.patch_len = patch_len
            self.stride = stride
            self.padding_patch = padding_patch

            # 计算单尺度的 Patch 数量
            patch_num = int((context_window - self.patch_len) / self.stride + 1)
            if padding_patch == 'end': # 如果末尾填充，增加一个 patch
                self.padding_patch_layer = nn.ReplicationPad1d((0, stride)) # (左填充, 右填充)
                patch_num += 1

            # Patch 嵌入层
            self.patching_embedder = nn.Linear(patch_len, d_model)

            # 位置编码
            W_pos, current_learn_pe = positional_encoding(pe, learn_pe, patch_num, d_model)
            if current_learn_pe:
                 # 注册为可学习参数
                 self.W_pos = nn.Parameter(W_pos)
            else:
                 # 注册为 buffer (不可学习)
                 self.register_buffer('W_pos', W_pos)

            self.dropout = nn.Dropout(dropout)
            # --- 结束单尺度逻辑 ---

        # Transformer 编码器主干
        self.backbone = TSTiEncoder(d_model, n_heads, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout,
                                    dropout=dropout, pre_norm=pre_norm, activation=act, res_attention=res_attention,
                                    n_layers=n_layers, store_attn=store_attn)

        # 计算预测头输入的维度 (现在 patch_num 对于单/多尺度都适用)
        self.head_nf = d_model * patch_num
        # 初始化预测头
        self.head = PatchTST_head(c_in, self.head_nf, target_window, head_dropout=head_dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        前向传播函数。

        参数:
        z (torch.Tensor): 输入张量，形状为 [bs, seq_len, nvars]。

        返回:
        torch.Tensor: 预测结果，形状为 [bs, target_window, nvars]。
        """
        # z 输入形状: [bs, seq_len, nvars]
        bs, seq_len, n_vars = z.shape

        # 1. RevIN 标准化 (如果启用)
        if self.revin:
            z = self.revin_layer(z, 'norm') # RevIN 输入形状 [bs, seq_len, nvars]

        # 2. Permute 以适应 Patching: [bs, nvars, seq_len]
        z = z.permute(0, 2, 1)

        # 3. Patching 和 Embedding
        if self.is_multi_scale:
            # 使用 DWM-Patching 模块
            u = self.patching(z) # 输出: [bs, nvars, target_patch_num, d_model]
        else:
            # --- 原始单尺度逻辑 ---
            if self.padding_patch == 'end':
                z = self.padding_patch_layer(z)
            # unfold 操作
            # 确保 size 和 step 是整数
            u = z.unfold(dimension=-1, size=int(self.patch_len), step=int(self.stride)) # [bs, nvars, patch_num, patch_len]
            # 嵌入
            u = self.patching_embedder(u) # [bs, nvars, patch_num, d_model]
            # 添加位置编码
            pos_encoding = self.W_pos if hasattr(self, 'W_pos') else self.get_buffer('W_pos') # 获取参数或 buffer
            if pos_encoding is not None:
                # 检查长度是否匹配
                if u.shape[2] != pos_encoding.shape[-2]:
                    # 如果不匹配则调整
                    if u.shape[2] < pos_encoding.shape[-2]:
                         pos_encoding_adjusted = pos_encoding[:, :u.shape[2], :]
                    else:
                         padding_size = u.shape[2] - pos_encoding.shape[-2]
                         padding_tensor = torch.zeros(pos_encoding.shape[0], padding_size, self.d_model, device=pos_encoding.device, dtype=pos_encoding.dtype)
                         pos_encoding_adjusted = torch.cat([pos_encoding, padding_tensor], dim=1)
                    u = u + pos_encoding_adjusted
                else:
                    u = u + pos_encoding # 添加位置编码
            u = self.dropout(u) # 应用 dropout, 输出 [bs, nvars, patch_num, d_model]
            # --- 结束单尺度逻辑 ---

        # 4. Reshape 进入 Backbone: [(bs * nvars), patch_num, d_model]
        # patch_num 现在统一代表最终的 patch 数量 (单尺度或 DWM 对齐后的)
        patch_num = u.shape[-2]
        # 将 bs 和 nvars 合并到第一个维度
        u = u.reshape(bs * n_vars, patch_num, u.shape[-1])

        # 5. 通过 Transformer Backbone
        z_backbone = self.backbone(u) # Backbone 输出: [(bs * nvars), patch_num, d_model]

        # 6. 通过预测头
        # Head 输入形状: [(bs * nvars), patch_num, d_model] -> 输出 [(bs * nvars), target_window]
        z_head = self.head(z_backbone)
        # Reshape 回 [bs, nvars, target_window]
        z_head = z_head.reshape(bs, n_vars, -1)

        # 7. RevIN 反向标准化 (如果启用)
        if self.revin:
            # 将 [bs, nvars, target_window] 送入 denorm
            z_final = self.revin_layer(z_head, 'denorm')
        else:
            z_final = z_head

        # 8. Permute 最终输出回 [bs, target_window, nvars]
        return z_final.permute(0, 2, 1)