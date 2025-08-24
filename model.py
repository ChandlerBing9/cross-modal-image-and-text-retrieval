import torch
import math
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from timm.models.layers import trunc_normal_, DropPath, LayerNorm2d
from torch.autograd import Variable
from timm.models.layers import trunc_normal_, DropPath, LayerNorm2d


class TextFeatureExtractor(nn.Module):
    def __init__(self, 
                 input_dim=768,
                 hidden_dim=512,
                 num_tencoder=4,
                 num_heads=8,
                 norm_first=True,
                 max_seq_len=64,  # 必须与 TextEmbedder 的 max_length 一致
                 dropout=0.1):
        super().__init__()

        self.embed_dim = input_dim
        self.register_buffer(
            "position_emb",
            self._create_sinusoidal_embeddings(max_seq_len, input_dim)
        )
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=input_dim, nhead=num_heads, dim_feedforward=hidden_dim, 
            dropout=dropout, activation='gelu', batch_first=True, norm_first=norm_first
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layers, num_layers=num_tencoder, norm=nn.LayerNorm(input_dim)
        )
        
        # 输出投影层
        # self.proj = nn.Sequential(
        #     nn.Linear(input_dim, hidden_dim),
        #     nn.GELU(),
        #     nn.Dropout(dropout)
        # )
        self.position_emb = nn.Parameter(torch.zeros(1, max_seq_len, input_dim))  # 初始化的位置编码

    def _create_sinusoidal_embeddings(self, max_len, dim):
        """创建固定正弦位置编码"""
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # [1, max_len, dim]

    # def _extend_position_embeddings(self, seq_len):
    #     """动态扩展位置编码（推理时）"""
    #     if seq_len > self.position_emb.size(1):
    #         # 动态生成新位置编码
    #         new_pe = self._create_sinusoidal_embeddings(seq_len, self.embed_dim)
    #         self.register_buffer("position_emb", new_pe.to(self.position_emb.device))

    def forward(self, precomputed_embeddings):
        """
        :param precomputed_embeddings: 预计算BERT嵌入 [B, L, D]
        :return: 文本特征 [B, L, hidden_dim]
        """
        batch_size, seq_len, hidden_dim = precomputed_embeddings.size()

        # # 动态调整位置编码
        # if seq_len > self.position_emb.size(1):
        #     self._extend_position_embeddings(seq_len)

        # 添加位置编码
        x = precomputed_embeddings + self.position_emb[:, :seq_len, :]

        # Transformer 编码
        x = self.transformer(x)  # [B, L, D]

        # 输出映射
        # x = self.proj(x)  # [B, L, hidden_dim]

        return x
    

#  Get Image Features
def window_partition(x, window_size):
    B, C, H, W = x.shape
    x = x.view(B, C, H // window_size, window_size, W // window_size, window_size)
    windows = x.permute(0, 2, 4, 3, 5, 1).reshape(-1, window_size*window_size, C)
    return windows


def window_reverse(windows, window_size, H, W, B):
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 5, 1, 3, 2, 4).reshape(B, windows.shape[2], H, W)
    return x


def ct_dewindow(ct, W, H, window_size):
    bs = ct.shape[0]
    N=ct.shape[2]
    ct2 = ct.view(-1, W//window_size, H//window_size, window_size, window_size, N).permute(0, 5, 1, 3, 2, 4)
    ct2 = ct2.reshape(bs, N, W*H).transpose(1, 2)
    return ct2


def ct_window(ct, W, H, window_size):
    bs = ct.shape[0]
    N = ct.shape[2]
    ct = ct.view(bs, H // window_size, window_size, W // window_size, window_size, N)
    ct = ct.permute(0, 1, 3, 2, 4, 5)
    return ct


class PosEmbMLPSwinv2D(nn.Module):
    def __init__(self,
                 window_size,
                 pretrained_window_size,
                 num_heads, seq_length,
                 ct_correct=False,
                 no_log=False):
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        self.cpb_mlp = nn.Sequential(nn.Linear(2, 512, bias=True),
                                     nn.ReLU(inplace=True),
                                     nn.Linear(512, num_heads, bias=False))
        relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
        relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
        relative_coords_table = torch.stack(
            torch.meshgrid([relative_coords_h,
                            relative_coords_w])).permute(1, 2, 0).contiguous().unsqueeze(0)  # 1, 2*Wh-1, 2*Ww-1, 2
        if pretrained_window_size[0] > 0:
            relative_coords_table[:, :, :, 0] /= (pretrained_window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (pretrained_window_size[1] - 1)
        else:
            relative_coords_table[:, :, :, 0] /= (self.window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (self.window_size[1] - 1)

        if not no_log:
            relative_coords_table *= 8  # normalize to -8, 8
            relative_coords_table = torch.sign(relative_coords_table) * torch.log2(
                torch.abs(relative_coords_table) + 1.0) / np.log2(8)

        self.register_buffer("relative_coords_table", relative_coords_table)
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)
        self.grid_exists = False
        self.pos_emb = None
        self.deploy = False
        relative_bias = torch.zeros(1, num_heads, seq_length, seq_length)
        self.seq_length = seq_length
        self.register_buffer("relative_bias", relative_bias)
        self.ct_correct=ct_correct

    def switch_to_deploy(self):
        self.deploy = True

    def forward(self, input_tensor, local_window_size):
        if self.deploy:
            input_tensor += self.relative_bias
            return input_tensor
        else:
            self.grid_exists = False

        if not self.grid_exists:
            self.grid_exists = True

            relative_position_bias_table = self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads)
            relative_position_bias = relative_position_bias_table[self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1],
                -1)
            relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
            relative_position_bias = 16 * torch.sigmoid(relative_position_bias)
            n_global_feature = input_tensor.shape[2] - local_window_size
            if n_global_feature > 0 and self.ct_correct:

                step_for_ct=self.window_size[0]/(n_global_feature**0.5+1)
                seq_length = int(n_global_feature ** 0.5)
                indices = []
                for i in range(seq_length):
                    for j in range(seq_length):
                        ind = (i+1)*step_for_ct*self.window_size[0] + (j+1)*step_for_ct
                        indices.append(int(ind))

                top_part = relative_position_bias[:, indices, :]
                lefttop_part = relative_position_bias[:, indices, :][:, :, indices]
                left_part = relative_position_bias[:, :, indices]
            relative_position_bias = torch.nn.functional.pad(relative_position_bias, (n_global_feature,
                                                                                      0,
                                                                                      n_global_feature,
                                                                                      0)).contiguous()
            if n_global_feature>0 and self.ct_correct:
                relative_position_bias = relative_position_bias*0.0
                relative_position_bias[:, :n_global_feature, :n_global_feature] = lefttop_part
                relative_position_bias[:, :n_global_feature, n_global_feature:] = top_part
                relative_position_bias[:, n_global_feature:, :n_global_feature] = left_part

            self.pos_emb = relative_position_bias.unsqueeze(0)
            self.relative_bias = self.pos_emb

        input_tensor += self.pos_emb
        return input_tensor


class PosEmbMLPSwinv1D(nn.Module):
    def __init__(self,
                 dim,
                 rank=2,
                 seq_length=4,
                 conv=False):
        super().__init__()
        self.rank = rank
        if not conv:
            self.cpb_mlp = nn.Sequential(nn.Linear(self.rank, 512, bias=True),
                                         nn.ReLU(),
                                         nn.Linear(512, dim, bias=False))
        else:
            self.cpb_mlp = nn.Sequential(nn.Conv1d(self.rank, 512, 1,bias=True),
                                         nn.ReLU(),
                                         nn.Conv1d(512, dim, 1,bias=False))
        self.grid_exists = False
        self.pos_emb = None
        self.deploy = False
        relative_bias = torch.zeros(1,seq_length, dim)
        self.register_buffer("relative_bias", relative_bias)
        self.conv = conv

    def switch_to_deploy(self):
        self.deploy = True

    def forward(self, input_tensor):
        seq_length = input_tensor.shape[1] if not self.conv else input_tensor.shape[2]
        if self.deploy:
            return input_tensor + self.relative_bias
        else:
            self.grid_exists = False
        if not self.grid_exists:
            self.grid_exists = True
            if self.rank == 1:
                relative_coords_h = torch.arange(0, seq_length, device=input_tensor.device, dtype = input_tensor.dtype)
                relative_coords_h -= seq_length//2
                relative_coords_h /= (seq_length//2)
                relative_coords_table = relative_coords_h
                self.pos_emb = self.cpb_mlp(relative_coords_table.unsqueeze(0).unsqueeze(2))
                self.relative_bias = self.pos_emb
            else:
                seq_length = int(seq_length**0.5)
                relative_coords_h = torch.arange(0, seq_length, device=input_tensor.device, dtype = input_tensor.dtype)
                relative_coords_w = torch.arange(0, seq_length, device=input_tensor.device, dtype = input_tensor.dtype)
                relative_coords_table = torch.stack(torch.meshgrid([relative_coords_h, relative_coords_w])).contiguous().unsqueeze(0)
                relative_coords_table -= seq_length // 2
                relative_coords_table /= (seq_length // 2)
                if not self.conv:
                    self.pos_emb = self.cpb_mlp(relative_coords_table.flatten(2).transpose(1,2))
                else:
                    self.pos_emb = self.cpb_mlp(relative_coords_table.flatten(2))
                self.relative_bias = self.pos_emb
        input_tensor = input_tensor + self.pos_emb
        return input_tensor


class Mlp(nn.Module):
    """
    MLP块
    """

    def __init__(self,
                 in_features,
                 hidden_features=None,
                 out_features=None,
                 act_layer=nn.GELU,
                 drop=0.):
        """
        Args:
            in_features：输入特征维度。
            hidden_features：隐藏特征维度。
            out_features：输出特征维度。
            act_layer：激活函数。
            drop：dropout rate。
        """

        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x_size = x.size()
        x = x.view(-1, x_size[-1])
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        x = x.view(x_size)
        return x


class Downsample(nn.Module):
    """
    下采样块
    """

    def __init__(self,
                 dim,
                 keep_dim=False,
                 ):
        """
        Args:
            dim：特征尺寸维度。
            norm_layer：规范化层。
            keep_dim：是否使用下采样。
        """

        super().__init__()
        if keep_dim:
            dim_out = dim
        else:
            dim_out = 2 * dim
        self.norm = LayerNorm2d(dim)
        self.reduction = nn.Sequential(
            nn.Conv2d(dim, dim_out, 3, 2, 1, bias=False),
        )

    def forward(self, x):
        x = self.norm(x)
        x = self.reduction(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(self, in_chans=3, in_dim=64, dim=96):
        """
        Args:
            in_chans: 输出通道数
            dim: 特征维度
        """
        super().__init__()
        self.proj = nn.Identity()
        self.conv_down = nn.Sequential(
            nn.Conv2d(in_chans, in_dim, 3, 2, 1, bias=False),
            nn.BatchNorm2d(in_dim, eps=1e-4),
            nn.ReLU(),
            nn.Conv2d(in_dim, dim, 3, 2, 1, bias=False),
            nn.BatchNorm2d(dim, eps=1e-4),
            nn.ReLU()
            )

    def forward(self, x):
        x = self.proj(x)
        x = self.conv_down(x)
        return x


class ConvBlock(nn.Module):
    def __init__(self, dim,
                 drop_path=0.,
                 layer_scale=None,
                 kernel_size=3):
        super().__init__()
        """
        Args:
            drop_path：drop路径。
            layer_scale：图层比例系数。
            kernel_size：核大小。
        """
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=kernel_size, stride=1, padding=1)
        self.norm1 = nn.BatchNorm2d(dim, eps=1e-5)
        self.act1 = nn.GELU()
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=kernel_size, stride=1, padding=1)
        self.norm2 = nn.BatchNorm2d(dim, eps=1e-5)
        self.layer_scale = layer_scale
        if layer_scale is not None and type(layer_scale) in [int, float]:
            self.gamma = nn.Parameter(layer_scale * torch.ones(dim))
            self.layer_scale = True
        else:
            self.layer_scale = False
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, global_feature=None):
        input = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.norm2(x)
        if self.layer_scale:
            x = x * self.gamma.view(1, -1, 1, 1)
        x = input + self.drop_path(x)
        return x, global_feature


class WindowAttention(nn.Module):
    """
    窗口注意力
    """
    def __init__(self,
                 dim,
                 num_heads=8,
                 qkv_bias=False,
                 qk_scale=None,
                 attn_drop=0.,
                 proj_drop=0.,
                 resolution=0,
                 seq_length=0):
        super().__init__()
        """
        Args:
            dim：特征尺寸维度。
            num_heads：多头注意头数。
            qkv_bias：用于查询、键、值可学习偏差的bool参数。
            qk_scale：缩放查询的bool参数，键。
            attn_drop：注意力丢失率。
            proj_drop：输出丢失率。
            resolution：特征分辨率。
            seq_length：序列长度。
        """
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        # attention positional bias
        self.pos_emb_funct = PosEmbMLPSwinv2D(window_size=[resolution, resolution],
                                              pretrained_window_size=[resolution, resolution],
                                              num_heads=num_heads,
                                              seq_length=seq_length)

        self.resolution = resolution

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, -1, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.pos_emb_funct(attn, self.resolution ** 2)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, -1, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class HAT(nn.Module):
    """
    融合注意力
    """
    def __init__(self,
                 dim,
                 num_heads,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm,
                 sr_ratio=1.,
                 window_size=7,
                 last=False,
                 layer_scale=None,
                 ct_size=1,
                 do_propagation=False):
        super().__init__()
        """
        Args:
            dim：特征尺寸维度。
            num_heads：多头注意头数。
            mlp_aratio:mlp比率。
            qkv_bias：用于查询、键、值可学习偏差的bool参数。
            qk_scale：缩放查询的bool参数，键。
            drop：drop率。
            attn_drop：注意力drop率。
            proj_drop：输出drop率。
            act_layer：激活函数。
            norm_layer：规范化层。
            sr_ratio：输入与窗口大小之比。
            windows_size：窗口大小。
            last：最后一层标志。
            layer_scale：图层比例系数。
            ct_size：载体令牌本地窗口的维度。
            do_propropagation：启用ct传播。
        """
        # 窗口注意标记的位置编码
        self.pos_embed = PosEmbMLPSwinv1D(dim, rank=2, seq_length=window_size**2)
        self.norm1 = norm_layer(dim)
        # 每个窗口的ct令牌数量
        cr_tokens_per_window = ct_size**2 if sr_ratio > 1 else 0
        # ct总数
        cr_tokens_total = cr_tokens_per_window*sr_ratio*sr_ratio
        self.cr_window = ct_size
        self.attn = WindowAttention(dim,
                                    num_heads=num_heads,
                                    qkv_bias=qkv_bias,
                                    qk_scale=qk_scale,
                                    attn_drop=attn_drop,
                                    proj_drop=drop,
                                    resolution=window_size,
                                    seq_length=window_size**2 + cr_tokens_per_window)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.window_size = window_size

        use_layer_scale = layer_scale is not None and type(layer_scale) in [int, float]
        self.gamma3 = nn.Parameter(layer_scale * torch.ones(dim))  if use_layer_scale else 1
        self.gamma4 = nn.Parameter(layer_scale * torch.ones(dim))  if use_layer_scale else 1

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            # 如果进行分层注意，这部分是对ct的
            self.hat_norm1 = norm_layer(dim)
            self.hat_norm2 = norm_layer(dim)
            self.hat_attn = WindowAttention(
                dim,
                num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                attn_drop=attn_drop, proj_drop=drop, resolution=int(cr_tokens_total**0.5),
                seq_length=cr_tokens_total)

            self.hat_mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
            self.hat_drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
            self.hat_pos_embed = PosEmbMLPSwinv1D(dim, rank=2, seq_length=cr_tokens_total)
            self.gamma1 = nn.Parameter(layer_scale * torch.ones(dim)) if use_layer_scale else 1
            self.gamma2 = nn.Parameter(layer_scale * torch.ones(dim)) if use_layer_scale else 1
            self.upsampler = nn.Upsample(size=window_size, mode='nearest')

        # 跟踪最后一个块，将载体标记添加到特征图中
        self.last = last
        self.do_propagation = do_propagation

    def forward(self, x, carrier_tokens):
        B, T, N = x.shape
        ct = carrier_tokens
        x = self.pos_embed(x)

        if self.sr_ratio > 1:
            # 通过ct令牌进行分层关注
            # 首先注意ct
            Bg, Ng, Hg = ct.shape

            ct = ct_dewindow(ct, self.cr_window*self.sr_ratio, self.cr_window*self.sr_ratio, self.cr_window)

            # ct位置偏差
            ct = self.hat_pos_embed(ct)

            # 注意力+mlp
            ct = ct + self.hat_drop_path(self.gamma1*self.hat_attn(self.hat_norm1(ct)))
            ct = ct + self.hat_drop_path(self.gamma2*self.hat_mlp(self.hat_norm2(ct)))

            # ct放回窗口
            ct = ct_window(ct, self.cr_window * self.sr_ratio, self.cr_window * self.sr_ratio, self.cr_window)

            ct = ct.reshape(x.shape[0], -1, N)
            # 将carrier_tokens连接到窗口标记
            x = torch.cat((ct, x), dim=1)

        # ct和窗口注意力
        x = x + self.drop_path(self.gamma3*self.attn(self.norm1(x)))
        x = x + self.drop_path(self.gamma4*self.mlp(self.norm2(x)))

        if self.sr_ratio > 1:
            # 将窗口和ct拆分
            ctr, x = x.split([x.shape[1] - self.window_size*self.window_size, self.window_size*self.window_size], dim=1)
            ct = ctr.reshape(Bg, Ng, Hg) # reshape ct.
            if self.last and self.do_propagation:
                # 将ct传到图像
                ctr_image_space = ctr.transpose(1, 2).reshape(B, N, self.cr_window, self.cr_window)
                x = x + self.gamma1 * self.upsampler(ctr_image_space.to(dtype=torch.float32)).flatten(2).transpose(1, 2).to(dtype=x.dtype)
        return x, ct


class TokenInitializer(nn.Module):
    """
    ct初始化
    """
    def __init__(self,
                 dim,
                 input_resolution,
                 window_size,
                 ct_size=1):
        """
        Args:
            dim：特征尺寸维度。
            input_resolution：输入图像分辨率。
            windows_size：窗口大小。
            ct_size：ct局部窗口的空间维度
        """
        super().__init__()

        output_size = int(ct_size * input_resolution/window_size)
        stride_size = int(input_resolution/output_size)
        kernel_size = input_resolution - (output_size - 1) * stride_size
        self.pos_embed = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        to_global_feature = nn.Sequential()
        to_global_feature.add_module("pos", self.pos_embed)
        to_global_feature.add_module("pool", nn.AvgPool2d(kernel_size=kernel_size, stride=stride_size))
        self.to_global_feature = to_global_feature
        self.window_size = ct_size

    def forward(self, x):
        x = self.to_global_feature(x)
        B, C, H, W = x.shape
        ct = x.view(B, C, H // self.window_size, self.window_size, W // self.window_size, self.window_size)
        ct = ct.permute(0, 2, 4, 3, 5, 1).reshape(-1, H*W, C)
        return ct


class FasterViTLayer(nn.Module):
    def __init__(self,
                 dim,
                 depth,
                 input_resolution,
                 num_heads,
                 window_size,
                 ct_size=1,
                 conv=False,
                 downsample=True,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 layer_scale=None,
                 layer_scale_conv=None,
                 only_local=False,
                 hierarchy=True,
                 do_propagation=False
                 ):
        """
        Args:
            dim：特征尺寸维度。
            depth：层深度。
            input_resolution：输入分辨率。
            num_heads：关注头部的数量。
            windows_size：窗口大小。
            ct_size：载体令牌本地窗口的空间维度。
            conv：基于conv的阶段标志。
            降采样：降采样旗。
            mlp_aratio:mlp比率。
            qkv_bias：用于查询、键、值可学习偏差的bool参数。
            qk_scale：缩放查询的bool参数，键。
            drop：辍学率。
            attn_drop：注意力丢失率。
            drop_path：下降路径速率。
            layer_scale：图层比例系数。
            layer_scale_conv:conv层尺度系数。
            only _local：本地关注标志。
            hierarchy：层次结构关注标志。
            do_propagation: 启用ct.
        """
        super().__init__()
        self.conv = conv
        self.transformer_block = False
        if conv:
            self.blocks = nn.ModuleList([
                ConvBlock(dim=dim,
                          drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                          layer_scale=layer_scale_conv)
                for i in range(depth)])
            self.transformer_block = False
        else:
            sr_ratio = input_resolution // window_size if not only_local else 1
            self.blocks = nn.ModuleList([
                HAT(dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    sr_ratio=sr_ratio,
                    window_size=window_size,
                    last=(i == depth-1),
                    layer_scale=layer_scale,
                    ct_size=ct_size,
                    do_propagation=do_propagation,
                    )
                for i in range(depth)])
            self.transformer_block = True
        self.downsample = None if not downsample else Downsample(dim=dim)
        if len(self.blocks) and not only_local and input_resolution // window_size > 1 and hierarchy and not self.conv:
            self.global_tokenizer = TokenInitializer(dim,
                                                     input_resolution,
                                                     window_size,
                                                     ct_size=ct_size)
            self.do_gt = True
        else:
            self.do_gt = False

        self.window_size = window_size

    def forward(self, x):
        ct = self.global_tokenizer(x) if self.do_gt else None
        B, C, H, W = x.shape
        if self.transformer_block:
            x = window_partition(x, self.window_size)
        for bn, blk in enumerate(self.blocks):
            x, ct = blk(x, ct)
        if self.transformer_block:
            x = window_reverse(x, self.window_size, H, W, B)
        if self.downsample is None:
            return x
        return self.downsample(x)


class FasterViT(nn.Module):
    def __init__(self,
                 dim,
                 in_dim,
                 depths,
                 window_size,
                 ct_size,
                 mlp_ratio,
                 num_heads,
                 resolution=224,
                 drop_path_rate=0.2,
                 in_chans=3,
                 num_classes=1000,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 layer_scale=None,
                 layer_scale_conv=None,
                 layer_norm_last=False,
                 hat=[False, False, True, False],
                 do_propagation=False,
                 **kwargs):
        """
        Args:
            dim: 特征尺寸的维度。
            in_dim: 内平面特征尺寸的维度。
            depths: 层的深度。
            window_size: 窗口大小。
            ct_size: 载体标记局部窗口的空间维度。
            mlp_ratio: 多层感知机（MLP）的比例系数。
            num_heads: 注意力头的数量。
            resolution: 图像分辨率。
            drop_path_rate: 随机深度（Drop Path）比率。
            in_chans: 输入通道的维度。
            qkv_bias: 查询（Query）、键（Key）、值（Value）是否使用可学习的偏置，布尔值参数。
            qk_scale: 是否对查询和键进行缩放，布尔值参数。
            drop_rate: Dropout 比率。
            attn_drop_rate: 注意力机制中的 Dropout 比率。
            layer_scale: 层缩放系数。
            layer_scale_conv: 卷积层的缩放系数。
            layer_norm_last: 最后阶段是否使用层归一化（Layer Norm），标志位。
            hat: 层次化注意力（Hierarchical Attention）标志位。
            do_propagation: 是否启用载体标记传播（Carrier Token Propagation）。
        """
        super().__init__()
        num_features = int(dim * 2 ** (len(depths) - 1))
        self.patch_embed = PatchEmbed(in_chans=in_chans, in_dim=in_dim, dim=dim)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.levels = nn.ModuleList()
        if hat is None: hat = [True, ]*len(depths)
        for i in range(len(depths)):
            conv = True if (i == 0 or i == 1) else False
            level = FasterViTLayer(dim=int(dim * 2 ** i),
                                   depth=depths[i],
                                   num_heads=num_heads[i],
                                   window_size=window_size[i],
                                   ct_size=ct_size,
                                   mlp_ratio=mlp_ratio,
                                   qkv_bias=qkv_bias,
                                   qk_scale=qk_scale,
                                   conv=conv,
                                   drop=drop_rate,
                                   attn_drop=attn_drop_rate,
                                   drop_path=dpr[sum(depths[:i]):sum(depths[:i + 1])],
                                   downsample=(i < 3),
                                   layer_scale=layer_scale,
                                   layer_scale_conv=layer_scale_conv,
                                   input_resolution=int(2 ** (-2 - i) * resolution),
                                   only_local=not hat[i],
                                   do_propagation=do_propagation)
            self.levels.append(level)
        self.norm = LayerNorm2d(num_features) if layer_norm_last else nn.BatchNorm2d(num_features)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Identity()
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, LayerNorm2d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'rpb'}

    def forward_features(self, x):
        x = self.patch_embed(x)
        for level in self.levels:
            x = level(x)
        x = self.norm(x)
        return x
    
    # def forward_head(self, x):
    #     x = self.avgpool(x)
    #     x = torch.flatten(x, 1)
    #     x = self.head(x)
    #     return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.forward_head(x)
        return x
    

def l1norm(X, dim, eps=1e-8):
    """L1-normalize columns of X
    """
    norm = torch.abs(X).sum(dim=dim, keepdim=True) + eps
    X = torch.div(X, norm)
    return X


def l2norm(X, dim, eps=1e-8):
    """L2-normalize columns of X
    """
    norm = torch.pow(X, 2).sum(dim=dim, keepdim=True).sqrt() + eps
    X = torch.div(X, norm)
    return X


def func_attention(query, context, opt, smooth, eps=1e-8):
    """
    query: (n_context, queryL, d)
    context: (n_context, sourceL, d)
    """
    batch_size_q, queryL = query.size(0), query.size(1)
    batch_size, sourceL = context.size(0), context.size(1)


    # Get attention
    # --> (batch, d, queryL)
    queryT = torch.transpose(query, 1, 2)

    # (batch, sourceL, d)(batch, d, queryL)
    # --> (batch, sourceL, queryL)
    attn = torch.bmm(context, queryT)
    if opt.raw_feature_norm == "softmax":
        # --> (batch*sourceL, queryL)
        attn = attn.view(batch_size*sourceL, queryL)
        attn = nn.Softmax()(attn)
        # --> (batch, sourceL, queryL)
        attn = attn.view(batch_size, sourceL, queryL)
    elif opt.raw_feature_norm == "l2norm":
        attn = l2norm(attn, 2)
    elif opt.raw_feature_norm == "clipped_l2norm":
        attn = nn.LeakyReLU(0.1)(attn)
        attn = l2norm(attn, 2)
    elif opt.raw_feature_norm == "l1norm":
        attn = l1norm(attn, 2)
    elif opt.raw_feature_norm == "clipped_l1norm":
        attn = nn.LeakyReLU(0.1)(attn)
        attn = l1norm(attn, 2)
    elif opt.raw_feature_norm == "clipped":
        attn = nn.LeakyReLU(0.1)(attn)
    elif opt.raw_feature_norm == "no_norm":
        pass
    else:
        raise ValueError("unknown first norm type:", opt.raw_feature_norm)
    # --> (batch, queryL, sourceL)
    attn = torch.transpose(attn, 1, 2).contiguous()
    # --> (batch*queryL, sourceL)
    attn = attn.view(batch_size*queryL, sourceL)
    attn = nn.Softmax()(attn*smooth)
    # --> (batch, queryL, sourceL)
    attn = attn.view(batch_size, queryL, sourceL)
    # --> (batch, sourceL, queryL)
    attnT = torch.transpose(attn, 1, 2).contiguous()

    # --> (batch, d, sourceL)
    contextT = torch.transpose(context, 1, 2)
    # (batch x d x sourceL)(batch x sourceL x queryL)
    # --> (batch, d, queryL)
    weightedContext = torch.bmm(contextT, attnT)
    # --> (batch, queryL, d)
    weightedContext = torch.transpose(weightedContext, 1, 2)

    return weightedContext, attnT


def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    """Returns cosine similarity between x1 and x2, computed along dim."""
    w12 = torch.sum(x1 * x2, dim)
    w1 = torch.norm(x1, 2, dim)
    w2 = torch.norm(x2, 2, dim)
    return (w12 / (w1 * w2).clamp(min=eps)).squeeze()


def xattn_score_t2i(images, captions, cap_lens, opt):
    """
    Images: (n_image, n_regions, d) matrix of images
    Captions: (n_caption, max_n_word, d) matrix of captions
    CapLens: (n_caption) array of caption lengths
    """
    similarities = []
    n_image = images.size(0)
    n_caption = captions.size(0)
    for i in range(n_caption):
        # Get the i-th text description
        n_word = cap_lens[i]
        cap_i = captions[i, :n_word, :].unsqueeze(0).contiguous()
        # --> (n_image, n_word, d)
        cap_i_expand = cap_i.repeat(n_image, 1, 1)
        """
            word(query): (n_image, n_word, d)
            image(context): (n_image, n_regions, d)
            weiContext: (n_image, n_word, d)
            attn: (n_image, n_region, n_word)
        """
        weiContext, attn = func_attention(cap_i_expand, images, opt, smooth=opt.lambda_softmax)
        cap_i_expand = cap_i_expand.contiguous()
        weiContext = weiContext.contiguous()
        # (n_image, n_word)
        row_sim = cosine_similarity(cap_i_expand, weiContext, dim=2)
        if opt.agg_func == 'LogSumExp':
            row_sim.mul_(opt.lambda_lse).exp_()
            row_sim = row_sim.sum(dim=1, keepdim=True)
            row_sim = torch.log(row_sim)/opt.lambda_lse
        elif opt.agg_func == 'Max':
            row_sim = row_sim.max(dim=1, keepdim=True)[0]
        elif opt.agg_func == 'Sum':
            row_sim = row_sim.sum(dim=1, keepdim=True)
        elif opt.agg_func == 'Mean':
            row_sim = row_sim.mean(dim=1, keepdim=True)
        else:
            raise ValueError("unknown aggfunc: {}".format(opt.agg_func))
        similarities.append(row_sim)

    # (n_image, n_caption)
    similarities = torch.cat(similarities, 1)
    
    return similarities


def xattn_score_i2t(images, captions, cap_lens, opt):
    """
    Images: (batch_size, n_regions, d) matrix of images
    Captions: (batch_size, max_n_words, d) matrix of captions
    CapLens: (batch_size) array of caption lengths
    """
    similarities = []
    n_image = images.size(0)
    n_caption = captions.size(0)
    for i in range(n_caption):
        # Get the i-th text description
        n_word = cap_lens[i]
        cap_i = captions[i, :n_word, :].unsqueeze(0).contiguous()
        # (n_image, n_word, d)
        cap_i_expand = cap_i.repeat(n_image, 1, 1)
        """
            word(query): (n_image, n_word, d)
            image(context): (n_image, n_region, d)
            weiContext: (n_image, n_region, d)
            attn: (n_image, n_word, n_region)
        """
        weiContext, attn = func_attention(images, cap_i_expand, opt, smooth=opt.lambda_softmax)
        # (n_image, n_region)
        row_sim = cosine_similarity(images, weiContext, dim=2)
        if opt.agg_func == 'LogSumExp':
            row_sim.mul_(opt.lambda_lse).exp_()
            row_sim = row_sim.sum(dim=1, keepdim=True)
            row_sim = torch.log(row_sim)/opt.lambda_lse
        elif opt.agg_func == 'Max':
            row_sim = row_sim.max(dim=1, keepdim=True)[0]
        elif opt.agg_func == 'Sum':
            row_sim = row_sim.sum(dim=1, keepdim=True)
        elif opt.agg_func == 'Mean':
            row_sim = row_sim.mean(dim=1, keepdim=True)
        else:
            raise ValueError("unknown aggfunc: {}".format(opt.agg_func))
        similarities.append(row_sim)

    # (n_image, n_caption)
    similarities = torch.cat(similarities, 1)
    return similarities


class ContrastiveLoss(nn.Module):
    """
    Compute contrastive loss
    """
    def __init__(self, opt, margin=0, max_violation=True):
        super(ContrastiveLoss, self).__init__()
        self.opt = opt
        self.margin = margin
        self.max_violation = max_violation

    def forward(self, im, s, s_l, device):
        # compute image-sentence score matrix
        if self.opt.cross_attn == 't2i':
            scores = xattn_score_t2i(im, s, s_l, self.opt)
        elif self.opt.cross_attn == 'i2t':
            scores = xattn_score_i2t(im, s, s_l, self.opt)
        else:
            raise ValueError("unknown first norm type:", self.opt.raw_feature_norm)
        diagonal = scores.diag().view(im.size(0), 1)
        d1 = diagonal.expand_as(scores)
        d2 = diagonal.t().expand_as(scores)

        # compare every diagonal score to scores in its column
        # caption retrieval
        cost_s = (self.margin + scores - d1).clamp(min=0)
        # compare every diagonal score to scores in its row
        # image retrieval
        cost_im = (self.margin + scores - d2).clamp(min=0)

        # clear diagonals
        mask = torch.eye(scores.size(0), device=scores.device) > .5
        I = Variable(mask).to(device)
        # if torch.cuda.is_available():
        #     I = I.cuda()
        cost_s = cost_s.masked_fill_(I, 0)
        cost_im = cost_im.masked_fill_(I, 0)

        # keep the maximum violating negative for each query
        if self.max_violation:
            cost_s = cost_s.max(1)[0]
            cost_im = cost_im.max(0)[0]
        return cost_s.sum() + cost_im.sum()
    

# 1. GCN特征对齐模块
class GCNAlign(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x, edge_index):
        x = self.relu(self.conv1(x, edge_index))
        x = self.relu(self.conv2(x, edge_index))
        x = self.conv3(x, edge_index)
        return x

# 2. 跨模态模型整合
class CrossModalModel(nn.Module):
    def __init__(self, img_encoder, txt_encoder, gcn_hidden, gcn_out):
        super().__init__()
        self.img_encoder = img_encoder
        self.txt_encoder = txt_encoder
        
        # 图像特征投影
        self.img_proj = nn.Sequential(
            nn.Linear(768, 1024),
            nn.GELU(),
            nn.LayerNorm(1024),
            nn.Linear(1024, gcn_out))

        self.txt_proj = nn.Sequential(
            nn.Linear(768, 1024),
            nn.GELU(),
            nn.LayerNorm(1024),
            nn.Linear(1024, gcn_out))
        
        # GCN对齐模块
        self.gcn = GCNAlign(gcn_out, gcn_hidden, gcn_out)

        self.sim_matrix = nn.Parameter(torch.randn(gcn_out, gcn_out))

        self.cross_attn = nn.MultiheadAttention(embed_dim=gcn_out, num_heads=8)

    def forward(self, imgs, txt_embeds):
        # 提取图像特征
        img_feats = self.img_encoder.forward_features(imgs)
        img_feats = img_feats.flatten(2).permute(0, 2, 1)
        img_feats = self.img_proj(img_feats)
        
        # if imgs is None or txt_embeds is None:
        #     return img_feats, txt_embeds

        # 提取文本特征
        txt_feats = self.txt_encoder(txt_embeds)
        # txt_feats = torch.mean(txt_feats, dim=1)
        txt_feats = self.txt_proj(txt_feats)

        img_feats = img_feats @ self.sim_matrix
        txt_feats = txt_feats @ self.sim_matrix.T

        # 构建图数据
        batch_size = imgs.size(0)
        node_feats = torch.cat([img_feats, txt_feats], dim=0)
        
        # 构建边索引 (图像-文本全连接)
        edge_indices = []
        for i in range(batch_size):
            edge_indices.append([i, i + batch_size])
            edge_indices.append([i + batch_size, i])
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous().to(imgs.device)
        
        # GCN处理
        aligned_feats = self.gcn(node_feats, edge_index)
        
        # 分离特征
        img_aligned = aligned_feats[:batch_size]
        txt_aligned = aligned_feats[batch_size:]

        # 归一化
        img_aligned = F.normalize(img_aligned, p=2, dim=-1)
        txt_aligned = F.normalize(txt_aligned, p=2, dim=-1)

        cross_feats, _ = self.cross_attn(
            img_aligned.transpose(0,1), 
            txt_aligned.transpose(0,1), 
            txt_aligned.transpose(0,1)
        )
        img_aligned = cross_feats.transpose(0,1)

        return img_aligned, txt_aligned



class PhraseLevelEncoder(nn.Module):
    """短语级特征编码器（式4-3至4-6）"""
    def __init__(self, d_model, nhead, num_layers=2, k=3):
        super().__init__()
        self.k = k  # 滑动窗口大小
        self.pool = nn.AdaptiveAvgPool1d(1)
        encoder_layer = nn.TransformerEncoderLayer(d_model*k, nhead, dim_feedforward=4*d_model)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.reduce_dim = nn.Linear(d_model*k, d_model)
        
    def forward(self, T_word):
        # T_word: [B, L, d]
        B, L, d = T_word.shape
        # 滑动窗口生成短语组（式4-3）
        phrases = [T_word[:, i:i+self.k] for i in range(L - self.k + 1)]
        phrases = torch.stack(phrases, dim=1)  # [B, n_phrase, k, d]
        phrases = phrases.view(B, -1, self.k*d)  # [B, n_phrase, k*d]
        # Transformer编码（式4-4）
        P = self.transformer(phrases)  
        # 池化（式4-5）
        p = self.pool(P.transpose(1,2)).squeeze(-1)  
        return self.reduce_dim(p)  # [B, n_phrase, d]

class UGCNLayer(nn.Module):
    """U-GCN单层（实现式4-20至4-40）"""
    def __init__(self, in_dim, out_dim, theta=0.2):
        super().__init__()
        self.theta = theta
        # 更新门参数
        self.W_z = nn.Linear(2*in_dim, 1)
        # 变化感知门参数
        self.W_c = nn.Linear(2*in_dim, 1)
        # 特征聚合参数
        self.W_o = nn.Linear(in_dim, out_dim)
        self.W_h = nn.Linear(2*in_dim, out_dim)

        self.W_z_t = nn.Linear(2*in_dim, 1)  # 文本模态更新门
        self.W_c_t = nn.Linear(2*in_dim, 1)  # 文本模态变化感知门
        self.W_o_t = nn.Linear(in_dim, out_dim)  # 文本特征投影
        self.W_h_t = nn.Linear(2*in_dim, out_dim)  # 文本特征更新
        
    def compute_gates(self, x1, x2, delta_x1, delta_x2, W):
        """计算门控值（式4-20至4-30）"""
        x_concat = torch.cat([x1, x2], dim=-1)
        z = torch.sigmoid(self.W_z(x_concat))  # 更新门
        delta_concat = torch.cat([delta_x1, delta_x2], dim=-1)
        c = torch.sigmoid(self.W_c(delta_concat))  # 变化感知门
        g = z * c
        g = torch.where(g > self.theta, g, torch.ones_like(g))  # 应用阈值
        return g.squeeze()
    
    def forward(self, v, t, omega_v, omega_t, omega_vt, prev_v, prev_t):
        # v/t: 当前层特征，prev_v/t: 前一层特征
        delta_v = torch.abs(v - prev_v)  # 式4-23
        delta_t = torch.abs(t - prev_t)  # 式4-24
        
        # 更新边权重（式4-31至4-33）
        B, Nv, _ = v.shape
        Nt = t.shape[1]
        
        # 模态内边更新（示例图像模态）
        g_v = self.compute_gates(v.unsqueeze(2), v.unsqueeze(1), 
                               delta_v.unsqueeze(2), delta_v.unsqueeze(1), 
                               self.W_z)
        omega_v_new = g_v * omega_v + (1 - g_v) * omega_v  # 简化的权重更新
        
        # 跨模态边更新（示例）
        g_vt = self.compute_gates(v.unsqueeze(2), t.unsqueeze(1),
                                delta_v.unsqueeze(2), delta_t.unsqueeze(1),
                                self.W_z)
        omega_vt_new = g_vt * omega_vt + (1 - g_vt) * omega_vt
        
        # 特征聚合（式4-34至4-37）
        O_v = torch.einsum('bnm,bmd->bnd', omega_v_new, self.W_o(v)) + \
              torch.einsum('bnt,btd->bnd', omega_vt_new, self.W_o(t))
        v_new = torch.sigmoid(self.W_h(torch.cat([v, O_v], dim=-1)))
        
        # === 文本模态边更新 ===
        # 计算文本模态门控（式4-21,4-26）
        g_t = self.compute_gates(t.unsqueeze(2), t.unsqueeze(1), 
                               delta_t.unsqueeze(2), delta_t.unsqueeze(1), 
                               self.W_z_t)
        omega_t_new = g_t * omega_t + (1 - g_t) * omega_t  # 式4-32

        # === 跨模态边更新（文本到图像方向）===
        g_tv = self.compute_gates(t.unsqueeze(2), v.unsqueeze(1),
                                 delta_t.unsqueeze(2), delta_v.unsqueeze(1),
                                 self.W_z)
        omega_vt_tv = g_tv * omega_vt + (1 - g_tv) * omega_vt  # 反向边更新

        # === 文本特征聚合 ===
        # 模态内聚合（式4-35前半）
        O_t_intra = torch.einsum('bnm,bmd->bnd', omega_t_new, self.W_o_t(t))
        # 跨模态聚合（式4-35后半，考虑双向边）
        O_t_cross = torch.einsum('bnm,bmd->bnd', omega_vt_tv.transpose(1,2), self.W_o_t(v))
        O_t = O_t_intra + O_t_cross  # 式4-35组合

        # === 文本特征更新 ===
        t_new = torch.sigmoid(self.W_h_t(torch.cat([t, O_t], dim=-1)))  # 式4-37

        return v_new, t_new, omega_v_new, omega_t_new, omega_vt_new

class CrossModalModelFour(nn.Module):
    """整合所有组件的新模型（对应论文第4章）"""
    def __init__(self, img_encoder, txt_encoder, gcn_hidden=512, gcn_out=256):
        super().__init__()
        self.img_encoder = img_encoder
        self.txt_encoder = txt_encoder
        
        # 图像特征投影（式4-1,4-2）
        self.proj_vl = nn.Sequential(
            nn.Linear(768, gcn_out), nn.GELU(), nn.LayerNorm(gcn_out))
        self.proj_vg = nn.Sequential(
            nn.Linear(768, gcn_out), nn.GELU(), nn.LayerNorm(gcn_out))
        
        # 文本特征处理（式4-3至4-6）
        self.word_proj = nn.Linear(768, gcn_out)
        self.phrase_encoder = PhraseLevelEncoder(gcn_out, nhead=8, k=3)
        
        # 图结构初始化
        self.gcn_low = UGCNLayer(gcn_out, gcn_out)  # 底层图
        self.gcn_mid = UGCNLayer(gcn_out, gcn_out)  # 中层图
        
        # 负感知注意力参数（参考n_model.py）
        self.lambda_softmax = nn.Parameter(torch.tensor(9.0))
        self.thres = nn.Parameter(torch.tensor(0.5))  # 式4-11的t_k
        
        # 相似度融合参数（式4-44）
        self.delta = nn.Parameter(torch.tensor(0.7))
        
    def compute_negative_aware_attn(self, img_feats, txt_feats):
        """负感知注意力计算（式4-7至4-19，参考n_model.py的xattn_score）"""
        # 简化的实现，实际需按论文细节调整
        attn = torch.einsum('bnd,bmd->bnm', txt_feats, img_feats)
        attn_pos = F.softmax(attn * self.lambda_softmax, dim=-1)
        attn_neg = F.softmax((attn - self.thres) * self.lambda_softmax, dim=-1)
        return attn_pos - attn_neg  # 组合正负注意力
    
    def forward(self, imgs, txt_embeds):
        # === 图像特征提取 ===
        img_feats = self.img_encoder.forward_features(imgs)
        # 提取V_L和V_G（假设从HAT层获取）
        V_L = self.proj_vl(img_feats['hat_vl'])  # 式4-1
        V_G = self.proj_vg(img_feats['hat_vg'])  # 式4-2
        
        # === 文本特征提取 ===
        txt_word = self.txt_encoder(txt_embeds)  # 词级特征
        txt_word = self.word_proj(txt_word)
        txt_phrase = self.phrase_encoder(txt_word)  # 短语级特征
        
        # === 构建图结构 ===
        # 图像图（底层V_L，中层V_G）
        omega_v_low = F.cosine_similarity(V_L.unsqueeze(2), V_L.unsqueeze(1), dim=-1)
        omega_v_mid = F.cosine_similarity(V_G.unsqueeze(2), V_G.unsqueeze(1), dim=-1)
        
        # 文本图（单词级和短语级）
        omega_t_word = F.cosine_similarity(txt_word.unsqueeze(2), txt_word.unsqueeze(1), dim=-1)
        omega_t_phrase = F.cosine_similarity(txt_phrase.unsqueeze(2), txt_phrase.unsqueeze(1), dim=-1)
        
        # 跨模态边权重（式4-12至4-19）
        omega_vt_low = self.compute_negative_aware_attn(V_L, txt_word)
        omega_vt_mid = self.compute_negative_aware_attn(V_G, txt_phrase)
        
        # === U-GCN处理 ===
        # 底层图处理（示例）
        v_low, t_word, *_ = self.gcn_low(
            V_L, txt_word, omega_v_low, omega_t_word, omega_vt_low, V_L, txt_word)
        
        # 中层图处理
        v_mid, t_phrase, *_ = self.gcn_mid(
            V_G, txt_phrase, omega_v_mid, omega_t_phrase, omega_vt_mid, V_G, txt_phrase)
        
        # === 相似度计算（式4-41至4-44）===
        sim_low = F.cosine_similarity(v_low.mean(1), t_word.mean(1))
        sim_mid = F.cosine_similarity(v_mid.mean(1), t_phrase.mean(1))
        sim_final = self.delta * sim_low + (1 - self.delta) * sim_mid
        
        return sim_final
    
    def compute_smooth_loss(self, omega_prev, omega_current):
        """平滑约束损失（式4-38至4-40）"""
        loss_intra = F.mse_loss(omega_prev['intra'], omega_current['intra'])
        loss_cross = F.mse_loss(omega_prev['cross'], omega_current['cross'])
        return loss_intra + 0.5 * loss_cross  # λ=0.5