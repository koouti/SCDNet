#from symbol import factor

import torch
from torch import nn, einsum
import math
import numpy as np
from einops import rearrange
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super(MultiHeadAttention, self).__init__()

    def positional_encoding_2d(self, d_model, height, width):
        """
        reference: wzlxjtu/PositionalEncoding2D

        :param d_model: dimension of the model
        :param height: height of the positions
        :param width: width of the positions
        :return: d_model*height*width position matrix
        """
        if d_model % 4 != 0:
            raise ValueError("Cannot use sin/cos positional encoding with "
                             "odd dimension (got dim={:d})".format(d_model))
        pe = torch.zeros(d_model, height, width)
        try:
            pe = pe.to(torch.device("cuda:0"))
        except RuntimeError:
            pass
        # Each dimension use half of d_model
        d_model = int(d_model / 2)
        div_term = torch.exp(
            torch.arange(0., d_model, 2) * -(math.log(10000.0) / d_model))
        pos_w = torch.arange(0., width).unsqueeze(1)
        pos_h = torch.arange(0., height).unsqueeze(1)
        pe[0:d_model:2, :, :] = torch.sin(pos_w * div_term).transpose(
            0, 1).unsqueeze(1).repeat(1, height, 1)
        pe[1:d_model:2, :, :] = torch.cos(pos_w * div_term).transpose(
            0, 1).unsqueeze(1).repeat(1, height, 1)
        pe[d_model::2, :, :] = torch.sin(pos_h * div_term).transpose(
            0, 1).unsqueeze(2).repeat(1, 1, width)
        pe[d_model + 1::2, :, :] = torch.cos(pos_h * div_term).transpose(
            0, 1).unsqueeze(2).repeat(1, 1, width)
        return pe

    def forward(self, x):
        raise NotImplementedError()

class Conv(nn.Module):
    def __init__(self, inp_dim, out_dim, kernel_size=3, stride=1, bn=False, relu=True, bias=True):
        super(Conv, self).__init__()
        self.inp_dim = inp_dim
        self.conv = nn.Conv2d(inp_dim, out_dim, kernel_size, stride, padding=(kernel_size-1)//2, bias=bias)
        self.relu = None
        self.bn = None
        if relu:
            self.relu = nn.ReLU(inplace=True)
        if bn:
            self.bn = nn.BatchNorm2d(out_dim)

    def forward(self, x):
        assert x.size()[1] == self.inp_dim, "{} {}".format(x.size()[1], self.inp_dim)
        # print("++",x.size()[1],self.inp_dim,x.size()[1],self.inp_dim)
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x
class Residual(nn.Module):
    def __init__(self, inp_dim, out_dim):
        super(Residual, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(inp_dim)
        self.conv1 = Conv(inp_dim, int(out_dim/2), 1, relu=False)
        self.bn2 = nn.BatchNorm2d(int(out_dim/2))
        self.conv2 = Conv(int(out_dim/2), int(out_dim/2), 3, relu=False)
        self.bn3 = nn.BatchNorm2d(int(out_dim/2))
        self.conv3 = Conv(int(out_dim/2), out_dim, 1, relu=False)
        self.skip_layer = Conv(inp_dim, out_dim, 1, relu=False)
        if inp_dim == out_dim:
            self.need_skip = False
        else:
            self.need_skip = True
        
    def forward(self, x):
        if self.need_skip:
            residual = self.skip_layer(x)
        else:
            residual = x
        out = self.bn1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn3(out)
        out = self.relu(out)
        out = self.conv3(out)
        out += residual
        return out 
    
class ConvRelPosEnc(nn.Module):
    """ Convolutional relative position encoding. """
    def __init__(self, Ch, h, window):
        """
        Initialization.
            Ch: Channels per head.
            h: Number of heads.
            window: Window size(s) in convolutional relative positional encoding. It can have two forms:
                    1. An integer of window size, which assigns all attention heads with the same window size in ConvRelPosEnc.
                    2. A dict mapping window size to #attention head splits (e.g. {window size 1: #attention head split 1, window size 2: #attention head split 2})
                       It will apply different window size to the attention head splits.
        """
        super().__init__()

        if isinstance(window, int):
            window = {window: h}                                                         # Set the same window size for all attention heads.
            self.window = window
        elif isinstance(window, dict):
            self.window = window
        else:
            raise ValueError()            
        
        self.conv_list = nn.ModuleList()
        self.head_splits = []
        for cur_window, cur_head_split in window.items():
            dilation = 1                                                                 # Use dilation=1 at default.
            padding_size = (cur_window + (cur_window - 1) * (dilation - 1)) // 2         # Determine padding size. Ref: https://discuss.pytorch.org/t/how-to-keep-the-shape-of-input-and-output-same-when-dilation-conv/14338
            cur_conv = nn.Conv2d(cur_head_split*Ch, cur_head_split*Ch,
                kernel_size=(cur_window, cur_window), 
                padding=(padding_size, padding_size),
                dilation=(dilation, dilation),                          
                groups=cur_head_split*Ch,
            )
            self.conv_list.append(cur_conv)
            self.head_splits.append(cur_head_split)
        self.channel_splits = [x*Ch for x in self.head_splits]

    def forward(self, q, v, size):
        B, h, N, Ch = q.shape
        H, W = size
        assert N == H * W
        # print(q.shape,v.shape)
        # Convolutional relative position encoding.
        # q_img = q                                                             # Shape: [B, h, H*W, Ch].
        # v_img = v                                                             # Shape: [B, h, H*W, Ch].
        #print(q.shape,v.shape)
        v_img = rearrange(v, 'B h (H W) Ch -> B (h Ch) H W', H=H, W=W)               # Shape: [B, h, H*W, Ch] -> [B, h*Ch, H, W].
        #print(f"v_img shape: {v_img.shape}")
        #print(f"self.channel_splits: {self.channel_splits}")
        v_img_list = torch.split(v_img, self.channel_splits, dim=1)                      # Split according to channels.
        conv_v_img_list = [conv(x) for conv, x in zip(self.conv_list, v_img_list)]
        conv_v_img = torch.cat(conv_v_img_list, dim=1)
        conv_v_img = rearrange(conv_v_img, 'B (h Ch) H W -> B h (H W) Ch', h=h)          # Shape: [B, h*Ch, H, W] -> [B, h, H*W, Ch].

        EV_hat_img = q* conv_v_img
        # print(EV_hat_img.shape)
        zero = torch.zeros((B, h, 0, Ch), dtype=q.dtype, layout=q.layout, device=q.device)
        EV_hat = torch.cat((zero, EV_hat_img), dim=2)                                # Shape: [B, h, N, Ch].
        # print(EV_hat.shape)
        return EV_hat
        
class FactorAtt_ConvRelPosEnc(nn.Module):
    """ Factorized attention with convolutional relative position encoding class. """
    def __init__(self, dim, num_heads=8, qkv_bias=False,  proj_drop=0.):
        super().__init__()
        """
        初始化函数，设置各个层和超参数。

        参数:
        dim (int): 输入特征维度（例如，模型的隐藏层大小）。
        num_heads (int, 默认为 8): 多头注意力中的头数。
        qkv_bias (bool, 默认为 False): 是否在 Q, K, V 的线性变换中添加偏置项。
        proj_drop (float, 默认为 0.0): 输出投影的 Dropout 比例。
        """
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # 定义 Q, K, V 的线性变换（输入 dim -> dim * 3）
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)                                       # Note: attn_drop is actually not used.
        self.proj = nn.Linear(dim, dim)

        # Dropout 层，用于输出投影后的丢弃
        self.proj_drop = nn.Dropout(proj_drop)

        # Shared convolutional relative position encoding.
        # 定义共享的卷积相对位置编码（ConvRelPosEnc）
        # 使用一个卷积来获取不同窗口大小的相对位置编码
        self.crpe = ConvRelPosEnc(Ch=dim // num_heads, h=num_heads, window={3:2, 5:3, 7:3})

    def forward(self, q,k,v, size):
        B, N, C = size[0],size[1],size[2]

        # # Generate Q, K, V.
        # qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)  # Shape: [3, B, h, N, Ch].
        # q, k, v = qkv[0], qkv[1], qkv[2]                                                 # Shape: [B, h, N, Ch].

        # q, k, v : [1, 8, 128*128, 8] [Batch_size, Heads, Squence, Channels] 多头数、时序长度、通道数
        # Factorized attention. 对 k 的第 2 个维度（序列长度 NN）应用 Softmax 操作，计算每个序列位置的归一化权重
        # k_softmax: [1, 8, 128*128, 8]
        k_softmax = k.softmax(dim=2)

        # Softmax on dim N. 使用爱因斯坦求和约定 (einsum) 将 k_softmax 和 v 进行逐位置点积，结果相当于计算 kT⋅v。
        # k_softmax: [1,8,128*128,8] * v:[1,8,128*128,8] -> k_softmax_T_dot_v: [1,8,8,8]
        k_softmax_T_dot_v = einsum('b h n k, b h n v -> b h k v', k_softmax, v)          # Shape: [B, h, Ch, Ch].

        # 使用 einsum 将 q 与 k_softmax_T_dot_v 进行点积，计算注意力权重的加权值。结果相当于计算 q⋅vT。
        # q:[1, 8, 128*128, 8] * k_softmax_T_dot_v:[1,8,8,8] -> factor_att:[1, 8, 128*128, 8]
        factor_att        = einsum('b h n k, b h k v -> b h n v', q, k_softmax_T_dot_v)  # Shape: [B, h, N, Ch].

        # Convolutional relative position encoding. 计算卷积相对位置编码 (CRPE)
        # crpe : [1, 8, 128*128, 8]
        crpe = self.crpe(q, v, size=[size[3],size[4]])                                                # Shape: [B, h, N, Ch].

        # Merge and reshape. 合并注意力结果和位置编码
        # x: [1, 8, 128*128, 8]
        x = self.scale * factor_att + crpe

        x = x.transpose(1, 2).reshape(B, N, C)                                           # Shape: [B, h, N, Ch] -> [B, N, h, Ch] -> [B, N, C].

        # Output projection.
        x = self.proj(x)
        x = self.proj_drop(x)

        return x   
    
class PositionalEncoding2D(nn.Module):
    def __init__(self, channels):
        """
        :param channels: The last dimension of the tensor you want to apply pos emb to.
        """
        super(PositionalEncoding2D, self).__init__()
        channels = int(np.ceil(channels / 2))
        self.channels = channels
        inv_freq = 1. / (10000
                         **(torch.arange(0, channels, 2).float() / channels))
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, tensor):
        """
        :param tensor: A 4d tensor of size (batch_size, x, y, ch)
        :return: Positional Encoding Matrix of size (batch_size, x, y, ch)
        """
        if len(tensor.shape) != 4:
            raise RuntimeError("The input tensor has to be 4d!")
        batch_size, x, y, orig_ch = tensor.shape
        pos_x = torch.arange(x,
                             device=tensor.device).type(self.inv_freq.type())
        pos_y = torch.arange(y,
                             device=tensor.device).type(self.inv_freq.type())
        sin_inp_x = torch.einsum("i,j->ij", pos_x, self.inv_freq)
        sin_inp_y = torch.einsum("i,j->ij", pos_y, self.inv_freq)
        
        emb_x = torch.cat((sin_inp_x.sin(), sin_inp_x.cos()),
                          dim=-1).unsqueeze(1)
        emb_y = torch.cat((sin_inp_y.sin(), sin_inp_y.cos()), dim=-1)
        emb = torch.zeros((x, y, self.channels * 2),
                          device=tensor.device).type(tensor.type())
        emb[:, :, :self.channels] = emb_x
        emb[:, :, self.channels:2 * self.channels] = emb_y

        return emb[None, :, :, :orig_ch].repeat(batch_size, 1, 1, 1)

class PositionalEncodingPermute2D(nn.Module):
    def __init__(self, channels):
        """
        Accepts (batchsize, ch, x, y) instead of (batchsize, x, y, ch)        
        """
        super(PositionalEncodingPermute2D, self).__init__()
        self.penc = PositionalEncoding2D(channels)
        

    def forward(self, tensor):
        tensor = tensor.permute(0, 2, 3, 1)
        enc = self.penc(tensor)
        return enc.permute(0, 3, 1, 2)


class MultiHeadDense(nn.Module):
    def __init__(self, d, bias=False):
        super(MultiHeadDense, self).__init__()

        # 初始化权重矩阵，d是输入和输出的维度（注意，这里假设输入和输出维度相同）
        # 定义一个可学习的权重矩阵
        self.weight = nn.Parameter(torch.Tensor(d, d))
        # 如果bias参数为True，则抛出异常
        # 此处并没有实现带偏置项的情况，因此如果bias为True，程序会抛出NotImplementedError
        if bias:
            raise NotImplementedError()
            self.bias = Parameter(torch.Tensor(d, d))
        else:
            self.register_parameter('bias', None)
        # 如果不使用偏置项，则注册一个空的参数（即None）
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # 使用Kaiming均匀分布初始化权重参数
        # Kaiming初始化常用于ReLU激活函数，以避免梯度消失或爆炸
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # x:[b, h*w, d]
        # x的形状为：[b, h*w, d]
        # b: batch size, h*w: 特征的数量（如图像的宽度*高度），d: 特征的维度

        b, wh, d = x.size()

        # 对输入x应用批量矩阵乘法（batch matrix multiplication）操作
        # 将x（[b, h*w, d]）与权重矩阵self.weight（[d, d]）进行乘法
        # 由于self.weight的形状为[d, d]，为了实现批量矩阵乘法，需要将权重矩阵扩展为[b, d, d]的形状
        # 此时初始化的权重矩阵可以同 batch_size x hw x d 的数据张量进行批量矩阵乘法运算
        # 使用torch.bmm进行批量矩阵乘法计算
        x = torch.bmm(x, self.weight.repeat(b, 1, 1))
        # x = F.linear(x, self.weight, self.bias)
        return x

class MultiHeadCrossAttention(MultiHeadAttention):
    def __init__(self, channelY, channelS, ch_out, drop_rate=0.2,qkv_bias=False):
        super(MultiHeadCrossAttention, self).__init__()
        self.Sconv = nn.Sequential(
            nn.Conv2d(channelS, channelS, kernel_size=1),
            nn.BatchNorm2d(channelS), nn.ReLU(inplace=True))
        self.Yconv = nn.Sequential(
            nn.Conv2d(channelY, channelS, kernel_size=1),
            nn.BatchNorm2d(channelS), nn.ReLU(inplace=True))

        # 初始化权重矩阵
        self.query = MultiHeadDense(channelS, bias=False)
        self.key = MultiHeadDense(channelS, bias=False)
        self.value = MultiHeadDense(channelS, bias=False)

        self.softmax = nn.Softmax(dim=1)
        # 初始化位置编码
        self.Spe = PositionalEncodingPermute2D(channelS)
        self.Ype = PositionalEncodingPermute2D(channelY)

        self.qkv = nn.Linear(channelS, channelS * 3, bias=qkv_bias)
        self.num_heads = 8
        head_dim = channelS// 8
        self.scale = head_dim ** -0.5
        self.factoratt_crpe = FactorAtt_ConvRelPosEnc(channelS,self.num_heads,qkv_bias=qkv_bias,  proj_drop=drop_rate)
        self.residual = Residual(channelS*2, ch_out)
        self.dropout = nn.Dropout2d(drop_rate)
        self.drop_rate = drop_rate

    def forward(self, Y, S):
        # Y is content, S is style
        #print(1)
        Sb, Sc, Sh, Sw = S.size()
        Yb, Yc, Yh, Yw = Y.size()
#-------------------------------------------------------------------
#-------------------------------------------------------------------
        #print(1)
        Spe = self.Spe(S)
        S = S + Spe
        S1 = self.Sconv(S)
        S1=S1.reshape(Yb, Sc, Yh * Yw).permute(0, 2, 1)
#-------------------------------------------------------------------
#-------------------------------------------------------------------
        #print(1)
        Ype = self.Ype(Y)
        Y = Y + Ype
        Y1 = self.Yconv(Y).reshape(Yb, Sc, Yh * Yw).permute(0, 2, 1)
        B, N, C = Y1.shape
        size=[B, N, C,Sh, Sw ]
#-------------------------------------------------------------------
#-------------------------------------------------------------------
# Q is content, K and V are both from style
        #print(1)
        qkv_l= self.qkv(Y1)   # nn.linear
        qkv_l=qkv_l.reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)  # Shape: [3, B, h, N, Ch].
        q_l, k_l, v_l = qkv_l[0], qkv_l[1], qkv_l[2] 
        # l for content

        #print(1)
        qkv_g = self.qkv(S1)
        qkv_g=qkv_g.reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)  # Shape: [3, B, h, N, Ch].
        q_g, k_g, v_g = qkv_g[0], qkv_g[1], qkv_g[2] 
        # g for style

        #print(1)
        # 因子化注意力 用于 分块进行注意力计算
        cur1 = self.factoratt_crpe(q_g, k_l, v_l, size).permute(0, 2, 1).reshape(Yb, Sc, Yh, Yw) 
        #cur1 --> focus on content
        cur2 = self.factoratt_crpe(q_l, k_g, v_g, size).permute(0, 2, 1).reshape(Yb, Sc, Yh, Yw)
        #cur1 --> focus on style

        fuse = self.residual(torch.cat([cur1,cur2], 1))
        #fuse ---> focus on both content and style
        #print(1)
        if self.drop_rate > 0:
            return self.dropout(fuse)
        else:
            return fuse
        
# tensor1 = torch.ones(10,32,512,512)
# att = MultiHeadCrossAttention(channelY=32, channelS=32, ch_out=32)

class ProbMask():
    def __init__(self, B, H, L, index, scores, device="cpu"):
        _mask = torch.ones(L, scores.shape[-1], dtype=torch.bool).to(device).triu(1)
        _mask_ex = _mask[None, None, :].expand(B, H, L, scores.shape[-1])
        indicator = _mask_ex[torch.arange(B)[:, None, None],
                    torch.arange(H)[None, :, None],
                    index, :].to(device)
        self._mask = indicator.view(scores.shape).to(device)

    @property
    def mask(self):
        return self._mask

# 稀疏注意机制
class ProbAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(ProbAttention, self).__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def _prob_QK(self, Q, K, sample_k, n_top):  # n_top: c*ln(L_q)
        # Q [B, H, L, D]
        B, H, L_K, E = K.shape
        _, _, L_Q, _ = Q.shape

        # calculate the sampled Q_K
        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
        index_sample = torch.randint(L_K, (L_Q, sample_k))  # real U = U_part(factor*ln(L_k))*L_q
        K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), index_sample, :]
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze(-2)

        # find the Top_k query with sparisty measurement
        M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), L_K)
        M_top = M.topk(n_top, sorted=False)[1]

        # use the reduced Q to calculate Q_K
        Q_reduce = Q[torch.arange(B)[:, None, None],
                   torch.arange(H)[None, :, None],
                   M_top, :]  # factor*ln(L_q)
        Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1))  # factor*ln(L_q)*L_k

        return Q_K, M_top

    def _get_initial_context(self, V, L_Q):
        B, H, L_V, D = V.shape
        if not self.mask_flag:
            # V_sum = V.sum(dim=-2)
            V_sum = V.mean(dim=-2)
            contex = V_sum.unsqueeze(-2).expand(B, H, L_Q, V_sum.shape[-1]).clone()
        else:  # use mask
            assert (L_Q == L_V)  # requires that L_Q == L_V, i.e. for self-attention only
            contex = V.cumsum(dim=-2)
        return contex

    def _update_context(self, context_in, V, scores, index, L_Q, attn_mask):
        B, H, L_V, D = V.shape

        if self.mask_flag:
            attn_mask = ProbMask(B, H, L_Q, index, scores, device=V.device)
            scores.masked_fill_(attn_mask.mask, -np.inf)

        attn = torch.softmax(scores, dim=-1)  # nn.Softmax(dim=-1)(scores)

        context_in[torch.arange(B)[:, None, None],
        torch.arange(H)[None, :, None],
        index, :] = torch.matmul(attn, V).type_as(context_in)
        if self.output_attention:
            attns = (torch.ones([B, H, L_V, L_V]) / L_V).type_as(attn).to(attn.device)
            attns[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], index, :] = attn
            return (context_in, attns)
        else:
            return (context_in, None)

    def forward(self, queries, keys, values, attn_mask):
        B, L_Q, H, D = queries.shape
        _, L_K, _, _ = keys.shape

        queries = queries.transpose(2, 1)
        keys = keys.transpose(2, 1)
        values = values.transpose(2, 1)

        U_part = self.factor * np.ceil(np.log(L_K)).astype('int').item()  # c*ln(L_k)
        u = self.factor * np.ceil(np.log(L_Q)).astype('int').item()  # c*ln(L_q)

        U_part = U_part if U_part < L_K else L_K
        u = u if u < L_Q else L_Q

        scores_top, index = self._prob_QK(queries, keys, sample_k=U_part, n_top=u)

        # add scale factor
        scale = self.scale #or 1. / sqrt(D)
        if scale is not None:
            scores_top = scores_top * scale
        # get the context
        context = self._get_initial_context(values, L_Q)
        # update the context with selected top_k queries
        context, attn = self._update_context(context, values, scores_top, index, L_Q, attn_mask)

        return context.transpose(2, 1).contiguous(), attn

class SPareFactorAtt_ConvRelPosEnc(nn.Module):
    """ Factorized attention with convolutional relative position encoding class. """
    def __init__(self, dim, num_heads=8, qkv_bias=False, factor=5, proj_drop=0.):
        super().__init__()
        """
        初始化函数，设置各个层和超参数。

        参数:
        dim (int): 输入特征维度（例如，模型的隐藏层大小）。
        num_heads (int, 默认为 8): 多头注意力中的头数。
        qkv_bias (bool, 默认为 False): 是否在 Q, K, V 的线性变换中添加偏置项。
        proj_drop (float, 默认为 0.0): 输出投影的 Dropout 比例。
        """
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.factor = factor # 定义稀疏化因子

        # 定义 Q, K, V 的线性变换（输入 dim -> dim * 3）
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)                                       # Note: attn_drop is actually not used.
        self.proj = nn.Linear(dim, dim)

        # Dropout 层，用于输出投影后的丢弃
        self.proj_drop = nn.Dropout(proj_drop)

        # Shared convolutional relative position encoding.
        # 定义共享的卷积相对位置编码（ConvRelPosEnc）
        # 使用一个卷积来获取不同窗口大小的相对位置编码

        self.crpe = ConvRelPosEnc(Ch=dim // num_heads, h=num_heads, window={3:2, 5:3, 7:3})


    def _prob_QK(self, Q, K, sample_k, n_top):  # n_top: c*ln(L_q)
        # Q [B, H, L, D]
        B, H, L_K, E = K.shape
        _, _, L_Q, _ = Q.shape

        # calculate the sampled Q_K
        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
        index_sample = torch.randint(L_K, (L_Q, sample_k))  # real U = U_part(factor*ln(L_k))*L_q
        K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), index_sample, :]
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze(-2)

        # find the Top_k query with sparisty measurement
        # M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), L_K)
        
        # 计算 Q_K_sample 的行平均值
        M = Q_K_sample_row_mean = Q_K_sample.mean(dim=-1)  # 沿着最后一维（列）计算平均
 
        
        M_top = M.topk(n_top, sorted=False)[1]

        # use the reduced Q to calculate Q_K
        Q_reduce = Q[torch.arange(B)[:, None, None],
                   torch.arange(H)[None, :, None],
                   M_top, :]  # factor*ln(L_q)
        # Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1))  # factor*ln(L_q)*L_k

        # return Q_K, M_top
        # 返回稀疏化后的Q矩阵
        return Q_reduce, M_top

    def forward(self, q,k,v, size):


        B, N, C = size[0],size[1],size[2]

        
        #q, k, v: [1,8,128*128,8]  [Batch_size, Heads, Squence, Channels] 多头数、时序长度、通道数
        

        # 0.在计算因子化注意力之前，先完成对Q的稀疏化
        queries = q
        keys = k
        vals = v
        # 获取多头数，dq与dk
        _, H, L_Q, D = queries.shape
        _, _, L_K, _ = keys.shape

        U_part = self.factor * np.ceil(np.log(L_K)).astype('int').item()  # c*ln(L_k)
        u = self.factor * np.ceil(np.log(L_Q)).astype('int').item()  # c*ln(L_q)

        U_part = U_part if U_part < L_K else L_K
        u = u if u < L_Q else L_Q

        # 稀疏化 sample_k: k抽样 n_top: Q的选择个数
        # 返回稀疏化后的Q矩阵 以及 索引
        Q_R, index = self._prob_QK(queries, keys, sample_k=U_part, n_top=u)
        # 稀疏化 K
        K_R, index2 = self._prob_QK(keys, queries, sample_k=U_part, n_top=u)
        V_R, index2 = self._prob_QK(vals, queries, sample_k=U_part, n_top=u)
        

        # print(1)
        # # Generate Q, K, V.
        # qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)  # Shape: [3, B, h, N, Ch].
        # q, k, v = qkv[0], qkv[1], qkv[2]                                                 # Shape: [B, h, N, Ch].

        # q, k, v : [1, 8, 128*128, 8] [Batch_size, Heads, Squence, Channels] 多头数、时序长度、通道数
        # print(1)
        # Factorized attention. 对 k 的第 2 个维度（序列长度 NN）应用 Softmax 操作，计算每个序列位置的归一化权重
        # k_softmax: [1, 8, 128*128, 8]
        
        #k_softmax = k.softmax(dim=2)
        
        k_softmax = K_R.softmax(dim=2)

        # Softmax on dim N. 使用爱因斯坦求和约定 (einsum) 将 k_softmax 和 v 进行逐位置点积，结果相当于计算 kT⋅v。
        # k_softmax: [1,8,128*128,8] * v:[1,8,128*128,8] -> k_softmax_T_dot_v: [1,8,8,8]
        #print(k_softmax.shape)  # 输出 k_softmax 的形状
        #print(V_R.shape)          # 输出 v 的形状

        
        #k_softmax_T_dot_v = einsum('b h n k, b h n v -> b h k v', k_softmax, v)          # Shape: [B, h, Ch, Ch].
        
        k_softmax_T_dot_v = einsum('b h n k, b h n v -> b h k v', k_softmax, V_R)  
        
        '''
        # 原Q.(K.vT)T
        # 使用 einsum 将 q 与 k_softmax_T_dot_v 进行点积，计算注意力权重的加权值。结果相当于计算 q⋅vT。
        # q:[1, 8, 128*128, 8] * k_softmax_T_dot_v:[1,8,8,8] -> factor_att:[1, 8, 128*128, 8]
        factor_att        = einsum('b h n k, b h k v -> b h n v', q, k_softmax_T_dot_v)  # Shape: [B, h, N, Ch].
        '''

        # 稀疏化的 Q.(K.vT)T
        # 使用 einsum 将 q 与 k_softmax_T_dot_v 进行点积，计算注意力权重的加权值。结果相当于计算 q⋅vT。
        # q:[1, 8, factor * ln(128*128), 8] * k_softmax_T_dot_v:[1,8,8,8] -> factor_att:[1, 8,factor * ln(128*128), 8]
        # q = Q_R
        factor_att = einsum('b h n k, b h k v -> b h n v', Q_R, k_softmax_T_dot_v)  # Shape: [B, h, N, Ch].

        # 要还原回去不然后续位置编码算不了
        # 插值扩展
        restored_matrix = F.interpolate(factor_att, size=(L_Q, D), mode='bilinear', align_corners=False)


        #print(1)
        # Convolutional relative position encoding. 计算卷积相对位置编码 (CRPE)
        # crpe : [1, 8, 128*128, 8]
        crpe = self.crpe(q, v, size=[size[3],size[4]])                                                # Shape: [B, h, N, Ch].

        '''
        # 原合并
        # Merge and reshape. 合并注意力结果和位置编码
        # x: [1, 8, 128*128, 8]
        x = self.scale * factor_att + crpe
        '''
        # 后合并
        # Merge and reshape. 合并注意力结果和位置编码
        # x: [1, 8, 128*128, 8]
        x = self.scale * restored_matrix + crpe


        x = x.transpose(1, 2).reshape(B, N, C)                                           # Shape: [B, h, N, Ch] -> [B, N, h, Ch] -> [B, N, C].

        # Output projection.
        x = self.proj(x)
        x = self.proj_drop(x)
        # print("SP out")
        return x

class SPareMultiHeadCrossAttention(MultiHeadAttention):
    def __init__(self, channelY, channelS, ch_out, heads=8, factor=8,drop_rate=0.2,qkv_bias=False):
        super(SPareMultiHeadCrossAttention, self).__init__()
        self.Sconv = nn.Sequential(
            nn.Conv2d(channelS, channelS, kernel_size=1),
            nn.BatchNorm2d(channelS), nn.ReLU(inplace=True))
        self.Yconv = nn.Sequential(
            nn.Conv2d(channelY, channelS, kernel_size=1),
            nn.BatchNorm2d(channelS), nn.ReLU(inplace=True))

        # 初始化权重矩阵
        self.query = MultiHeadDense(channelS, bias=False)
        self.key = MultiHeadDense(channelS, bias=False)
        self.value = MultiHeadDense(channelS, bias=False)

        self.softmax = nn.Softmax(dim=1)
        # 初始化位置编码
        self.Spe = PositionalEncodingPermute2D(channelS)
        self.Ype = PositionalEncodingPermute2D(channelY)

        self.qkv = nn.Linear(channelS, channelS * 3, bias=qkv_bias)
        self.num_heads = heads
        head_dim = channelS// 8
        self.factor = factor
        self.scale = head_dim ** -0.5
        self.factoratt_crpe = SPareFactorAtt_ConvRelPosEnc(channelS,num_heads=self.num_heads,factor=self.factor,qkv_bias=qkv_bias,  proj_drop=drop_rate)

        # self.ProbAttention = ProbAttention()
        self.residual = Residual(channelS*2, ch_out)
        self.dropout = nn.Dropout2d(drop_rate)
        self.drop_rate = drop_rate

    def forward(self, Y, S):
        # Y is content, S is style
        # print(1)
        Sb, Sc, Sh, Sw = S.size()
        Yb, Yc, Yh, Yw = Y.size()
#-------------------------------------------------------------------
#-------------------------------------------------------------------
        # print(1)
        Spe = self.Spe(S)
        S = S + Spe
        S1 = self.Sconv(S)
        S1=S1.reshape(Yb, Sc, Yh * Yw).permute(0, 2, 1)
#-------------------------------------------------------------------
#-------------------------------------------------------------------
        # print(1)
        Ype = self.Ype(Y)
        Y = Y + Ype
        Y1 = self.Yconv(Y).reshape(Yb, Sc, Yh * Yw).permute(0, 2, 1)
        B, N, C = Y1.shape
        size=[B, N, C,Sh, Sw ]
#-------------------------------------------------------------------
#-------------------------------------------------------------------
# Q is content, K and V are both from style
#         print(1)
        qkv_l= self.qkv(Y1)   # nn.linear
        qkv_l=qkv_l.reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)  # Shape: [3, B, h, N, Ch].
        q_l, k_l, v_l = qkv_l[0], qkv_l[1], qkv_l[2]
        # l for content

        # print(1)
        qkv_g = self.qkv(S1)
        qkv_g=qkv_g.reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)  # Shape: [3, B, h, N, Ch].
        q_g, k_g, v_g = qkv_g[0], qkv_g[1], qkv_g[2]
        # g for style

        '''
        q_g, k_g, v_g : [1,8,128*128,8]  [Batch_size, Heads, Squence, Channels] 多头数、时序长度、通道数
        '''

        # 1.原注意力机制
        # print(1)
        # 因子化注意力 用于 分块进行注意力计算
        cur1 = self.factoratt_crpe(q_g, k_l, v_l, size).permute(0, 2, 1).reshape(Yb, Sc, Yh, Yw)
        #cur1 --> focus on content
        cur2 = self.factoratt_crpe(q_l, k_g, v_g, size).permute(0, 2, 1).reshape(Yb, Sc, Yh, Yw)
        #cur1 --> focus on style
        

        #fuse = self.residual(torch.cat([cur1,cur2], 1))
        #fuse ---> focus on both content and style
        # print(1)
        # print("CS out")
        if self.drop_rate > 0:
            return self.dropout(cur1), self.dropout(cur2)
        else:
            #return fuse
            return cur1, cur2
