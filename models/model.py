import torch
import torch.nn as nn
import torch.nn.functional as F
from debugpy.launcher import channel
from models.resnet import resnet18
from models.mdfm import MDFM
from models.decoder_new import ChangeInformationExtractionModule, GuidedRefinementModule_concat, Decoder
from models.proposed_module import Our_module#(32,32) #Our_module(64,64)
from models.CrossAttention import MultiHeadCrossAttention, Residual, SPareMultiHeadCrossAttention#(channelY=32, channelS=32, ch_out=32)
from tensorflow.python.ops.gen_sparse_ops import sparse_cross_hashed_eager_fallback
####
from torch.nn import Sequential as Seq
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from einops import rearrange
# from remote.new_model_icme_11_21.vis_embedding import embedding
# from ARConv import ARConv

class FFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,  drop_path=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Sequential(
            nn.Conv2d(in_features, hidden_features, 5, stride=1, padding=2,groups=in_features),
            nn.BatchNorm2d(hidden_features),
        )
        self.act = nn.GELU()

        self.fc2 = nn.Sequential(
            nn.Conv2d(hidden_features, out_features, 5, stride=1, padding=2,groups=in_features),
            nn.BatchNorm2d(out_features),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        # FNN = DROP(BN.CONv2d.BN.CONv2d(.))

        x = self.fc1(x)
        x = self.act(x)

        x = self.fc2(x)
        x = self.drop_path(x)
        return x

class DiversityAttention(nn.Module):
    def __init__(self, in_features, input_dim=64, hidden_dim = 16,hidden_features=None, out_features=None, drop_path=0.0, embedding = 512, heads = 2, reduced_dim = 64, hidden_channels = 16):
        super().__init__()

        self.drop_rate = drop_path
        # embedding == channels
        self.embedding = in_features
        self.channels = in_features
        self.heads = heads
        self.hidden_channels = hidden_channels
        self.hidden_dim = hidden_dim

        # nn.Conv2d(hidden_features, 64, 5, stride=1, padding=2, groups=in_features)
        # self.reduce = nn.Linear(input_dim, reduced_dim)  # 降维
        self.ffn = FFN(self.channels, self.channels * 4, drop_path=self.drop_rate)
        # embed_dim 必须能被 num_heads 整除
        self.attention = nn.MultiheadAttention(embed_dim=self.embedding, num_heads=self.heads)
        # self.expand = nn.Linear(reduced_dim, input_dim)  # 升维

    def forward(self, x):

        # 降采样，输入太大

        batch_size, channels, height, width = x.shape
        short_cut = x

        x = self.ffn(x)

        x = F.adaptive_avg_pool2d(x, (self.hidden_dim, self.hidden_dim))
        x = x.permute(2, 3, 0, 1).reshape(self.hidden_dim * self.hidden_dim, batch_size, channels)  # [256*256, 2, 64]

        '''
        x = x.reshape(batch_size, channels, height * width)
        # print(1)
        x = self.reduce(x)

        # print(1)
        # 转换输入形状：[Batch, Channels, Height, Width] -> [H*W, Batch, Channels]
        x = x.permute(2, 0, 1)

        # 转换输入形状：[Batch, Channels, Height, Width] -> [H*W, Batch, Channels]
        #x = x.permute(2, 3, 0, 1).reshape(height * width, batch_size, channels)  # [256*256, 2, 64]
        '''

        # nn.MultiheadAttention 期望输入为 (B, L, E) L为序列长度，E为嵌入维度
        # attn_output：多头注意力的输出，形状为 [L, N, E]；
        # attn_weights：注意力权重矩阵，形状为 [N, L, S]，表示每个序列元素的注意力分布。
        attn_output, attn_weights = self.attention(x, x, x)
        # [H*W, Batch, Channels] -> [Batch, Channels, H, W]
        attn_output = attn_output.permute(1, 2, 0)

        attn_output = attn_output.reshape(batch_size, channels, self.hidden_dim, self.hidden_dim)
        attn_output = F.interpolate(attn_output, size=(height, width), mode='bilinear', align_corners=True)

        return attn_output + short_cut


class TwoLayerConv2d(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__(nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                            padding=kernel_size // 2, stride=1, bias=False),
                         nn.BatchNorm2d(in_channels),
                         nn.ReLU(),
                         nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                            padding=kernel_size // 2, stride=1)
                         )

class CDNet(nn.Module):
    def __init__(self, in_channels, out_channels, H, W):
        super().__init__()

        self.classifier = TwoLayerConv2d(in_channels=in_channels, out_channels=out_channels)
        self.avg_pooling = torch.nn.AdaptiveMaxPool2d((H, W))
        self.act1 = nn.ReLU()

        self.conv1d = nn.Conv1d(in_channels, H , kernel_size=3, padding=1, groups=1, stride=1, bias=False)
        self.conv1d_ = nn.Conv1d(H, in_channels , kernel_size=3, padding=1, groups=1, stride=1, bias=False)


        self.fuse = MultiHeadCrossAttention(channelY=in_channels, channelS=out_channels, ch_out=out_channels)
        
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, groups=1, stride=1, bias=False)
        self.act2 = nn.Sigmoid()
        self.conv2d_ = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, groups=1, stride=1, bias=False)
        self.residual = Residual(in_channels*2, out_channels)
        
    def forward(self, x1, x2):

        # x:[B, C, H, W] x1:[2, 64, 128, 128]
        # print(1)
        c11 = self.classifier(x1)
        c21 = self.classifier(x2) 
 
        # c1:[B, C, H, W] c1:[2, 64, 128, 128]
        # c2:[B, C, H, W] c2:[2, 64, 128, 128]
        c12 = self.avg_pooling(c11)
        c22 = self.avg_pooling(c21)

        #  # c2:[B, C, H*W] c2:[2, 64, 16384]
        c12 = rearrange(c12, 'b c h w -> b c (h w)')
        c12 = self.act1(self.conv1d(c12))
        c13 = self.conv1d_(c12)
        
        c22 = rearrange(c22, 'b c h w -> b c (h w)')
        c22 = self.act1(self.conv1d(c22))
        c23 = self.conv1d_(c22)


        c14 = c13.reshape(x1.shape[0], x1.shape[1], x1.shape[2], x1.shape[3], )
        c24 = c23.reshape(x2.shape[0], x2.shape[1], x2.shape[2], x2.shape[3], )

        m11 = c14 * x1
        m21 = c24 * x2

        # m1、c21:[B, C, H， W] [2, 64, 128， 128]
        #c21 = self.conv2d(m1)
        #c21 = self.act2(c21)

        #c22 = self.conv2d_(c21)

        
        c15 = self.fuse(m11, m21)

        m12 = c15 * m11
        m22 = c15 * m21
        
        d = torch.abs(m12 - m22)
        
        return d

class DGMAANet(nn.Module):
    def __init__(self, input_nc, output_nc, drop_path = 0.6, n_blocks = 5, heads = 4, embedding = 512):
        super(DGMAANet, self).__init__()
        self.backbone = resnet18(pretrained=True)
        self.mid_d = 64

        # 新参数
        self.drop_path = drop_path
        self.n_blocks = n_blocks
        self.heads = heads
        self.embedding = embedding

        print("this version")

        dpr = [x.item() for x in torch.linspace(0, drop_path, self.n_blocks)]
        
        self.conv0 = nn.Conv2d(64, 16, 1, stride=1, bias=False)
        self.conv1 = nn.Conv2d(128, 16, 1, stride=1, bias=False)
        self.conv2 = nn.Conv2d(256, 16, 1, stride=1, bias=False)
        self.conv3 = nn.Conv2d(512, 16, 1, stride=1, bias=False)


        self.convU0 = nn.Conv2d(16, 64, 1, stride=1, bias=False)
        self.convU1 = nn.Conv2d(16, 128, 1, stride=1, bias=False)
        self.convU2 = nn.Conv2d(16, 256, 1, stride=1, bias=False)
        self.convU3 = nn.Conv2d(16, 512, 1, stride=1, bias=False)


        #1.定义跳跃连接层
        self.diversity = Seq(*[Seq(
                                DiversityAttention(in_features = 16, heads = heads, drop_path=dpr[i]),
                                nn.Conv2d(in_channels= 16, out_channels= 16, kernel_size=1)   #用1X1二维卷积等效linear层
                                  ) for i in range(self.n_blocks)])

        self.fuse1 = MultiHeadCrossAttention(channelY=64, channelS=64, ch_out=64)
        self.fuse2 = MultiHeadCrossAttention(channelY=128, channelS=128, ch_out=128)
        self.fuse3 = MultiHeadCrossAttention(channelY=256, channelS=256, ch_out=256)
        self.fuse4 = MultiHeadCrossAttention(channelY=512, channelS=512, ch_out=512)



        self.cdnet = CDNet(64,64,128,128)
        self.cdnet2 = CDNet(128, 128, 64, 64)
        self.cdnet3 = CDNet(256, 256, 32, 32)
        self.cdnet4 = CDNet(512, 512, 16, 16)



        # self.edge2 = nn.Conv2d(64,1,1,1,0)
        # self.edge3 = nn.Conv2d(128,1,1,1,0)
        # self.edge4 = nn.Conv2d(256,1,1,1,0)
        # self.edge5 = nn.Conv2d(512,1,1,1,0)
        # self.edge_all = nn.Conv2d(4,1,1,1,0)
        # 
        self.decoder = Decoder(self.mid_d, output_nc)

    def forward(self, x1, x2):
        # forward backbone resnet 72.412G 37.103M

        print(1)
        # x1:[2,3,512,512] x1_1:[2,64,256,256], x1_2:[2,64,128,128], x1_3:[2,128,64,64], x1_4:[2,256,32,32], x1_5:[2,512,16,16]
        x1_1, x1_2, x1_3, x1_4, x1_5 = self.backbone.base_forward(x1)
        x2_1, x2_2, x2_3, x2_4, x2_5 = self.backbone.base_forward(x2)
        
        
        '''
        cd1_2 = self.cdnet(x1_2)
        cd1_3 = self.cdnet2(x1_3)
        cd1_4 = self.cdnet3(x1_4)
        cd1_5 = self.cdnet4(x1_5)

        
        cd2_2 = self.cdnet(x2_2)
        cd2_3 = self.cdnet2(x2_3)
        cd2_4 = self.cdnet3(x2_4)
        cd2_5 = self.cdnet4(x2_5)

        d2 = torch.abs(cd1_2-cd2_2)
        d3 = torch.abs(cd1_3-cd2_3)
        d4 = torch.abs(cd1_4-cd2_4)
        d5 = torch.abs(cd1_5-cd2_5)
        '''
        
        
        d2 = self.cdnet(x1_2, x2_2)
        d3 = self.cdnet2(x1_3, x2_3)
        d4 = self.cdnet3(x1_4, x2_4)
        d5 = self.cdnet4(x1_5, x2_5)
        
        
        print(1)
        cx1_2 = self.conv0(x1_2)
        cx2_2 = self.conv0(x2_2)
        cx1_3 = self.conv1(x1_3)
        cx1_4 = self.conv2(x1_4)
        cx1_5 = self.conv3(x1_5)
        cx2_3 = self.conv1(x2_3)
        cx2_4 = self.conv2(x2_4)
        cx2_5 = self.conv3(x2_5)

        #print(1)
        # 1.权重共享，A，B图片在特征多样性提取过程中共享diversity模块的权重        
        dx1_2 = self.diversity(cx1_2) 
        dx1_3 = self.diversity(cx1_3)
        dx1_4 = self.diversity(cx1_4)
        dx1_5 = self.diversity(cx1_5)

        dx2_2 = self.diversity(cx2_2)
        dx2_3 = self.diversity(cx2_3)
        dx2_4 = self.diversity(cx2_4)
        dx2_5 = self.diversity(cx2_5)

        
        x1_2 = x1_2 + self.convU0(dx1_2)
        x1_3 = x1_3 + self.convU1(dx1_3)
        x1_4 = x1_4 + self.convU2(dx1_4)
        x1_5 = x1_5 + self.convU3(dx1_5)
        
        x2_2 = x2_2 + self.convU0(dx2_2)
        x2_3 = x2_3 + self.convU1(dx2_3)
        x2_4 = x2_4 + self.convU2(dx2_4)
        x2_5 = x2_5 + self.convU3(dx2_5)
        
        '''
        x1_3 = x1_3 + dx1_3
        x1_4 = x1_4 + dx1_4
        x1_5 = x1_5 + dx1_5
        '''
        # x2_2 = x2_2 + dx2_2
        # x2_3 = x2_3 + dx2_3
        # x2_4 = x2_4 + dx2_4
        # x2_5 = x2_5 + dx2_5


        # print(1)
        # torch.Size([4, 64, 256, 256]) #不用 x1_1 尾号是1的
        # torch.Size([4, 64, 128, 128])
        # torch.Size([4, 128, 64, 64])
        # torch.Size([4, 256, 32, 32])
        # torch.Size([4, 512, 16, 16])

        # x1:[2,3,512,512] x1_1:[2,64,256,256], x1_2:[2,64,128,128], x1_3:[2,128,64,64], x1_4:[2,256,32,32], x1_5:[2,512,16,16]
        # d1, d2, d3, d4, d5
        #d5 = self.fuse4(x1_5, x2_5)  # 1/32
        #d4 = self.fuse3(x1_4, x2_4)  # 1/16
        #d3 = self.fuse2(x1_3, x2_3)  # 1/8
        #d2 = self.fuse1(x1_2, x2_2)  # 1/4

        # print(1)
        # edge_d5 = self.edge5(d5)
        # edge_d4 = self.edge4(d4)
        # edge_d3 = self.edge3(d3)
        # edge_d2 = self.edge2(d2)

        # print(1)
        # edge_d5 = F.interpolate(edge_d5, x1.size()[2:], mode='bilinear', align_corners=True) #通过interpolate函数对edge插值进行缩放
        # edge_d4 = F.interpolate(edge_d4, x1.size()[2:], mode='bilinear', align_corners=True)
        # edge_d3 = F.interpolate(edge_d3, x1.size()[2:], mode='bilinear', align_corners=True)
        # edge_d2 = F.interpolate(edge_d2, x1.size()[2:], mode='bilinear', align_corners=True)

        # print(1)
        # edge = F.sigmoid(self.edge_all(torch.cat((edge_d5, edge_d4, edge_d3, edge_d2), dim=1)))
        #print(d2.shape,d3.shape,d4.shape,d5.shape,"d2-d3-d4-d5")
        #torch.Size([6, 64, 128, 128]) torch.Size([6, 128, 64, 64]) torch.Size([6, 256, 32, 32]) torch.Size([6, 512, 16, 16]) d2-d3-d4-d5
        #print(edge.shape,"edge")

        #  print(1)
        # d5 = d5 * F.interpolate(edge, d5.size()[2:], mode='bilinear', align_corners=True) + d5
        # d4 = d4 * F.interpolate(edge, d4.size()[2:], mode='bilinear', align_corners=True) + d4
        # d3 = d3 * F.interpolate(edge, d3.size()[2:], mode='bilinear', align_corners=True) + d3
        # d2 = d2 * F.interpolate(edge, d2.size()[2:], mode='bilinear', align_corners=True) + d2

        # print(1)
        
        #F.interpolate(mask, x1.size()[2:], mode='bilinear', align_corners=True)
        # ##DAM1
        # d5_p, d4_p, d3_p, d2_p = self.CIEM1(d5, d4, d3, d2)
        # d5, d4, d3, d2 = self.GRM1(d5, d4, d3, d2, d5_p, d4_p, d3_p, d2_p)

        # ##DAM2
        # d5_p, d4_p, d3_p, d2_p = self.CIEM2(d5, d4, d3, d2)
        # # CIEM2 就是吧d5 d4 d3 d2 堆叠生成一个新的 然后再pool出来
        # #不知道啥意思
        
        # d5, d4, d3, d2 = self.GRM2(d5, d4, d3, d2, d5_p, d4_p, d3_p, d2_p)
        #self.GRM2 就是之前通过 双时态进行减法注意力 生成的dx  和  又 pool出来的dx_p进行双通道合并 然后输出
        #([4, 512, 16, 16]) ([4, 256, 32, 32]) ([4, 128, 64, 64]) ([4, 64, 128, 128])
        #([4, 64, 128, 128]) ([4, 128, 64, 64]) ([4, 256, 32, 32]) ([4, 512, 16, 16])
        # ([4, 64, 128, 128]) ([4, 128, 64, 64]) ([4, 256, 32, 32]) ([4, 512, 16, 16])
        
        #print(".shape", d5.shape, d4.shape, d3.shape, d2.shape, x1_2.shape, x1_3.shape, x1_4.shape, x1_5.shape, x2_2.shape, x2_3.shape, x2_4.shape, x2_5.shape )
        mask,decoder = self.decoder(d5, d4, d3, d2, x1_2, x1_3, x1_4, x1_5, x2_2, x2_3, x2_4, x2_5)
        #print(mask.shape,"mask shape") [6, 2, 128, 128]

        # print(1)

        mask = F.interpolate(mask, x1.size()[2:], mode='bilinear', align_corners=True)
        mask = torch.sigmoid(mask)

        # print(1)
        _ = []
        return mask,_,decoder,x1_2,x1_5


class SpareNet(nn.Module):
    def __init__(self, in_channels, out_channels, H, W):
        super().__init__()

        self.classifier = TwoLayerConv2d(in_channels=in_channels, out_channels=out_channels)
        self.avg_pooling = torch.nn.AdaptiveMaxPool2d((H, W))
        self.act1 = nn.ReLU()

        self.conv1d = nn.Conv1d(in_channels, H, kernel_size=3, padding=1, groups=1, stride=1, bias=False)
        self.conv1d_ = nn.Conv1d(H, in_channels, kernel_size=3, padding=1, groups=1, stride=1, bias=False)

        # self.fuse = MultiHeadCrossAttention(channelY=in_channels, channelS=out_channels, ch_out=out_channels)
        self.fuse = SPareMultiHeadCrossAttention(channelY=in_channels, channelS=out_channels, ch_out=out_channels)

        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, groups=1, stride=1, bias=False)
        self.act2 = nn.Sigmoid()
        self.conv2d_ = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, groups=1, stride=1, bias=False)
        self.residual = Residual(in_channels*2, out_channels)

    def forward(self, x1, x2):
        # x:[B, C, H, W] x1:[2, 64, 128, 128]
        # print(1)
        c11 = self.classifier(x1)
        c21 = self.classifier(x2)

        # c1:[B, C, H, W] c1:[2, 64, 128, 128]
        # c2:[B, C, H, W] c2:[2, 64, 128, 128]
        c12 = self.avg_pooling(c11)
        c22 = self.avg_pooling(c21)

        #  # c2:[B, C, H*W] c2:[2, 64, 16384]
        c12 = rearrange(c12, 'b c h w -> b c (h w)')
        c12 = self.act1(self.conv1d(c12))
        c13 = self.conv1d_(c12)

        c22 = rearrange(c22, 'b c h w -> b c (h w)')
        c22 = self.act1(self.conv1d(c22))
        c23 = self.conv1d_(c22)

        c14 = c13.reshape(x1.shape[0], x1.shape[1], x1.shape[2], x1.shape[3], )
        c24 = c23.reshape(x2.shape[0], x2.shape[1], x2.shape[2], x2.shape[3], )

        m11 = c14 * x1
        m21 = c24 * x2

        fuse = self.residual(torch.cat([m11,m21], 1))
        m12 = fuse * m11
        m22 = fuse * m21

        d = torch.abs(m12 - m22)
        
        #d = torch.abs(m11 - m21)

        return d

class ResAttention(nn.Module):
    def __init__(self, channel = 512, num_class = 1000, la=0.2):
        super(ResAttention, self).__init__()
        self.la = la
        self.fc = nn.Conv2d(in_channels=channel, out_channels= num_class, kernel_size=1, stride=1, bias=False)

    def forward(self,x):
        B,C,H,W = x.shape
        # print(1)
        # x12: [1,64,128,128] y_raw: [1, num_class: 1000, 128 * 128]
        y_raw = self.fc(x).flatten(2)

        # y_avg [1, num_class: 1000]
        y_avg = torch.mean(y_raw, dim=2)

        # y_max []
        y_max = torch.max(y_raw, dim=2)
        y_max = y_max.values

        # 确保 self.la 是张量
        la_tensor = torch.tensor(self.la, device=y_avg.device, dtype=y_avg.dtype)

        score = y_avg + la_tensor * y_max

        score = score.view(B,C,1,1)
        x = x * score
        # print(1)
        return x


class DiversityConv(nn.Module):
    def __init__(self, in_features, input_dim=64, hidden_dim = 16,hidden_features=None, out_features=None, drop_path=0.0, embedding = 512, heads = 2, reduced_dim = 64, hidden_channels = 16):
        super().__init__()

        self.drop_rate = drop_path
        # embedding == channels
        self.embedding = in_features
        self.channels = in_features
        self.heads = heads
        self.hidden_channels = hidden_channels
        self.hidden_dim = hidden_dim

        self.ffn = FFN(self.channels, self.channels * 4, drop_path=self.drop_rate)

        self.ffn2 = FFN(self.channels, self.channels * 2, drop_path=self.drop_rate)
        self.conv = nn.Conv2d(self.channels,self.channels,kernel_size=1, stride=1, bias=False)

    def forward(self, x):

        # 降采样，输入太大

        batch_size, channels, height, width = x.shape
        short_cut = x

        x = self.ffn(x)
        x = self.ffn2(x)

        x = self.conv(x)

        return x + short_cut

def autopad(k, p=None, d=1):
    """
    自动计算卷积操作所需的 padding 大小，以保证输出特征图的尺寸与特定模式相同。
    Args:
        k (int or tuple): 卷积核的大小 (kernel size)。如果为 int，则高度和宽度相同；如果为 tuple，则分别为 (height, width)。
        p (int or tuple, optional): 手动指定的 padding 大小。如果为 None，则自动计算。默认为 None。
        d (int or tuple, optional): 卷积的空洞率 (dilation rate)。默认为 1。
    Returns:
        int or tuple: 计算得到的 padding 大小。
    """
    if d > 1:
        if isinstance(k, int):
            k = d * (k - 1) + 1  # 计算实际的有效卷积核大小（考虑空洞）
        else:
            k = [d * (x - 1) + 1 for x in k]  # 对高度和宽度分别计算
    if p is None:
        if isinstance(k, int):
            p = k // 2  # 当 padding 为 None 时，自动计算 'same' padding
        else:
            p = [x // 2 for x in k]
    return p

class Conv(nn.Module):
    """
    标准的二维卷积层，包含卷积、批归一化和激活函数。
    参数 (ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)。
    """
    default_act = nn.SiLU()  # 默认激活函数为 SiLU

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """
        初始化 Conv 层。
        Args:
            c1 (int): 输入通道数 (channels in)。
            c2 (int): 输出通道数 (channels out)。
            k (int or tuple, optional): 卷积核的大小。默认为 1。
            s (int or tuple, optional): 卷积步长 (stride)。默认为 1。
            p (int or tuple, optional): padding 大小。如果为 None，则使用 autopad 计算。默认为 None。
            g (int, optional): 分组卷积的组数 (groups)。默认为 1 （标准卷积）。
            d (int or tuple, optional): 卷积的空洞率。默认为 1。
            act (bool or nn.Module, optional): 激活函数。如果为 True，则使用默认的 SiLU；
                                              如果为 nn.Module 对象，则使用该激活函数；
                                              如果为 False，则不使用激活函数 (nn.Identity)。默认为 True。
        """
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """
        前向传播函数：对输入张量进行卷积、批归一化和激活。
        Args:
            x (torch.Tensor): 输入张量 (batch_size, channels_in, height, width)。
        Returns:
            torch.Tensor: 输出张量 (batch_size, channels_out, height', width')。
        """
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """
        前向传播融合版本（用于模型部署或加速），将 BatchNorm 合并到 Conv 中。
        Args:
            x (torch.Tensor): 输入张量。
        Returns:
            torch.Tensor: 输出张量。
        """
        return self.act(self.conv(x))

def create_diagonal_kernel(k, diagonal_value=1.0, in_channels=1, out_channels=1, groups=1):
    kernel = torch.zeros((out_channels, in_channels // groups, k, k))
    for i in range(k):
        kernel[:, :, i, i] = diagonal_value
    return nn.Parameter(kernel, requires_grad=False)

def create_anti_diagonal_kernel(k, diagonal_value=1.0, in_channels=1, out_channels=1, groups=1):
    kernel = torch.zeros((out_channels, in_channels // groups, k, k))
    for i in range(k):
        kernel[:, :, i, k - 1 - i] = diagonal_value
    return nn.Parameter(kernel, requires_grad=False)

class Pinwheel_shapedConv(nn.Module):
    '''
    风车形状的卷积，使用了非对称的 Padding 方法。
    '''
    def __init__(self, c1, c2, k, s):
        """
        初始化 Pinwheel_shapedConv 层。
        Args:
            c1 (int): 输入通道数。
            c2 (int): 输出通道数。
            k (int): 卷积核的大小 (假设为正方形)。
            s (int or tuple): 卷积步长。
        """
        super().__init__()
        # self.k = k
        # 定义四种不同方向的非对称 padding。
        # padding 格式为 (padding_left, padding_right, padding_top, padding_bottom)
        p = [(k, 0, 1, 0), (0, k, 0, 1), (0, 1, k, 0), (1, 0, 0, k)]
        # 创建四个 ZeroPad2d 层，每个对应一个方向的 padding
        self.pad = [nn.ZeroPad2d(padding=(p[g])) for g in range(4)]
        # 创建水平方向的卷积分支，使用 (1, k) 的卷积核
        self.cw = Conv(c1, c2 // 4, (1, k), s=s, p=0)
        # 创建垂直方向的卷积分支，使用 (k, 1) 的卷积核
        self.ch = Conv(c1, c2 // 4, (k, 1), s=s, p=0)
        # 创建一个 2x2 的卷积层，用于融合四个分支的输出
        self.cat = Conv(c2, c2, 2, s=1, p=0)

    def forward(self, x):
        """
        前向传播函数：对输入进行风车形状的卷积操作。
        Args:
            x (torch.Tensor): 输入张量 (batch_size, channels_in, height, width)。
        Returns:
            torch.Tensor: 输出张量 (batch_size, channels_out, height', width')。
        """
        # 对输入进行四种不同方向的非对称 padding，并分别进行卷积
        yw0 = self.cw(self.pad[0](x)) # 左侧填充 k，顶部填充 1
        yw1 = self.cw(self.pad[1](x)) # 右侧填充 k，底部填充 1
        yh0 = self.ch(self.pad[2](x)) # 顶部填充 k，右侧填充 1
        yh1 = self.ch(self.pad[3](x)) # 底部填充 k，左侧填充 1
        # 将四个卷积分支的输出在通道维度上进行拼接
        cat_output = torch.cat([yw0, yw1, yh0, yh1], dim=1)
        print(1)
        # 使用一个 2x2 的卷积层融合拼接后的特征图
        return self.cat(cat_output)


def create_diagonal_kernel(k, diagonal_value=1.0, in_channels=1, out_channels=1, groups=1):
    kernel = torch.zeros((out_channels, in_channels // groups, k, k))
    for i in range(k):
        kernel[:, :, i, i] = diagonal_value
    return nn.Parameter(kernel, requires_grad=False)

def create_anti_diagonal_kernel(k, diagonal_value=1.0, in_channels=1, out_channels=1, groups=1):
    kernel = torch.zeros((out_channels, in_channels // groups, k, k))
    for i in range(k):
        kernel[:, :, i, k - 1 - i] = diagonal_value
    return nn.Parameter(kernel, requires_grad=False)

class StarConvModule(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, groups=4):
        super().__init__()
        self.pad = [nn.ZeroPad2d(padding=(p)) for p in [(k, 0, 1, 0), (0, k, 0, 1), (0, 1, k, 0), (1, 0, 0, k)]]
        out_channels_per_direction = c2 // 4

        self.horizontal_conv = Conv(c1, out_channels_per_direction, (1, k), s=s, p=0, g=groups)
        self.vertical_conv = Conv(c1, out_channels_per_direction, (k, 1), s=s, p=0, g=groups)

        # 更接近对角线卷积的实现
        self.diag1_conv = nn.Conv2d(c1, out_channels_per_direction, kernel_size=k, stride=s, padding=autopad(k), groups=groups, bias=False)
        self.diag1_conv.weight = create_diagonal_kernel(k, in_channels=c1, out_channels=out_channels_per_direction, groups=groups)

        self.diag2_conv = nn.Conv2d(c1, out_channels_per_direction, kernel_size=k, stride=s, padding=autopad(k), groups=groups, bias=False)
        self.diag2_conv.weight = create_anti_diagonal_kernel(k, in_channels=c1, out_channels=out_channels_per_direction, groups=groups)

        self.cat = Conv(c2, c2, 1, s=1, p=0, act=False, g=groups) # 修改 self.cat 的输出通道数为 64

    def forward(self, x):
        yw = self.horizontal_conv(self.pad[0](x) + self.pad[1](x))
        yh = self.vertical_conv(self.pad[2](x) + self.pad[3](x))
        d1 = self.diag1_conv(x)
        d2 = self.diag2_conv(x)

        # 获取 yw 的空间维度作为目标尺寸
        target_h, target_w = yw.size(2), yw.size(3)

        # 调整其他特征图的尺寸到与 yw 相同
        yh_resized = F.interpolate(yh, size=(target_h, target_w), mode='bilinear', align_corners=False)
        d1_resized = F.interpolate(d1, size=(target_h, target_w), mode='bilinear', align_corners=False)
        d2_resized = F.interpolate(d2, size=(target_h, target_w), mode='bilinear', align_corners=False)

        # self.cat(torch.cat([yw, yh_resized, d1_resized, d2_resized], dim=1))
        # print(1)

        return self.cat(torch.cat([yw, yh_resized, d1_resized, d2_resized], dim=1))


class DFormer(nn.Module):
    def __init__(self, input_nc, output_nc, drop_path=0.6, n_blocks=4, heads=4, factor=5, embedding=512):
        super(DFormer, self).__init__()
        self.backbone = resnet18(pretrained=True)
        self.mid_d = 64

        # 新参数
        self.drop_path = drop_path
        self.n_blocks = n_blocks
        self.heads = heads
        self.factor = factor
        self.embedding = embedding

        '''
        self.pc = nn.Sequential(
            Pinwheel_shapedConv(c1=64, c2=128, k=3, s=1),
            Conv(c1=128, c2=64, k=1, s=1, p=0, act=False)
        )
        self.pc2 = nn.Sequential(
            Pinwheel_shapedConv(c1=128, c2=256, k=3, s=1),
            Conv(c1=256, c2=128, k=1, s=1, p=0, act=False)
        )
        self.pc3 = nn.Sequential(
            Pinwheel_shapedConv(c1=256, c2=512, k=3, s=1),
            Conv(c1=512, c2=256, k=1, s=1, p=0, act=False)
        )
        self.pc4 = nn.Sequential(
            Pinwheel_shapedConv(c1=512, c2=512, k=3, s=1),
            Conv(c1=512, c2=512, k=1, s=1, p=0, act=False)
        )
        '''

        self.pc = nn.Sequential(
            StarConvModule(c1=64, c2=128, k=3, s=1),
            Conv(c1=128, c2=64, k=1, s=1, p=0, act=False)
        )
        self.pc2 = nn.Sequential(
            StarConvModule(c1=128, c2=256, k=3, s=1),
            Conv(c1=256, c2=128, k=1, s=1, p=0, act=False)
        )
        self.pc3 = nn.Sequential(
            StarConvModule(c1=256, c2=512, k=3, s=1),
            Conv(c1=512, c2=256, k=1, s=1, p=0, act=False)
        )
        self.pc4 = nn.Sequential(
            StarConvModule(c1=512, c2=512, k=3, s=1),
            Conv(c1=512, c2=512, k=1, s=1, p=0, act=False)
        )


        
        self.conv0 = nn.Conv2d(64, 16, 1, stride=1, bias=False)
        self.conv1 = nn.Conv2d(128, 16, 1, stride=1, bias=False)
        self.conv2 = nn.Conv2d(256, 16, 1, stride=1, bias=False)
        self.conv3 = nn.Conv2d(512, 16, 1, stride=1, bias=False)


        self.convU0 = nn.Conv2d(16, 64, 1, stride=1, bias=False)
        self.convU1 = nn.Conv2d(16, 128, 1, stride=1, bias=False)
        self.convU2 = nn.Conv2d(16, 256, 1, stride=1, bias=False)
        self.convU3 = nn.Conv2d(16, 512, 1, stride=1, bias=False)

        dpr = [x.item() for x in torch.linspace(0, drop_path, self.n_blocks)]
        #1.定义跳跃连接层
        self.diversity = Seq(*[Seq(
                                DiversityAttention(in_features = 16, heads = heads, drop_path=dpr[i]),
                                nn.Conv2d(in_channels= 16, out_channels= 16, kernel_size=1)   #用1X1二维卷积等效linear层
                                  ) for i in range(self.n_blocks)])
        
        
        self.spa = SPareMultiHeadCrossAttention(channelY=64, channelS=64, heads=self.heads, factor=self.factor,ch_out=64)
        self.spa2 = SPareMultiHeadCrossAttention(channelY=128, channelS=128, heads=self.heads, factor=self.factor,ch_out=128)
        self.spa3 = SPareMultiHeadCrossAttention(channelY=256, channelS=256, heads=self.heads, factor=self.factor,ch_out=256)
        self.spa4 = SPareMultiHeadCrossAttention(channelY=512, channelS=512, heads=self.heads, factor=self.factor,ch_out=512)
        
        
        self.decoder = Decoder(self.mid_d, output_nc)

        # self.arconv = ARConv()

    def forward(self, x1, x2):
        # forward backbone resnet 72.412G 37.103M

        # x1:[2,3,512,512] x1_1:[2,64,256,256], x1_2:[2,64,128,128], x1_3:[2,128,64,64], x1_4:[2,256,32,32], x1_5:[2,512,16,16]
        x1_1, x1_2, x1_3, x1_4, x1_5 = self.backbone.base_forward(x1)
        x2_1, x2_2, x2_3, x2_4, x2_5 = self.backbone.base_forward(x2)


        # px1_2, px2_2 = self.ppc(x1_2), self.ppc(x2_2)
        # print(1)

        #px1_2, px2_2 = self.pc(x1_2), self.pc(x2_2)
        # print(1)
        px1_3, px2_3 = self.pc2(x1_3), self.pc2(x2_3)
        px1_4, px2_4 = self.pc3(x1_4), self.pc3(x2_4)
        px1_5, px2_5 = self.pc4(x1_5), self.pc4(x2_5)
        px1_2, px2_2 = self.pc(x1_2), self.pc(x2_2)
        # print(1)
        px1_2, px2_2 = x1_2, x2_2
        px1_3, px2_3 = x1_3, x2_3
        px1_4, px2_4 = x1_4, x2_4
        px1_5, px2_5 = x1_5, x2_5
        d2= torch.abs(px1_2 - px2_2)
        d3= torch.abs(px1_3 - px2_3)
        d4= torch.abs(px1_4 - px2_4)
        d5= torch.abs(px1_5 - px2_5)
        
        x1_2h, x1_3h, x1_4h, x1_5h = x1_2.size(2), x1_3.size(2), x1_4.size(2), x1_5.size(2)
        x1_2w, x1_3w, x1_4w, x1_5w = x1_2.size(3), x1_3.size(3), x1_4.size(3), x1_5.size(3)
        d2 = F.interpolate(d2, size=(x1_2h, x1_2w), mode='bilinear', align_corners=False)
        d3 = F.interpolate(d3, size=(x1_3h, x1_3w), mode='bilinear', align_corners=False)
        d4 = F.interpolate(d4, size=(x1_4h, x1_4w), mode='bilinear', align_corners=False)
        d5 = F.interpolate(d5, size=(x1_5h, x1_5w), mode='bilinear', align_corners=False)

        # print(1)
        x1_2, x2_2 = self.spa(x1_2, x2_2)
        x1_3, x2_3 = self.spa2(x1_3, x2_3)
        x1_4, x2_4 = self.spa3(x1_4, x2_4)
        x1_5, x2_5 = self.spa4(x1_5, x2_5)


        # print(".shape", d5.shape, d4.shape, d3.shape, d2.shape, x1_2.shape, x1_3.shape, x1_4.shape, x1_5.shape, x2_2.shape, x2_3.shape, x2_4.shape, x2_5.shape )
        # print(1)
        mask, decoder = self.decoder(d5, d4, d3, d2, x1_2, x1_3, x1_4, x1_5, x2_2, x2_3, x2_4, x2_5)
        # print(mask.shape,"mask shape") [6, 2, 128, 128]

        # print(1)

        mask = F.interpolate(mask, x1.size()[2:], mode='bilinear', align_corners=True)
        mask = torch.sigmoid(mask)

        # print(1)
        _ = []
        return mask, _, decoder, x1_2, x1_5
