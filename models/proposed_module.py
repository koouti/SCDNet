from .fuse import Restormer_Encoder
from .attention import SpatialAttention
import torch.nn as nn
import torch


class Our_module(nn.Module):
    def __init__(self, in_d, out_d):
        super(Our_module, self).__init__()
    
        
        self.RE = Restormer_Encoder(in_d,out_d,out_d)
        self.SA = SpatialAttention(3)
        
        self.convmix_1 = nn.Sequential(
            nn.Conv2d(2 * in_d, out_d, 3, groups=in_d, padding=1, bias=False),
            nn.BatchNorm2d(out_d),
            nn.ReLU(inplace=True),
        )
        self.convmix_2 = nn.Sequential(
            nn.Conv2d(2 * in_d, out_d, 3, groups=in_d, padding=1, bias=False),
            nn.BatchNorm2d(out_d),
            nn.ReLU(inplace=True),
        )

    def forward(self, x1, x2):
        
        sub_attention =  torch.sigmoid(torch.abs(x1 - x2))
        
        base_feature_1, detailed_feature_1 = self.RE(x1)
        base_feature_2, detailed_feature_2 = self.RE(x2)
        
        base_feature_1 = sub_attention*base_feature_1
        detailed_feature_1 = sub_attention*detailed_feature_1
        base_feature_2 = sub_attention*base_feature_2
        detailed_feature_2 = sub_attention*detailed_feature_2
        
        detailed_feature_2 = self.SA(base_feature_1)*detailed_feature_2
        detailed_feature_1 = self.SA(base_feature_2)*detailed_feature_1
        
        fuse1  = self.convmix_1(torch.cat([detailed_feature_1, base_feature_2], dim=1))
        fuse2  = self.convmix_2(torch.cat([detailed_feature_2, base_feature_1], dim=1))
        
        return torch.abs(fuse1-fuse2)
    
# tensor1 = torch.randn(1,32,64,64)
# tensor2 = torch.randn(1,32,64,64)
# module = Our_module(32,32)
# print(module(tensor1,tensor2)[0].shape)