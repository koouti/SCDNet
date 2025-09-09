import torch.nn as nn
import torch
import torch.nn.functional as F
from torch.distributions import Normal, Independent, kl
from torch.autograd import Variable
CE = torch.nn.BCELoss(reduction='sum')
class Mutual_info_reg(nn.Module):
    def __init__(self, input_channels, channels, size,device, latent_size=2):
        super(Mutual_info_reg, self).__init__()
        self.device = device
        self.contracting_path = nn.ModuleList()
        self.input_channels = input_channels
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = nn.Conv2d(input_channels, channels, kernel_size=4, stride=2, padding=1)
        # self.bn1 = nn.BatchNorm2d(channels)
        self.layer2 = nn.Conv2d(input_channels, channels, kernel_size=4, stride=2, padding=1)
        # self.bn2 = nn.BatchNorm2d(channels)
        self.layer3 = nn.Conv2d(channels, channels, kernel_size=4, stride=2, padding=1)
        self.layer4 = nn.Conv2d(channels, channels, kernel_size=4, stride=2, padding=1)
        self.channel = channels
        #self.dimension = int(size / 4 )
        outsize = int(input_channels*size*size*0.5*0.5*0.5)
        #outsize2 = int(outsize1*0.5+1)
        self.fc1_rgb3 = nn.Linear(outsize, latent_size)
        self.fc2_rgb3 = nn.Linear(outsize, latent_size)
        self.fc1_depth3 = nn.Linear(outsize, latent_size)
        self.fc2_depth3 = nn.Linear(outsize, latent_size)

        self.leakyrelu = nn.LeakyReLU()
        self.tanh = torch.nn.Tanh()

    def kl_divergence(self, posterior_latent_space, prior_latent_space):
        kl_div = kl.kl_divergence(posterior_latent_space, prior_latent_space)
        return kl_div

    def reparametrize(self, mu, logvar):
        std = logvar.mul(0.5).exp_().to(self.device)
        eps = torch.cuda.FloatTensor(std.size()).normal_().to(self.device)
        eps = Variable(eps).to(self.device)
        return eps.mul(std).add_(mu)

    def forward(self, rgb_feat, depth_feat):
        #print(rgb_feat.shape[1]*rgb_feat.shape[2]*rgb_feat.shape[3],"ininininininininininininini")
        rgb_feat = self.layer3(self.leakyrelu(self.layer1(rgb_feat)))
        depth_feat = self.layer4(self.leakyrelu(self.layer2(depth_feat)))
        #print(rgb_feat.shape[1]*rgb_feat.shape[2]*rgb_feat.shape[3],"ouououououououououou")
        # rgb_feat = rgb_feat.view(-1, self.channel * 1 * 32 * 32)
        # rgb_feat = rgb_feat.view(-1, self.channel * 1 * 32 * 32)
        a, b, c, d = rgb_feat.shape
        #print(c, d)
        # rgb_feat = rgb_feat.view(-1, self.channel *   c * d)
        rgb_feat = rgb_feat.view(a, -1)
        #print(rgb_feat.shape,"rgb_feat")
        # depth_feat = depth_feat.view(-1, self.channel *  c * d)

        depth_feat = depth_feat.view(a, -1)
        #print("---", rgb_feat.shape)
        #print("---", self.fc1_rgb3)
        #print("---", self.channel)
        mu_rgb = self.fc1_rgb3(rgb_feat)
        logvar_rgb = self.fc2_rgb3(rgb_feat)
        mu_depth = self.fc1_depth3(depth_feat)
        logvar_depth = self.fc2_depth3(depth_feat)





        mu_depth = self.tanh(mu_depth)
        mu_rgb = self.tanh(mu_rgb)
        logvar_depth = self.tanh(logvar_depth)
        logvar_rgb = self.tanh(logvar_rgb)



        z_rgb = self.reparametrize(mu_rgb, logvar_rgb) #z_rgb

        dist_rgb = Independent(Normal(loc=mu_rgb, scale=torch.exp(logvar_rgb)), 1)
        z_depth = self.reparametrize(mu_depth, logvar_depth)
        dist_depth = Independent(Normal(loc=mu_depth, scale=torch.exp(logvar_depth)), 1)
        bi_di_kld = torch.mean(self.kl_divergence(dist_rgb, dist_depth)) + torch.mean(
            self.kl_divergence(dist_depth, dist_rgb))
        z_rgb_norm = torch.sigmoid(z_rgb) #z_rgb
        z_depth_norm = torch.sigmoid(z_depth)
        ce_rgb_depth = CE(z_rgb_norm, z_depth_norm.detach())
        ce_depth_rgb = CE(z_depth_norm, z_rgb_norm.detach())
        latent_loss = ce_rgb_depth + ce_depth_rgb - bi_di_kld
        # latent_loss = torch.abs(cos_sim(z_rgb,z_depth)).sum()

        return 1/latent_loss #0.000002 + Ô­±¾loss
#
#device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  
#mutual = Mutual_info_reg(input_channels=64, channels=128, size=128,device=device, latent_size=2).to(device)

#dummy_input = torch.randn(3, 64,  128, 128).to(device)
#print(mutual(dummy_input,dummy_input))