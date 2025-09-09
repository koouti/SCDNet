
# --- top_of_train_can_patch.py (paste into top of train_can.py) ---
import os, argparse, sys

parser = argparse.ArgumentParser()
parser.add_argument('--gpu_id', default='0')
# 解析已知参数（不会打断 script 的其它 arg）
args, _ = parser.parse_known_args()

# **在任何 import torch 之前** 设置可见 GPU（shell 里也可以用 CUDA_VISIBLE_DEVICES=...）
os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
print(">>> Set CUDA_VISIBLE_DEVICES =", os.environ['CUDA_VISIBLE_DEVICES'])

# 现在导入 torch（或其他可能触发 CUDA 初始化的库）
import torch
print(">>> torch:", torch.__version__, "torch.version.cuda:", torch.version.cuda)
print(">>> torch.cuda.is_available():", torch.cuda.is_available())
print(">>> torch.cuda.device_count():", torch.cuda.device_count())
if torch.cuda.is_available():
    try:
        print(">>> device0 name:", torch.cuda.get_device_name(0))
    except Exception as e:
        print(">>> get_device_name(0) failed:", repr(e))

# 明确选择 device：当你设置 CUDA_VISIBLE_DEVICES 后，进程内的可见 GPU 索引从 0 起
try:
    # 这里使用“进程内索引”0（即映射后的第一个可见 GPU）
    device = torch.device("cuda:0" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")
except Exception as e:
    print(">>> device selection exception:", e)
    device = torch.device("cpu")

print(">>> Using device:", device)
# -----------------------------------------------------------------


# coding=utf-8
import os
import torch.optim as optim
import torch.utils.data
from torch.utils.data import DataLoader
from tqdm import tqdm
from data_utils import LoadDatasetFromFolder, DA_DatasetFromFolder, calMetric_iou,DA_DatasetFromFolder2
import numpy as np
import random
from models.model import DGMAANet, DFormer #DGMAANet(3,2)
#from train_options import parser
import itertools
from loss.losses import cross_entropy
from argparse import ArgumentParser
import torch.nn as nn
#mutual = Mutual_info_reg(input_channels=64, channels=128, size=128,device=device, latent_size=2).to(device)
import argparse
from contra import contrastive_loss


#training options
parser = argparse.ArgumentParser(description='Training Change Detection Network')

# training parameters 

#parser.add_argument('--drop_path', default=0.6, type=float, help='drop_path')
#parser.add_argument('--n_blocks', default=5, type=int, help='n_blocks')
#parser.add_argument('--heads', default=4, type=int, help='heads')


parser.add_argument('--num_epochs', default=140, type=int, help='train epoch number')
parser.add_argument('--batchsize', default=6, type=int, help='batchsize')
parser.add_argument('--val_batchsize', default=2, type=int, help='batchsize for validation')
parser.add_argument('--num_workers', default=4, type=int, help='num of workers')
parser.add_argument('--n_class', default=2, type=int, help='number of class')
parser.add_argument('--gpu_id', default="1", type=str, help='which gpu to run.')
parser.add_argument('--suffix', default=['.png','.jpg','.tif'], type=list, help='the suffix of the image files.')

parser.add_argument('--para1', type=float, default=0.0001, help='initial learning rate for adam')
parser.add_argument('--para2', type=float, default=0.00001, help='initial learning rate for adam')

parser.add_argument('--lr', type=float, default=0.0001, help='initial learning rate for adam')
#0.0001 0.00001
# path for loading data from folder/home/wei/Dataset/BCDD//home/liwei/gutai2/home/wei/SSDnew/Dataset/
#parser.add_argument('--hr1_train', default='/root/Dataset/BCDD/train/A', type=str, help='image at t1 in training set')
#parser.add_argument('--hr2_train', default='/root/Dataset/BCDD/train/B', type=str, help='image at t2 in training set')
#parser.add_argument('--lab_train', default='/root/Dataset/BCDD/train/label', type=str, help='label image in training set')

#parser.add_argument('--hr1_val', default='/root/Dataset/BCDD/val/A', type=str, help='image at t1 in validation set')
#parser.add_argument('--hr2_val', default='/root/Dataset/BCDD/val/B', type=str, help='image at t2 in validation set')
#parser.add_argument('--lab_val', default='/root/Dataset/BCDD/val/label', type=str, help='label image in validation set')

# network saving 
#parser.add_argument('--model_dir', default='./epochs/BCDD/', type=str, help='model save path')

parser.add_argument('--dataset_name', required=False,default='CLCD', type=str, help='model save path')

parser.add_argument('--mutual_para', default=1, type=float, help='model save path')

parser.add_argument('--drop_path', default=0.4, type=float, help='drop_path')
parser.add_argument('--n_blocks', default=5, type=int, help='n_blocks')
parser.add_argument('--heads', default=8, type=int, help='heads')

parser.add_argument('--factor', default=8, type=int, help='factor')

args = parser.parse_args()

parser.add_argument('--hr1_train', default='/data0/rs_cd/'+args.dataset_name+'/train/A', type=str, help='image at t1 in training set')
parser.add_argument('--hr2_train', default='/data0/rs_cd/'+args.dataset_name+'/train/B', type=str, help='image at t2 in training set')
parser.add_argument('--lab_train', default='/data0/rs_cd/'+args.dataset_name+'/train/label', type=str, help='label image in training set')

parser.add_argument('--hr1_val', default='/data0/rs_cd/'+args.dataset_name+'/val/A', type=str, help='image at t1 in validation set')
parser.add_argument('--hr2_val', default='/data0/rs_cd/'+args.dataset_name+'/val/B', type=str, help='image at t2 in validation set')
parser.add_argument('--lab_val', default='/data0/rs_cd/'+args.dataset_name+'/val/label', type=str, help='label image in validation set')
#parser.add_argument('--model_dir', default='./epochs/'+args.dataset_name+'/'+str(args.para1)+'_'+str(args.para2)+'/', type=str, help='model save path')
parser.add_argument('--model_dir', type=str, default="./checkpoints/")
parser.add_argument('--model_path', type=str, default="", help="model save path")


#python train_can.py --dataset_name 'PRELEVIR-CD512' --gpu_id '0' --mutual_para 0.0001
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
#os.environ["CUDA_VISIBLE_DEVICES"] = '0'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if not os.path.exists(args.model_dir):
    os.makedirs(args.model_dir)

# set seeds
def seed_torch(seed=2022):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
seed_torch(2022)

if __name__ == '__main__':
    mloss = 0

    # load data
    train_set = DA_DatasetFromFolder(args.hr1_train, args.hr2_train, args.lab_train, crop=False)
    val_set = LoadDatasetFromFolder(args, args.hr1_val, args.hr2_val, args.lab_val)
    train_loader = DataLoader(dataset=train_set, num_workers=args.num_workers, batch_size=args.batchsize, shuffle=True)
    val_loader = DataLoader(dataset=val_set, num_workers=args.num_workers, batch_size=args.val_batchsize, shuffle=True)


    # define model
    #CDNet = CDNet = DGMAANet(3,2).to(device, dtype=torch.float
    #device ='cuda:0'
    #print('device:')
    #print(device)
    print('args.gpu_id=', args.gpu_id)
    print('torch.cuda.is_available=', torch.cuda.is_available())
    print('torch.cuda.device_count=', torch.cuda.device_count())
    print('CUDA_VISIBLE_DEVICES=', os.environ.get('CUDA_VISIBLE_DEVICES'))
    CDNet = DFormer(3, 2, heads=args.heads, factor=args.factor).to(device, dtype=torch.float)
    
    #if torch.cuda.device_count() > 1:
    #    print("Let's use", torch.cuda.device_count(), "GPUs!")
    #    CDNet = torch.nn.DataParallel(CDNet, device_ids=range(torch.cuda.device_count()))

    # set optimization
    optimizer = optim.Adam(itertools.chain(CDNet.parameters()), lr= args.lr, betas=(0.9, 0.999))
    CDcriterionCD = cross_entropy().to(device, dtype=torch.float)
    mse_loss = nn.MSELoss().to(device, dtype=torch.float)
#-----------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------
    '''
    if args.num_epochs <= 200:
            #------------------------------------------------------------------------
            url = './used_pth/'+str(args.dataset_name)+'/netCD_epoch_best.pth'
            state_dict = torch.load(url)
            # Get the current model's state dict
            model_state_dict = CDNet.state_dict()
            # Filter out any weights that do not match
            filtered_dict = {k: v for k, v in state_dict.items() if k in model_state_dict and v.size() == model_state_dict[k].size()}
            model_state_dict.update(filtered_dict)
            CDNet.load_state_dict(model_state_dict)
            print("-------------------------加载预训练,okokokok-------------------------")
        '''
#-----------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------
    # training
    for epoch in range(1, args.num_epochs + 1):
        train_bar = tqdm(train_loader)
        running_results = {'batch_sizes': 0, 'edge_loss':0, 'CD_loss':0, 'loss': 0 }

        CDNet.train()
        for hr_img1, hr_img2, label,edge in train_bar:
            running_results['batch_sizes'] += args.batchsize

            hr_img1 = hr_img1.to(device, dtype=torch.float)
            hr_img2 = hr_img2.to(device, dtype=torch.float)
            label = label.to(device, dtype=torch.float)
            #edge= edge.to(device, dtype=torch.float)
            result1,_,decoder,_,_ = CDNet(hr_img1, hr_img2)
            #base_feature_3,       base_feature_2,         base_feature_1,
            #detail_feature_3,     detail_feature_2,     detail_feature_1,
            #Two_base_feature_3,   Two_base_feature_2,   Two_base_feature_1, 
            #Two_detail_feature_3, Two_detail_feature_2, Two_detail_feature_1]
            #edge = torch.argmax(edge, 1).unsqueeze(1).float()

            #4, 64, 32, 32;                             4, 64, 64, 64;                          4, 64, 128, 128
            # print(type(label),"type")  
            # print((label.shape),"shape")
            # print(type(edge),"edge")  
            # print((edge.shape),"edge")
            # # #--------------------------------------------------------------------------
            # import numpy as np
            # import matplotlib.pyplot as plt

            # #假设你的 Tensor 是一个 512x512 的 numpy 数组
            # tensor = edge[0][0].cpu()  # 示例随机数据，可以替换为实际数据
            
            # # 可视化为黑白图像
            # plt.figure(figsize=(8, 8))
            # plt.imshow(tensor, cmap='gray', aspect='auto')  # 使用灰度图
            # plt.colorbar()  # 显示颜色条
            # plt.title('Tensor Visualization (512x512, Grayscale)')
            # plt.axis('off')  # 关闭坐标轴

            # # 保存图片
            # output_path = '/data0/mxx_code/remote_sensing_code/new_model_icme_11_21/vis.png'
            # plt.savefig(output_path, bbox_inches='tight')  # 保存图像到文件
            # plt.close()
            
            # # tensor = label[0][0].cpu()
            # # plt.figure(figsize=(8, 8))
            # plt.imshow(tensor, cmap='gray', aspect='auto')  # 使用灰度图
            # plt.colorbar()  # 显示颜色条
            # plt.title('Tensor Visualization (512x512, Grayscale)')
            # plt.axis('off')  # 关闭坐标轴

            # # 保存图片
            # output_path = '/data0/mxx_code/remote_sensing_code/new_model_icme_11_21/vis2.png'
            # plt.savefig(output_path, bbox_inches='tight')  # 保存图像到文件
            # plt.close()
            #--------------------------------------------------------------------------

            #edge_results
            #label_pre = label
            label = torch.argmax(label, 1).unsqueeze(1).float()
            #edge = torch.argmax(edge, 1).unsqueeze(1).float()
            
            #print("loss 1",CDcriterionCD(result1, label))#CDcriterionCD(edge_results, edge)
            #print("loss 2",mse_loss(edge_results, edge)) 0.0001 0.00001
            #print(decoder[0].shape,decoder[1].shape,label.shape,"decoder[0].shape,decoder[1].shape label_pre.shape")
            loss = CDcriterionCD(result1, label) + args.para2* contrastive_loss(decoder[0],decoder[1],label)
            CDNet.zero_grad()
            loss.backward()
            optimizer.step()

            running_results['CD_loss'] += loss.item() * args.batchsize

            train_bar.set_description(
                desc='[%d/%d] loss: %.4f' % (
                    epoch, args.num_epochs,
                    running_results['CD_loss'] / running_results['batch_sizes'],
                    ))

        # eval
        CDNet.eval()
        with torch.no_grad():
            val_bar = tqdm(val_loader)
            inter, unin = 0,0
            valing_results = {'batch_sizes': 0, 'IoU': 0}

            for hr_img1, hr_img2, label in val_bar:
                valing_results['batch_sizes'] += args.val_batchsize

                hr_img1 = hr_img1.to(device, dtype=torch.float)
                hr_img2 = hr_img2.to(device, dtype=torch.float)
                label = label.to(device, dtype=torch.float)
                label = torch.argmax(label, 1).unsqueeze(1).float()
                
                

                result1,_,_,_,_ = CDNet(hr_img1, hr_img2)

                cd_map = torch.argmax(result1, 1).unsqueeze(1).float()

                gt_value = (label > 0).float()
                prob = (cd_map > 0).float()
                prob = prob.cpu().detach().numpy()

                gt_value = gt_value.cpu().detach().numpy()
                gt_value = np.squeeze(gt_value)
                result = np.squeeze(prob)
                intr, unn = calMetric_iou(gt_value, result)
                inter = inter + intr
                unin = unin + unn

                valing_results['IoU'] = (inter * 1.0 / unin)

                val_bar.set_description(
                    desc='IoU: %.4f' % (  valing_results['IoU'],))

        # save model parameters
        '''
        val_loss = valing_results['IoU']

        if val_loss > mloss or epoch==1:
            mloss = val_loss
            torch.save(CDNet.state_dict(),  args.model_dir+'netCD_epoch_best.pth')
        '''
                # save model parameters
        val_loss = valing_results['IoU']

        if val_loss > mloss or epoch == 1:
            mloss = val_loss

            # ========= 改动 1：构造保存目录和文件名（包含超参数信息） =========
            model_tag = f"{args.dataset_name}_f{args.factor}_p1{str(args.para1).replace('.', 'p')}_p2{str(args.para2).replace('.', 'p')}_gpu{args.gpu_id}"
            save_dir = os.path.join(args.model_dir, model_tag)
            os.makedirs(save_dir, exist_ok=True)

            save_path = os.path.join(save_dir, "netCD_best.pth")
            torch.save(CDNet.state_dict(), save_path)
            print(f"Model saved at {save_path}")

            # ========= 改动 2：保存后自动运行一次预测 =========
            import subprocess
            predict_cmd = [
                "python", "predict-Copy1.py",
                "--dataset_name", args.dataset_name,
                "--factor", str(args.factor),
                "--gpu_id", str(args.gpu_id),
                "--para1", str(args.para1),
                "--para2", str(args.para2),
                "--model_path", save_path
            ]
            print("Running prediction:", " ".join(predict_cmd))
            subprocess.run(predict_cmd)

