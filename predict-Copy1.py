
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
import torch.utils.data
from data_utils import TestDatasetFromFolder, calMetric_iou, calMetric_somemetric
import cv2
from tqdm import tqdm
import csv
import argparse
from torch.utils.data import DataLoader
import numpy as np
from models.model import DGMAANet,DFormer #DGMAANet(3,2)
#netCD = ICIFNet(pretrained=True)
from loss.losses import cross_entropy
from data_utils import calMetric_somemetric
from data_utils import calMetric_somemetric,visualize_metrics
import matplotlib.pyplot as plt
# predict-Copy1.py

parser = argparse.ArgumentParser(description='Test Change Detection Models')
#CLCD PRELEVIR-CD512 GoogleBuilding
parser.add_argument('--dataset_name', required=False,default='CLCD', type=str, help='model save path')
parser.add_argument('--net_name', required=False,default='ours', type=str, help='model save path')
parser.add_argument('--weight_AB', default=1.0, type=float, help='model save path')
parser.add_argument('--weight_mutual', default=0.1, type=float, help='model save path')
parser.add_argument('--para1', default=1.2, type=float, help='model save path')
parser.add_argument('--para2', default=3, type=float
                    , help='model save path')
parser.add_argument('--gpu_id', default="0", type=str, help='which gpu to run.')

parser.add_argument('--model_path', type=str, required=True, help='Path to the trained model checkpoint.')
parser.add_argument('--factor', default=8, type=int)


args = parser.parse_args()
#/root/mxx/rs_cd/'+args.dataset_name+'/train/A
#predict-Copy1.py   1.2-0.1-1.1-7   0.8975829428483577

parser.add_argument('--hr1_dir', default='/data0/rs_cd/'+args.dataset_name+'/test/A', type=str)
parser.add_argument('--lr2_dir', default='/data0/rs_cd/'+args.dataset_name+'/test/B', type=str)
parser.add_argument('--label_dir', default='/data0/rs_cd/'+args.dataset_name+'/test/label', type=str)
parser.add_argument('--save_cd', default='./results/'+args.net_name+'/'+args.dataset_name+'/', type=str)
parser.add_argument('--suffix', default=['.png','.jpg','.tif'], type=list, help='the suffix of the image files.')
parser.add_argument('--save_cd_color', default='./results_color/'+args.net_name+'/'+args.dataset_name+'/', type=str)
#parser.add_argument('--factor', default=8, type=int)
parser.add_argument('--heads', default=8, type=int)

args = parser.parse_args()
parser.add_argument('--model_dir', default='./epochs/'+args.dataset_name+'/'+str(args.para1)+'_'+str(args.para2)+'/'+'netCD_epoch_best.pth', type=str, help='model save path')

#GoogleBuilding  PRELEVIR-CD512
#0.01   0.8901
args = parser.parse_args()
#1e-06  0.8944
print("-=-=-=-=-=-=-=========================================================================")
print("weight_AB,weight_mutual,temporal_scale,head_kernel")
#print(args.weight_AB,args.weight_mutual,args.temporal_scale,args.head_kernel)
#PRELEVIR-CD512
#0.1        0.8474
#0.01       0.8473
#0.0001     0.8458
#1e-06
#1e-08
#1e-09
#1e-10
#1e-12
#1e-13
#1e-14
#
#
#
#

# parser = argparse.ArgumentParser(description='Test Change Detection Models')
# parser.add_argument('--gpu_id', default="0", type=str, help='which gpu to run.')
# parser.add_argument('--model_dir', default='epochs/GoogleBuilding/netCD_epoch_best.pth', type=str)
# parser.add_argument('--hr1_dir', default='/root/autodl-tmp/Dataset/GoogleBuilding/test/A', type=str)
# parser.add_argument('--lr2_dir', default='/root/autodl-tmp/Dataset/GoogleBuilding/test/B', type=str)
# parser.add_argument('--label_dir', default='/root/autodl-tmp/Dataset/GoogleBuilding/test/label', type=str)
# parser.add_argument('--save_cd', default='/root/autodl-tmp/modelResult/WNet/GoogleBuilding/', type=str)



os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#device = torch.device('cpu')
if not os.path.exists(args.save_cd):
    os.makedirs(args.save_cd)
if not os.path.exists(args.save_cd_color):
    os.makedirs(args.save_cd_color)

#CDNet = CDNet = DGMAANet(3,2).to(device, dtype=torch.float)
    
CDNet = CDNet = DFormer(3,2,factor=args.factor,heads=args.heads).to(device, dtype=torch.float)
#ICIFNet(pretrained=True,weight_AB=args.weight_AB,temporal_scale=args.temporal_scale,head_kernel=args.head_kernel)
netCD = CDNet
netCD = netCD.to(device, dtype=torch.float)
print("Let's use", torch.cuda.device_count(), "GPUs!")

# if torch.cuda.device_count() > 1:
#     print("Let's use", torch.cuda.device_count(), "GPUs!")
#     netCD = networks.BASE_Transformer(input_nc=3, output_nc=2, token_len=4, resnet_stages_num=4, with_pos='learned', enc_depth=1, dec_depth=8, decoder_dim_head=8).to(device, dtype=torch.float)

#netCD.load_state_dict(torch.load(args.model_dir))
netCD.load_state_dict(torch.load(args.model_path, map_location=device))
netCD.eval()

if __name__ == '__main__':
    test_set = TestDatasetFromFolder(args, args.hr1_dir, args.lr2_dir, args.label_dir)
    test_loader = DataLoader(dataset=test_set, num_workers=4, batch_size=1, shuffle=False)
    test_bar = tqdm(test_loader)

    inter, unin= 0,0
    test_results = {'batch_sizes': 0, 'IoU': 0,'tp':0,'fp':0,'fn':0,'tn':0,'cd_f1scores':0,'cd_precisions':0,'cd_recalls':0}#tp, fp, fn
    for hr_img1, lr_img2, label, image_name in test_bar:

        hr_img1 = hr_img1.to(device, dtype=torch.float)
        lr_img2 = lr_img2.to(device, dtype=torch.float)
        label = label.to(device, dtype=torch.float)
        
        result1,_,_,_,_ = netCD(hr_img1, lr_img2)
        prob= result1 
        prob=prob.squeeze(0)
        prob = torch.argmax(prob, 0)
        prob = prob.cpu().data.numpy()
        result = np.squeeze(prob)

        label = label.squeeze(0)
        label = torch.argmax(label, 0)
        gt_value = label.cpu().detach().numpy()
        gt_value = np.squeeze(gt_value)

        intr, unn = calMetric_iou(gt_value, result)
        inter = inter + intr
        unin = unin + unn

        test_bar.set_description(
            desc='IoU: %.4f' % (inter * 1.0 / unin))
        #
        #print(intr,"intrintr intrintr")
        this_iou = (inter * 1.0 / unin)
        #str(this_iou)[:4] + '_' + 
        cv2.imwrite(args.save_cd + image_name[0][:-4]  +".png", result*255)
        
         # 生成可视化数组
        visual_output = visualize_metrics(gt_value, result)

        # 保存为 PNG 图片
        #output_filename = 'visualization_output.png'
        plt.imsave(args.save_cd_color + image_name[0][:-4] +".png", visual_output)
        
        
        
        #cv2.imwrite(args.save_cd + str(this_iou)[:4] + '_' + image_name[0][:-4] + '_real' +".png", np.array(label.cpu())*255)
        tp,tn,fp,fn = calMetric_somemetric(gt_value, result)#
        intr, unn = calMetric_iou(gt_value, result)
        inter = inter + intr
        unin = unin + unn
        #pr = calMetric_pr(gt_value, result)

        test_results['IoU'] = (inter * 1.0 / unin)
        test_results['tp'] += tp
        test_results['fp'] += fp
        test_results['fn'] += fn
        test_results['tn'] += tn
        
        with open(args.dataset_name + ".csv", "a", newline="") as csvfile:
          writer = csv.writer(csvfile)
          writer.writerow(["Filename", "IOU", "F1" ])
          f1temp = 2 * (tp / (tp + fp)) * (tp / (tp + fn)) / (tp / (tp + fn) + tp / (tp + fp))
          writer.writerow([image_name, (inter * 1.0 / unin), f1temp])
        
        #test_results['pr'] = (pr * 1.0 / unin)
    print(test_results)
    fp, fn, tp,tn =  test_results['fp'], test_results['fn'], test_results['tp'],test_results['tn'] #tn
    P = tp / (tp + fp)
    R = tp / (tp + fn)
    F1 = 2 * P * R / (R + P)
    IOU = tp / (fn + tp + fp)

    ttt_test = tn + fp + fn + tp
    TA_test = (tp + tn) / ttt_test
    Pcp1_test = (tp + fn) / ttt_test
    Pcp2_test = (tp + fp) / ttt_test
    Pcn1_test = (fp + tn) / ttt_test
    Pcn2_test = (fn + tn) / ttt_test
    Pc_test = Pcp1_test * Pcp2_test + Pcn1_test * Pcn2_test
    kappa_test = (TA_test - Pc_test) / (1 - Pc_test)

    test_results['cd_f1scores'] = F1
    test_results['cd_precisions'] = P
    test_results['cd_recalls'] = R
    print("TEST Result"+ str(test_results))
