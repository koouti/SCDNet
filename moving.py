import shutil
import os

destination_folder = './compare/CLCD'
if not os.path.exists(destination_folder):
    os.makedirs(destination_folder)
    


# 定义源文件夹和目标文件夹路径
source_folder = "./results_color/ours/CLCD"  # 请替换为实际的源文件夹路径

# 定义要复制的文件名列表
file_names = ["00502.png", "00529.png", "00498.png","00527.png","00581.png","00499.png","00535.png","00522.png","00579.png","00537.png"]

# 遍历文件名列表，并将文件从源文件夹复制到目标文件夹
for file_name in file_names:
    source_path = os.path.join(source_folder, file_name)
    destination_path = os.path.join(destination_folder, file_name)
    if os.path.exists(source_path):  # 检查源文件是否存在
        shutil.copy(source_path, destination_path)
        print(f"Copied {file_name} to {destination_folder}")
    else:
        print(f"File {file_name} not found in {source_folder}")
