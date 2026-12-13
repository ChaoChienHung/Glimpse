import numpy as np
import cv2
import glob
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--prot_scheme", type=str, required=True)
parser.add_argument("--data_dir", type=str, default="./data")
parser.add_argument("--recovery", action='store_true')
args = parser.parse_args()

if args.recovery:
    scheme = f'{args.prot_scheme}_recovered'
else:
    scheme = args.prot_scheme
original_image_paths = sorted(glob.glob(f"{args.data_dir}/unprotected/train/images/*.npy")) # unprotected images
reconstructed_image_paths = sorted(glob.glob(f"{args.data_dir}/{scheme}/test/reconstructed_images/*.npy"))

# store images in a folder as pytorch_fid required format
og_path = f'fid/original'
rec_path = f'fid/reconstructed_{scheme}'

original_images = [np.moveaxis(np.load(p),  0, -1) for p in original_image_paths]
reconstructed_images = [np.moveaxis(np.load(p),  0, -1) for p in reconstructed_image_paths]

os.makedirs(og_path, exist_ok=True)
os.makedirs(rec_path, exist_ok=True)

if len(original_images) != len(glob.glob(f'{og_path}/*.png')):
    for i in range(len(original_images)):
        og_img = original_images[i]
        cv2.imwrite(og_path+f'/{os.path.basename(original_image_paths[i]).split(".")[0]}.png', og_img)

for i in range(len(reconstructed_images)):
    rec_img = reconstructed_images[i]
    cv2.imwrite(rec_path+f'/{os.path.basename(reconstructed_image_paths[i]).split(".")[0]}.png', rec_img)

print(f"Images saved for {scheme} reconstructed FID calculation.")