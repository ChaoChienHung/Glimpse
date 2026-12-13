

import numpy as np
import os
import shutil
import argparse
import time
import pandas as pd
import glob

import argparse
parser = argparse.ArgumentParser(description='Recover MRP embeddings')
parser.add_argument('--data_dir', metavar='<data_dir>', type= str, required=True,
                    help='dataset to be used')
parser.add_argument('--device', metavar='<device>', type= str, default='cuda',
                    help='device to be used, cuda or cpu')
args = parser.parse_args()


input_folder = f'{args.data_dir}/mrp'
prot_scheme = 'mrp_recovered'
output_folder = f'{args.data_dir}/mrp_recovered'
os.makedirs(output_folder, exist_ok=True)
os.makedirs(os.path.join(output_folder, 'train', 'embeddings'), exist_ok=True)
os.makedirs(os.path.join(output_folder, 'test', 'embeddings'), exist_ok=True)

# generate the data
print("Start datagen")
start_time = time.time()

for dset in ["train", "test"]:
    # Load all embeddings from data_dir, which are all of the form y || R.flatten(). 
    files = glob.glob(f'{input_folder}/{dset}/embeddings/*.npy')
    for file in files:
        filename = os.path.basename(file)
        x = np.load(file).flatten()
        # Recover MRP embeddings while preserving the (embedding_dim, 1, 1) format
        
        # Split the concatenated vector into protected vector y (n) and projection matrix R (n x m)
        n = 128
        m = 512
        y = x[:n]
        matrix = x[n:].reshape(n, m)

        # Compute the pseudo-inverse of R
        pseudo_inverse = np.linalg.pinv(matrix)
        
        # Approximate the original embedding x' using √n * pseudo-inverse * y
        x = np.sqrt(n) * (pseudo_inverse @ y.reshape(n, 1))

        x = x.reshape(x.shape[0],1,1)
        np.save(os.path.join(output_folder, dset, 'embeddings', filename), x)

# Copy train and test images
os.makedirs(os.path.join(output_folder, 'train', 'images'), exist_ok=True)
os.makedirs(os.path.join(output_folder, 'test', 'images'), exist_ok=True)
for dset in ["train", "test"]:
    files = glob.glob(f'{input_folder}/{dset}/images/*')
    for file in files:
        base_file = os.path.basename(file)
        if not os.path.exists(os.path.join(output_folder, dset, 'images', base_file)):
            shutil.copy(file, os.path.join(output_folder, dset, 'images', base_file))

end_time = time.time()
time_elapsed = end_time - start_time
print(f"Time elapsed for datagen {time_elapsed/60:.2f} min, or {time_elapsed/3600:.2f} hours. " )
