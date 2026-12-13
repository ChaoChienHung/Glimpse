import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns
import argparse
import time
import cv2
import torch

from src.loss.FaceIDLoss import get_FaceRecognition_transformer
from src.Dataset import MyReconstructedDataset
from torch.utils.data import DataLoader


def main():
    args = create_argparser().parse_args()
    eval_dset = args.eval_dset
    output_dir = args.output_dir
    prot_scheme = args.prot_scheme

    main_data_dir=args.data_dir
    if args.prot_scheme == 'mrp' and args.recovery:
        data_dir = f'{main_data_dir}/mrp_recovered'
    else:
        data_dir = f'{main_data_dir}/{args.prot_scheme}'

    if args.recovery:
        print("Evaluating", output_dir, "mrp with recovery", eval_dset)
    else:
        print("Evaluating", output_dir,prot_scheme, eval_dset)
    start_time = time.time()

    # Compute distances between original and reconstructed embeddings
    rec_dataset = MyReconstructedDataset(dataset_dir=data_dir, mode=eval_dset, device='cpu')
    rec_loader = DataLoader(rec_dataset, batch_size=32, shuffle=False)
    distances_list = []
    for rec_batch in rec_loader:
        _, recon_embeddings, _, original_embeddings, _ = rec_batch
        recon_embeddings = recon_embeddings.view(recon_embeddings.size(0), -1) # size [32, 512]
        original_embeddings = original_embeddings.view(original_embeddings.size(0), -1) # size [32, 512]
        recon_embeddings = recon_embeddings / torch.norm(recon_embeddings, dim=1, keepdim=True)
        original_embeddings = original_embeddings / torch.norm(original_embeddings, dim=1, keepdim=True)
        distances = torch.norm(recon_embeddings - original_embeddings, p=2, dim=1)
        distances_list.append(distances.detach().cpu())
    distances = torch.cat(distances_list, dim=0).numpy()

    # Compute ASR wrt to threshold
    threshold = 1.1007
    asr = np.mean(distances < threshold)
    print(f"Attack Success Rate (ASR) at threshold {threshold}: {asr}")

    # Save results
    result_path = os.path.join(os.getcwd(), output_dir, prot_scheme, eval_dset)
    if args.recovery:
        result_path = os.path.join(os.getcwd(), output_dir, 'mrp_recovered', eval_dset)
    if not os.path.exists(result_path):
        os.makedirs(result_path)

    distances_path = os.path.join(result_path, f"distances")
    plot_path = os.path.join(result_path, f"plot.png")

    np.save(distances_path, distances)
    sns.kdeplot(distances)
    plt.axvline(x=threshold, color='r', linestyle='--')
    plt.xlabel('L2 Distance')
    plt.ylabel('Density')
    plt.savefig(plot_path)
    #plt.show()
    print(f"Saved distances and plot to {distances_path} and {plot_path}")

    end_time = time.time()
    time_elapsed = end_time - start_time
    print(f"Time elapsed for evaluation {time_elapsed/60:.2f} min, or {time_elapsed/3600:.2f} hours. " )

def create_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--prot_scheme", type=str, required=True)
    parser.add_argument("--eval_dset", type=str, default="test", help='name of eval dataset, train or test')
    parser.add_argument('--recovery', action='store_true', help='whether mrp recovery embeddings is used or not')

    return parser

if __name__ == "__main__":
    main()