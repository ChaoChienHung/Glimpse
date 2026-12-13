#!/bin/bash

#SBATCH --job-name=evaluate
#SBATCH --output=soc_output/l2fe/evaluate-%j.out
#SBATCH --time=72:00:00
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-40:1
#SBATCH --mem=64G
#SBATCH --partition=gpu

source venv/bin/activate

python FID_process_img.py --prot_scheme unprotected --data_dir ./data
python -m pytorch_fid fid/original/ fid/reconstructed_unprotected/ --device cuda

# python FID_process_img.py --prot_scheme mrp --data_dir ./data
# python -m pytorch_fid fid/original/ fid/reconstructed_mrp/ --device cuda

# python FID_process_img.py --prot_scheme mrp  --data_dir ./data --recovery
# python -m pytorch_fid fid/original/ fid/reconstructed_mrp/ --device cuda

# python FID_process_img.py --prot_scheme l2fe --data_dir ./data
# python -m pytorch_fid fid/original/ fid/reconstructed_l2fe/ --device cuda