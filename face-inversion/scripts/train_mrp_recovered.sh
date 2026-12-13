#!/bin/bash

#SBATCH --job-name=train_mrp_recovered
#SBATCH --output=soc_output/mrp-recovered-%j.out
#SBATCH --time=72:00:00
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-40:1
#SBATCH --mem=64G
#SBATCH --partition=gpu

source venv/bin/activate

# python train.py --prot_scheme unprotected --data_dir ./data --length_of_embedding 512 --device cuda
# python train.py --prot_scheme mrp --data_dir ./data --length_of_embedding 65664 --device cuda
python train.py --prot_scheme mrp --data_dir ./data --length_of_embedding 512 --device cuda --recovery
# python train.py --prot_scheme l2fe --data_dir ./data --length_of_embedding 10980 --device cuda
