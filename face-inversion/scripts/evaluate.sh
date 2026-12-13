#!/bin/bash

#SBATCH --job-name=evaluate
#SBATCH --output=soc_output/l2fe/evaluate-%j.out
#SBATCH --time=72:00:00
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-40:1
#SBATCH --mem=64G
#SBATCH --partition=gpu

source venv/bin/activate

COMMON="--data_dir ./data --output_dir results"

# python evaluation.py ${COMMON} --prot_scheme unprotected --eval_dset test
# python evaluation.py ${COMMON} --prot_scheme mrp --eval_dset test
# python evaluation.py ${COMMON} --prot_scheme mrp --eval_dset test --recovery
python evaluation.py ${COMMON} --prot_scheme l2fe --eval_dset test

