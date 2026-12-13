python FID_process_img.py --prot_scheme unprotected --data_dir ./data
python -m pytorch_fid fid/original/ fid/reconstructed_unprotected/ --device cpu

# python FID_process_img.py --prot_scheme mrp --data_dir ./data
# python -m pytorch_fid fid/original/ fid/reconstructed_mrp/

# python FID_process_img.py --prot_scheme mrp  --data_dir ./data --recovery
# python -m pytorch_fid fid/original/ fid/reconstructed_mrp/ --device cpu

# python FID_process_img.py --prot_scheme l2fe --data_dir ./data
# python -m pytorch_fid fid/original/ fid/reconstructed_l2fe/ --device cpu
