COMMON="--data_dir ./data --output_dir results"

python evaluation.py ${COMMON} --prot_scheme unprotected --eval_dset test 
# python evaluation.py ${COMMON} --prot_scheme mrp --eval_dset test 
# python evaluation.py ${COMMON} --prot_scheme mrp --eval_dset test --recovery
# python evaluation.py ${COMMON} --prot_scheme l2fe --eval_dset test 
