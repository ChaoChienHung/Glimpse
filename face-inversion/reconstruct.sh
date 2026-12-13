COMMON="--generator_checkpoint 50 --data_dir ./data"
python reconstruct.py ${COMMON} --prot_scheme unprotected --embedding_size 512 --eval_dset test 
# python reconstruct.py ${COMMON} --prot_scheme mrp --embedding_size 65664 --eval_dset test 
# python reconstruct.py ${COMMON} --prot_scheme mrp --embedding_size 512 --eval_dset test --recovery
# python reconstruct.py ${COMMON} --prot_scheme l2fe --embedding_size 10980 --eval_dset test 
