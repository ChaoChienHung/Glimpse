import numpy as np
import os
import argparse
import torch
from transformers import InversionTransformer
import time


def get_reconstructed_image(emb_model, inv_model, image, device, img_id=None):
    image = torch.from_numpy(image).to(device)
    embedding = emb_model(torch.from_numpy(image).unsqueeze(0).to(device), img_id = img_id)
    embedding = embedding.cpu()
    reconstructed_image = inv_model.transform(embedding.cpu())[0].data/255
    return reconstructed_image


def main():
    args = create_argparser().parse_args()
    generator_checkpoint = args.generator_checkpoint
    eval_dset = args.eval_dset
    prot_scheme = args.prot_scheme
    embedding_size = args.embedding_size
    samples = args.samples

    main_data_dir=args.data_dir
    if args.prot_scheme == 'mrp' and args.recovery:
        data_dir = f'{main_data_dir}/mrp_recovered'
    else:
        data_dir = f'{main_data_dir}/{args.prot_scheme}'

    original_path = os.path.join(data_dir, eval_dset, "embeddings")
    reconstructed_path = os.path.join(data_dir, eval_dset, "reconstructed_images")
    if not os.path.exists(reconstructed_path):
        os.makedirs(reconstructed_path)

    # Load inversion model
    generator_path = f'{os.getcwd()}/training_files/{prot_scheme}/models/Generator_{generator_checkpoint}.pth'
    if args.recovery:
        generator_path = f'{os.getcwd()}/training_files/mrp_recovered/models/Generator_{generator_checkpoint}.pth'
    inv_model = InversionTransformer(checkpoint=generator_path, length_of_embedding=embedding_size)

    # Reconstruct image from embeddings
    print("Sampling", f'{prot_scheme}',  eval_dset)
    start_time = time.time()

    emb_paths = os.listdir(original_path)
    emb_paths.sort()

    for i in range(samples):
        if i % 100 == 0:
            print(f"Processing {i}/{samples} images")
        embedding = np.load(os.path.join(original_path, emb_paths[i]))
        embedding = np.reshape(embedding, (1, embedding_size))
        embedding = torch.from_numpy(embedding)

        reconstructed_image = inv_model.transform(embedding)
        reconstructed_image = reconstructed_image[0].data
        reconstructed_image = reconstructed_image.astype(np.uint8)
        np.save(os.path.join(reconstructed_path, emb_paths[i]), reconstructed_image)
        
    end_time = time.time()
    time_elapsed = end_time - start_time
    print(f"Time elapsed for generating reconstructed images {time_elapsed/60:.2f} min, or {time_elapsed/3600:.2f} hours. " )


def create_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--generator_checkpoint", type=str, required=True)
    parser.add_argument("--eval_dset", type=str, required=True, help='name of eval dataset, train or test')
    parser.add_argument("--prot_scheme", type=str, required=True, choices=['unprotected', 'mrp', 'l2fe', 'facialfe'])
    parser.add_argument("--embedding_size", type=int, default=512)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument('--recovery', action='store_true', help='whether mrp recovery embeddings is used or not')
    return parser


if __name__ == "__main__":
    main()