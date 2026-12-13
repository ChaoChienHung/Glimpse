# SPDX-FileCopyrightText: Copyright © 2024 Idiap Research Institute <contact@idiap.ch>
# SPDX-FileContributor: Hatef OTROSHI <hatef.otroshi@idiap.ch>
# SPDX-License-Identifier: MIT
'''
Note: If you use this implementation, please cite the following paper:
- Hatef Otroshi Shahreza, Vedrana Krivokuća Hahn, and Sébastien Marcel. "Vulnerability of
  State-of-the-Art Face Recognition Models to Template Inversion Attack", IEEE Transactions 
  on Information Forensics and Security, 2024.
'''
import torch
from torch.utils.data import Dataset
import glob
import random
import numpy as np
import cv2
from src.loss.FaceIDLoss import get_FaceRecognition_transformer

seed=2021
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

class MyDataset(Dataset):
    def __init__(self, dataset_dir,
                       mode='test',
                       device='cpu',
                ):
        self.dataset_dir = dataset_dir
        self.device = device
        self.mode = mode

        self.dir_all_images = []
        all_files = glob.glob(dataset_dir+'/'+mode+'/images/*')
        for file in all_files:
            file = file.split('/')[-1]
            self.dir_all_images.append(file)
        self.dir_all_images.sort()
                
            
    def __len__(self):
        return len(self.dir_all_images)

    def __getitem__(self, idx):

        image = f"{self.dataset_dir}/{self.mode}/images/{self.dir_all_images[idx]}"
        embedding = f"{self.dataset_dir}/{self.mode}/embeddings/{self.dir_all_images[idx]}"
       
        image     = np.load(image) # range (0,1), shape (3, 112, 112) 
        # print(image.shape)
        embedding = np.load(embedding) # shape (512,1,1)
        
        image     = self.transform_image(image)
        embedding = self.transform_embedding(embedding)
        id =  self.dir_all_images[idx] # remove .npy from the name
        id = id.replace('.npy', '.jpg')
        return embedding, image, id
    
    def transform_image(self,image):
        # ======= RESIZE ========
        image = image/255.
        # image = image - 127.5
        # image = image / 128.0
        image = torch.Tensor(image).to(self.device)
        return image
    
    def transform_embedding(self, embedding):
        embedding = torch.Tensor(embedding).to(self.device)
        return embedding
    

class MyReconstructedDataset(Dataset):
    def __init__(self, dataset_dir,
                    mode='test',
                    device='cpu',
            ):
        self.dataset_dir = dataset_dir
        self.device = device
        self.mode = mode

        self.dir_all_images = []
        all_files = glob.glob(dataset_dir+'/'+mode+'/images/*')
        for file in all_files:
            file = file.split('/')[-1]
            self.dir_all_images.append(file)
        self.dir_all_images.sort()

        self.Face_Recognition_Network = get_FaceRecognition_transformer(prot_scheme="unprotected", device=self.device).eval()
                
            
    def __len__(self):
        return len(self.dir_all_images)

    def __getitem__(self, idx):

        image = f"{self.dataset_dir}/../unprotected/{self.mode}/images/{self.dir_all_images[idx]}"
        embedding = f"{self.dataset_dir}/../unprotected/{self.mode}/embeddings/{self.dir_all_images[idx]}"
        recon_image_path = f"{self.dataset_dir}/{self.mode}/reconstructed_images/{self.dir_all_images[idx]}"
        img = np.load(image)
        emb = np.load(embedding)
        re_img = np.load(recon_image_path)

        image     = self.transform_image(img)
        embedding = self.transform_embedding(emb)
        recon_image = self.transform_image(re_img)
       
        # print(image.shape, embedding.shape, recon_image.shape)
        # print(image[0,0,0], embedding[0], recon_image[0,0,0])

        # Compute reconstructed embedding

        img = np.moveaxis(re_img, 0, -1)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img -127.5
        img /= 128.0
        img = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).to(self.device).float()
        rec_emb = self.Face_Recognition_Network(img)
        recon_embedding = self.transform_embedding(rec_emb)

        id =  self.dir_all_images[idx] # remove .npy from the name
        id = id.replace('.npy', '.jpg')
        return recon_image, recon_embedding, image, embedding, id
    
    def transform_image(self,image):
        # ======= RESIZE ========
        image = image/255.
        # image = image - 127.5
        # image = image / 128.0
        image = torch.Tensor(image).to(self.device)
        return image
    
    def transform_embedding(self, embedding):
        embedding = torch.Tensor(embedding).to(self.device)
        return embedding