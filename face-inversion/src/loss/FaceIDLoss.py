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
import numpy as np

from model import IResNet34MRP, IResNet34L2FE, iresnet34

def get_FaceRecognition_transformer(prot_scheme='unprotected', device='cpu'):
    pretrained = True
    if prot_scheme== 'unprotected':
        FaceRecognition_transformer = iresnet34(pretrained = pretrained, device=device)
    elif prot_scheme== 'mrp':
        FaceRecognition_transformer = IResNet34MRP(pretrained = pretrained, device=device, sameR=False)
    elif prot_scheme== 'l2fe':
        FaceRecognition_transformer = IResNet34L2FE(pretrained = pretrained, device=device, sameR=False)
    else:
        print(f"Bad prot_scheme: {prot_scheme}")
    print(f"Load model {prot_scheme}")
    return FaceRecognition_transformer 


class ID_Loss:
    def __init__(self, prot_scheme='unprotected', device='cpu' ):
        self.FaceRecognition_transformer = get_FaceRecognition_transformer(prot_scheme=prot_scheme,device=device).eval()
        self.prot_scheme = prot_scheme
        self.device = device

    def __call__(self, img1, img2, id=None):
        # Note: input img should be in (-1,1)
        # originally, img1 img2 in [0,1]
        img1 = img1 * 2 - 1
        img2 = img2 * 2 - 1
        id = np.array(id)
        if self.prot_scheme == 'unprotected':
            embedding1 = self.FaceRecognition_transformer(img1)
            embedding2 = self.FaceRecognition_transformer(img2)
        else:
            embedding1 = self.FaceRecognition_transformer(img1, img_id = id) 
            embedding2 = self.FaceRecognition_transformer(img2, img_id = id)
        return torch.nn.L1Loss()(embedding1,embedding2)-torch.nn.CosineSimilarity()(embedding1,embedding2).mean()