# -*- coding: utf-8 -*-
import json
import torch
import numpy as np
import torch.nn as nn
# Load path prefix to arcface_pytorch
import sys
sys.path.append('../')
from arcface_pytorch import IResNet, IBasicBlock, iresnet34, model_paths as arcface_model_paths
import pandas as pd 

# facial fe constants
T_ARCFACE = 1.39

# l2fe parameters 
l2fe_params = json.load(open('parameters.json'))['parameters'][0]

# seeds 
SAMER_SEED = 2840470466
PROJECTION_SEED = 1740470466

id_map_csv = pd.read_csv('img_id_map.csv')
id_map = dict(zip(id_map_csv['img'], id_map_csv['id']))

def get_seed(img_id):
    if img_id is None:
        return SAMER_SEED
    else:
        return id_map[img_id]


class L2FETransform(nn.Module):
    """A layer that applies a batch multiplication of A matrices, and addition of b vectors, to a batch of input feature vectors.
   Float64 is used internally to avoid overflow in Zq field during matrix multiplications. Final output is float32.
    """
    def __init__(self, indim=180, outdim=60, q=130003, max_proj=7.606603529311344, min_proj=-7.366873290369691, scale=0.0014, device="cuda"):
        # @See parameters.json file in ./Comp_FOWH for min_proj, max_proj, q, scale
        super().__init__()
        self.indim = indim
        self.outdim = outdim
        self.q = q
        self.max_proj = max_proj
        self.min_proj = min_proj
        self.scale = scale
        self.device = device

        self.projection_seed = PROJECTION_SEED
        np.random.seed(self.projection_seed)
        projection_matrix = np.random.randn(512, self.indim)
        projection_matrix = projection_matrix / np.sqrt(self.indim)
        self.projection_matrix = torch.from_numpy(projection_matrix).to(torch.float64).to(self.device)

    def zq_x(self, x):
        # almost all entries of x are from min_proj to max_proj
        x = (x - self.min_proj) / (self.max_proj - self.min_proj) * self.q
        x = (x.floor().int() % self.q)
        if self.scale:
            x = x*self.scale
            x = (x.floor().int() % self.q)
        return x.to(torch.float64)
    
    def forward(self, x, img_id=None):
        """
        x: Tensor of shape (bs, 180)  - Feature vectors
        A: Tensor of shape (bs, 180, 60) - Transformation matrices
        b: Tensor of shape (bs, 60) - Translation vectors
        Returns:
            A*b + x mod q, Transformed tensor of shape (1, 180)
        """
        if img_id is None:
            seeds = [get_seed(None) for i in range(x.shape[0])]
        else:
            seeds = [get_seed(img_id[i]) for i in range(img_id.shape[0])]
        As = []
        bs = []
        for i in range(len(seeds)):
            seed = seeds[i]
            np.random.seed(seed)
            A = np.random.rand(self.indim, self.outdim)
            A = np.floor(A * self.q).astype(int) % self.q
            b = np.random.rand(self.outdim)
            b = np.floor(b * self.q).astype(int) % self.q
            As.append(A)
            bs.append(b)
        As = np.array(As)
        bs = np.array(bs)
        As = torch.from_numpy(As).to(torch.float64).to(self.device)
        bs = torch.from_numpy(bs).to(torch.float64).to(self.device)

        x = x.to(torch.float64).to(self.device)
        x = x @ self.projection_matrix.to(self.device)  # Project to 180 dimensions
        x = self.zq_x(x) 
        c = (torch.bmm(As.type_as(x), bs.type_as(x).unsqueeze(-1)).squeeze(-1) % self.q + x) % self.q
        As_flat = As.view(As.size(0), -1) 
        # Concatenate along dimension 1 (feature axis)
        result = torch.cat((c, As_flat), dim=1)
        result = result.to(torch.float32)
        return result

class IResNet34L2FE(IResNet):
    def __init__(self, sameR = True, pretrained=None, classify=False, num_classes=None, device=None):
        super().__init__(IBasicBlock, [3,4,6,3])
        # Parameters for L2FE embeddings
        self.sameR = sameR
        self.seed = SAMER_SEED
        self.pretrained = pretrained
        self.classify = classify
        self.num_classes = num_classes
        self.device = device
        # from parameters.json file
        self.indim = l2fe_params['m']
        self.outdim = l2fe_params['n']
        self.q = l2fe_params['q']
        self.scale = l2fe_params['scale']
        self.max_proj = l2fe_params['max_proj']
        self.min_proj = l2fe_params['min_proj']
        
        if self.pretrained:
            state_dict = torch.load(arcface_model_paths['iresnet34'], weights_only=True) # using weights converted from deepface keras implementation of arcface
            self.load_state_dict(state_dict)

        if self.classify and self.num_classes is not None:
            embed_dim =self.indim + self.outdim * self.indim  # 180 + 180*60
            self.logits = nn.Linear(embed_dim, self.num_classes)

        self.fe = L2FETransform(indim=self.indim, outdim=self.outdim, q=self.q, max_proj=self.max_proj, min_proj=self.min_proj, scale=self.scale, device=device)

        if device is not None:
            self.to(self.device)
        
    def forward(self, x, img_id=None):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.bn2(x)
        x = self.dropout(x)
        x = torch.permute(x, (0, 2, 3, 1)) # for consistency with keras flatten
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = self.features(x)
        
        with torch.no_grad():
            x = self.fe(x, img_id)
        if self.classify:
            x = self.logits(x)
        return x



class RTransform(nn.Module):
    """A layer that applies a batch of R matrices to a batch of input feature vectors."""
    def __init__(self, indim=512, outdim=128, device='cuda'):
        super().__init__()
        self.indim = indim
        self.outdim = outdim
        self.scale = torch.sqrt(torch.tensor(self.outdim))
        self.device = device

    def forward(self, x, img_id=None):
        """
        x: Tensor of shape (1, 512)  - Feature vectors
        R: Tensor of shape (1, 128, 512) - Transformation matrices
        Returns:
            Transformed tensor of shape (1, 128)
        """
        # print(img_id)
        x = x.to(torch.float32)
        if img_id is None:
            seeds = [get_seed(None) for i in range(x.shape[0])]
        else:
            seeds = [get_seed(img_id[i]) for i in range(img_id.shape[0])]
        Rs = []
        for i in range(len(seeds)):
            seed = seeds[i]
            np.random.seed(seed)
            R = np.random.randn(self.outdim, self.indim)
            Rs.append(R)
        Rs = np.array(Rs)
        # print(Rs[0,:5,:5])
        Rs = torch.from_numpy(Rs).to(torch.float32).to(self.device)
        v = torch.bmm(Rs.type_as(x), x.unsqueeze(-1)).squeeze(-1)
        v /= self.scale
        Rs_flat = Rs.view(Rs.size(0), -1) # shape: [bs, 128*512]
        vs_append_Rs = torch.cat((v, Rs_flat), dim=1) # [bs, 128 + 128*512]
        return vs_append_Rs
        # return v

class IResNet34MRP(IResNet):
    def __init__(self, sameR = True, pretrained=None, classify=False, num_classes=None, device=None):
        super().__init__(IBasicBlock, [3,4,6,3])
        # Parameters for MRP embeddings
        self.sameR = sameR
        self.indim = 512
        self.outdim = 128
        
        self.pretrained = pretrained
        self.classify = classify
        self.num_classes = num_classes
        self.device = device
        
        if self.pretrained:
            state_dict = torch.load(arcface_model_paths['iresnet34'], weights_only=True) # using weights converted from deepface keras implementation of arcface
            self.load_state_dict(state_dict)

        #* Modify classification layer for 128-dim embeddings, Rx || R
        if self.classify:
            embed_dim =self.outdim + self.outdim * self.indim  # 128 + 128*512
            self.logits = nn.Linear(embed_dim, self.num_classes)

        self.mrp = RTransform(indim=self.indim, outdim=self.outdim, device=device)

        if device is not None:
            self.to(self.device)
            
        
    def forward(self, x, img_id=None):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.bn2(x)
        x = self.dropout(x)
        x = torch.permute(x, (0, 2, 3, 1)) # for consistency with keras flatten
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = self.features(x)

        with torch.no_grad():
            x = self.mrp(x, img_id)
        if self.classify:
            x = self.logits(x) 
        return x