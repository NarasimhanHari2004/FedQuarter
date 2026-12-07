"""Batched CPU image transforms for the separately identified follow-up study.

Keeps raw uint8 pixels. Fixed-work training draws full minibatches uniformly
with replacement; evaluation visits each supplied example exactly once.
Padded crops and flips have the torchvision distributions, but draw randomness
in a different order. Not bitwise-equivalent to the historical image pipeline.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader as TorchLoader, Subset

class ImageData:
    def __init__(self, source, mean, std, augment=False):
        raw = torch.as_tensor(np.asarray(source.data))
        self.data = raw.unsqueeze(1) if raw.ndim == 3 else raw.permute(0,3,1,2)
        self.targets = torch.as_tensor(np.asarray(source.targets),dtype=torch.long)
        self.mean = torch.tensor(mean,dtype=torch.float32).view(1,-1,1,1)
        self.std = torch.tensor(std,dtype=torch.float32).view(1,-1,1,1)
        self.augment = augment
    def __len__(self): return len(self.targets)
    def batch(self, indices):
        pixels=self.data[indices]
        if self.augment:
            n,c,h,w=pixels.shape
            padded=F.pad(pixels,(4,4,4,4))
            rows=torch.randint(0,9,(n,))[:,None]+torch.arange(h)[None,:]
            cols=torch.randint(0,9,(n,))[:,None]+torch.arange(w)[None,:]
            pixels=padded.permute(0,2,3,1)[torch.arange(n)[:,None,None],rows[:,:,None],cols[:,None,:]].permute(0,3,1,2).contiguous()
            flip=torch.rand(n)<.5
            pixels[flip]=pixels[flip].flip(-1)
        return pixels.to(torch.float32).div_(255).sub_(self.mean).div_(self.std),self.targets[indices]

class BatchedLoader:
    def __init__(self,dataset,batch_size,shuffle,generator,max_steps=0):
        if isinstance(dataset,Subset):
            self.dataset=dataset.dataset
            self.indices=torch.as_tensor(dataset.indices,dtype=torch.long)
        else:
            self.dataset=dataset
            self.indices=torch.arange(len(dataset))
        self.batch_size,self.shuffle,self.generator,self.max_steps=batch_size,shuffle,generator,max_steps
    def __len__(self):return self.max_steps or math.ceil(len(self.indices)/self.batch_size)
    def __iter__(self):
        n=len(self.indices)
        if self.max_steps:
            for _ in range(self.max_steps):
                pos=torch.randint(n,(self.batch_size,),generator=self.generator)
                yield self.dataset.batch(self.indices[pos])
        else:
            order=torch.randperm(n,generator=self.generator) if self.shuffle else torch.arange(n)
            for start in range(0,n,self.batch_size):
                yield self.dataset.batch(self.indices[order[start:start+self.batch_size]])

class RepeatedLoader:
    def __init__(self,loader,max_steps):self.loader,self.max_steps=loader,max_steps
    def __len__(self):return self.max_steps
    def __iter__(self):
        iterator=iter(self.loader)
        for _ in range(self.max_steps):
            try:batch=next(iterator)
            except StopIteration:
                iterator=iter(self.loader);batch=next(iterator)
            yield batch

def DataLoader(dataset,batch_size=1,shuffle=False,num_workers=0,generator=None,max_steps=0,**kwargs):
    base=dataset.dataset if isinstance(dataset,Subset) else dataset
    if isinstance(base,ImageData):return BatchedLoader(dataset,batch_size,shuffle,generator,max_steps)
    loader=TorchLoader(dataset,batch_size=batch_size,shuffle=shuffle,num_workers=num_workers,generator=generator,**kwargs)
    return RepeatedLoader(loader,max_steps) if max_steps else loader
