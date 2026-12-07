"""Independent image-transform and sampler checks; no performance results."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torchvision import transforms as T
from torchvision.transforms import functional as TF
from PIL import Image
from torch.utils.data import Subset
from tensor_batches import ImageData,DataLoader

torch.set_num_threads(1)
raw=np.random.default_rng(37).integers(0,256,(23,32,32,3),dtype=np.uint8)
source=SimpleNamespace(data=raw,targets=np.arange(23))
mean=(.49,.48,.45);std=(.2,.19,.2)
evaluation=ImageData(source,mean,std)
x,y=evaluation.batch(torch.arange(23))
expected=torch.stack([T.Normalize(mean,std)(TF.to_tensor(Image.fromarray(a))) for a in raw])
assert torch.equal(x,expected)
train=ImageData(source,mean,std,True)
torch.manual_seed(73)
actual,_=train.batch(torch.arange(23))
torch.manual_seed(73)
top=torch.randint(0,9,(23,));left=torch.randint(0,9,(23,));flip=torch.rand(23)<.5
reference=[]
for i,a in enumerate(raw):
    im=TF.crop(TF.pad(Image.fromarray(a),4),int(top[i]),int(left[i]),32,32)
    if flip[i]:im=TF.hflip(im)
    reference.append(T.Normalize(mean,std)(TF.to_tensor(im)))
assert torch.equal(actual,torch.stack(reference))
loader=DataLoader(Subset(evaluation,[2,4,6]),batch_size=128,shuffle=True,
                  max_steps=32,generator=torch.Generator().manual_seed(12))
batches=list(loader)
assert len(batches)==32 and all(len(y)==128 and set(y.tolist())<={2,4,6} for x,y in batches)
eval_y=torch.cat([y for x,y in DataLoader(Subset(evaluation,[2,4,6]),batch_size=2)])
assert eval_y.tolist()==[2,4,6]
record={'status':'passed','checks':['Exact evaluation pixels vs torchvision',
 'Exact crop/flip/normalization vs independent PIL implementation given identical draws',
 'Fixed 32 full minibatches use only assigned client indices',
 'Evaluation visits every example exactly once'],'benchmark_runs':0}
(Path(__file__).resolve().parents[1]/'strengthened_build/batch_checks.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
