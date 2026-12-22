#!/usr/bin/env python3
"""Create a face-parsing candidate for visual review. Never an acceptance decision."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageFilter
from facexlib.parsing.bisenet import BiSeNet

EXPECTED='468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567'
p=argparse.ArgumentParser()
p.add_argument('--image',type=Path,required=True)
p.add_argument('--weights',type=Path,required=True)
p.add_argument('--crop',type=int,nargs=4,required=True,metavar=('LEFT','TOP','RIGHT','BOTTOM'))
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if hashlib.sha256(a.weights.read_bytes()).hexdigest()!=EXPECTED: raise SystemExit('unexpected weight SHA-256')
x=Image.open(a.image).convert('RGB'); left,top,right,bottom=a.crop
if not (0<=left<right<=x.width and 0<=top<bottom<=x.height):raise SystemExit('crop outside image')
crop=x.crop(a.crop).resize((512,512),Image.Resampling.BILINEAR)
arr=np.asarray(crop,dtype=np.float32)/255.
arr=(arr-np.array([.485,.456,.406],dtype=np.float32))/np.array([.229,.224,.225],dtype=np.float32)
t=torch.from_numpy(arr.transpose(2,0,1)).unsqueeze(0)
torch.set_num_threads(4)
model=BiSeNet(num_class=19);model.load_state_dict(torch.load(a.weights,map_location='cpu',weights_only=True));model.eval()
with torch.inference_mode(): labels=model(t)[0].argmax(1)[0].numpy().astype('uint8')
# Skin and facial features, excluding hair, background, ears, jewellery and neck.
face=np.isin(labels,[1,2,3,4,5,10,11,12,13]).astype('uint8')*255
m=Image.fromarray(face).resize((right-left,bottom-top),Image.Resampling.NEAREST)
m=m.filter(ImageFilter.GaussianBlur(max(1,round(min(right-left,bottom-top)*.01))))
full=Image.new('L',x.size);full.paste(m,(left,top));a.output.parent.mkdir(parents=True,exist_ok=True);full.save(a.output)
meta={'model':'facexlib BiSeNet 0.3.0','weights_sha256':EXPECTED,'crop':a.crop,'labels':[1,2,3,4,5,10,11,12,13],'review':'required','note':'CelebAMask-HQ training data has research-use limitations; confirm rights before production use.'}
a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps({'labels':np.unique(labels,return_counts=True)[0].tolist(),'bbox':full.getbbox()}))
