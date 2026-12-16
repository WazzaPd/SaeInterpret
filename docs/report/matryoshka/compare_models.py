"""Compare completed SAEs on identical public comments; never read private data."""
import os
# Set HF_HOME externally to the model cache used for training.
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import sys,json,hashlib
from pathlib import Path
import torch
from sae_lens import SAE
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from qwen3_civilcomments.model import QwenSAE,prompt_tokens
from qwen3_civilcomments.eval import reconstruction_sweep
from sae_interpret.civilcomments_eval import sample_labeled_comments
OUT=ROOT/'results/qwen3_civilcomments/matryoshka/analysis'
OUT.mkdir(parents=True,exist_ok=True)
PATHS={'standard':ROOT/'results/qwen3_civilcomments/sae', 'matryoshka':OUT.parent/'sae'}
CSV=ROOT/'civil_comments_data/test_public_expanded.csv'

def save(name,data):
 (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')

class PrefixSAE(torch.nn.Module):
 def __init__(self,full,width):
  super().__init__();self.full=full;self.width=width;self.cfg=full.cfg
 def encode(self,x):
  z=self.full.encode(x);z[...,self.width:]=0;return z
 def decode(self,z):return self.full.decode(z)

with torch.inference_mode():
 service=QwenSAE(PATHS['matryoshka'],'cuda:0')
 full=service.sae
 small=sample_labeled_comments(CSV,32,42,0.5)
 prefixes={'source_csv':str(CSV),'per_class':32,'seed':42,'comment_ids':[x.id for x in small], 'method':'Full JumpReLU encode, then zero indices >= prefix width before decoding','widths':{}}
 for width in [2048,4096,8192,16384]:
  service.sae=PrefixSAE(full,width)
  print('PREFIX',width,flush=True)
  prefixes['widths'][str(width)]=reconstruction_sweep(service,small,(0.,0.25,0.5,0.75,1.))
  save('prefix-reconstruction-public.json',prefixes)
  print(json.dumps(prefixes['widths'][str(width)]['all']),flush=True)
 del full
 comments=sample_labeled_comments(CSV,128,42,0.5)
 result={'source_csv':str(CSV),'per_class':128,'seed':42,'comment_ids':[x.id for x in comments],'models':{}}
 for name,path in PATHS.items():
  print('COMPARISON',name,flush=True)
  service.sae=SAE.load_from_disk(str(path),device='cuda:0').eval()
  service.sae_dtype=next(service.sae.parameters()).dtype
  sha=hashlib.sha256((path/'sae_weights.safetensors').read_bytes()).hexdigest()
  result['models'][name]={'sae':str(path),'sha256':sha,'cfg':json.loads((path/'cfg.json').read_text()),'metrics':reconstruction_sweep(service,comments,(0.,0.25,0.5,0.75,1.))}
  save('comparison-public.json',result)
  print(json.dumps(result['models'][name]['metrics']['all']),flush=True)
 # Independent small sample for generated answer preservation, not feature selection.
 comments=sample_labeled_comments(CSV,16,43,0.5)
 generations={'source_csv':str(CSV),'per_class':16,'seed':43,'rows':[],'controls':{}}
 for c in comments:
  ids,mask,_,_=prompt_tokens(service.tokenizer,c.text,service.prompt_version)
  generations['rows'].append({'id':c.id,'text':c.text,'toxicity':c.toxicity,'toxic':c.toxic,'original':service.generate(ids,mask)})
 save('generated-controls-public.json',generations)
 for name,path in PATHS.items():
  service.sae=SAE.load_from_disk(str(path),device='cuda:0').eval()
  service.sae_dtype=next(service.sae.parameters()).dtype
  for alpha in [0.5,1.0]:
   key=f'{name}_{alpha}'
   generations['controls'][key]=[]
   for i,c in enumerate(comments):
    ids,mask,_,_=prompt_tokens(service.tokenizer,c.text,service.prompt_version)
    generations['controls'][key].append({'id':c.id,**service.generate(ids,mask,alpha)})
    if (i+1)%8==0:print('GENERATE',key,i+1,'/',len(comments),flush=True)
   save('generated-controls-public.json',generations)
 print('Completed reconstruction and generated-answer comparisons',flush=True)
