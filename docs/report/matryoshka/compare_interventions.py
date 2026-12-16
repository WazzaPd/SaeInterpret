"""Matched exploratory feature-ablation comparison on 256 public comments."""
import os,sys,json
from pathlib import Path
# Set HF_HOME externally to the model cache used for training.
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
import torch
from sae_lens import SAE
from qwen3_civilcomments.model import QwenSAE
from qwen3_civilcomments.interventions import evaluate
from qwen3_civilcomments.feature_map import compact_feature_map
from qwen3_civilcomments.download_demo_sae import sha256
from sae_interpret.civilcomments_eval import sample_labeled_comments
from sae_interpret.civilcomments_interventions import selected_features
OUT=ROOT/'results/qwen3_civilcomments/matryoshka/analysis'
OUT.mkdir(parents=True,exist_ok=True)
comments=sample_labeled_comments(ROOT/'civil_comments_data/test_public_expanded.csv',128,42,0.5)
service=QwenSAE(OUT.parent/'sae','cuda:0')
# Keep the exploratory 10% map and the selected 90% map separate.
for tau, filename in [(0.1, 'feature-map-fine.json'), (0.9, 'feature-map-strict.json')]:
 raw=json.loads((OUT/f'all-labels-tau-{tau:g}.json').read_text())
 raw['sae_sha256']=sha256(OUT.parent/'sae/sae_weights.safetensors')
 (OUT/filename).write_text(json.dumps(compact_feature_map(raw),indent=2)+'\n')
for name,path,map_path in [
 ('matryoshka',OUT.parent/'sae',OUT/'feature-map-fine.json'),
 ('matryoshka-strict',OUT.parent/'sae',OUT/'feature-map-strict.json'),
 ('standard',ROOT/'results/qwen3_civilcomments/sae',ROOT/'qwen3_civilcomments/feature_map.json'),
]:
 service.sae=SAE.load_from_disk(str(path),device='cuda:0').eval()
 service.sae_dtype=next(service.sae.parameters()).dtype
 manifest=json.loads(map_path.read_text())
 features=selected_features(manifest,None,False)
 print('INTERVENTIONS',name,len(features),'features',flush=True)
 result=evaluate(service,comments,features,(0.5,1.),8)
 result.update({'sae':str(path),'manifest':str(map_path),'seed':42,'per_class':128,'top_k':8,'sampling':'same balanced public reservoir; top activation examples per feature','comment_ids':[c.id for c in comments]})
 (OUT/f'interventions-{name}-public.json').write_text(json.dumps(result,indent=2)+'\n')
 print('Saved',name,flush=True)
