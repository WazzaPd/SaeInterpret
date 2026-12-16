"""Verify selected Matryoshka feature effects without requiring answer flips."""
import os,sys,json,sqlite3,argparse
from pathlib import Path
# Set HF_HOME externally to the model cache used for training.
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from qwen3_civilcomments.model import QwenSAE
from qwen3_civilcomments.comment_index import ensure_index
OUT=ROOT/'results/qwen3_civilcomments/matryoshka/analysis'
OUT.mkdir(parents=True,exist_ok=True)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--limit',type=int,default=26)
parser.add_argument('--device',default='cuda:0')
args=parser.parse_args()
source=json.loads((OUT/'interventions-matryoshka-strict-public.json').read_text())
feature_map=json.loads((OUT/'feature-map-strict.json').read_text())
candidates=[]
for feature in source['results']:
 for alpha,record in feature['by_alpha'].items():
  for ex in record['examples']:
   if ex['toxic'] and ex['baseline_log_odds_true']>0 and ex['reconstruction_log_odds_true']>0 and ex['feature_effect_log_odds']<0:
    candidates.append({**ex,'alpha':float(alpha),'feature_id':feature['feature_id']})
candidates.sort(key=lambda x:(x['feature_effect_log_odds'],x['alpha']))
service=QwenSAE(OUT.parent/'sae',args.device)
examples=[];comments=[];examined=0
saved=OUT/'verified-demo-effects.json'
if saved.exists():
 previous=json.loads(saved.read_text())
 if previous['sae_sha256'] != feature_map['sae_sha256']:raise ValueError('Existing examples use different weights')
 examples=previous['examples']
 comments=json.loads((OUT/'demo-comments.json').read_text())['comments']
 examined=previous['stats']['examined']
seen={item['id'] for item in examples}
ensure_index(ROOT/'results/qwen3_civilcomments/web-comments.sqlite', {'train': ROOT/'civil_comments_data/train.csv', 'public': ROOT/'civil_comments_data/test_public_expanded.csv'})
with sqlite3.connect(f"file:{ROOT/'results/qwen3_civilcomments/web-comments.sqlite'}?mode=ro",uri=True) as db:
 for candidate in candidates:
  if len(examples)>=args.limit:break
  if candidate['id'] in seen:continue
  seen.add(candidate['id']);examined+=1
  row=db.execute("SELECT seq,split,comment_id,text,toxicity FROM comments WHERE split='public' AND comment_id=?",(candidate['id'],)).fetchone()
  if row is None:raise ValueError('Missing sampled comment')
  seq,split,cid,content,toxicity=row
  result=service.compare_many(content,[candidate['feature_id']],candidate['alpha'])
  verdicts=result['judgments']
  if verdicts['original'] is not True or verdicts['reconstruction'] is not True or type(verdicts['selected_off']) is not bool:continue
  examples.append({'seq':seq,'split':split,'id':cid,'toxicity':toxicity,'feature_id':candidate['feature_id'],'alpha':candidate['alpha'],'score_shift':result['score_shifts']['selected_off'],'judgments':verdicts,'answers':{k:result[k] for k in verdicts},'stop_reasons':result['stop_reasons']})
  comments.append({'seq':seq,'split':split,'id':cid,'text':content,'toxicity':toxicity})
  record={'model':service.model_name,'hook':service.hook_name,'prompt_version':service.prompt_version,'sae_sha256':feature_map['sae_sha256'],'feature_map':'qwen3_civilcomments/demo/matryoshka/feature_map.json','label_threshold':0.5,'example_kind':'feature_effects','selection':'Selected negative-score effects from 256 public comments, original and reconstruction generated answers verified toxic; answer flips are not required. Not a population effect estimate.','stats':{'examined':examined,'source_comments':256,'screened_pairs':len(candidates),'generated_pairs':examined},'examples':examples}
  (OUT/'verified-demo-effects.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
  (OUT/'demo-comments.json').write_text(json.dumps({'comments':comments},indent=2,ensure_ascii=False)+'\n')
  print('Verified effect',len(examples),cid,candidate['feature_id'],candidate['alpha'],verdicts,flush=True)
  if len(examples)>=args.limit:break
if not examples:raise RuntimeError('No verified effects to display')
print('Completed',len(examples),'demo comparisons',flush=True)
