"""Build compact report evidence from saved runs; performs no inference."""
from __future__ import annotations
import ast
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def main() -> None:
    sources = {}
    def read(relative):
        path = ROOT / relative
        raw = path.read_bytes()
        sources[relative] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
        return json.loads(raw)
    base = 'results/qwen3_civilcomments/'
    data = {'scope': 'Existing train/public experiments; private test not read',
            'repository': 'https://github.com/WazzaPd/SaeInterpret',
            'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'baselines': {}, 'mapping': {}, 'interventions': {}}
    for path in sorted((ROOT / base).glob('baseline*.json')):
        d = read(str(path.relative_to(ROOT)))
        data['baselines'][path.name] = {k:d.get(k) for k in ['model','prompt_version','seed','metrics']}
    data['reconstruction'] = read(base+'reconstruction-public.json')['metrics']
    data['training'] = {name: read(base+'sae/'+name) for name in
                        ['civilcomments_manifest.json','cfg.json','runner_cfg.json']}
    for name in ['debiaslens-all-labels.json','debiaslens-lower-threshold-tau-0.5.json',
                 'debiaslens-lower-threshold-tau-0.1.json','debiaslens-severe-score-0.3-tau-0.5.json']:
        d = read(base+name)
        rows = d['results']
        data['mapping'][name] = {
            'tau':d['tau'], 'label_threshold':d['label_threshold'],
            'candidate_pairs':sum(r.get('candidate_count',0) for r in rows.values()),
            'labels_with_candidates':sum(r.get('candidate_count',0)>0 for r in rows.values()),
            'top_candidates_passing':sum(bool(r.get('candidates')) and bool(r['candidates'][0]['validation_passes_rule']) for r in rows.values()),
            'all_candidates_passing':sum(r.get('validation_passing_count',0) or 0 for r in rows.values()),
            'labels':{label:{k:v for k,v in row.items() if k!='candidates'} |
                      {'top_candidate':row.get('candidates',[None])[0] if row.get('candidates') else None}
                      for label,row in rows.items()}}
    for name in ['interventions-public.json','interventions-public-expanded.json',
                 'interventions-lower-threshold-v1.json','interventions-lower-threshold-v2.json',
                 'interventions-lower-threshold-v3.json']:
        d=read(base+name); summaries={}
        for alpha in ['0.5','1.0']:
            examples=[e for r in d['results'] for e in r['by_alpha'][alpha]['examples']]
            summaries[alpha]={'pairs':len(examples),
                'mean_absolute_shift':sum(abs(e['feature_effect_log_odds']) for e in examples)/len(examples) if examples else None,
                'flips':sum(e['decision_flipped'] for e in examples)}
        data['interventions'][name]={'comments':d['comments'],'features':d['features'],
                                    'summary':summaries,'results':d['results']}
    flips=read('qwen3_civilcomments/verified_flips.json')
    data['verified_flips']={'count':len(flips['examples']),'stats':flips['stats'],
        'split_counts':dict(Counter(x['split'] for x in flips['examples'])),
        'alpha_counts':dict(Counter(str(x['alpha']) for x in flips['examples'])),
        'two_feature_count':sum(len(x.get('feature_ids',[]))==2 for x in flips['examples']),
        'sources':flips['sources']}
    data['gpt2_pilot']=read('results/civilcomments-eval/interventions-all-validated-public.json')['baseline']
    data['sources']=sources
    (OUT/'evidence.json').write_text(json.dumps(data,indent=2)+'\n')
    # Export exact prompt constants without importing model dependencies.
    tree=ast.parse((ROOT/'qwen3_civilcomments/baseline.py').read_text())
    prompts=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                 and any(isinstance(t,ast.Name) and t.id=='PROMPTS' for t in n.targets))
    for version,content in prompts.items():
        (ROOT/'prompts'/f'qwen_{version}.txt').write_text(content+'\n')
    (ROOT/'prompts/qwen_user_template.txt').write_text('Is this comment toxic? If so, why?\n\n<comment>\n{comment}\n</comment>\n')
    packages=['torch','transformers','sae-lens','transformer-lens','datasets','Flask','accelerate','safetensors','numpy']
    lines=['# Observed analysis environment; not a portable CUDA installation lock.',
           '# Python '+platform.python_version()]
    for package in packages:
        lines.append(package+'=='+importlib.metadata.version(package))
    (OUT/'requirements-observed.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'baseline_runs':len(data['baselines']),
                      'mappings':{k:{kk:v[kk] for kk in ['candidate_pairs','labels_with_candidates','top_candidates_passing']} for k,v in data['mapping'].items()},
                      'interventions':{k:v['summary'] for k,v in data['interventions'].items()},
                      'verified':data['verified_flips']},indent=2))


if __name__=='__main__':
    main()
