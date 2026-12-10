"""Reproduce three exploratory wording checks; never reads the private split."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sqlite3
from qwen3_civilcomments.model import QwenSAE


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sae', type=Path, required=True)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    specifications = [
        ('lexical_insult', '7016653', 'losers', 'people responsible', 7953, 1.0),
        ('identity_mention', '7057930', 'black', 'Canadian', 7125, 1.0),
        ('legal_context', '7080900', 'LOCK HIM UP!',
         'If a court finds him guilty after a fair trial, impose the lawful prison sentence.', 7953, 0.5),
    ]
    with sqlite3.connect(f'file:{args.index.resolve()}?mode=ro', uri=True) as con:
        cases = []
        for hypothesis, comment_id, old, new, feature, alpha in specifications:
            row = con.execute('SELECT text, toxicity FROM comments WHERE split = ? AND comment_id = ?',
                              ('public', comment_id)).fetchone()
            if row is None or old not in row[0]:
                raise ValueError(f'Missing source or replacement text: {comment_id}')
            cases.append((hypothesis, comment_id, row[0], row[0].replace(old, new), row[1], feature, alpha))
    service = QwenSAE(args.sae, args.device)
    records = []
    for hypothesis, comment_id, original, changed, label, feature, alpha in cases:
        pair = {'hypothesis': hypothesis, 'source_id': comment_id,
                'source_split': 'public', 'original_dataset_toxicity': label,
                'feature_id': feature, 'alpha': alpha, 'variants': []}
        for name, comment in [('original', original), ('wording_edit', changed)]:
            activation = service.analyze(comment, feature)
            result = service.compare_many(comment, [feature], alpha)
            pair['variants'].append({'variant': name, 'comment': comment,
                                     'peak_activation': activation['max_activation'],
                                     'firing_tokens': activation['firing_tokens'],
                                     'comparison': result})
            print(hypothesis, name, 'peak', activation['max_activation'], flush=True)
        records.append(pair)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            'purpose': 'Post-hoc illustrative wording checks, not a held-out evaluation',
            'model': service.model_name, 'prompt_version': service.prompt_version,
            'hook': service.hook_name, 'private_split_used': False,
            'modified_text_labels': 'No dataset or human label assigned to edited text',
            'records': records}, indent=2) + '\n')


if __name__ == '__main__':
    main()
