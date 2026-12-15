"""FOS-01. Fixed-prefix interventions on frozen Qwen3 MATH trajectories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from grading import last_boxed, grade_math

HERE = Path(__file__).resolve().parent
FROZEN = '10a388a2a651242f697731afd90950e204765e17d8b9b34d980c5f9d8cdd4821'
ERRORS = {'grader_timeout','grader_error','reference_parse_failure'}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def anchors():
    data = (HERE/'data/paired.jsonl').read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != FROZEN:
        raise ValueError('Frozen anchors changed')
    return [json.loads(line) for line in data.splitlines()]


def source_rows(root, items):
    records = {}
    for a in items:
        if a['id'] not in records:
            r = read(root/'rows'/a['row'])
            if (r.pop('record_hash') != a['source_hash'] or digest(r) != a['source_hash']
                    or r['id'] != a['id'] or r['split'] != 'fit' or not r['gold_answer']):
                raise ValueError('Source mismatch: '+a['row'])
            records[a['id']] = {k:r[k] for k in ['prompt_token_ids','generated_token_ids','gold_answer']}
        if records[a['id']]['generated_token_ids'][a['t']] != a['original_token']:
            raise ValueError('Anchor offset mismatch')
    return records


def point_id(a):
    return digest([a['id'], a['t']])


def prepare(args):
    items = [a for a in anchors() if args.phase != 'smoke' or a['smoke']]
    settings = read(args.source/'manifest.json')['settings']
    if settings['thinking'] is not False or settings['temperature'] != 0:
        raise ValueError('Expected non-thinking greedy source')
    rows = source_rows(args.source, items)
    model = args.model or settings['model']
    print(f"Verified {len(rows)} questions / {len(items)} anchors / {len(items)*12} continuations. Model {model}")
    return items, rows, model


def run(args):
    items, rows, model = prepare(args)
    if args.phase == 'check':
        return
    import torch
    import transformers
    import math_verify
    from importlib.metadata import version
    from decoder import Decoder
    cfg = dict(model=str(Path(model).resolve()), anchors=FROZEN, seed=args.seed, budget=args.budget,
               batch=args.batch, repeats=4, temperature=.7, top_p=.9, top_k=3,
               torch=str(torch.__version__), transformers=transformers.__version__,
               verifier=version('math-verify'), code=digest([(HERE/name).read_text(encoding='utf-8')
               for name in ('experiment.py','decoder.py','grading.py')]))
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    manifest = out/'manifest.json'
    if manifest.exists():
        if read(manifest) != cfg:
            raise ValueError('Settings changed. Choose a new RUN_ID.')
    elif any(out.glob('points/*.json')):
        raise ValueError('Found points without a manifest')
    save(manifest,cfg)
    (out/'points').mkdir(exist_ok=True)
    decoder = None
    for i,a in enumerate(items,1):
        path = out/'points'/(point_id(a)+'.json')
        r = rows[a['id']]
        if path.exists():
            obj = read(path)
            validate(obj,a,cfg)
            if not any(z['status'] in ERRORS for z in obj['trials']):
                continue
        else:
            if decoder is None:
                decoder = Decoder(cfg)
            obj = decoder.branch(a,r)
            obj.update(anchor=a,signature=digest(cfg))
        for z in obj['trials']:
            for attempt in range(2):
                ok,status = grade_math(last_boxed(z['answer']),r['gold_answer'])
                if status not in ERRORS:
                    break
            z.update(correct=bool(ok),status=status,parsed=last_boxed(z['answer']))
        validate(obj,a,cfg)
        save(path,obj)
        print(f"[{i}/{len(items)}] {a['id']} t={a['t']} match={obj['match']} "
              f"correct={sum(t['correct'] for t in obj['trials'])}/12")
    from analysis import analyze
    analyze(out, args.phase)


def validate(obj,a,cfg):
    expected={(j,i) for j in range(3) for i in range(4)}
    trials=obj['trials']
    if (obj['signature']!=digest(cfg) or obj['anchor']!=a or len(trials)!=12
            or {(z['rank'],z['rep']) for z in trials}!=expected):
        raise ValueError('Invalid cached result '+point_id(a))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase', choices=['check','smoke','full','analyze'])
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch',type=int,choices=[1,2,3,4,6,12],default=12)
    p.add_argument('--budget',type=int,default=2048)
    args=p.parse_args()
    if args.budget<1:
        p.error('budget must be positive')
    if args.phase=='analyze':
        from analysis import analyze
        analyze(args.output,'full')
    else:
        run(args)
