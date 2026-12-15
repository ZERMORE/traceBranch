"""Question-paired estimates. Negative bias-corrected estimates are intentional."""
import csv
import numpy as np
from experiment import anchors, read, save, point_id, validate, ERRORS
def sensitivity(counts, n, weights=None):
    """Independent binomial counts per forced branch, equal trial budgets."""
    c = np.asarray(counts, float)
    if c.ndim != 1 or len(c)<2 or n<2 or int(n)!=n or not np.all((c>=0)&(c<=n)&(c==np.floor(c))):
        raise ValueError("invalid trial counts")
    w = np.ones_like(c) if weights is None else np.asarray(weights,float)
    if w.shape!=c.shape or not np.all(np.isfinite(w)&(w>=0)) or w.sum()<=0:
        raise ValueError("invalid branch weights")
    w = w/w.sum()
    q = c/n
    naive = w@((q-w@q)**2)
    bias = (w*(1-w))@(q*(1-q))/(n-1)
    return float(naive-bias), float(q[0]-w@q)

def analyze(out,phase):
    cfg=read(out/'manifest.json')
    points=[]
    paired={}
    for a in anchors():
        if phase=='smoke' and not a['smoke']:
            continue
        path=out/'points'/(point_id(a)+'.json')
        if not path.exists():
            raise RuntimeError('Incomplete run. Missing '+str(path))
        obj=read(path)
        validate(obj,a,cfg)
        trials=obj['trials']
        errors=sum(z['status'] in ERRORS for z in trials)
        counts=[sum(z['correct'] for z in trials if z['rank']==j) for j in range(3)]
        u,adv=sensitivity(counts,4)
        up,_=sensitivity(counts,4,obj['probs'])
        valid=not errors and obj['match'] and not obj['prefix_boxed']
        if valid:
            paired.setdefault(a['id'],{})[a['phase'],a['competition']]=u
        points.append(dict(**a,match=obj['match'],tie=obj['tie'],gap_error=abs(obj['gap']-a['logit_margin']),
            prefix_boxed=obj['prefix_boxed'],mass=sum(obj['probs']),p3=obj['probs'][2],
            forced_eos=sum(z['stop']=='forced_eos' for z in trials),
            budget=sum(z['stop']=='budget' for z in trials),unparsed=sum(z['parsed'] is None for z in trials),
            grader_errors=errors,valid=valid,**{f'q{j+1}':v/4 if not errors else None for j,v in enumerate(counts)},
            mu=sum(counts)/12 if not errors else None,U=u if not errors else None,
            A=adv if not errors and obj['match'] else None,U_prob=up if not errors else None))
    with (out/(phase+'_points.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(points[0]))
        w.writeheader()
        w.writerows(points)
    diffs=[np.mean([v[j,'high']-v[j,'low'] for j in (0,1)]) for v in paired.values() if len(v)==4]
    report=dict(points=len(points),paired_questions=len(diffs),trials=len(points)*12,
                mismatches=sum(not x['match'] for x in points),
                **{k:sum(x[k] for x in points) for k in ('tie','prefix_boxed','budget','forced_eos','unparsed','grader_errors')})
    if len(diffs)>=2:
        boot=np.random.default_rng(42).choice(diffs,(3000,len(diffs))).mean(1)
        report.update(delta_U=float(np.mean(diffs)),ci95=np.quantile(boot,[.025,.975]).tolist())
    save(out/(phase+'_summary.json'),report)
    print(report)
    if len(diffs)<2 or report['grader_errors']:
        raise RuntimeError('Check grader or insufficient matched questions. Inspect summary before proceeding.')
