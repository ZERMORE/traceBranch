from types import SimpleNamespace
import torch
import numpy as np
import experiment as exp
from decoder import Decoder,sample
from analysis import sensitivity,analyze
from grading import last_boxed


def test_estimator():
    assert len(exp.anchors())==400
    assert last_boxed(r'\boxed{\frac{3}{5}}')==r'\frac{3}{5}'
    assert sensitivity([2,2,2],4)[0]<0
    assert np.allclose(sensitivity([4,0,0],4),[2/9,2/3])
    c=np.random.default_rng(3).binomial(4,.5,(3000,3))
    assert abs(np.mean([sensitivity(v,4)[0] for v in c]))<.005


def test_sampler():
    l=torch.tensor([[.7,.2,.1]]).log().repeat(2,1)
    assert sample(l,torch.tensor([[.1],[.99]]),1,.85).tolist()==[[0],[1]]


def test_pilot(tmp_path,monkeypatch):
    d=Decoder.__new__(Decoder)
    d.cfg=dict(budget=2,batch=4,temperature=.7,top_p=.9,seed=42)
    d.device='cpu'
    d.model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=32))
    d.tokenizer=SimpleNamespace(decode=lambda ids,**kw: str(ids),convert_ids_to_tokens=lambda ids:list(map(str,ids)))
    d.stop={2}
    def step(x,cache=None):
        if x.shape[1]==2:
            assert x.tolist()==[[7,8]]
            return torch.tensor([[6.,5.,4.]]),None
        return torch.tensor([[0.,0.,20.]]).repeat(len(x),1),None
    d.step=step
    items=[dict(id=str(i),phase=j,competition=k,smoke=True,t=1+j*2+int(k=='low'),original_token=0,logit_margin=1)
           for i in range(2) for j in range(2) for k in ('high','low')]
    monkeypatch.setattr('analysis.anchors',lambda:items)
    (tmp_path/'points').mkdir()
    exp.save(tmp_path/'manifest.json',d.cfg)
    for a in items:
        obj=d.branch(dict(a,t=1),dict(prompt_token_ids=[7],generated_token_ids=[8,0,12]))
        assert obj['trials'][0]['answer']=='[8, 0, 2]'
        assert obj['trials'][-1]['stop']=='forced_eos'
        assert len({z['seed'] for z in obj['trials']})==12
        for z in obj['trials']:
            z.update(status='exact',correct=z['rank']==0,parsed='1')
        obj.update(anchor=a,signature=exp.digest(d.cfg))
        exp.save(tmp_path/'points'/(exp.point_id(a)+'.json'),obj)
    analyze(tmp_path,'smoke')
    assert exp.read(tmp_path/'smoke_summary.json')['delta_U']==0
