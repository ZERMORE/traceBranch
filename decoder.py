import torch
from experiment import digest
from grading import last_boxed


def sample(logits,u,temp,p):
    # Inverse CDF over the smallest descending prefix with mass >= p.
    v,idx=(logits.float()/temp).sort(dim=-1,descending=True)
    cdf=v.softmax(-1).cumsum(-1)
    cut=(cdf<p).sum(-1,keepdim=True).clamp_max(idx.size(-1)-1)
    pick=(cdf<=u*cdf.gather(1,cut)).sum(-1,keepdim=True)
    return idx.gather(1,torch.minimum(pick,cut))


class Decoder:
    def __init__(self,cfg):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Qwen3 pilot needs a BF16 CUDA device')
        self.cfg=cfg
        self.device='cuda'
        self.tokenizer=AutoTokenizer.from_pretrained(cfg['model'],local_files_only=True)
        self.model=AutoModelForCausalLM.from_pretrained(cfg['model'],local_files_only=True,
            torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
        if self.model.config.model_type!='qwen3':
            raise ValueError('Expected Qwen3')
        eos=self.model.generation_config.eos_token_id
        self.stop=set(eos if isinstance(eos,list) else [eos])
        self.stop.add(self.tokenizer.eos_token_id)
        self.stop.discard(None)
        print(torch.cuda.get_device_name(), 'EOS:', sorted(self.stop))

    def step(self,x,cache=None):
        out=self.model.model(input_ids=x,past_key_values=cache,use_cache=True,return_dict=True)
        return self.model.get_output_embeddings()(out.last_hidden_state[:,-1,:]).float(),out.past_key_values

    @torch.inference_mode()
    def branch(self,a,row):
        c=self.cfg
        prefix=row['generated_token_ids'][:a['t']]
        context=row['prompt_token_ids']+prefix
        if len(context)+1+c['budget']>self.model.config.max_position_embeddings:
            raise ValueError('Requested continuation exceeds model context')
        ctx=torch.tensor([context],device=self.device)
        logits,cache=self.step(ctx)
        del cache
        vals,ix=logits[0].topk(3)
        ids=ix.tolist()
        probs=logits[0].softmax(0)[ix].tolist()
        gap=float(vals[0]-vals[1])
        def decode(seq):
            return self.tokenizer.decode(seq,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        trials=[]
        for rank,token in enumerate(ids):
            for rep in range(4):
                seed=int(digest([c['seed'],a['id'],a['t'],token,rep])[:15],16)
                trials.append(dict(rank=rank,rep=rep,seed=seed,token=token,ids=[]))
        pending=[z for z in trials if z['token'] not in self.stop]
        for start in range(0,len(pending),c['batch']):
            group=pending[start:start+c['batch']]
            # Independent random streams even when one branch terminates early.
            u=torch.stack([torch.rand(c['budget'],generator=torch.Generator().manual_seed(z['seed']))
                           for z in group],1).to(self.device)
            forced=torch.tensor([[z['token']] for z in group],device=self.device)
            x=torch.cat([ctx.expand(len(group),-1),forced],dim=1)
            cache=None
            done=set()
            for step in range(c['budget']):
                logits,cache=self.step(x,cache)
                x=sample(logits,u[step,:,None],c['temperature'],c['top_p'])
                for i,v in enumerate(x[:,0].tolist()):
                    if i not in done:
                        group[i]['ids'].append(v)
                        if v in self.stop:
                            done.add(i)
                if len(done)==len(group):
                    break
            del cache
        for z in trials:
            seq=[z['token']]+z.pop('ids')
            z.update(answer=decode(prefix+seq),new_tokens=len(seq)-1,
                     stop='forced_eos' if len(seq)==1 else 'eos' if seq[-1] in self.stop else 'budget')
        return dict(tokens=ids,pieces=self.tokenizer.convert_ids_to_tokens(ids),probs=probs,
                    match=ids[0]==a['original_token'],tie=gap==0,gap=gap,
                    prefix_boxed=last_boxed(decode(prefix)) is not None,trials=trials)
