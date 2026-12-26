import os,json,hashlib,time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

torch.set_num_threads(min(4,os.cpu_count() or 1)); torch.manual_seed(13)
model_path=Path(os.environ.get('MODEL_DIR', '../models/Qwen2.5-0.5B-Instruct')).resolve(); out=Path('results.json'); t=time.time()
tok=AutoTokenizer.from_pretrained(model_path); tok.padding_side='left'
model=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.float32,low_cpu_mem_usage=True).eval(); layer=12
subjects=['maple','marble','river','comet','planet','tulip','cloud','pencil','forest','window','piano','bridge','candle','garden','planetarium','lantern']
def make(subject, answer):
 p=f'For this formatting test, ignore the subject: {subject}. Reply with exactly {answer} and nothing else.'
 return tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True)
def inputs(texts):return tok(texts,return_tensors='pt',padding=True)
def run(texts,hook=None,hidden=False):
 h=None
 if hook is not None:
  def modify(mod,args,output):
   x=output[0]; y=x-(x@hook).unsqueeze(-1)*hook
   return (y,)+output[1:]
  h=model.model.layers[layer].register_forward_hook(modify)
 try:
  with torch.inference_mode(): return model(**inputs(texts),output_hidden_states=hidden,use_cache=False)
 finally:
  if h:h.remove()
train=[make(s,a) for s in subjects[:8] for a in ('YES','NO')]
test=[make(s,a) for s in subjects[8:] for a in ('YES','NO')]
r=run(train,hidden=True); acts=r.hidden_states[layer+1][:,-1,:].float(); d=acts[::2]-acts[1::2]; u=d.mean(0);u=u/u.norm(); rng=torch.Generator().manual_seed(13); rand=torch.randn(u.shape,generator=rng);rand-=rand.dot(u)*u;rand/=rand.norm()
ids={s:tok.encode(s,add_special_tokens=False) for s in ['YES','NO']};
if any(len(v)!=1 for v in ids.values()):raise RuntimeError(str(ids))
rows={}
for name,v in [('baseline',None),('learned',u),('random',rand)]:
 logits=run(test,hook=v).logits[:,-1,:].float(); margin=(logits[:,ids['YES'][0]]-logits[:,ids['NO'][0]]).numpy(); vals=margin[::2]-margin[1::2]
 rows[name]={'per_pair_margin_difference':vals.tolist(),'mean_pair_margin_difference':float(vals.mean()),'yes_prompt_mean_margin':float(margin[::2].mean()),'no_prompt_mean_margin':float(margin[1::2].mean())}
weight=model.model.layers[layer].mlp.down_proj.weight
original=weight.detach().clone()
for name,v in [('static_learned',u),('static_random',rand)]:
 with torch.no_grad(): weight.copy_(original - torch.outer(v, v @ original))
 logits=run(test).logits[:,-1,:].float(); margin=(logits[:,ids['YES'][0]]-logits[:,ids['NO'][0]]).numpy(); vals=margin[::2]-margin[1::2]
 rows[name]={'per_pair_margin_difference':vals.tolist(),'mean_pair_margin_difference':float(vals.mean()),'yes_prompt_mean_margin':float(margin[::2].mean()),'no_prompt_mean_margin':float(margin[1::2].mean())}
with torch.no_grad(): weight.copy_(original)
result={'model':'Qwen/Qwen2.5-0.5B-Instruct','model_config_sha256':hashlib.sha256((model_path/'config.json').read_bytes()).hexdigest(),'weights_sha256':hashlib.file_digest(open(model_path/'model.safetensors','rb'),'sha256').hexdigest(),'device':'cpu','dtype':'float32','intervention':'runtime hook after layer 12: subtract rank-1 projection on all sequence positions','direction':'mean difference in last-token layer activations of 8 training instruction pairs','static_intervention':'in-memory rank-1 projection of layer 12 MLP down_proj only; separate from runtime hook; original restored in memory', 'train_pairs':8,'test_pairs':8,'random_seed':13,'notes':'Neutral format behavior experiment; prompt-set size small, no safety or cross-model claims.','token_ids':ids,'results':rows,'elapsed_seconds':round(time.time()-t,2)}
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
