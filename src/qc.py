"""qc.py FILE [K N]: Qwen3-ASR 识别 synth2/FILE.{bin,jsonl} -> synth2/FILE.qw_K.jsonl; 首尾补 0.3s"""
import paths
import sys,json,time,numpy as np,torch
from qwen_asr import Qwen3ASRModel
import os; D=os.environ.get('SD',paths.R+'synth2/'); s=sys.argv[1]; K,N=map(int,sys.argv[2:4]) if len(sys.argv)>3 else (0,1)
X=sorted((d for d in map(json.loads,open(D+s+'.jsonl')) if d['n']>0),key=lambda d:d['n'])[K::N]; b=np.memmap(D+s+'.bin','<i2','r'); z=np.zeros(4800,'f4')
m=Qwen3ASRModel.from_pretrained(paths.QWEN,dtype=torch.bfloat16,device_map='cuda:0',max_inference_batch_size=128,max_new_tokens=64); f=open(D+f'{s}.qw_{K}.jsonl','w'); t=time.time()
for i in range(0,len(X),128):
    c=X[i:i+128]; r=m.transcribe(audio=[(np.concatenate([z,b[d['off']:d['off']+d['n']].astype('f4')/32768,z]),16000) for d in c],language=['Chinese']*len(c))
    for d,x in zip(c,r): f.write(json.dumps(dict(id=d['id'],hz=x.text),ensure_ascii=False)+'\n')
print('DONE',s,len(X),'%.0fs'%(time.time()-t))
