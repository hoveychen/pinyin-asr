"""qw.py SET K N: Qwen3-ASR-1.7B 识别 data/SET -> synth/qw_SET_K.jsonl (合成质检/理解率上限)"""
import paths
import sys,json,time,numpy as np,torch
from qwen_asr import Qwen3ASRModel
R=paths.R; s,K,N=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
D=sorted(map(json.loads,open(R+f'data/{s}.jsonl')),key=lambda d:d['n'])[K::N]; b=np.memmap(R+f'data/{s}.bin','<i2','r')
m=Qwen3ASRModel.from_pretrained(paths.QWEN,dtype=torch.bfloat16,device_map='cuda:0',max_inference_batch_size=64,max_new_tokens=128)
f=open(R+f'synth/qw_{s}_{K}.jsonl','w'); t=time.time()
for i in range(0,len(D),64):
    c=D[i:i+64]; r=m.transcribe(audio=[(np.array(b[d['off']:d['off']+d['n']]).astype('f4')/32768,16000) for d in c],language=['Chinese']*len(c))
    for d,x in zip(c,r): f.write(json.dumps(dict(id=d['id'],hz=x.text),ensure_ascii=False)+'\n')
print('DONE',len(D),'%.0fs'%(time.time()-t),torch.cuda.max_memory_allocated()>>20)
