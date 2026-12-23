"""synth.py K N: 第 K/N 份 jobs 用 OmniVoice 克隆合成 -> out/K.npz 式的 bin+jsonl(16k int16)"""
import paths
import sys,json,time,os,warnings; warnings.filterwarnings('ignore')
import numpy as np,torch,soundfile as sf
from scipy.signal import resample_poly
from omnivoice import OmniVoice
K,N=map(int,sys.argv[1:3]); lim=int(sys.argv[3]) if len(sys.argv)>3 else None
D=os.environ.get('SD',paths.R+'synth/'); os.makedirs(D+'out',exist_ok=True)
J=[json.loads(l) for l in open(D+'jobs.jsonl')]; S={s['sid']:s for s in json.load(open(D+'spk.json'))}
sids=sorted(S)[K::N]; J=[j for j in J if j['sid'] in set(sids)]
if lim: J=J[:lim]
m=OmniVoice.from_pretrained(paths.OMNI,device_map='cuda:0',dtype=torch.float16); torch.manual_seed(K)
def load(p): x,sr=sf.read(p,dtype='float32'); return torch.from_numpy(x)[None],sr
P={s:m.create_voice_clone_prompt(ref_audio=load(D+f'ref/{s}.wav'),ref_text=S[s]['text']) for s in {j['sid'] for j in J}}
J.sort(key=lambda j:len(j['syl'])); f=open(D+f'out/{K}.bin','wb'); g=open(D+f'out/{K}.jsonl','w'); off=0; t=time.time(); B=24
for i in range(0,len(J),B):
    c=J[i:i+B]; A=m.generate(text=[j['text'] for j in c],language=['Chinese']*len(c),voice_clone_prompt=[P[j['sid']] for j in c],num_step=32)
    for j,a in zip(c,A):
        x=resample_poly(np.asarray(a,'f4').reshape(-1),2,3); pk=np.abs(x).max() if len(x) else 0; x=np.clip(x*(min(1,.98/pk) if pk else 1)*32767,-32767,32767).astype('<i2'); f.write(x.tobytes()); g.write(json.dumps(dict(j,off=off,n=len(x),split='test',spk=j['sid']),ensure_ascii=False)+'\n'); off+=len(x)
    if i//B%10==0: print(i+len(c),len(J),'%.0fs'%(time.time()-t),'%.1fh'%(off/57.6e6),'%.1fGB'%(torch.cuda.max_memory_allocated()/2**30),flush=True)
print('DONE',flush=True)
