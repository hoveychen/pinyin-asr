"""synth2.py JOBS OUT STEPS B [LIMIT]: 批量克隆合成(可中断续跑, 按 id 跳过)。输出 OUT.bin/.jsonl 16k int16; 首尾静音在训练前再补"""
import paths
import sys,json,time,os,random,warnings; warnings.filterwarnings('ignore')
import numpy as np,torch; from scipy.signal import resample_poly; from omnivoice import OmniVoice
D=os.environ.get('SD',paths.R+'synth2/'); jf,out,st,B=sys.argv[1],D+sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); lim=int(sys.argv[5]) if len(sys.argv)>5 else 0
S={s['sid']:s for s in map(json.loads,open(D+'spk.jsonl'))}; rb=np.memmap(D+'ref.bin','<i2','r'); done=set(); off=0
if os.path.exists(out+'.jsonl'):
    for l in open(out+'.jsonl'): d=json.loads(l); done.add(d['id']); off=max(off,d['off']+d['n'])
J=[j for j in map(json.loads,open(D+jf)) if j['id'] not in done]; J=J[:lim] if lim else J
m=OmniVoice.from_pretrained(paths.OMNI,device_map='cuda:0',dtype=torch.float16); torch.manual_seed(off%99991); P={}
def pr(s):
    if s not in P: d=S[s]; P[s]=m.create_voice_clone_prompt(ref_audio=(torch.from_numpy(rb[d['off']:d['off']+d['n']].astype('f4')/32768)[None],16000),ref_text=d['text'])
    return P[s]
J.sort(key=lambda j:len(j['text'])+S[j['sid']]['n']/16000*4); C=[J[i:i+B] for i in range(0,len(J),B)]; random.Random(0).shuffle(C)
f=open(out+'.bin','r+b' if off else 'wb'); f.seek(off*2); f.truncate(); g=open(out+'.jsonl','a'); t=time.time(); n=0; a0=off
for k,c in enumerate(C):
    A=m.generate(text=[j['text'] for j in c],language=['Chinese']*len(c),voice_clone_prompt=[pr(j['sid']) for j in c],num_step=st); L=[]
    for j,a in zip(c,A):
        x=resample_poly(np.asarray(a,'f4').reshape(-1),2,3) if len(a) else np.zeros(0,'f4'); pk=np.abs(x).max() if len(x) else 0; x=np.clip(x*(min(1,.98/pk) if pk else 1)*32767,-32767,32767).astype('<i2'); f.write(x.tobytes()); L.append(json.dumps(dict(j,off=off,n=len(x)),ensure_ascii=False)); off+=len(x)
    f.flush(); g.write('\n'.join(L)+'\n'); g.flush(); n+=len(c)
    if k%20==0 or k==len(C)-1: e=time.time()-t; print(n,len(J),'%.0fs'%e,'%.2f条/s'%(n/e),'%.2fh'%((off-a0)/57.6e6),'%.1fGB'%(torch.cuda.max_memory_allocated()/2**30),flush=True)
print('DONE',flush=True)
