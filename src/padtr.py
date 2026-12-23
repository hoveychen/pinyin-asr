"""padtr.py: synth2/tr.{bin,jsonl} (按 keep.json 筛过) -> data/syntr.*; 首尾随机补 0.1-0.6s 静音 + 随机底噪; synth3/en -> data/en2(测试, 首尾 0.3s)"""
import paths
import json,numpy as np,sys,os
R=paths.R; g=np.random.default_rng(5)
def run(src,dst,keep,sp):
    b=np.memmap(R+src+'.bin','<i2','r'); f=open(R+f'data/{dst}.bin','wb'); j=open(R+f'data/{dst}.jsonl','w'); o=k=0
    for d in map(json.loads,open(R+src+'.jsonl')):
        if d['n']==0 or keep is not None and d['id'] not in keep: continue
        a,c=(4800,4800) if sp=='test' else g.integers(1600,9601,2); x=np.concatenate([np.zeros(a),b[d['off']:d['off']+d['n']],np.zeros(c)]); x=np.clip(x+g.normal(0,26 if sp=='test' else 10**g.uniform(0,2),len(x)),-32767,32767).astype('<i2'); f.write(x.tobytes())
        d.update(off=o,n=len(x),split=sp,spk=d['sid']); d.setdefault('syl',['a']); o+=len(x); k+=1; j.write(json.dumps(d,ensure_ascii=False)+'\n')
    print(dst,k,'%.1fh'%(o/57.6e6))
if sys.argv[1]=='en': run('synth3/en','en2',None,'test')
else: run('synth2/tr','syntr',set(json.load(open(R+'synth2/keep.json'))),'train')
