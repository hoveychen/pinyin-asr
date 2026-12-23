"""syn -> synz(首尾各补0.3s数字静音) / synp(首尾各补0.3s, 全程叠加约-62dBFS底噪); 修正「调到」注音。检查原首尾静音长度"""
import paths
import json,numpy as np
R=paths.R; D=[json.loads(l) for l in open(R+'data/syn.jsonl')]; b=np.memmap(R+'data/syn.bin','<i2','r'); g=np.random.default_rng(0); P=4800; n=0
def edge(x):
    e=np.sqrt(np.convolve(x.astype('f4')**2,np.ones(160)/160,'same')); k=np.where(e>.02*e.max())[0]; return k[0]/16000,(len(x)-k[-1])/16000
F={s:(open(R+f'data/{s}.bin','wb'),open(R+f'data/{s}.jsonl','w')) for s in('synz','synp')}; o=0; E=[]
for d in D:
    x=np.array(b[d['off']:d['off']+d['n']]); E.append(edge(x)); s=d['syl']
    k=d['text'].find('调到')
    if k>=0 and len(d['text'])==len(s) and s[k]=='diao': s[k]='tiao'; n+=1
    z=np.concatenate([np.zeros(P,'<i2'),x,np.zeros(P,'<i2')]); q=np.clip(z+g.normal(0,26,len(z)),-32767,32767).astype('<i2')
    d.update(off=o,n=len(z)); o+=len(z)
    for s,y in(('synz',z),('synp',q)): F[s][0].write(y.tobytes()); F[s][1].write(json.dumps(d,ensure_ascii=False)+'\n')
rl=[json.loads(l) for l in open(R+'data/synreal.jsonl')]; rb=np.memmap(R+'data/synreal.bin','<i2','r')
print('修注音',n,'合成首/尾静音中位',np.median(E,0).round(2),'真人',np.median([edge(rb[d['off']:d['off']+d['n']]) for d in rl],0).round(2))
