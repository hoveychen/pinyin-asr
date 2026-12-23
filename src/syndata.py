"""合并合成结果和真人校准录音 -> data/syn.* data/synreal.*  (之后 noise.py test syn synreal)"""
import paths
import json,numpy as np,soundfile as sf,glob,os
R=paths.R; S=R+'synth/'
f=open(R+'data/syn.bin','wb'); g=open(R+'data/syn.jsonl','w'); o=0; ids=set(); Z=[]
for k in range(3):
    b=np.fromfile(S+f'out/{k}.bin','<i2')
    for l in open(S+f'out/{k}.jsonl'):
        d=json.loads(l)
        if d['n']==0: Z.append(d['id']); continue
        x=b[d['off']:d['off']+d['n']]; assert len(x)==d['n']>0; f.write(x.tobytes()); d['off']=o; o+=d['n']; ids.add(d['id']); g.write(json.dumps(d,ensure_ascii=False)+'\n')
J=[json.loads(l) for l in open(S+'jobs.jsonl')]; assert ids|set(Z)=={j['id'] for j in J},(len(ids),len(J)); print('空',Z); print('合成',len(ids),'%.2fh'%(o/57.6e6))
f=open(R+'data/synreal.bin','wb'); g=open(R+'data/synreal.jsonl','w'); o=0
for j in J:
    if j['set']!='real': continue
    x,_=sf.read(S+f"real/{j['id']}.wav",dtype='int16'); f.write(x.tobytes()); g.write(json.dumps(dict(j,off=o,n=len(x),split='test',spk=j['sid']),ensure_ascii=False)+'\n'); o+=len(x)
print('真人 %.2fh'%(o/57.6e6))
