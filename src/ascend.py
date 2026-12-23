"""ascend.py: ASCEND(香港真人中英混说对话)的 test -> data/asc.{bin,jsonl}(只测试, 首尾各补 0.3s), 同时出克隆对照用的 synth4/{jobs,spk}.jsonl, ref.bin"""
import paths
import io,json,re,os,random,collections,numpy as np,soundfile as sf,torchaudio.functional as AF,torch
import pyarrow.parquet as pq
R=paths.R; o=0; rows=[]; f=open(R+'data/asc.bin','wb'); st=collections.Counter()
for s in('test',):
    for d in pq.read_table(R+f'dl/ascend/{s}.pq').to_pylist():
        t=d['transcription']; st[d['language']]+=1
        if re.search(r'[\[\]<>\d]',t) or not .8<d['duration']<18: continue      # 笑声/听不清标记、阿拉伯数字不好对标签
        x,sr=sf.read(io.BytesIO(d['audio']['bytes']),dtype='float32',always_2d=True); x=torch.from_numpy(x.mean(1)); x=AF.resample(x,sr,16000).numpy() if sr!=16000 else x.numpy()
        y=np.zeros(len(x)+9600,'f4'); y[4800:-4800]=x; y+=np.random.default_rng(len(rows)).normal(0,26/32768,len(y)); y=(np.clip(y,-1,1)*32767).astype('<i2'); f.write(y.tobytes())
        rows.append(dict(id=f'asc_{s}_{d["id"]}',spk=str(d['original_speaker_id']),lang=d['language'],text=t,syl=['a'],off=o,n=len(y),split='test')); o+=len(y)
assert len({r['id'] for r in rows})==len(rows)
open(R+'data/asc.jsonl','w').write('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n'); f.close()
print(st,'留',collections.Counter(r['lang'] for r in rows),'人',len({r['spk'] for r in rows}),'%.1fh'%(o/57.6e6))
# 对照: 每人挑一条 4-9 秒的中文/混说做参考音, 克隆后念自己说过的混说句
os.makedirs(R+'synth4',exist_ok=True); b=np.memmap(R+'data/asc.bin','<i2','r'); g=random.Random(3); by=collections.defaultdict(list); [by[r['spk']].append(r) for r in rows]; J=[];S=[];q=0; w=open(R+'synth4/ref.bin','wb')
for k,v in sorted(by.items()):
    c=[r for r in v if r['lang']!='en' and 4<r['n']/16000<9.5]; m=[r for r in v if r['lang']=='mixed' and r['n']/16000>2]
    if not c or not m: continue
    r=g.choice(c); x=b[r['off']+4800:r['off']+r['n']-4800]; w.write(x.tobytes()); S.append(dict(sid=k,text=r['text'],off=q,n=len(x))); q+=len(x)
    J+=[dict(id=x['id'],sid=k,text=x['text']) for x in g.sample([x for x in m if x is not r],min(40,len(m)-(r in m)))]
for n,X in(('jobs',J),('spk',S)): open(R+f'synth4/{n}.jsonl','w').write('\n'.join(json.dumps(x,ensure_ascii=False) for x in X)+'\n')
print('克隆对照',len(S),'人',len(J),'句')
