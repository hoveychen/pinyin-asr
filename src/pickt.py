"""pickt.py: 从训练说话人里挑约 2000 位, 每人 1 条参考音 -> synth2/spk.jsonl + synth2/ref.bin。排除 60 位测试声音"""
import paths
import json,random,collections,os,numpy as np
R=paths.R; O=R+'synth2/'; os.makedirs(O,exist_ok=True); rg=random.Random(7); T={s['sid'].split('_',1)[1] for s in json.load(open(R+'synth/spk.json'))}
hyp={}
import glob,sys
sys.path.insert(0,R+'src'); from ana_ed import ed
for f in glob.glob(R+'runs/full1/cvhyp_*.jsonl'):
    for l in open(f): h=json.loads(l); hyp[h['id']]=(h['ref'],h['hyp'])
o=[];f=open(O+'ref.bin','wb');off=0
for n,k in(('aishell1',340),('aishell3',162),('cvtrain',1500)):
    g=collections.defaultdict(list)
    for d in map(json.loads,open(R+f'data/{n}.jsonl')):
        if d['split']=='train' and 3<=d['n']/16000<=9 and len(d['syl'])>=8: g[str(d['spk'])].append(d)
    assert not set(g)&T; ks=sorted(g); rg.shuffle(ks); b=np.memmap(R+f'data/{n}.bin','<i2','r'); c=0
    for s in ks:
        if c==k: break
        L=g[s]; rg.shuffle(L)
        for d in L[:15]:
            if n=='cvtrain':                       # 参考音要和文本对得上: 第一版识别错误率 <=20%
                a=hyp.get(d['id']); 
                if not a or ed(*a)>.2*len(a[0]): continue
            x=np.array(b[d['off']:d['off']+d['n']]); 
            if np.abs(x).max()<1500: continue
            f.write(x.tobytes()); o.append(dict(sid=f'{n}_{s}',text=d['text'],off=off,n=len(x))); off+=len(x); c+=1; break
    print(n,len(ks),'取',c)
open(O+'spk.jsonl','w').write('\n'.join(json.dumps(x,ensure_ascii=False) for x in o)+'\n'); print(len(o))
