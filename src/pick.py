"""挑 60 位训练外说话人: 每人 1 条参考音 + 最多 6 条真人录音(校准用) -> synth/ref/*.wav synth/real/*.wav synth/spk.json synth/jobs.jsonl"""
import paths
import json,csv,random,os,sys,collections,numpy as np,soundfile as sf
R=paths.R; O=R+'synth/'; csv.field_size_limit(10**9); rng=random.Random(20261223)
for d in('ref','real'): os.makedirs(O+d,exist_ok=True)
J=lambda n:[d for d in map(json.loads,open(R+f'data/{n}.jsonl')) if d['split']=='test']
meta={}
for r in csv.DictReader(open(R+'dl/cv/tsv/test.tsv',encoding='utf-8'),delimiter='\t',quoting=csv.QUOTE_NONE):
    m=meta.setdefault(r['client_id'][:16],{}); [m.__setitem__(k,r.get(k) or m.get(k,'')) for k in('age','gender','accents')]
spk=[];jobs=[]
def grp(n):
    g=collections.defaultdict(list)
    for d in J(n): g[str(d['spk'])].append(d)
    return g
trs={json.loads(l)['spk'] for l in open(R+'data/cvtrain.jsonl')}
for n,k in(('cv',30),('a3new',14),('thchs',8),('aishell1',8)):
    g=grp(n); ok=[]
    for s,L in g.items():
        ref=[d for d in L if 3<=d['n']/16000<=(10 if n!='thchs' else 12) and len(d['syl'])>=8]
        if n=='cv': assert s not in trs
        if ref and len({d['text'] for d in L})>=4: ok.append((s,L,ref))
    ok.sort(key=lambda x:x[0]); rng.shuffle(ok)
    if n=='cv':   # 轮流从 (口音,年龄,性别) 各组取, 尽量分散
        b=collections.defaultdict(list)
        for x in ok: m=meta[x[0]]; b[(m['accents'],m['age'],m['gender'])].append(x)
        print('cv 候选',len(ok),'分组',len(b)); ks=sorted(b); rng.shuffle(ks); ks.sort(key=lambda t:-sum(map(bool,t))); q=[]
        while len(q)<k:
            for t in ks:
                if b[t] and len(q)<k: q.append(b[t].pop())
        ok=q
    for s,L,ref in ok[:k]:
        r=rng.choice(ref); sid=f'{n}_{s}'; b=np.memmap(R+f'data/{n}.bin','<i2','r'); rd=lambda d:np.array(b[d['off']:d['off']+d['n']])
        sf.write(O+f'ref/{sid}.wav',rd(r),16000); spk.append(dict(sid=sid,src=n,text=r['text'],dur=r['n']/16000,**meta.get(s,{}) if n=='cv' else {}))
        seen={r['text']}; c=0; L=L[:]; rng.shuffle(L)
        for d in L:
            if d['text'] in seen or c==6: continue
            seen.add(d['text']); c+=1; i=f'{sid}__r{c}'; sf.write(O+f'real/{i}.wav',rd(d),16000); jobs.append(dict(id=i,sid=sid,set='real',text=d['text'],syl=d['syl']))
items=json.load(open(O+'items.json')); vs=[s['sid'] for s in spk]; fo=lambda x:{'shei':'shui','dei':'de'}.get(x[:-1],x[:-1])
for it in items:
    for s in(vs if it['set']=='cmd' else rng.sample(vs,3)): jobs.append(dict(id=f"{s}__{it['id']}",sid=s,set=it['set'],cat=it['cat'],item=it['id'],text=it['hz'],syl=[*map(fo,it['syl'])]))
json.dump(spk,open(O+'spk.json','w'),ensure_ascii=False,indent=0); open(O+'jobs.jsonl','w').write('\n'.join(json.dumps(j,ensure_ascii=False) for j in jobs)+'\n')
print(len(spk),collections.Counter(j['set'] for j in jobs)); 
for s in spk: print(s)
