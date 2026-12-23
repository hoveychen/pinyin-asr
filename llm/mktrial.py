"""每条指令固定抽 8 个声音(cv4 a3 2 thchs1 aishell1 1), 每句对话 2 个声音; 各条件共用同一批录音。需 synth/hyp/{full1,cv1}_{syn,syn_noisy}.jsonl, synth/qw.jsonl"""
import json,random,re,collections
from pypinyin import lazy_pinyin
S='../synth/'; J=[json.loads(l) for l in open(S+'jobs.jsonl')]; ok={json.loads(l)['id'] for l in open(S+'hyp/cv1_synp.jsonl')}; r=random.Random(5)
by=collections.defaultdict(lambda:collections.defaultdict(list))
for j in J:
    if j['set']!='real' and j['id'] in ok: by[(j['set'],j['item'])][j['sid'].split('_')[0] if j['set']=='cmd' else 'x'].append(j['id'])
rep={'cmd':[[] for _ in range(8)],'woz':[[],[]]}
for (st,it),g in sorted(by.items()):
    p=sum((r.sample(g[k],n) for k,n in(('cv',4),('a3new',2),('thchs',1),('aishell1',1))),[]) if st=='cmd' else r.sample(g['x'],2)
    r.shuffle(p); [rep[st][i].append(x) for i,x in enumerate(p)]
T={}
for st,R in rep.items():
    T[st]=[]
    for L in R:                       # 每轮含每条指令各一次, 同一批请求里不会重复同一条指令
        r.shuffle(L); T[st]+=[L[i:i+15] for i in range(0,len(L),15)]
json.dump(T,open('trial/trials.json','w')); ids={x for v in T.values() for b in v for x in b}; print({k:(len(v),sum(map(len,v))) for k,v in T.items()})
for m,s,o in(('full1','synp','v1'),('cv1','synp','v2'),('cv1','synp_noisy','v2n'),('full1','synp_noisy','v1n')):
    H={h['id']:' '.join(h['hyp']) for h in map(json.loads,open(S+f'hyp/{m}_{s}.jsonl'))}; json.dump({i:H[i] for i in ids},open(f'trial/{o}.json','w'))
Q={h['id']:h['hz'] for h in map(json.loads,open(S+'qw.jsonl'))}
py=lambda t:' '.join(lazy_pinyin(re.sub(r'[^\w]','',t).replace('调到','条到')))
json.dump({i:' '.join(re.findall('[a-z0-9]+',py(Q[i]).lower())) for i in ids},open('trial/qw.json','w'))
