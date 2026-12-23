import paths
import json,collections,random,numpy as np,sys
sys.argv=['x','full1','none']
R=paths.R
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        p,d[0]=d[0],i
        for j,y in enumerate(b,1): p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(x!=y))
    return d[-1]
M={d['id']:d for d in map(json.loads,open(R+'data/thchs.jsonl'))}
H=[json.loads(l) for l in open(R+'runs/full1/hyp_thchs.jsonl')]
S=collections.defaultdict(lambda:[0,0]);T=collections.defaultdict(list);pos=collections.Counter();den=collections.Counter()
for h in H:
    e=ed(h['ref'],h['hyp']);s=S[M[h['id']]['spk']];s[0]+=e;s[1]+=len(h['ref']);T[h['text']].append(e/len(h['ref']))
    if len(h['ref'])==len(h['hyp']):
        for c,a,b in zip(h['text'],h['ref'],h['hyp']): den[c]+=1; pos[(c,a,b)]+=a!=b
print('说话人',{k:round(100*a/b,1) for k,(a,b) in sorted(S.items())})
print('文本SER分位',np.percentile([100*np.mean(v) for v in T.values()],[5,25,50,75,95]).round(1))
print('最常错的字(疑似标签错):',[(k,n,den[k[0]]) for k,n in pos.most_common(400) if n>.75*den[k[0]] and n>=6][:30])
A=[json.loads(l) for l in open(R+'data/aishell3.jsonl')];tr={d['spk'] for d in A if d['split']=='train'};te=[d for d in A if d['split']=='test'];un=[d for d in te if d['spk'] not in tr]
print('a3 test',len(te),'训练里没出现的说话人',len({d['spk'] for d in un}),'句',len(un), '平均音节',np.mean([len(d['syl']) for d in te]))
trt={d['text'] for d in A if d['split']=='train'}; print('a3 测试文本与训练重复',np.mean([d['text'] in trt for d in te]))
t1={json.loads(l)['text'] for l in open(R+'data/aishell1.jsonl') if '"train"' in l}; a1=[json.loads(l) for l in open(R+'data/aishell1.jsonl') if '"test"' in l]; print('a1 测试文本与训练重复',np.mean([d['text'] in t1 for d in a1]))
json.dump
import os
if un:
    open(R+'data/a3new.jsonl','w').write('\n'.join(json.dumps(d,ensure_ascii=False) for d in un)+'\n')
    if not os.path.exists(R+'data/a3new.bin'): os.symlink('aishell3.bin',R+'data/a3new.bin')
random.seed(1)
for h in random.sample(H,3): print(h['text'],'\n 标',' '.join(h['ref']),'\n 出',' '.join(h['hyp']))
