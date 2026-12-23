"""spont.py A B [C..]: 真人口语测试集(RAMC 官方 test)上各模型音节错误率; 分句长、口音性别、语气词; 有大识别模型结果(synth5/rt.qw_0.jsonl)时在同一批句上对照"""
import paths
import json,re,sys,os,collections,numpy as np
from ramc import erhua; from lab import zh
R=paths.R; ms=sys.argv[1:]; L=lambda f:{h['id']:h for h in map(json.loads,open(R+f))}; M=L('data/ramc_test.jsonl'); H={m:L(f'runs/{m}/hyp_ramc_test.jsonl') for m in ms}
FILL=set('n en e a o ai ei ya ha wa hng'.split()); en=lambda x:x[0] in '_+' or x.isupper()
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        p,d[0]=d[0],i
        for j,y in enumerate(b,1): p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(x!=y))
    return d[-1]
f=lambda s:re.sub(r'ng$','n',re.sub(r'^([zcs])h',r'\1',s)); rng=np.random.default_rng(0)
def rep(nm,I,P,fn=lambda x:x):
    if not I: return
    sp=np.unique([M[i]['spk'] for i in I],return_inverse=True)[1]; n=np.array([len(fn(M[i]['syl'])) for i in I]); X=np.array([[ed(fn(M[i]['syl']),fn(p[i])) for p in P.values()] for i in I])
    N=np.bincount(sp,n); E=np.stack([np.bincount(sp,X[:,k]) for k in range(X.shape[1])],1); g=rng.integers(len(N),size=(2000,len(N))); T=100*E[g].sum(1)/N[g].sum(1)[:,None]
    print(nm,f'句{len(I)} 音节{n.sum()} 人{len(N)}',*(f'{m} {e:.1f}[{a:.1f},{b:.1f}]' for m,e,a,b in zip(P,100*X.sum(0)/n.sum(),*np.percentile(T,[2.5,97.5],axis=0))),*(f'差({m}-{list(P)[0]}) [{np.percentile(T[:,k+1]-T[:,0],2.5):+.1f},{np.percentile(T[:,k+1]-T[:,0],97.5):+.1f}]' for k,m in enumerate(list(P)[1:])),sep=' | ')
P={m:{i:h['hyp'] for i,h in H[m].items()} for m in ms}; I=sorted(M); ln=lambda i:len(M[i]['syl'])
rep('全部',I,P); rep('忽略平翘舌和前后鼻音',I,P,lambda y:[*map(f,y)]); rep('去掉语气词',[i for i in I if any(s not in FILL for s in M[i]['syl'])],P,lambda y:[s for s in y if s not in FILL])
for a,b in((1,1),(2,3),(4,7),(8,15),(16,99)): rep(f'{a}-{b}音节',[i for i in I if a<=ln(i)<=b],P)
for s in '男女': rep(s,[i for i in I if M[i]['sex']==s],P)
print('误写英文的句数',{m:sum(any(map(en,h)) for h in P[m].values()) for m in ms},'空输出',{m:sum(not h for h in P[m].values()) for m in ms},'共',len(I))
q=R+'synth5/rt.qw_0.jsonl'
if os.path.exists(q):
    Q={i:zh(erhua(''.join(re.findall('[\u4e00-\u9fff]',h['hz'])))) if re.search('[\u4e00-\u9fff]',h['hz']) else [] for i,h in L('synth5/rt.qw_0.jsonl').items()}; J=sorted(Q); rep('同一批抽样句, 含大识别模型',J,{**{m:P[m] for m in ms},'大模型':Q}); rep('同上去掉语气词',[i for i in J if any(s not in FILL for s in M[i]['syl'])],{**{m:P[m] for m in ms},'大模型':Q},lambda y:[s for s in y if s not in FILL]); rep('同上 8 音节以上',[i for i in J if ln(i)>=8],{**{m:P[m] for m in ms},'大模型':Q})
for i in np.random.default_rng(1).choice([i for i in I if ln(i)>=8],8): print(M[i]['text'][:40],*(' '.join(P[m][i])[:110] for m in ms),sep='\n   ')
