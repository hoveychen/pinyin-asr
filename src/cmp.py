"""cmp.py A B: 两个 run 在同一批测试句上的音节错误率配对对比(差值区间按说话人重采样), 分句长/忽略近音/噪声场景"""
import paths
import json,re,sys,os,numpy as np
from multiprocessing import Pool
R=paths.R; A,B=sys.argv[1:3]
SETS=['aishell1','thchs','aishell1_noisy','thchs_noisy','a3new','cv_new','cv_short']
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        p,d[0]=d[0],i
        for j,y in enumerate(b,1): p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(x!=y))
    return d[-1]
f=lambda s:re.sub(r'ng$','n',re.sub(r'^([zcs])h',r'\1',s))
def one(n):
    P=[{h['id']:h for h in map(json.loads,open(R+f'runs/{r}/hyp_{n}.jsonl'))} for r in(A,B)]
    assert P[0].keys()==P[1].keys(),n
    M={d['id']:d for d in map(json.loads,open(R+f'data/{n}.jsonl')) if d['id'] in P[0]}
    I=sorted(P[0]); assert all(P[0][i]['ref']==P[1][i]['ref'] for i in I),n
    L=np.array([len(P[0][i]['ref']) for i in I])
    E=[np.array([ed(p[i]['ref'],p[i]['hyp']) for i in I]) for p in P]
    F=[np.array([ed([*map(f,p[i]['ref'])],[*map(f,p[i]['hyp'])]) for i in I]) for p in P]
    r=lambda X,m:round(100*X[m].sum()/max(1,L[m].sum()),2)
    al=np.ones(len(I),bool); G={'全部':al,'<8音节':L<8,'8-15':(L>=8)&(L<16),'>15':L>15}
    if 'noise' in M[I[0]]:
        ns=np.array([M[i]['noise'] for i in I]); sn=np.array([int(M[i]['snr']//5)*5 for i in I])
        G|={k:ns==k for k in np.unique(ns)}|{f'{k}dB+':sn==k for k in np.unique(sn)}
    sp=np.unique([str(M[i]['spk']) for i in I],return_inverse=True)[1]; c=lambda x:np.bincount(sp,x)
    l,ea,eb=c(L),c(E[0]),c(E[1]); g=np.random.default_rng(0).integers(len(l),size=(2000,len(l)))
    ci=np.percentile(100*(eb[g].sum(1)-ea[g].sum(1))/l[g].sum(1),[2.5,97.5]).round(2).tolist()
    return n,dict(n=len(I),spk=len(l),diff_ci=ci,near=[r(F[0],al),r(F[1],al)],by={k:[int(m.sum()),r(E[0],m),r(E[1],m)] for k,m in G.items() if m.any()})
if __name__=='__main__':
    S=[n for n in SETS if all(os.path.exists(R+f'runs/{r}/hyp_{n}.jsonl') for r in(A,B))]
    with Pool(4) as p: res=dict(p.imap(one,S))
    for n,x in res.items(): print(n,json.dumps(x,ensure_ascii=False))
    json.dump(res,open(R+f'runs/{B}/cmp_{A}.json','w'),ensure_ascii=False,indent=1)
