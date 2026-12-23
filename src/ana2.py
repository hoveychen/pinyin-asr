"""短句差值区间、cv_short 文本见过/没见过、THCHS-30 按三音节搭配在哪版训练集里见过 分组"""
import json,sys,numpy as np
sys.argv=['x','full1','cv1']
from cmp import ed,R
J=lambda p:[json.loads(l) for l in open(R+p)]
def hy(r,n): return {h['id']:h for h in J(f'runs/{r}/hyp_{n}.jsonl')}
def ci(rows):
    s={}
    for k,l,a,b in rows: q=s.setdefault(k,np.zeros(3)); q+= (l,a,b)
    v=np.array(list(s.values())); g=np.random.default_rng(0).integers(len(v),size=(2000,len(v))); t=v[g].sum(1)
    return len(rows),len(v),(100*v[:,1:].sum(0)/v[:,0].sum()).round(2).tolist(),np.percentile(100*(t[:,2]-t[:,1])/t[:,0],[2.5,97.5]).round(2).tolist()
T={n:J(f'data/{n}.jsonl') for n in('aishell1','aishell3','cvtrain')}
tr={n:[d for d in v if d['split']=='train'] for n,v in T.items()}; print({n:(len(v),len(tr[n])) for n,v in T.items()})
seen={tuple(d['syl']) if not isinstance(d['syl'],str) else tuple(d['syl'].split()) for v in tr.values() for d in v}
for n in('aishell1','a3new','cv_short'):
    A,B=hy('full1',n),hy('cv1',n); M={d['id']:d for d in J(f'data/{n}.jsonl') if d['id'] in A}
    rows=[(M[i]['spk'],len(A[i]['ref']),ed(A[i]['ref'],A[i]['hyp']),ed(B[i]['ref'],B[i]['hyp']),tuple(A[i]['ref']) in seen) for i in A if len(A[i]['ref'])<8]
    print('短句',n,ci([r[:4] for r in rows])); 
    for s in(True,False):
        q=[r[:4] for r in rows if r[4]==s]
        if q: print('   文本拼音训练里','见过' if s else '没见过',ci(q))
tri=lambda v:{tuple(s[i:i+3]) for d in v for s in[d['syl'] if not isinstance(d['syl'],str) else d['syl'].split()] for i in range(len(s)-2)}
o=tri(tr['aishell1'])|tri(tr['aishell3']); c=tri(tr['cvtrain'])
for n in('aishell1','thchs'):
    A,B=hy('full1',n),hy('cv1',n); K={}
    for i in A:
        r=A[i]['ref']; a,b=A[i]['hyp'],B[i]['hyp']
        if not len(a)==len(b)==len(r): continue
        for j in range(1,len(r)-1):
            t=tuple(r[j-1:j+2]); k='第一版就见过' if t in o else '新数据才见过' if t in c else '都没见过'
            q=K.setdefault(k,[0,0,0]); q[0]+=1; q[1]+=a[j]!=r[j]; q[2]+=b[j]!=r[j]
    N=sum(q[0] for q in K.values()); print(n,{k:(f'{100*q[0]/N:.0f}%',round(100*q[1]/q[0],2),round(100*q[2]/q[0],2)) for k,q in K.items()})
