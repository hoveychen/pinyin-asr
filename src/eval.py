"""eval.py RUN [d L e]: ema 权重在各测试集上的 SER。不丢任何句子; 输出 错误类型/混淆对/按说话人重采样的95%区间"""
import sys,json,time,os,collections
import numpy as np
run=sys.argv[1]; sets=sys.argv[2].split(','); sys.argv=sys.argv[:1]
import train as T,torch
R=T.R
class D:
    def rd(s,d): return s.b[d['off']:d['off']+d['n']]
def load(n):
    d=D(); d.b=np.memmap(R+f'data/{n}.bin','<i2','r'); d.x=[x for x in map(json.loads,open(R+f'data/{n}.jsonl')) if x['split']=='test']; return d
def align(r,h):
    n,m=len(r),len(h); d=np.zeros((n+1,m+1),int); d[:,0]=range(n+1); d[0]=range(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1): d[i,j]=min(d[i-1,j]+1,d[i,j-1]+1,d[i-1,j-1]+(r[i-1]!=h[j-1]))
    i,j,o=n,m,[]
    while i or j:
        if i and j and d[i,j]==d[i-1,j-1]+(r[i-1]!=h[j-1]):
            if r[i-1]!=h[j-1]: o.append(('替',r[i-1],h[j-1]))
            i-=1;j-=1
        elif i and d[i,j]==d[i-1,j]+1: o.append(('漏',r[i-1],'')); i-=1
        else: o.append(('多','',h[j-1])); j-=1
    return o
c=torch.load(R+f'runs/{run}/last.pt',map_location='cuda'); a=c['args']; T.setlab(a.get('lab','')); net=T.Net(len(T.VOC),a['d'],a['L'],e=a['e'],p=0).cuda(); net.load_state_dict(c['ema']); res={}
for n in sets:
    t=time.time(); ds=load(n); out=R+f'runs/{run}/hyp_{n}.jsonl'; ser=T.evaluate(net,ds,out=out); H=[json.loads(l) for l in open(out)]; assert len(H)==len(ds.x)
    meta={x['id']:x for x in ds.x}; K=collections.Counter(); C=collections.Counter(); S=collections.defaultdict(lambda:[0,0]); tot=0; ok=0; B=collections.defaultdict(lambda:[0,0])
    for h in H:
        o=align(h['ref'],h['hyp']); ok+=not o; tot+=len(h['ref']); m=meta[h['id']]
        for k,x,y in o: K[k]+=1; C[(k,x,y)]+=1
        g=[S[m['spk']]]+([B[m['noise']],B[f"{int(m['snr']//5)*5}dB+"]] if 'noise' in m else [])
        for q in g: q[0]+=len(o); q[1]+=len(h['ref'])
    v=np.array(list(S.values())); rg=np.random.default_rng(0); bs=[(lambda q:100*q[:,0].sum()/q[:,1].sum())(v[rg.integers(len(v),size=len(v))]) for _ in range(2000)]
    assert abs(100*sum(K.values())/tot-ser)<1e-6
    r=dict(ser=round(ser,2),ci=[round(x,2) for x in np.percentile(bs,[2.5,97.5])],n=len(H),syl=tot,spk=len(v),sent_ok=round(100*ok/len(H),1),types={k:round(100*x/tot,2) for k,x in K.items()},top=[f'{k}:{x}>{y} {z}' for (k,x,y),z in C.most_common(20)],by={k:round(100*x[0]/x[1],2) for k,x in sorted(B.items())},sec=round(time.time()-t))
    res[n]=r; print(n,json.dumps(r,ensure_ascii=False),flush=True)
json.dump(dict(step=c['step'],**res),open(R+f'runs/{run}/eval_{"_".join(sets)[:60]}.json','w'),ensure_ascii=False,indent=1)
