"""cvfilt.py hyp K N: 用 full1 识别第 K/N 份训练候选 -> runs/full1/cvhyp_K.jsonl
cvfilt.py stat: 看已核对/未核对的错误率分布;  cvfilt.py make TH: 写 data/cvtrain.jsonl, cv_new/cv_short 测试索引"""
import paths
import sys,json,random,os,collections,re
import numpy as np
A=sys.argv[1:]; sys.argv=sys.argv[:1]; R=paths.R
D=[json.loads(l) for l in open(R+'data/cv.jsonl')]
TE=[d for d in D if d['split']=='test']; tr={d['text'] for d in D if d['split']!='test'}
rg=random.Random(20261222); lo=[d for d in TE if len(d['syl'])>=8]; NEW=[d for d in lo if d['text'] not in tr]+rg.sample([d for d in lo if d['text'] in tr],2000); HOLD={d['text'] for d in NEW}
if A[0]=='hyp':
    import train as T,torch
    k,n=int(A[1]),int(A[2]); X=[d for d in D if d['split']!='test' and d['text'] not in HOLD]; X=X[len(X)*k//n:len(X)*(k+1)//n]
    class O:
        def rd(s,d): return s.b[d['off']:d['off']+d['n']]
    o=O(); o.b=np.memmap(R+'data/cv.bin','<i2','r'); o.x=X
    c=torch.load(R+'runs/full1/last.pt',map_location='cuda'); a=c['args']; net=T.Net(len(T.VOC),a['d'],a['L'],e=a['e'],p=0).cuda(); net.load_state_dict(c['ema'])
    print(k,len(X),'SER %.2f'%T.evaluate(net,o,out=R+f'runs/full1/cvhyp_{k}.jsonl'),flush=True)
else:
    sys.path.insert(0,R+'src'); from ana_ed import ed
    from multiprocessing import Pool
    def one(k):
        return [(h['id'],ed(h['ref'],h['hyp']),len(h['ref']),len(h['hyp'])) for h in map(json.loads,open(R+f'runs/full1/cvhyp_{k}.jsonl'))]
    ks=[int(re.search(r'_(\d+)',f).group(1)) for f in os.listdir(R+'runs/full1') if f.startswith('cvhyp_')]
    with Pool(8) as p: E={i:(e,n,m) for o in p.map(one,ks) for i,e,n,m in o}
    X=[d for d in D if d['id'] in E]
    if A[0]=='stat':
        for sp in('train','other'):
            for nm,f in(('1字',lambda n:n==1),('2-7',lambda n:1<n<8),('>=8',lambda n:n>=8)):
                v=np.array([E[d['id']][0]/E[d['id']][1] for d in X if d['split']==sp and f(len(d['syl']))]); print(sp,nm,len(v),'错误率分位10/50/75/90/95/98',(100*np.percentile(v,[10,50,75,90,95,98])).round(0),'保留比例 <=.3/.5/.7: %.3f %.3f %.3f'%tuple((v<=t).mean() for t in(.3,.5,.7)))
        b=[d for d in X if d['split']=='other' and len(d['syl'])>=8 and E[d['id']][0]/E[d['id']][1]>.7]; H={h['id']:h for k in ks[:1] for h in map(json.loads,open(R+f'runs/full1/cvhyp_{k}.jsonl'))}
        for d in [d for d in b if d['id'] in H][:6]: print(d['text'],'|',' '.join(H[d['id']]['hyp']))
    else:
        th=float(A[1]); st=collections.Counter(); o=[]
        for d in X:
            e,n,m=E[d['id']]; ok=d['split']=='train' or (e/n<=th if n>1 else e==0)     # 已核对的全留; 未核对单字须全对
            st[d['split']+('_留' if ok else '_弃')]+=1
            if ok: st['小时']+=d['n']/57.6e6; st['留_短句']+=n<8; o.append(dict(d,split='train'))
        w=lambda n,L:(open(R+f'data/{n}.jsonl','w').write('\n'.join(json.dumps(x,ensure_ascii=False) for x in L)+'\n'),os.path.lexists(R+f'data/{n}.bin') or os.symlink('cv.bin',R+f'data/{n}.bin'))
        w('cvtrain',o); w('cv_new',NEW); w('cv_short',[d for d in TE if len(d['syl'])<8]); print({k:round(v,1) for k,v in st.items()},'cv_new',len(NEW),'人',len({d['spk'] for d in NEW}),'说话人',len({d['spk'] for d in o}),'文本与cv_new重叠',sum(d['text'] in HOLD for d in o),'说话人与测试重叠',len({d['spk'] for d in o}&{d['spk'] for d in TE}))
