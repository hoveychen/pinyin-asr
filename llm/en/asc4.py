"""asc.py: ASCEND 真人对话: 纯中文句音节错误率(重训前后); 混说/英文句的英文符号错误率、中文部分错误率"""
import json,re,collections,sys,numpy as np
import entest as E,g2p; sys.path.append('../../text'); sys.path.append('../../src')
from lab import zh
S='../../synth/'; L=lambda f:{h['id']:h for h in map(json.loads,open(S+f))}; M=L('asc.jsonl')
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        p,d[0]=d[0],i
        for j,y in enumerate(b,1): p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(x!=y))
    return d[-1]
en=lambda x:x[0] in '_+' or x.isupper()
H={m:L(f'hyp/{m}_asc.jsonl') for m in('en_sp','sp_ctl','sp_ramc')}
FE={i for i in M if any(map(en,H['en_sp'][i]['hyp']))}
rng=np.random.default_rng(0)
for nm,I in(('纯中文',[i for i in M if M[i]['lang']=='zh']),('纯中文·误出英文的那些',[i for i in M if M[i]['lang']=='zh' and i in FE]),('纯中文·其余',[i for i in M if M[i]['lang']=='zh' and i not in FE])):
    R={i:zh(re.sub('[^\u4e00-\u9fff]','',M[i]['text'])) for i in I}; I=[i for i in I if R[i]]; n=np.array([len(R[i]) for i in I]); X=np.array([[ed(R[i],H[m][i]['hyp']) for m in H] for i in I]); g=rng.integers(len(I),size=(2000,len(I)))
    print(nm,len(I),n.sum(),dict(zip(H,(100*X.sum(0)/n.sum()).round(1))),*('差 [%+.1f,%+.1f]'%tuple(np.percentile(100*(X[g,k].sum(1)-X[g,0].sum(1))/n[g].sum(1),[2.5,97.5])) for k in(1,2)))
for l in('mixed','en'):
    I=[i for i in M if M[i]['lang']==l]
    for m,k in(('en_sp','sp'),('sp_ctl','sp'),('sp_ramc','sp')):
        v=np.zeros(4)
        for i in I:
            t=M[i]['text'].lower(); ws=re.findall("[a-z']+",t); ws=[w.replace("'",'') for w in ws]; h=H[m][i]['hyp']
            e=[x for w in ws if w for x in g2p.word(w)] if k=='ph' else list(''.join(ws)); he=[x for x in h if x.isupper()] if k=='ph' else [c for x in h if x[0] in '_+' for c in x[1:]]
            z=zh(re.sub('[^\u4e00-\u9fff]','',t)) if l=='mixed' else []; v+=[ed(e,he),len(e),ed(z,[x for x in h if not en(x)]) if z else 0,len(z)]
        print(l,m,len(I),'英文符号错误率 %.1f 中文部分 %.1f'%(100*v[0]/v[1],100*v[2]/max(1,v[3])))
for i in [i for i in M if M[i]['lang']=='zh' and i in FE][:10]: print(M[i]['text'][:40],*(' '.join(H[m][i]['hyp'])[:80] for m in H),sep=' | ')
