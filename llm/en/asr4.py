"""asr3.py: 合成指令集上重训前后音节错误率(不含英文的句子)、按长度; 新英文指令集上 中文部分漏字、英文词错误率(学过/没学过)"""
import json,re,collections,numpy as np
import entest as E,g2p; from real import rend,NEW,HELD; from pypinyin import lazy_pinyin
S='../../synth/'; L=lambda f:{h['id']:h for h in map(json.loads,open(S+f))}; M=L('synp_lab.jsonl'); ms=('en_sp','sp_ctl','sp_ramc')
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        p,d[0]=d[0],i
        for j,y in enumerate(b,1): p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(x!=y))
    return d[-1]
def ser(P,ids,ref,by):
    c=collections.defaultdict(lambda:np.zeros(1+len(P)))
    for i in ids: r=ref(i); c[by(i)]+=[len(r)]+[ed(r,p[i]['hyp']) for p in P]
    v=np.array(list(c.values())); g=np.random.default_rng(0).integers(len(v),size=(2000,len(v))); t=v[g].sum(1); e=100*v[:,1:].sum(0)/v[:,0].sum()
    return len(ids),' '.join('%.2f'%x for x in e),*('差%+.2f [%+.2f,%+.2f]'%(e[k]-e[0],*np.percentile(100*(t[:,1+k]-t[:,1])/t[:,0],[2.5,97.5])) for k in range(1,len(e)))
print('列: 重训前 音素版 字母版')
for s in('synp','synp_noisy'):
    P=[L(f'hyp/{m}_{s}.jsonl') for m in ms]; ref=lambda i:M[i]['syl']; by=lambda i:M[i]['sid']; I=[i for i in P[0] if i in M]
    sel=dict(短指令=[i for i in I if M[i].get('cat')=='short'],实体=[i for i in I if M[i].get('cat')=='entity'],对话=[i for i in I if M[i]['set']=='woz'],真人同句=[i for i in I if M[i]['set']=='real']); sel['纯中文指令']=sel['短指令']+sel['实体']
    A=sel['纯中文指令']+sel['对话']
    for a,b in((1,1),(2,2),(3,4),(5,7),(8,99)): sel[f'{a}-{b}音节']=[i for i in A if a<=len(M[i]['syl'])<=b]
    SEEN={'停','对','不对','好的','不要','可以','关灯','取消'}; sel['短指令(训练里有原句)']=[i for i in sel['短指令'] if M[i]['text'] in SEEN]; sel['短指令(没有原句)']=[i for i in sel['短指令'] if M[i]['text'] not in SEEN]; sel['两字(没有原句)']=[i for i in A if len(M[i]['syl'])==2 and M[i]['text'] not in SEEN]
    for k,v in sel.items():
        if v: print(s,k,*ser(P,v,ref,by))
    print(s,'纯中文里误出英文符号的句数',[sum(any(x[0] in '_+' or x.isupper() for x in p[i]['hyp']) for i in A) for p in P],len(A),'空输出',[sum(not p[i]['hyp'] for i in A) for p in P])
    o=collections.defaultdict(lambda:[0]*4)
    for i in A:
        if len(M[i]['syl'])==1:
            q=o[M[i]['text']]; q[0]+=1
            for k,p in enumerate(P): q[k+1]+=p[i]['hyp']==M[i]['syl']
    print(s,'单字全对',dict(o))
for s in('en2','en2_noisy'):
    for m,k in(('en_sp','sp'),('sp_ctl','sp'),('sp_ramc','sp')):
        R=collections.defaultdict(lambda:np.zeros(6)); H=L(f'hyp/{m}_{s}.jsonl')
        for i,h in H.items():
            t=NEW[int(i.split('__en')[1])][0]; ws=re.findall('[a-z]+',t); zh=lazy_pinyin(re.sub('[^\u4e00-\u9fff]','',t)); hz=[x for x in h['hyp'] if not(x[0] in '_+' or x.isupper())]
            en=[x for w in ws for x in g2p.word(w)] if k=='ph' else list(''.join(ws)); he=[x for x in h['hyp'] if x.isupper()] if k=='ph' else [c for x in h['hyp'] if x[0] in '_+' for c in x[1:]]
            R['没学过' if HELD[i] else '学过']+=[1,he==en,ed(en,he),len(en),ed(zh,hz),len(zh)]
        for q,v in sorted(R.items()): print(s,m,q,'n=%d 英文完全对 %.1f%% 英文符号错误率 %.1f 中文错误率 %.1f'%(v[0],100*v[1]/v[0],100*v[2]/v[3],100*v[4]/v[5]))
