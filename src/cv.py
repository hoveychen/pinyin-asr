"""Common Voice 中文 25.0。
sel [CAP]: 读 tsv 定用哪些句子 -> data/cv.sel.json。官方 test 留作测试, 其说话人不进训练; 未核对(other)每人最多 CAP 句
prep: 流式解包+多进程解码 -> data/cv.bin/.jsonl; split = train(已核对) / test / other(未核对, 待模型筛)"""
import sys,os,re,csv,json,tarfile,time,random,threading,collections
from multiprocessing import Pool
from prep import R,text2syl,dec
C=R+'dl/cv/'; csv.field_size_limit(10**9)
P=re.compile(r'[^\w]|_')
def rd(n):
    return list(csv.DictReader(open(C+f'tsv/{n}.tsv',encoding='utf-8'),delimiter='\t',quoting=csv.QUOTE_NONE))
def sel(cap=400):
    T=rd('test'); ts={r['client_id'] for r in T}; V=rd('validated'); O=rd('other'); tp={r['path'] for r in T}; S={}; st=collections.Counter()
    def add(r,sp):
        t=P.sub('',r['sentence']); s=text2syl(t) if t else None
        if not s: st[sp+'_文本弃用']+=1; return 0
        S[r['path'][:-4]]=dict(split=sp,text=t,syl=s,spk=r['client_id'][:16]); st[sp]+=1; st[sp+'_不足8音节']+=len(s)<8; return 1
    for r in T: add(r,'test')
    tt={S[k]['text'] for k in S}
    for r in V:
        if r['path'] in tp: continue
        if r['client_id'] in ts: st['已核对_测试说话人']+=1; continue
        add(r,'train')
    random.Random(0).shuffle(O); c=collections.Counter()
    for r in O:
        k=r['client_id']
        if k in ts: st['未核对_测试说话人']+=1; continue
        if c[k]>=cap: st['未核对_超每人上限']+=1; continue
        c[k]+=add(r,'other')
    tr=[d for d in S.values() if d['split']!='test']; st['训练说话人']=len({d['spk'] for d in tr}); st['测试说话人']=len({d['spk'] for d in S.values() if d['split']=='test'}); st['与测试同文本的训练句']=sum(d['text'] in tt for d in tr)
    for n in('thchs','aishell1'):                 # 训练里不能有测试集原文
        u={json.loads(l)['text'] for l in open(R+f'data/{n}.jsonl') if n=='thchs' or '"test"' in l}; st['与%s测试同文本'%n]=sum(d['text'] in u for d in tr)
    print(dict(st),'未核对说话人',len(c),'前10人原始占比',round(sum(v for _,v in collections.Counter(r['client_id'] for r in O).most_common(10))/len(O),3)); json.dump(S,open(R+'data/cv.sel.json','w'),ensure_ascii=False)
def job(L):
    o=[]
    for i,b in L:
        try: o.append((i,dec(b)))
        except Exception: o.append((i,None))
    return o
def prep():
    S=json.load(open(R+'data/cv.sel.json')); t0=time.time(); sem=threading.Semaphore(200); off=0; st=collections.Counter()
    def gen():
        L=[]
        with tarfile.open(C+'cv.tgz','r|gz') as t:
            for m in t:
                i=os.path.basename(m.name)[:-4]
                if m.name.endswith('.mp3') and i in S:
                    L.append((i,t.extractfile(m).read()))
                    if len(L)==64: sem.acquire(); yield L; L=[]
        if L: sem.acquire(); yield L
    with open(R+'data/cv.bin','wb') as f,open(R+'data/cv.jsonl','w') as j,Pool(int(os.environ.get('NP','12'))) as p:
        for o in p.imap(job,gen()):
            sem.release()
            for i,x in o:
                if x is None or not 3200<len(x)<20*16000: st['弃']+=1; continue
                d=S[i]; j.write(json.dumps(dict(id=i,off=off,n=len(x),**d),ensure_ascii=False)+'\n'); f.write(x.tobytes()); off+=len(x); st[d['split']]+=1; st[d['split']+'_h']+=len(x)/57.6e6
            if sum(st[k] for k in('train','test','other'))%64000<64: print(dict(st),'%.0fs'%(time.time()-t0),flush=True)
    print('完成',{k:round(v,1) for k,v in st.items()},'选中',len(S),'%.0fs'%(time.time()-t0),flush=True); assert sum(st[k] for k in('train','test','other','弃'))==len(S),'有选中的句子没找到音频'
if __name__=='__main__': globals()[sys.argv[1]](*map(int,sys.argv[2:]))
