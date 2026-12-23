"""原始包 -> 16k int16 连续存储 (data/{name}.bin) + 索引 (data/{name}.jsonl: off,n,syl,text,spk,split)。流式读 tgz，不落地 wav。"""
import paths
import sys,io,json,tarfile,re,os,hashlib
from multiprocessing import Pool
import numpy as np, soundfile as sf
import paths
from pypinyin import lazy_pinyin
R=paths.R
VOC=[l.strip() for l in open(R+'src/vocab.txt')]; VS=set(VOC)
FOLD=dict(shei='shui',dei='de')       # 谁/得 的口语音并入 pypinyin 的默认注音, 与 AISHELL-1 标签一致
def text2syl(t):
    t=re.sub(r'\s','',t)
    if re.search(r'[^\u4e00-\u9fff]',t): return None      # 含英文/数字的句子弃用
    s=[FOLD.get(x,x) for x in lazy_pinyin(t)]
    return s if all(x in VS for x in s) else None
def dec(b):
    x,sr=sf.read(io.BytesIO(b),dtype='float32')
    if x.ndim>1:x=x.mean(1)
    if sr!=16000:
        from math import gcd; from scipy.signal import resample_poly
        g=gcd(sr,16000); x=resample_poly(x,16000//g,sr//g)
    return (np.clip(x,-1,1)*32767).astype('<i2')
def job(a):
    try: return a[0],dec(a[1])
    except Exception as e: return a[0],None
def write(name,gen,meta):
    f=open(R+f'data/{name}.bin','wb'); j=open(R+f'data/{name}.jsonl','w'); off=0; st={}; 
    with Pool(int(os.environ.get('NP','8'))) as p:
        for k,x in p.imap(job,gen,chunksize=16):
            m=meta(k)
            if x is None or m is None: st['skip']=st.get('skip',0)+1; continue
            f.write(x.tobytes()); j.write(json.dumps(dict(id=k,off=off,n=len(x),**m),ensure_ascii=False)+'\n'); off+=len(x)
            s=m['split']; st[s]=st.get(s,0)+1; st[s+'_h']=st.get(s+'_h',0)+len(x)/16000/3600
    print(name,{k:round(v,2) for k,v in st.items()},flush=True)
def spkjob(b):
    o=[]
    with tarfile.open(fileobj=io.BytesIO(b),mode='r:gz') as q:
        for w in q:
            if w.name.endswith('.wav'):
                sp=[x for x in('train','dev','test') if f'{x}/' in w.name]; o.append((os.path.basename(w.name)[:-4],sp[0],dec(q.extractfile(w).read())))
    return o
def aishell1():
    """转写在 tar 末尾(音频之后), 所以先存音频+原文, 再由 label1 转标签"""
    import threading
    T={}; sem=threading.Semaphore(40)          # 限制在途说话人包, imap 本身会一口气读完生成器
    def gen():
        with tarfile.open(R+'dl/a1.tgz','r|gz') as t:
            for m in t:
                if not m.isfile(): continue
                if m.name.endswith('transcript_v0.8.txt'):
                    for l in t.extractfile(m).read().decode().splitlines():
                        k,_,x=l.partition(' '); T[k]=re.sub(r'\s','',x)
                elif m.name.endswith('.tar.gz'): sem.acquire(); yield t.extractfile(m).read()
    f=open(R+'data/aishell1.bin','wb'); X=[]; off=0
    with Pool(int(os.environ.get('NP','8'))) as p:
        for o in p.imap(spkjob,gen()):
            sem.release()
            for k,sp,x in o: f.write(x.tobytes()); X.append(dict(id=k,off=off,n=len(x),split=sp,spk=k[6:11])); off+=len(x)
    f.close(); no=[d['id'] for d in X if d['id'] not in T]
    with open(R+'data/aishell1.raw.jsonl','w') as j:
        for d in X:
            if d['id'] in T: j.write(json.dumps(dict(d,text=T[d['id']]),ensure_ascii=False)+'\n')
    print('aishell1 音频',len(X),'转写',len(T),'无转写',len(no),no[:3]); label1()
def label1():
    from collections import Counter
    st=Counter(); ms=Counter(); out=[]
    for l in open(R+'data/aishell1.raw.jsonl'):
        d=json.loads(l); t=d['text']; s=text2syl(t); sp=d['split']
        if s: d['syl']=s; out.append(json.dumps(d,ensure_ascii=False)); st[sp]+=1; st[sp+'_h']+=d['n']/57.6e6
        elif re.search(r'[^\u4e00-\u9fff]',t): st[sp+'_弃_非汉字']+=1
        else: st[sp+'_弃_词表外']+=1; ms.update(x for x in lazy_pinyin(t) if x not in VS)
    open(R+'data/aishell1.jsonl','w').write('\n'.join(out)+'\n'); print({k:round(v,2) for k,v in sorted(st.items())},'词表外',ms.most_common(20),flush=True)
    assert st['train']>115000 and st['dev']>14000 and st['test']>7000,'条数不对'
def aishell3():
    C={}
    pend=[]
    def gen():
        with tarfile.open(R+'dl/a3.tgz','r|gz') as t:
            for m in t:
                if not m.isfile(): continue
                bn=os.path.basename(m.name); sp='test' if '/test/' in '/'+m.name else 'train'
                if bn=='content.txt':
                    for l in t.extractfile(m).read().decode().splitlines():
                        k,_,x=l.partition('\t'); C[k.strip()[:-4]]=x.split()
                elif bn.endswith('.wav') and not bn.startswith('._'):
                    S[bn[:-4]]=sp; yield bn[:-4],t.extractfile(m).read()
    S={}
    def mf(k):
        # 先记原始标注，转写文件可能在 wav 之后出现，由 fix3 统一转标签
        return dict(split=S[k],spk=k[:7])
    write('aishell3',gen(),mf)
    from collections import Counter
    out=[];bad=0;diff=0;tot=0;ms=Counter()
    for l in open(R+'data/aishell3.jsonl').read().splitlines():
        d=json.loads(l); c=C.get(d['id'])
        if not c: bad+=1; ms['无转写']+=1; continue
        ch=''.join(c[0::2]); py=[re.sub(r'\d','',x) for x in c[1::2]]
        s=[]
        for x in py:
            x=FOLD.get(x,x)
            if x in VS: s.append(x)
            elif x.endswith('r') and x[:-1] in VS: s.append(x[:-1])   # 儿化并入前一音节
            else: ms[x]+=1; s=None;break
        if not s: bad+=1; continue
        q=text2syl(ch); tot+=1; diff+= q!=s
        d.update(syl=s,text=ch); out.append(json.dumps(d,ensure_ascii=False))
    open(R+'data/aishell3.jsonl','w').write('\n'.join(out)+'\n'); print('aishell3 可用',len(out),'弃用',bad,'与pypinyin不同的句',diff,'/',tot,'弃因',ms.most_common(20))
def thchs():
    import pyarrow.parquet as pq
    T={}
    def gen():
        for f in('t0','t1'):
            for b in pq.ParquetFile(R+f'dl/{f}.parquet').iter_batches(64):
                for i,r in enumerate(b.to_pylist()):
                    a=next(v for v in r.values() if isinstance(v,dict) and 'bytes' in v)
                    tx=[v for v in r.values() if isinstance(v,str)]
                    k=f"{os.path.basename(a.get('path') or '')}_{len(T)}"; T[k]=max(tx,key=lambda s:len(re.findall('[\u4e00-\u9fff]',s))); yield k,a['bytes']
    def mf(k):
        s=text2syl(re.sub(r'[^\u4e00-\u9fff]','',T[k])); return dict(syl=s,text=re.sub(r'\s','',T[k]),spk=k[:3],split='test') if s else None
    write('thchs',gen(),mf)
if __name__=='__main__': globals()[sys.argv[1]]()
