"""ramc.py DIR SPLIT NAME [--dry]: RAMC(真人随口对话, 单声道混录) 按时间戳切句 -> data/NAME.{bin,jsonl}
剔除: 抢话[+] 听不清[*] 笑声等标记、与邻句时间重叠、采集方固定开场白、<0.35s 或 >15s、注音出词表。前后优先用真实空隙补, 不够再补底噪。
test 只留纯中文; 训练保留 words.json 里有的英文词。儿化的「儿」并入前一音节(与 AISHELL-3 标注一致)。"""
import paths
import sys,re,glob,json,os,collections,random,hashlib
from multiprocessing import Pool
import numpy as np
R=paths.R
try: from lab import lab
except ImportError: sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../text')); from lab import lab
W=set(json.load(open(R+'src/words.json')))
KEEP=re.compile('(?<=[女婴幼孤少胎男孙健宠生侄产])儿|儿(?=[子童女媳歌科时孙戏])')
def erhua(t):
    k={m.start() for m in KEEP.finditer(t)}; return ''.join(c for i,c in enumerate(t) if c!='儿' or i in k or i==0 or not '\u4e00'<=t[i-1]<='\u9fff')
def parse(f):
    o=[]
    for l in open(f,encoding='utf-8-sig'):
        p=l.rstrip('\r\n').split('\t'); a,b=map(float,p[0][1:-1].split(',')); o.append((a,b,p[1],p[2],p[3]))
    return sorted(o)
def one(a):
    f,sp=a; st=collections.Counter(); bad=collections.Counter(); X=[]; Z=[]; k=os.path.basename(f)[:-4]; Q=parse(f); g=random.Random(int(hashlib.md5(k.encode()).hexdigest()[:8],16)); rg=np.random.default_rng(g.randrange(2**31))
    wav=None
    if not DRY:
        import soundfile as sf
        wav,sr=sf.read(f.replace('/txt/','/wav/')[:-4]+'.wav',dtype='int16'); assert sr==16000 and wav.ndim==1,(k,sr,wav.shape)
    for i,(a,b,s,m,t) in enumerate(Q):
        if s=='G00000000': st['非人声']+=1; continue
        L=max((q[1] for q in Q[max(0,i-8):i]),default=0); N=min((q[0] for q in Q[i+1:i+9]),default=1e9)
        c='标记' if '[' in t or '<' in t else '重叠' if L>a+.02 or N<b-.02 else '开场白' if '爱数智慧' in t or '语音采集' in t else '时长' if not .35<=b-a<=15 else ''
        if not c and re.search(r'[0-9０-９]',t): c='数字'
        if not c and sp=='test' and re.search('[A-Za-z]',t): c='英文'
        if c: st[c]+=1; continue
        y=lab(erhua(re.sub(r'(?<=[A-Z]) (?=[A-Z]\b)','，',t)))
        if not y or any(z[0]=='@' and z[1:] not in W for z in y): st['注不出']+=1; bad[t if len(t)<12 else t[:12]]+=1; continue
        r=dict(id=f'ramc_{k}_{i}',spk=s,sex=m[0],conv=k,text=re.sub(r'\s','',t),syl=y,split=sp); st['留']+=1; st['留秒']+=b-a; st['含英文']+=any(z[0]=='@' for z in y)
        if wav is not None:
            w0,w1=(.3,.3) if sp=='test' else (g.uniform(.05,.4),g.uniform(.05,.4)); e0=min(w0,max(0,a-L)/2); e1=min(w1,max(0,N-b)/2)
            x=wav[int((a-e0)*16000):int((b+e1)*16000)].astype('f4'); p0,p1=int((w0-e0)*16000),int((w1-e1)*16000); fl=max(3.,min(60.,np.percentile(np.abs(x),10)*1.2)) if len(x) else 3.
            x=np.concatenate([rg.normal(0,fl,p0),x,rg.normal(0,fl,p1)]); Z.append(np.clip(x,-32768,32767).astype('<i2')); r['n']=len(x)
        X.append(r)
    return X,Z,st,bad
if __name__=='__main__':
    DRY='--dry' in sys.argv; d,sp,name=sys.argv[1:4]; F=sorted(glob.glob(d+'/txt/*.txt')); st=collections.Counter(); bad=collections.Counter(); off=0; S=set(); X=[]
    fb=None if DRY else open(R+f'data/{name}.bin','wb')
    with Pool(8) as p:
        for x,z,a,b in p.imap(one,[(f,sp) for f in F]):
            st+=a; bad+=b
            for r,w in zip(x,z or [None]*len(x)):
                if w is not None: r['off']=off; off+=len(w); fb.write(w.tobytes())
                X.append(r); S.add(r['spk'])
    assert len({r['id'] for r in X})==len(X)
    print(len(F),'段对话',dict(st),'%.1fh'%(st['留秒']/3600),'人',len(S)); print('注不出',bad.most_common(25)); print('儿',collections.Counter(m for r in X for m in re.findall('.儿.?',r['text']) if 'er' in r['syl']).most_common(30))
    print('常见音',collections.Counter(' '.join(r['syl']) for r in X if len(r['syl'])<3).most_common(20))
    for r in random.Random(0).sample(X,min(8,len(X))): print(r['text'],' '.join(r['syl']))
    if not DRY: open(R+f'data/{name}.jsonl','w').write('\n'.join(json.dumps(r,ensure_ascii=False) for r in X)+'\n')
