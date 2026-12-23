"""qcsel.py: 按 Qwen3-ASR 识别结果剔除念错的合成语音 -> synth2/keep.json。看参考里有多少音被念出来(最长公共子序列, 忽略平翘舌/前后鼻音)"""
import paths
import sys,json,re,glob,collections; import paths; from pypinyin import lazy_pinyin
from lab import zh
D=paths.R+'synth2/'; N='零一二三四五六七八九'
def num(m):
    n=int(m.group())
    if n<10: return N[n]
    if n<100: return ('' if n<20 else N[n//10])+'十'+(N[n%10] if n%10 else '')
    if n<1000: return N[n//100]+'百'+(('' if n%100>9 else '零')+num(re.match(r'\d+',str(n%100))) if n%100 else '')
    return ''.join(N[int(c)] for c in m.group())
fz=lambda s:re.sub('ng$','n',re.sub('^([zcs])h',r'\1',s)).replace('hun','fen') if s!='hun' else s
P=lambda t:[fz(x) for x in zh(re.sub('[^\u4e00-\u9fff]','',re.sub(r'\d{1,6}',num,t.replace('%',''))))]; L=lambda t:re.sub('[^a-z]','',t.lower())
def lcs(a,b):
    d=[0]*(len(b)+1)
    for x in a:
        p=0
        for j,y in enumerate(b,1): p,d[j]=d[j],max(d[j],d[j-1],p+(x==y))
    return d[-1]
if __name__=='__main__':
    Q={h['id']:h['hz'] for f in glob.glob(D+'tr.qw_*.jsonl') for h in map(json.loads,open(f))}; st=collections.defaultdict(collections.Counter); K=[]; bad=collections.defaultdict(list); hrs=0
    for d in map(json.loads,open(D+'tr.jsonl')):
        q=Q.get(d['id']); c=d['cat']; st[c]['n']+=1
        if q is None: st[c]['空']+=1; continue
        a,b,e,f=P(d['text']),P(q),L(d['text']),L(q); r=lcs(a,b)/max(1,len(a)); s=lcs(e,f)/max(1,len(e)); ex=len(b)-lcs(a,b); dur=d['n']/16000; m=len(d['syl'])
        ok=(r==1 and ex==0 if len(a)<=3 else r>=.8 and ex<=.3*len(a)) if not e else (s>=.5 if not a else r>=.75 and (s>=.4 or ex>=1 and s<.4 and len(e)<=12))
        ok&=dur<1.5+.9*m
        if ok: K.append(d['id']); st[c]['留']+=1; hrs+=dur/3600; st[c]['英文全对']+=bool(e) and s==1
        else: bad[c].append((d['text'],q))
    json.dump(K,open(D+'keep.json','w')); print('留',len(K),'%.1fh'%hrs)
    import random
    for c,v in st.items(): print(c,dict(v),'%.3f'%(v['留']/v['n']),random.Random(1).sample(bad[c],min(6,len(bad[c]))))
