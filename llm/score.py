import json,glob,re,sys,random
from pypinyin import lazy_pinyin
items={x['id']:x for x in json.load(open('items.json'))}
def nv(v):
    v=re.sub(r'[^\w.\-]','',str(v)).lower().replace('_',''); return v
def py(v): return ''.join(lazy_pinyin(re.sub(r'(店|分店)$','',nv(v))))
def veq(a,b,ph=False):
    a,b=(py(a),py(b)) if ph else (nv(a),nv(b))
    return a==b or (min(len(a),len(b))>=2 and (a in b or b in a))
def f1(g,h,lv):
    h=[x for x in h if isinstance(x,list) and len(x)>=3]; h=[x+['']*(4-len(x)) for x in h]; used=set();tp=0
    for a in g:
        for i,b in enumerate(h):
            if i in used or list(map(str,a[:3]))!=list(map(str,b[:3])): continue
            if lv==0 or a[0]=='Request' or veq(a[3],b[3],lv==2): used.add(i);tp+=1;break
    return tp,len(g),len(h)
AL={'杰克':'jack','丽莎':'lisa','莉莎':'lisa','凯文':'kevin','托尼':'tony','泰勒':'taylor','泰勒斯威夫特':'taylor','taylorswift':'taylor','powerpoint':'ppt','谷歌浏览器':'chrome','油管':'youtube','生日快乐':'happybirthday','苹果':'apple','香蕉':'banana','bluetooth':'蓝牙'}
def cmd(g,h,ph):
    h=str(h)
    if g=='deny' and h=='cancel': h='deny'      # 不用了/不要 判成取消，效果等同
    h='|'.join(AL.get(nv(x),x) for x in h.split('|'))
    g=g.split('|');h=str(h).split('|');n=max(len(g),len(h));g+=['']*(n-len(g));h+=['']*(n-len(h))
    if g[0]!=h[0]: return 0
    for a,b in zip(g[1:],h[1:]):
        if a==b: continue
        if not a and b: 
            return 0
        if not (py(a)==py(b) if ph else nv(a)==nv(b)): return 0
    return 1
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        p,d[0]=d[0],i
        for j,y in enumerate(b,1): p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(x!=y))
    return d[-1]
def load(m,n):
    r={}
    for f in glob.glob(f'out/{m}__{n}__*.json'): r.update(json.load(open(f)))
    return r
if __name__=='__main__':
    m=sys.argv[1]; names=sys.argv[2].split(',')
    print('cond     | woz 结构F1 值F1 值F1(同音算对) 字错率 | 指令全对: 短 实体 混说 合计 | 同音算对 短 实体 混说 合计 | 缺')
    for n in names:
        r=load(m,n); T=[[0,0,0] for _ in range(3)];e=t=0;c={k:[] for k in('short','entity','mixed')};cp={k:[] for k in c};miss=0
        for k,it in items.items():
            if (it['set']=='cmd' and 'ctx' in n) or (it['set']=='woz' and 'list' in n): continue
            h=r.get(k); miss+=h is None; h=h or {}
            if it['set']=='woz':
                for lv in range(3):
                    for i,v in enumerate(f1(it['gold'],h.get('acts') or [],lv)): T[lv][i]+=v
                z=lambda s:re.sub(r'[^\u4e00-\u9fff]','',s); e+=ed(it['hz'],z(h.get('text','')));t+=len(it['hz'])
            else: c[it['cat']].append(cmd(it['gold'],h.get('act',''),0)); cp[it['cat']].append(cmd(it['gold'],h.get('act',''),1))
        F=[2*a/(b+d) if b+d else 0 for a,b,d in T]; pc=lambda q:' '.join(f'{100*sum(v)/max(1,len(v)):5.1f}' for v in list(q.values())+[sum(q.values(),[])])
        print(f'{n:8} | '+' '.join(f'{100*x:5.1f}' for x in F),f'{100*e/max(t,1):5.1f} | {pc(c)} | {pc(cp)} | {miss}')
