"""build2.py -> jobs.jsonl"""
import json,random,re,collections; from lab import lab
r=random.Random(20261223); P=json.load(open('pool.json')); O=json.load(open('oov.json')); S=open('sids.txt').read().split(); st=collections.Counter()
def fixw(t):                          # 按字母念的词转大写; 读不准的丢掉; Wi Fi 合并
    t=re.sub(r'\b[Ww]i [Ff]i\b','wifi',t); o=[]
    for w in t.split(' '):
        v=O.get(w)
        if v=='SKIP': return None
        o.append(w.upper() if v=='LETTERS' else w if w.isupper() or not re.match('[A-Za-z]',w) else w.lower())
    return ' '.join(o)
E={k[3:]:[x for x in map(fixw,v) if x] for k,v in P.items() if k[:3]=='en_'}; J=[]
def add(t,c):
    t=fixw(t); y=lab(t) if t else None
    if not y: st['弃 '+c]+=1; return
    J.append(dict(id=f't{len(J):06d}',sid=r.choice(S),cat=c,text=t,syl=y)); st[c]+=1
for _ in range(2): [add(t,'mix') for t in P['mix']]
use=dict(app=('app app brand movie tech',4500),name=('name',3500),music=('song song artist',3500),word=('freq freq freq freq daily tech city phrase',7000),thing=('brand tech daily phrase freq movie',3500)); q={}
def nxt(k):                           # 每类词轮着用完再重来, 覆盖尽量多的词
    if not q.get(k): q[k]=E[k][:]; r.shuffle(q[k])
    return q[k].pop()
for k,(cs,n) in use.items():
    for _ in range(n): add(r.choice(P['tpl_'+k]).replace('X',nxt(r.choice(cs.split()))),'tpl_'+k)
for _ in range(3000): add(nxt(r.choice('song phrase freq freq daily name app tech'.split())),'en_only')
for _ in range(2): [add(t,'zh') for t in P['zh']]
for t in P['short']: [add(t,'short%d'%min(3,len(t))) for _ in range({1:12,2:4}.get(len(t),2))]
from build1x import key,BAN
assert not [j for j in J if key(j['text']) in BAN]
W=collections.Counter(w for j in J for w in j['syl'] if w[0]=='@'); print(dict(st),'总',len(J),'英文词',len(W),'声音',len({j['sid'] for j in J})); H=json.load(open('heldout.json'))['words']; print('留出词泄漏',[w for w in H if W.get('@'+w)])
c=collections.defaultdict(collections.Counter)
for j in J:
    t=re.sub('[^\u4e00-\u9fff]','',j['text']); y=[x for x in j['syl'] if x[0]!='@']
    if len(t)==len(y): [c[a].update([b]) for a,b in zip(t,y)]
print('多音字',{a:dict(v) for a,v in sorted(c.items(),key=lambda x:-sum(x[1].values())) if len(v)>1})
open('jobs.jsonl','w').write('\n'.join(json.dumps(j,ensure_ascii=False) for j in J)+'\n')
