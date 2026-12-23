"""real.py run MODEL 条件,.. | score [-v]: 真实识别结果 -> LLM -> 指令判分。条件=写法:模型:测试集, 如 ph:en_ph:en2。
测试集 en2=70 条新英文指令(每条 8 个声音), synp=75 条指令(沿用 trial/trials.json 的 8 个声音), 后缀 _noisy=加噪。需 ../../synth/hyp/{模型}_{测试集}.jsonl"""
import sys,json,re,random,os,collections,glob
import entest as E; from entest import run,score; from concurrent.futures import ThreadPoolExecutor      # entest 会切到本目录
S='../../synth/'; DBL=2; V=set(run.VS); os.makedirs('out3',exist_ok=True)
def rend(h,k):
    """连续英文符号合并进一个方括号; sp 按词首符号断词"""
    o=[];c=[]
    def fl():
        if c: o.append('['+(' '.join(c) if k=='ph' else re.sub(' +',' ',''.join(' '+x[1:] if x[0]=='_' else x[1:] for x in c)).strip())+']'); c.clear()
    for x in h:
        if x[0] in '_+' or x.isupper(): c.append(x)
        else: fl(); o.append(x)
    fl(); return ' '.join(o)
items=score.items; J={}
for l in open(S+'jobs.jsonl'): j=json.loads(l); J[j['id']]=j.get('item')
NEW=[l.rstrip('\n').split('\t') for l in open('new.tsv')]
def gold(t): i=t.rsplit('__',1)[-1]; return NEW[int(i[2:])][1] if i.startswith('en') else items[J[t]]['gold']
def meta(t):
    i=t.rsplit('__',1)[-1]
    if i.startswith('en'): return i,('没学过的词' if HELD[t] else '学过的词'),NEW[int(i[2:])][0]
    x=items[J[t]]; return x['id'],x['cat'],x['hz']
HELD={}
def trials(s):
    if s.startswith('synp'): return json.load(open('../trial/trials.json'))['cmd']
    g=collections.defaultdict(list); r=random.Random(5)
    for d in map(json.loads,open(S+'en2.jsonl')): g[d['item']].append(d['id'])
    R=[[] for _ in range(8)]
    for i in sorted(g):
        for a,t in zip(R,r.sample(sorted(g[i]),8)): a.append(t)
    o=[]
    for L in R: r.shuffle(L); o+=[L[i:i+15] for i in range(0,len(L),15)]
    return o
if os.path.exists(S+'en2.jsonl'): HELD.update({d['id']:d['held'] for d in map(json.loads,open(S+'en2.jsonl'))})
def hyp(m,s): return {h['id']:h['hyp'] for h in map(json.loads,open(S+f'hyp/{m}_{s}.jsonl'))}
def main(m,C):
    jobs=[(*c.split(':'),b,ids) for c in C for b,ids in enumerate(trials(c.split(':')[2]))]; H={c:hyp(*c.split(':')[1:]) for c in C}
    def job(a):
        k,mo,s,b,ids=a; fn=f'out3/{m}__{k}__{mo}__{s}__{b}.json'
        if os.path.exists(fn): return 0
        al={f'q{i}':t for i,t in enumerate(ids)}; res={}; cost=0; h=H[f'{k}:{mo}:{s}']
        for _ in range(3):
            try: txt,x=run.call(m,E.sysp(k),'\n'.join(f"id={q}\n  {rend(h[t],k) or '（无声）'}" for q,t in al.items())); cost+=x
            except Exception as e: print(repr(e)[:150]); continue
            for l in txt.splitlines():
                try: j=json.loads(l.strip().rstrip(',')); res.setdefault(al[j['id']],j)
                except Exception: pass
            if len(res)==len(ids): break
        if len(res)==len(ids): json.dump(res,open(fn,'w'),ensure_ascii=False)
        else: print('缺',fn,len(res),'/',len(ids))
        return cost
    with ThreadPoolExecutor(int(os.environ.get('W','8'))) as ex: print(m,C,'批',len(jobs),'费用 %.2f'%sum(ex.map(job,jobs)))
def ci(g):
    r=random.Random(0); ks=sorted(g); b=[]
    for _ in range(2000): q=[g[r.choice(ks)] for _ in ks]; b.append(100*sum(x[0] for x in q)/sum(x[1] for x in q))
    b.sort(); return f'[{b[50]:.0f}-{b[1949]:.0f}]'
def report():
    R=collections.defaultdict(dict)
    for f in glob.glob('out3/*.json'): m,k,mo,s,_=os.path.basename(f)[:-5].split('__'); R[s,m,k+':'+mo].update(json.load(open(f)))
    OK={}
    for key,D in sorted(R.items()):
        g=collections.defaultdict(lambda:[0,0]); c=collections.defaultdict(lambda:[0,0]); bad=unk=0; w=collections.Counter()
        for t,h in D.items():
            a=str(h.get('act','')); o=int(bool(score.cmd(gold(t),a,1))); it,cat,tx=meta(t); OK[(*key,t)]=o
            for q in [cat]+(['纯中文'] if cat in('short','entity') else [])+(['单字'] if len(tx)==1 else []): c[q][0]+=o; c[q][1]+=1
            g[it][0]+=o; g[it][1]+=1
            if not o: u=not a or a.startswith('unknown'); unk+=u; bad+=not u; w[tx,h.get('text',''),a]+=1
        n=len(D); print(*key,f'n={n} 正确 {100*sum(OK[(*key,t)] for t in D)/n:.1f}',ci(g),f'做错动作 {100*bad/n:.1f} 没听懂 {100*unk/n:.1f}',{q:f'{100*a/b:.1f} (n={b})' for q,(a,b) in sorted(c.items())})
        if '-v' in sys.argv: print('   ',w.most_common(15))
    print('== 配对差')
    ks=sorted(R)
    for i,a in enumerate(ks):
        for b in ks:
            if a[:2]==b[:2] and a[2]<b[2]:
                T=set(R[a])&set(R[b])
                for nm in ('全部',*sorted({meta(t)[1] for t in T})):
                    g=collections.defaultdict(lambda:[0,0])
                    for t in T:
                        if nm in('全部',meta(t)[1]): x=g[meta(t)[0]]; x[0]+=OK[(*b,t)]-OK[(*a,t)]; x[1]+=1
                    print(*a[:2],a[2],'→',b[2],nm,'%+.1f'%(100*sum(v[0] for v in g.values())/sum(v[1] for v in g.values())),ci(g))
if __name__=='__main__':
    if sys.argv[1]=='score': report()
    else: main(sys.argv[2],sys.argv[3].split(','))
