"""判分沿用 score.py(同音算对); 区间按指令重采样; 按类别/音节数/做错动作 vs 没听懂"""
import json,glob,random,collections,sys
from score import items,cmd,f1,AL
J={json.loads(l)['id']:json.loads(l) for l in open('../synth/jobs.jsonl')}; N={'v1':'第一版','v2':'新版','v2n':'新版加噪','qw':'大识别模型'}
def ci(g):
    r=random.Random(0); ks=sorted(g); b=[]
    for _ in range(2000): s=[g[r.choice(ks)] for _ in ks]; b.append(100*sum(x[0] for x in s)/sum(x[1] for x in s))
    b.sort(); return f'[{b[50]:.0f}-{b[1949]:.0f}]'
S={}
for m in('claude-haiku-5-5','claude-sonnet-5-6'):
    for c in N:
        R={}; [R.update(json.load(open(f))) for f in glob.glob(f'out2/{m}__{c}__*.json')]
        g=collections.defaultdict(lambda:[0,0]); k=collections.defaultdict(lambda:[0,0]); bad=unk=n=0; T=[0,0,0]; w=collections.Counter()
        for t,h in R.items():
            it=items[J[t]['item']]
            if it['set']=='woz':
                for i,v in enumerate(f1(it['gold'],h.get('acts') or [],2)): T[i]+=v
                continue
            a=str(h.get('act','')); o=cmd(it['gold'],a,1); S[m,c,t]=o; n+=1
            ln=len(it['syl']); src=t.split('_')[0]
            for q in(it['cat'],'≤2音节' if ln<=2 else '3-7' if ln<8 else '≥8','声音:'+src): k[q][0]+=o; k[q][1]+=1
            g[it['id']][0]+=o; g[it['id']][1]+=1
            if not o: unk+=a.startswith('unknown') or not a; bad+=not(a.startswith('unknown') or not a); w[it['hz'],h.get('text',''),a]+=1
        if not n: continue
        print(m[7:],N[c],f'n={n}','正确 %.1f'%(100*sum(v[0] for v in g.values())/n),ci(g),'做错动作 %.1f 没听懂 %.1f'%(100*bad/n,100*unk/n),{q:round(100*a/b,1) for q,(a,b) in sorted(k.items())},'对话F1 %.1f'%(200*T[0]/max(1,T[1]+T[2])))
        if c in('v2',) or '-v' in sys.argv: print('   常见错',w.most_common(12))
    for a,b in(('v1','v2'),('v2','qw'),('v2','v2n')):
        g=collections.defaultdict(lambda:[0,0])
        for (mm,c,t),o in S.items():
            if mm==m and c==a and (m,b,t) in S: g[J[t]['item']][0]+=S[m,b,t]-o; g[J[t]['item']][1]+=1
        if g: print('  配对差',N[a],'→',N[b],'%+.1f'%(100*sum(v[0] for v in g.values())/sum(v[1] for v in g.values())),ci(g))
print('== 纯中文指令(短+实体)')
for m in('claude-haiku-5-5','claude-sonnet-5-6'):
    G={}
    for c in N:
        g=collections.defaultdict(lambda:[0,0])
        for (mm,cc,t),o in S.items():
            if mm==m and cc==c and items[J[t]['item']]['cat']!='mixed': g[J[t]['item']][0]+=o; g[J[t]['item']][1]+=1
        G[c]=g; print(m[7:],N[c],sum(v[1] for v in g.values()),'%.1f'%(100*sum(v[0] for v in g.values())/max(1,sum(v[1] for v in g.values()))),ci(g))
    for a,b in(('v1','v2'),('v2','v2n')): d={k:[G[b][k][0]-G[a][k][0],G[a][k][1]] for k in G[a]}; print('  差',N[a],N[b],'%+.1f'%(100*sum(v[0] for v in d.values())/sum(v[1] for v in d.values())),ci(d))
