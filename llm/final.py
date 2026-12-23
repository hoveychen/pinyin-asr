import random,score,run,sys
S=score;I=S.items
def items(st): return [k for k,v in I.items() if v['set']==st]
def ci(v,seedgroups):
    r=random.Random(0);ks=list(seedgroups);b=[]
    for _ in range(1000):
        s=[seedgroups[r.choice(ks)] for _ in ks]; f=sum(s,[]); b.append(sum(f)/len(f))
    b.sort(); return f'{100*b[25]:.0f}-{100*b[975]:.0f}'
for m in('claude-haiku-5-5','claude-sonnet-5-6'):
    print('=='+m); print('cond     n  指令正确% [95%CI] 短/实体/混说 | 做错动作% 未听懂% | 对话 结构F1 值F1 值F1同音 字错率')
    for n in['hz','tone0','plain0','list0','plain5','list5','plain10','tone10','cand10','list10','plain20','list20','hzctx','ctx0','ctx10','ctx20']:
        rs=[S.load(m,n)]
        if S.load(m,n+'s2'): rs.append(S.load(m,n+'s2'))
        if not rs[0]: continue
        g={};cat={};bad=unk=N=0;miss=0
        T=[[0,0,0] for _ in range(3)];e=t=0;hasw='w0' in ''.join(rs[0]) and any(k[0]=='w' for k in rs[0])
        for r in rs:
            if any(k[0]=='c' for k in r):
                for k in items('cmd'):
                    if k not in r: miss+=1; continue
                    a=str(r[k].get('act',''));o=S.cmd(I[k]['gold'],a,1); g.setdefault(k,[]).append(o);cat.setdefault(I[k]['cat'],[]).append(o);N+=1
                    if not o:
                        if a.split('|')[0] in('unknown','','null','None'): unk+=1
                        else: bad+=1
            if any(k[0]=='w' for k in r):
                for k in items('woz'):
                    if k not in r: miss+=1; continue
                    for lv in range(3):
                        for i,v in enumerate(S.f1(I[k]['gold'],r[k].get('acts') or [],lv)): T[lv][i]+=v
                    z=S.re.sub(r'[^\u4e00-\u9fff]','',r[k].get('text') or ''); e+=S.ed(I[k]['hz'],z);t+=len(I[k]['hz'])
        L=f'{n:8}'
        if N:
            f=sum(g.values(),[]); L+=f'{N:4} {100*sum(f)/N:5.1f} [{ci(f,g)}] '+'/'.join(f'{100*sum(v)/len(v):.0f}' for v in(cat['short'],cat['entity'],cat['mixed']))+f' | {100*bad/N:.0f} {100*unk/N:.0f}'
        if t: L+=' | '+' '.join(f'{100*2*a/(b+c):.1f}' for a,b,c in T)+f' {100*e/t:.1f}'
        print(L,'缺',miss)
import hashlib
for p in(.05,.1,.2):
    e=N=te=0
    for sd in('','s2'):
        for it in I.values():
            r=random.Random(hashlib.md5(f"{it['id']}|{p}{sd}".encode()).hexdigest()); c=run.corrupt(it['syl'],p,r)
            e+=S.ed([s[:-1] for s in it['syl']],[x[0] for x in c]); te+=S.ed(it['syl'],[x[0]+x[1] for x in c]); N+=len(it['syl'])
    print('名义',p,'实际无调音节错误率',round(100*e/N,1),'带调',round(100*te/N,1))
