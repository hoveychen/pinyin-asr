"""合成 vs 真人 校准; 指令音节错误率; 质检"""
import paths
import json,re,collections,numpy as np,sys
import paths; from pypinyin import lazy_pinyin
from ana_ed import ed
R=paths.R; L=lambda p:[json.loads(l) for l in open(R+p)]
M={d['id']:d for d in L('data/synp.jsonl')}; f=lambda x:{'shei':'shui','dei':'de'}.get(x,x)
try:
    import cn2an; num=lambda t:re.sub(r'\d+',lambda m:cn2an.an2cn(m.group()),t)
except ImportError: num=None
H={(m,s):{h['id']:h['hyp'] for h in L(f'runs/{m}/hyp_{s.replace("syn","synp") if s in("syn","syn_noisy") else s}.jsonl')} for m in('full1','cv1') for s in('syn','synreal','syn_noisy','synreal_noisy')}
for s in('syn','synreal'):
    q={}
    for k in(0,1):
        for h in L(f'synth/qw_{s}_{k}.jsonl'): q[h['id']]=[*map(f,lazy_pinyin(re.sub(r'[^\u4e00-\u9fff]','',(num(h['hz']) if num else h['hz']).replace('调到','条到'))))]
    H['qw',s]=q
def ser(P,ids,by='sid'):
    c=collections.defaultdict(lambda:np.zeros(1+len(P)))
    for i in ids: r=M[i]['syl']; c[M[i][by]]+=[len(r)]+[ed(r,p[i]) for p in P]
    v=np.array(list(c.values())); g=np.random.default_rng(0).integers(len(v),size=(2000,len(v))); t=v[g].sum(1); e=100*v[:,1:].sum(0)/v[:,0].sum()
    o=[f'{x:.2f}' for x in e]
    if len(P)==2: o.append('差 %+.2f [%+.2f,%+.2f]'%(e[1]-e[0],*np.percentile(100*(t[:,2]-t[:,1])/t[:,0],[2.5,97.5])))
    return len(ids),' '.join(o)
real=[i for i in M if M[i]['set']=='real']; print('cn2an',bool(num))
print('== 校准: 真人 vs 合成 (同人同句)')
src=lambda i:M[i]['sid'].split('_')[0]
for m in('full1','cv1','qw'):
    print(m,'全部',ser([H[m,'synreal'],H[m,'syn']],real),{k:ser([H[m,'synreal'],H[m,'syn']],[i for i in real if src(i)==k])[1] for k in('cv','a3new','thchs','aishell1')})
    if m!='qw': print(m,'加噪',ser([H[m,'synreal_noisy'],H[m,'syn_noisy']],real))
print('== 指令/对话 第一版 vs 新版; 大模型')
for nm,ids in(('短指令',[i for i in M if M[i].get('cat')=='short']),('含人名地名歌名',[i for i in M if M[i].get('cat')=='entity']),('对话',[i for i in M if M[i]['set']=='woz'])):
    print(nm,'安静',ser([H['full1','syn'],H['cv1','syn']],ids),'加噪',ser([H['full1','syn_noisy'],H['cv1','syn_noisy']],ids),'大模型',ser([H['qw','syn']],ids))
    for k in('cv','a3new','thchs','aishell1'): print('   ',k,ser([H['full1','syn'],H['cv1','syn']],[i for i in ids if src(i)==k]))
c=[i for i in M if M[i].get('cat')in('short','entity')]; it=collections.defaultdict(lambda:[0,0,0,0,0])
for i in c:
    q=it[M[i]['text']]; q[0]+=1; r=M[i]['syl']
    for k,p in enumerate((H['full1','syn'],H['cv1','syn'],H['cv1','syn_noisy'],H['qw','syn'])): q[k+1]+=p[i]==r
print('整句全对率: 第一版 新版 新版加噪 大模型',[round(100*sum(q[k] for q in it.values())/len(c),1) for k in(1,2,3,4)])
print('大模型最常错的指令(疑似合成念错)',[(t,f'{q[4]}/{q[0]}') for t,q in sorted(it.items(),key=lambda x:x[1][4])[:12]])
print('新版最常错的指令',[(t,f'{q[2]}/{q[0]}') for t,q in sorted(it.items(),key=lambda x:x[1][2])[:14]])
sp=collections.defaultdict(lambda:[0,0])
for i in c: q=sp[M[i]['sid']]; q[0]+=len(M[i]['syl']); q[1]+=ed(M[i]['syl'],H['cv1','syn'][i])
v=sorted((round(100*b/a,1),k) for k,(a,b) in sp.items()); print('说话人 最好/中位/最差',v[:3],v[30],v[-6:])

mx=[i for i in M if M[i].get('cat')=='mixed']; print('含英文的指令(参考为手写近似拼音,仅参考)',ser([H['full1','syn'],H['cv1','syn']],mx))
print('输出为空: 第一版/新版/新版加噪',[(k,sum(not H[k,s][i] for i in c)) for k,s in(('full1','syn'),('cv1','syn'),('cv1','syn_noisy'))],len(c))
for a,b in((1,1),(2,2),(3,4),(5,7),(8,99)): print('音节数',a,b,ser([H['full1','syn'],H['cv1','syn']],[i for i in M if M[i]['set'] in('cmd','woz') and M[i].get('cat')!='mixed' and a<=len(M[i]['syl'])<=b]))
print('真人短句(<8音节)校准',ser([H['full1','synreal'],H['cv1','synreal']],[i for i in real if len(M[i]['syl'])<8]),'合成同句',ser([H['full1','syn'],H['cv1','syn']],[i for i in real if len(M[i]['syl'])<8]))
