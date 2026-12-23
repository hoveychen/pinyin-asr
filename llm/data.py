import json,random,re,sys
from pypinyin import lazy_pinyin,Style
import cn2an
SRC=sys.argv[1]      # CrossWOZ 的 test.json
rng=random.Random(7)
SLOTDOM={'餐馆','景点','酒店','地铁','出租'}
def norm(t):
    t=re.sub(r'(\d+)\s*[-~～]\s*(\d+)',r'\1到\2',t)
    t=re.sub(r'\d+(\.\d+)?',lambda m:cn2an.an2cn(m.group()),t)
    return re.sub(r'[^\u4e00-\u9fffa-zA-Z]','',t)
def syl(t,en=None):
    out=[];en=list(en or [])
    for seg in re.findall(r'[a-zA-Z]+|[\u4e00-\u9fff]+',t):
        if seg[0].isascii():
            if en: out+= [s+'1' for s in en.pop(0).split()]
        else: out+=lazy_pinyin(seg,style=Style.TONE3,neutral_tone_with_five=True)
    return out
items=[]
d=json.load(open(SRC)); keys=sorted(d); rng.shuffle(keys)
for k in keys:
    ms=d[k]['messages']; c=[]
    for i,m in enumerate(ms):
        if m['role']!='usr' or re.search('[a-zA-Z]',m['content']): continue
        a=[x for x in m['dialog_act'] if x[0] in('Inform','Request') and x[1] in SLOTDOM]
        if not a or any(re.search('[a-zA-Z]',x[3]) for x in a): continue
        n=norm(m['content'])
        if 6<=len(n)<=45: c.append((i,m,a,n))
    if not c: continue
    i,m,a,n=rng.choice(c)
    ctx=[('用户' if x['role']=='usr' else '助手')+'：'+x['content'] for x in ms[max(0,i-2):i]]
    items.append(dict(id=f'w{len(items)}',set='woz',cat='woz',hz=n,syl=syl(n),gold=[x[:4] for x in a],ctx=ctx))
    if len(items)==120: break
for j,l in enumerate(open('cmds.tsv')):
    p=l.rstrip('\n').split('\t')
    en=p[3].split('|') if len(p)>3 else None
    items.append(dict(id=f'c{j}',set='cmd',cat=p[0],hz=p[1],syl=syl(p[1],en),gold=p[2],ctx=[]))
json.dump(items,open('items.json','w'),ensure_ascii=False,indent=0)
from collections import Counter
print(Counter(x['cat'] for x in items),sum(len(x['syl']) for x in items))
for x in items[:4]+items[-3:]: print(x['hz'],' '.join(x['syl']),x['gold'])
print(Counter((a[0],a[1],a[2]) for x in items if x['set']=='woz' for a in x['gold']).most_common(60))
