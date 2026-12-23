"""build1.py: 汇总素材 -> pool.json {类:[文本]} , words.txt 全部英文词, oov.txt 词典没有的词"""
import re,glob,json,collections,cmudict
D=cmudict.dict(); import g2p
norm=lambda t:re.sub(r'\s+',' ',re.sub(r"[^A-Za-z\u4e00-\u9fff' ]",' ',re.sub(r'([A-Za-z])([\u4e00-\u9fff])',r'\1 \2',re.sub(r'([\u4e00-\u9fff])([A-Za-z])',r'\1 \2',t)))).strip()
key=lambda t:re.sub(r'[^a-z\u4e00-\u9fff]','',t.lower())
TE=[l.split('\t')[1] for l in open('../llm/cmds.tsv')]; NW=[l.split('\t')[0] for l in open('../llm/en/new.tsv')]
BAN={key(t) for t in TE+NW if len(key(t))>=3}|{key(x['hz']) for x in json.load(open('../llm/items.json')) if x['set']=='woz'}
HO=[' '.join(re.findall('[a-z ]+',t)).strip() for t in NW[1::2]]; HK={key(h) for h in HO}; HW={w for h in HO for w in h.split() if len(h.split())==1 or w in('jingle','bells','california','bieber','coldplay')}
json.dump(dict(held=HO,words=sorted(HW)),open('heldout.json','w'),ensure_ascii=False); print('留出英文',len(HO),HO)
def rd(p): return [norm(l) for f in sorted(glob.glob(f'raw/{p}*.txt')) for l in open(f) if not re.search(r'\d',l)]
P={k:rd(k) for k in('mix','zh','short')}; P|={f:rd(f) for f in{'_'.join(re.sub(r'.*/|\.txt','',f).split('_')[:2]) for f in glob.glob('raw/en_*')}}; T={f:rd(f) for f in('tpl_app','tpl_name','tpl_music','tpl_word','tpl_thing')}
P['en_freq']=[w for w in open('freq.txt').read().split() if D.get(w)]
bad=collections.Counter()
def ok(t):
    ws=t.lower().split()
    if not t or key(t) in BAN: bad['测试原句']+=1; return 0
    if any(w in HW for w in ws) or any(h in key(t) for h in HK if len(h)>5): bad['留出词']+=1; return 0
    return 1
for k in P: P[k]=[t for t in dict.fromkeys(P[k]) if ok(t)]
P['zh']=[t for t in P['zh'] if not re.search('[A-Za-z]',t)]; P['short']=[t for t in P['short'] if re.fullmatch(r'[\u4e00-\u9fff]{1,5}',t)]; P['mix']=[t for t in P['mix'] if re.search('[A-Za-z]',t) and len(t)<60]
for k in T: P[k]=[t for t in dict.fromkeys(T[k]) if t.split().count('X')==1 and not re.search('[A-WYZa-z]',t)]
json.dump(P,open('pool.json','w'),ensure_ascii=False,indent=0); print({k:len(v) for k,v in P.items()},dict(bad))
W=collections.Counter(w for k,v in P.items() if k[:3] in('mix','en_') for t in v for w in t.split() if re.match('[A-Za-z]',w)); AC=[w for w in W if w.isupper()]
O=[w for w in W if not w.isupper() and not D.get(w.lower()) and w.lower() not in g2p.SP]; print('英文词',len(W),'缩写',len(AC),AC[:40],'词典外',len(O),O[:60])
open('oov.txt','w').write('\n'.join(O)+'\n'); print('全大写但很长',[w for w in AC if len(w)>5])
