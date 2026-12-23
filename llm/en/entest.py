"""entest.py MODEL 条件,..: 条件=写法(py/ph/sp)+错误率。90 条含英文指令"""
import sys,json,re,random,os,hashlib
sys.path[:0]=['..','.']; os.chdir(os.path.dirname(os.path.abspath(__file__))); d=os.getcwd(); os.chdir('..'); import run,score; from concurrent.futures import ThreadPoolExecutor
os.chdir(d); from pypinyin import lazy_pinyin; import g2p
A=[]
for l in open('../cmds.tsv'):
    p=l.rstrip('\n').split('\t')
    if p[0]=='mixed': A.append((p[1],p[2],'old'))
for l in open('new.tsv'): A.append((*l.rstrip('\n').split('\t'),'new'))
NB=dict(AA='AH AO AE',AE='EH AY AA',AH='AA ER EH',AO='OW AA',AW='AO AA',AY='AE EY',EH='AE EY IH',ER='AH EH',EY='EH IY',IH='IY EH',IY='IH EY',OW='AO UW',OY='AO',UH='UW AH',UW='UH OW',B='P D',CH='SH JH',D='T B',DH='D Z',F='V HH',G='K D',HH='F',JH='CH ZH',K='G T',L='R N W',M='N',N='M NG L',NG='N',P='B T',R='L W',S='TH Z SH',SH='S CH',T='D K',TH='S F',V='W F B',W='V',Y='IY',Z='S DH',ZH='SH R')
NB={k:v.split() for k,v in NB.items()}; LT={c:'aeiou' if c in 'aeiou' else 'bcdfghjklmnpqrstvwxyz' for c in 'abcdefghijklmnopqrstuvwxyz'}
LT.update(c='ks',k='cg',s='cz',z='s',f='pv',v='fw',b='p',p='b',t='d',d='t',l='r',r='l',m='n',n='m',g='jk',j='g')
def cor(seq,p,r,nb):
    o=[]
    for x in seq:
        if r.random()<p:
            k=r.random()
            if k<.65: o.append(r.choice(nb[x]))
            elif k<.80: o.append(r.choice(list(nb)))
            elif k<.92: pass
            else: o+= [x,r.choice(list(nb))]
        else: o.append(x)
    return o
def seg(t): return re.findall(r'[a-z][a-z ]*[a-z]|[a-z]|[\u4e00-\u9fff]+',t)
def rend(t,k,p,seed):
    r=random.Random(hashlib.md5(f'{t}|{k}|{p}|{seed}'.encode()).hexdigest()); o=[]
    pc=lambda sy:[h for h,*_ in run.corrupt([s+'1' for s in sy],p,r)] if p else sy
    for s in seg(t):
        if s[0]>='一': o+=pc(lazy_pinyin(s)); continue
        ws=s.split(); ph=[x for w in ws for x in g2p.word(w)]
        if k=='py': o+=pc([y for w in ws for y in g2p.pin(g2p.word(w),run.VS)])
        elif k=='ph': o.append('['+' '.join(cor(ph,p,r,NB) if p else ph)+']')
        else: o.append('['+' '.join(''.join(cor(w,p,r,LT)) if p else w for w in ws)+']')
    return ' '.join(o)
EXP={'py':'英文词也会被写成相近的拼音，请还原成英文。','ph':'英文词写在方括号里，用 ARPAbet 音素表示（没有重音，多个单词连在一起），请还原成英文单词。','sp':'英文词写在方括号里，直接是字母拼写，可能拼错，请还原成正确的英文单词。'}
def sysp(k): return run.CMD+'\n'+run.IN['plain']+run.ERR.replace('英文词也会被写成相近的拼音。',EXP[k])+run.LIST+'\n各条互不相关。只输出 JSON Lines，每条一行，不要代码块、不要解释：{"id":"..","text":"还原出的原话","act":..}'
AL=dict(脸书='facebook',推特='twitter',奈飞='netflix',网飞='netflix',领英='linkedin',亚马逊='amazon',昨天='yesterday',阿黛尔='adele',酷玩乐队='coldplay',碧昂丝='beyonce',碧昂斯='beyonce',埃米纳姆='eminem',阿姆='eminem',贾斯汀比伯='justinbieber',大象='elephant',美丽='beautiful',冰箱='refrigerator',环境='environment',雨伞='umbrella',草莓='strawberry',图书馆='library',知识='knowledge',巧克力='chocolate',蝴蝶='butterfly',蔬菜='vegetable',餐厅='restaurant',温度='temperature',医院='hospital',危险='dangerous'); score.AL.update(AL)
if __name__=='__main__':
    m=sys.argv[1]; Cn=sys.argv[2].split(',')
    if m=='show':
        for t,g,c in A[::4]: print(t,*[rend(t,x[:2],int(x[2:])/100,0) for x in Cn],sep=' | ')
        sys.exit()
    os.makedirs('out',exist_ok=True); I=list(range(len(A))); random.Random(4).shuffle(I); jobs=[(c,sd,b) for c in Cn for sd in((0,1) if c[2:]!='0' else (0,)) for b in range(0,90,15)]
    def job(a):
        c,sd,b=a; fn=f'out/{m}__{c}__{sd}_{b}.json'; ids=I[b:b+15]
        if os.path.exists(fn): return 0
        res={};cost=0
        for _ in range(3):
            try: txt,x=run.call(m,sysp(c[:2]),'\n'.join(f'id=q{i}\n  {rend(A[i][0],c[:2],int(c[2:])/100,sd)}' for i in ids)); cost+=x
            except Exception as e: print(repr(e)[:150]); continue
            for l in txt.splitlines():
                try: j=json.loads(l.strip().rstrip(',')); res.setdefault(j['id'],j)
                except Exception: pass
            if len(res)==15: break
        if len(res)==15: json.dump(res,open(fn,'w'),ensure_ascii=False)
        else: print('缺',fn,len(res))
        return cost
    with ThreadPoolExecutor(8) as ex: print(m,'费用 %.2f'%sum(ex.map(job,jobs)))
    for c in Cn:
        o={'old':[],'new':[]};bad=[]
        for (cc,sd,b) in jobs:
            fn=f'out/{m}__{c}__{sd}_{b}.json'
            if cc!=c or not os.path.exists(fn): continue
            for q,h in json.load(open(fn)).items():
                t,g,k=A[int(q[1:])]; v=score.cmd(g,h.get('act',''),1); o[k].append(v)
                if not v: bad.append((t,h.get('act')))
        a=o['old']+o['new']; print(m[7:],c,'原20条 %.1f 新70条 %.1f 合计 %.1f n=%d'%(100*sum(o['old'])/max(1,len(o['old'])),100*sum(o['new'])/max(1,len(o['new'])),100*sum(a)/max(1,len(a)),len(a)),bad[:6] if '-v' not in sys.argv else bad)
