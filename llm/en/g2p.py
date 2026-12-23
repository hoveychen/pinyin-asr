"""英文 -> ARPAbet(去重音) ; ARPAbet -> 近似拼音(规则)。词典优先, 其余 g2p_en"""
import re,functools
import cmudict
D=cmudict.dict()
L={c:[re.sub(r'\d','',p) for p in D[c][-1 if c=='a' else 0]] for c in 'abcdefghijklmnopqrstuvwxyz'}
SP=dict(wifi='W AY F AY',chrome='K R OW M',photoshop='F OW T OW SH AA P',youtube='Y UW T UW B',tiktok='T IH K T AA K',bluetooth='B L UW T UW TH',github='G IH T HH AH B',netflix='N EH T F L IH K S',instagram='IH N S T AH G R AE M',facebook='F EY S B UH K',gmail='JH IY M EY L',whatsapp='W AA T S AE P',firefox='F AY ER F AA K S',figma='F IH G M AH',onenote='W AH N N OW T',pinterest='P IH N T ER AH S T',evernote='EH V ER N OW T',paypal='P EY P AE L',linkedin='L IH NG K T IH N',telegram='T EH L AH G R AE M',beyonce='B IY AA N S EY',eminem='EH M IH N EH M',bieber='B IY B ER',gaga='G AA G AA',despacito='D EH S P AH S IY T OW',coldplay='K OW L D P L EY',adele='AH D EH L',discord='D IH S K AO R D',excel='IH K S EH L',email='IY M EY L',app='AE P',skype='S K AY P',outlook='AW T L UH K')
SP={k:v.split() for k,v in SP.items()}; SPELL={'ppt'}
@functools.lru_cache(None)
def _g():
    from g2p_en import G2p; return G2p()
@functools.lru_cache(None)
def word(w):
    w=w.lower()
    if w in SP: return tuple(SP[w])
    if w in SPELL or len(w)==1: return tuple(sum((L[c] for c in w),[]))
    if D.get(w): return tuple(re.sub(r'\d','',p) for p in D[w][0])
    return tuple(re.sub(r'\d','',p) for p in _g()(w) if re.match('[A-Z]',p))
V=dict(AA='a',AE='ai',AH='a',AO='ao',AW='ao',AY='ai',EH='ai',ER='e',EY='ei',IH='i',IY='i',OW='ou',OY='ou yi',UH='u',UW='u')
C=dict(B='b',CH='q',D='d',DH='z',F='f',G='g',HH='h',JH='j',K='k',L='l',M='m',N='n',NG='n',P='p',R='r',S='s',SH='x',T='t',TH='s',V='w',W='w',Y='y',Z='z',ZH='r')
CODA=dict(B='bu',CH='qi',D='de',DH='zi',F='fu',G='ge',JH='zhi',K='ke',L='er',M='mu',P='pu',R='er',S='si',SH='shi',T='te',TH='si',V='fu',W='wu',Y='yi',Z='zi',ZH='ri',HH='he',NG='en',N='en')
N0=dict(AA='a',AE='ai',AH='a',AO='ao',AW='ao',AY='ai',EH='ai',ER='er',EY='ei',IH='yi',IY='yi',OW='ou',OY='ou',UH='wu',UW='wu')
NAS=dict(AA='an',AE='an',AH='en',AO='ong',AW='ang',AY='an',EH='en',ER='en',EY='en',IH='in',IY='in',OW='ong',OY='ong',UH='en',UW='un')
def pin(ph,VS):
    """贪心: 辅音+元音(+鼻音) 合成一个音节, 不合法就换近的; 剩下的辅音单独成音节"""
    o=[];i=0
    def near(c,vs):
        for v in vs:
            if c+v in VS: return c+v
    while i<len(ph):
        p=ph[i]
        if p in C and i+1<len(ph) and ph[i+1] in V: c=C[p]; v=ph[i+1]; j=i+2
        elif p in V: c='';v=p;j=i+1
        else: o.append(CODA[p]); i+=1; continue
        ns=j<len(ph) and ph[j] in('N','NG') and not(j+1<len(ph) and ph[j+1] in V)
        if ns: s=near(c,[NAS[v],'en','an','in','un','ian','eng']) if c else {'in':'yin','un':'wen','ong':'weng'}.get(NAS[v],NAS[v]); j+=1
        else: s=near(c,[V[v].split()[0],'ei','a','e','i','u','ou','ia','ie','ao']) if c else N0[v]
        o.append(s); i=j
    return o
