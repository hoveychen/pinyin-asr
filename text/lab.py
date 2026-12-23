"""文本 -> 标签 token: 拼音音节 或 @英文词(大写=按字母念)"""
import re,sys
from pypinyin import lazy_pinyin
VS={l.strip() for l in open(__import__('os').path.join(__import__('os').path.dirname(__file__),'../src/vocab.txt'))}; F=dict(shei='shui',dei='de')
def zh(s):
    y=lazy_pinyin(s)
    for i,c in enumerate(s):
        p=s[i-1:i]; n=s[i+1:i+2]
        if c=='查': y[i]='cha'
        elif c=='咱': y[i]='zan'
        elif c=='说' and y[i]=='shui': y[i]='shuo'
        elif c=='没' and y[i]=='mo': y[i]='mei'
        elif c=='椎': y[i]='zhui'
        elif c=='和' and p!='暖': y[i]='he'
        elif c=='传' and n!='记' and p not in list('自浒'): y[i]='chuan'
        elif c=='了' and n=='得': y[i]='le'
        elif c=='还' and n=='有': y[i]='hai'
        elif c=='重' and n and n in '启说来扫连装做新放播补置试登写复选设听发命': y[i]='chong'
        elif c=='长' and (p and p in '好么多很太' and s[i-2:i]!='成' or n and n in '按时周一途'): y[i]='chang'
        elif c=='调' and y[i]=='diao' and (n and n in '到好大小成长整不钟硬改高低亮暗节一快慢下' or not(p and p in '背尽前后回低单色曲腔声强格基' or n and n in '查用动头研出度')): y[i]='tiao'
        elif c=='弹': y[i]='dan' if n and n in '幕药壳头' or p and p in '子导炸' else 'tan'
    return [F.get(x,x) for x in y]
def lab(t):
    o=[]
    for s in re.findall(r"[A-Za-z']+|[\u4e00-\u9fff]+",t):
        if s[0]<'z': o.append('@'+s.replace("'",'')) if not s.isupper() else o.append('@'+s)
        else:
            y=zh(s)
            if any(x not in VS for x in y): return None
            o+=y
    return o
