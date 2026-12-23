#!/bin/bash
# 8 路分段下载 Common Voice 中文 25.0 完整包并校验, 解出 tsv
S=22953106130; N=8; cd "$(dirname "$0")/.." && mkdir -p dl/cv && cd dl/cv || exit 1
u="https://www.modelscope.cn/api/v1/datasets/pengzhendong/Common-Voice-Chinese-China/repo?Revision=master&FilePath=Corpus-25.0.tar.gz"
P=$(( (S+N-1)/N ))
g(){ a=$(($1*P)); e=$((a+P-1)); [ $e -ge $S ] && e=$((S-1)); L=$((e-a+1)); f=p$1
 for i in $(seq 200); do h=$(stat -c %s $f 2>/dev/null || echo 0); [ $h -ge $L ] && return 0
  curl -sfL --connect-timeout 15 --speed-limit 50000 --speed-time 30 -r $((a+h))-$e "$u" >> $f; sleep 1; done; return 1; }
for k in $(seq 0 $((N-1))); do g $k & done; wait
# 逐段并入 p0, 不多占一份磁盘
for k in $(seq 1 $((N-1))); do cat p$k >> p0 && rm p$k; done; mv p0 cv.tgz
[ "$(stat -c %s cv.tgz)" = $S ] && echo "59ecd91ef0f2a23b5635c12c3dfab833721e4bb76518995811d5690893203d79  cv.tgz" | sha256sum -c \
 && mkdir -p tsv && tar xzf cv.tgz -C tsv --strip-components=2 --wildcards "*.tsv" && ls -l tsv && echo OK || echo FAIL
