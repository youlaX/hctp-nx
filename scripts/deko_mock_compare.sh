# Runs recorded sessions through the mock deko3d device, native and old way, and compares the drawing. Needs RUNS: the folder with rat.py and rat9.py
# (they play a recording: rat.py FRAMES a,b,step "tag:ENV=...") and build/mock/ps2run.exe (scripts/deko_mock.sh).
S=${RUNS:?the folder with rat.py and rat9.py}; W=$(cygpath -m "$(cd "$(dirname "$0")/.." && pwd)"); export RUN_EXE="$W/build/mock/ps2run.exe"; export S1=$(cygpath -m "$S"); cd "$S"
B="PS2_GS_HW=1;PS2_LOOK=0;PS2_NO_DEINTERLACE=1;PS2_LAZY_CLUT=1;PS2_HW_DECODE=1;PS2_HW_DECODE_KEEP=1000000;PS2_GS_HW_SLOTS=4;PS2_GS_HW_ZFMT=auto;PS2_GS_HW_KEEP24=1;PS2_GS_HW_LAZY_Z=1;PS2_THREADS=1;PS2_SKIP_EFFECTS=halfcrowd"
timeout 60 python rat9.py 7100 7000,7100,100 "m1:$B;DEKO_MOCK_OUT=$W/build/runs/m1.txt" "m0:$B;PS2_DEKO_NATIVE=0;DEKO_MOCK_OUT=$W/build/runs/m0.txt" &
timeout 60 python rat.py 7100 7000,7100,100 "n1:$B;DEKO_MOCK_OUT=$W/build/runs/n1.txt" "n0:$B;PS2_DEKO_NATIVE=0;DEKO_MOCK_OUT=$W/build/runs/n0.txt" & wait
cd "$W/build/runs"; python - <<'PY'
import re,os
for a,b in(('m1','m0'),('n1','n0')):
    x,y=[[l.split() for l in open(t+'.txt')] for t in (a,b)]
    sub=[[l for l in z if l[0]=='M'] for z in (x,y)]; lst=[[l for l in z if l[0]!='M'] for z in (x,y)]
    # the main lists (one a submission) differ by the copies the native way does not need; what they bring is in the M lines
    main=[[],[]]; fr=[[],[]]
    for k in (0,1):
        for i,l in enumerate(x if k==0 else y):
            if l[0]=='M' or int(l[1])<3: continue  # under three events: only a wait for the GPU, no work
            z=x if k==0 else y
            (main if i+1<len(z) and z[i+1][0]=='M' else fr)[k].append(l)
    d=[i for i,(p,q) in enumerate(zip(*fr)) if p[1:3]!=q[1:3]]; e=[i for i,(p,q) in enumerate(zip(*sub)) if p[1:]!=q[1:]]
    print(a,b,'| lists',len(fr[0]),len(fr[1]),'differ',len(d),[(fr[0][i][0],fr[1][i][0],fr[0][i][1],fr[1][i][1]) for i in d[:4]],'| submissions',len(sub[0]),len(sub[1]),'data differ',len(e),[(sub[0][i],sub[1][i]) for i in e[:2]],
          '| calls',sum(int(l[3]) for l in lst[0]),sum(int(l[3]) for l in lst[1]))
    for t in (a,b):
        g=open(next(p for p in (t+'/log.txt',os.environ['S1']+'/'+t+'/log.txt') if os.path.exists(p)),errors='replace').read(); print('  ',t,'RACE',g.count('RACE'),'STALE',g.count('STALE'),'errors',len(re.findall(r'\[deko\] (?:no |cannot|the |a )[^\n]*(?:past|not fit|cannot|no memory)',g)),'without drop',g.count('without dropping'),'old layer:',re.findall(r'old layer: (\w+)',g)[:12],'mip program','mipmap draw program' in g,'shown',len(re.findall('present #',g)))
PY
