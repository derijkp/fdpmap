# naive Waterman-Eggert: full recompute after each masking; same tie-breaking as fdpmap
import sys
A,Bm,O,E,T=2,3,5,2,int(sys.argv[3])
def rd(fn):
    d={};n=None
    for l in open(fn):
        l=l.strip()
        if l.startswith(">"): n=l[1:].split()[0]; d[n]=[]
        elif n: d[n].append(l)
    return {k:"".join(v) for k,v in d.items()}
R=rd(sys.argv[1]); Q=rd(sys.argv[2])
def rc(s): return s[::-1].translate(str.maketrans("ACGT","TGCA"))
NEG=-10**9
def sc(a,b): return -1 if a not in "ACGT" or b not in "ACGT" else (A if a==b else -Bm)
def we(q,r):
    m,w=len(q),len(r); mask=set(); out=[]
    while True:
        H=[[0]*(w+1) for _ in range(m+1)];Ee=[[NEG]*(w+1) for _ in range(m+1)];F=[[NEG]*(w+1) for _ in range(m+1)]
        bs,bi,bj=0,0,0
        for i in range(1,m+1):
            for j in range(1,w+1):
                if (i,j) in mask: continue
                e=max(H[i][j-1]-O-E,Ee[i][j-1]-E); f=max(H[i-1][j]-O-E,F[i-1][j]-E)
                h=max(0,H[i-1][j-1]+sc(q[i-1],r[j-1]),e,f); H[i][j]=h;Ee[i][j]=e;F[i][j]=f
                if h>bs: bs,bi,bj=h,i,j
        if bs<T: return out
        i,j,st=bi,bj,0
        while True:
            if st==0:
                if H[i][j]==H[i-1][j-1]+sc(q[i-1],r[j-1]):
                    mask.add((i,j))
                    if H[i-1][j-1]==0: break
                    i-=1;j-=1;continue
                st=1 if H[i][j]==Ee[i][j] else 2
            mask.add((i,j))
            if st==1: st=0 if Ee[i][j]==H[i][j-1]-O-E else 1; j-=1
            else: st=0 if F[i][j]==H[i-1][j]-O-E else 2; i-=1
        out.append((i-1,bi,j-1,bj,bs))
for qn,q in Q.items():
    for st,qq in ((0,q),(1,rc(q))):
        for rn,r in R.items():
            for (qs,qe,rs,re,s) in we(qq,r):
                m=len(q); fs,fe=(m-qe,m-qs) if st else (qs,qe)
                print(qn,fs,fe,"-+"[st==0],rn,rs,re,s)
