# re-score every SAM CIGAR against sequences; check AS and NM
import sys,re
A,Bm,O,E=2,3,5,2
ref={};n=None
for l in open(sys.argv[1]):
    l=l.strip()
    if l[0]==">": n=l[1:].split()[0]; ref[n]=[]
    else: ref[n].append(l)
ref={k:"".join(v) for k,v in ref.items()}
qs={};n=None
for l in open(sys.argv[2]):
    l=l.strip()
    if l[0]==">": n=l[1:].split()[0]; qs[n]=[]
    else: qs[n].append(l)
qs={k:"".join(v) for k,v in qs.items()}
rc=lambda s:s[::-1].translate(str.maketrans("ACGT","TGCA"))
bad=tot=0
for l in open(sys.argv[3]):
    if l[0]=="@": continue
    f=l.split("\t"); flag=int(f[1])
    if flag&4: continue
    q=qs[f[0]]; q=rc(q) if flag&16 else q; r=ref[f[2]]; p=int(f[3])-1
    tags=dict(t.split(":",1) for t in f[11:]); AS=int(tags["AS"][2:]); NM=int(tags["NM"][2:])
    qi=0; s=0; nm=0
    for ln,op in re.findall(r"(\d+)([MIDSH=X])",f[5]):
        ln=int(ln)
        if op in "SH": qi+=ln
        elif op in "M=X":
            for k in range(ln):
                a,b=q[qi+k],r[p+k]; s+= -1 if a not in"ACGT" or b not in "ACGT" else (A if a==b else -Bm); nm+= a!=b
            qi+=ln;p+=ln
        elif op=="I": s-=O+E*ln; nm+=ln; qi+=ln
        else: s-=O+E*ln; nm+=ln; p+=ln
    tot+=1
    if s!=AS or nm!=NM or qi!=len(q): bad+=1
print("alignments",tot,"inconsistent",bad)
