import random, sys
random.seed(int(sys.argv[1])); L=int(sys.argv[2]); nq=int(sys.argv[3]); qlen=int(sys.argv[4])
B="ACGT"
def mut(s, d):
    o=[]
    for c in s:
        r=random.random()
        if r<d*0.8: o.append(random.choice([x for x in B if x!=c]))
        elif r<d*0.9: pass
        elif r<d: o.append(c); o.append(random.choice(B))
        else: o.append(c)
    return "".join(o)
def rc(s): return s[::-1].translate(str.maketrans("ACGT","TGCA"))
refs=[]
for k in range(2):
    s=[random.choice(B) for _ in range(L)]
    # tandem/dispersed repeats in ref
    unit="".join(random.choice(B) for _ in range(300))
    for t in range(6):
        p=random.randrange(0,L-400); cp=mut(unit,0.15); s[p:p+len(cp)]=list(cp)
    refs.append("".join(s))
with open("ref.fa","w") as f:
    for k,s in enumerate(refs): f.write(f">chr{k}\n{s}\n")
with open("q.fa","w") as f:
    for i in range(nq):
        q=[random.choice(B) for _ in range(qlen)]
        for h in range(random.randint(0,4)):
            k=random.randrange(2); ln=random.randint(40,qlen//2); p=random.randrange(0,L-ln)
            seg=mut(refs[k][p:p+ln], random.choice([0.0,0.1,0.2,0.3]))
            if random.random()<0.5: seg=rc(seg)
            qp=random.randrange(0,max(1,qlen-len(seg))); q[qp:qp+len(seg)]=list(seg)
        q="".join(q)[:qlen]
        f.write(f">q{i}\n{q}\n")
