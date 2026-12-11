import random, itertools, sys
sys.path.insert(0,'.')
import gen_nlc_reason as G

def models(kind, P, Q, dom):
    vars_=sorted({x for _,*a in P+[Q] for x in a})
    if kind=="syl":
        pat=list(itertools.product([0,1],repeat=len(vars_)))
        idx={v:i for i,v in enumerate(vars_)}
        def ev(f,M):
            k,a,b=f; a=idx[a]; b=idx[b]
            if k in("all","qall"): return all((not e[a]) or e[b] for e in M)
            if k in("no","qno"):   return all(not(e[a] and e[b]) for e in M)
            return any(e[a] and e[b] for e in M)
        it=itertools.product(pat,repeat=dom)
    elif kind=="ord":
        idx={v:i for i,v in enumerate(vars_)}
        def ev(f,M):
            return M[idx[f[1]]]>M[idx[f[2]]]
        it=itertools.permutations(range(len(vars_)))
    else:
        idx={v:i for i,v in enumerate(vars_)}
        def ev(f,M):
            k=f[0]
            if k=="if": return (not M[idx[f[1]]]) or M[idx[f[2]]]
            if k in("fact","q"): return M[idx[f[1]]]
            if k in("not","qnot"): return not M[idx[f[1]]]
            if k=="or": return M[idx[f[1]]] or M[idx[f[2]]]
        it=itertools.product([False,True],repeat=len(vars_))
    t=f=0
    for M in it:
        if all(ev(p,M) for p in P):
            if ev(Q,M): t+=1
            else: f+=1
            if t and f: return "unknown"
    if t+f==0: return "INCONSISTENT"
    return "yes" if f==0 else "no"

bad=0; n=0
for name,(dmin,dmax) in {"id":(1,3),"ood":(4,5)}.items():
    rng=random.Random(99)
    for i in range(1500 if name=="id" else 400):
        g=G.GEN[i%4]; want=["yes","no","unknown"][(i//4)%3]; d=rng.randint(dmin,dmax)
        if g is G.disj: d=1 if d<=2 else 2
        P,Q,ans,kind=g(rng,d,want)
        P=[tuple(p) for p in P]; Q=tuple(Q)
        dom=3 if (kind=="syl" and d<=3) else 2
        got=models(kind,P,Q,dom); n+=1
        if got!=ans:
            bad+=1
            if bad<=8: print("MISMATCH",kind,d,want,"solver:",got,P,Q)
print("checked",n,"mismatches",bad)
