"""The same play calls to selfplay-hub with today's worker processes and with the compact engine (YOMI_ENGINE), networks on the CPU: results and recorded rows must be equal.
usage: hub_engine_same.py <folder with net-X.bin, net-W.bin, net-U.bin (nets.save_weights)> <sampled|self|budget|cap|greedy|hard|aug> <games> [hub exe]; the engine is YOMI_ENGINE_DLL.
sampled, self, budget, cap: one worker, so the draws are the same too (budget: a turn over 6 moves goes to the Hard AI; cap: games cut off at 60 moves). greedy: several workers, Hard AI games among them. hard: only games with the Hard AI in a seat; aug: starts it plays up to a turn (both greedy)."""
import subprocess, json, os, re, sys, hashlib, time, numpy as np
S=sys.argv.pop(1); which=sys.argv[1]; games=int(sys.argv[2]); exe=sys.argv[3] if len(sys.argv)>3 else "D:/Projects/yomi2/data/speed-compile/hub-rs/Yomi.Headless.exe"
base=dict(os.environ, YOMI_ROOT="D:/Projects/yomi2", YOMI_SPEED_INPUTS="1", YOMI_ORACLE="1", YOMI_NO_BACKOUT="1", YOMI_GEM_INPUTS="1", YOMI_GEMS8="1", YOMI_DDTRACE="0", YOMI_HUB_LISTEN="off", YOMI_HUB_CPU_THREADS="1", YOMI_ENGINE_DLL=os.environ.get("YOMI_ENGINE_DLL", "D:/Projects/yomi2/data/engine-rs/yomi2_engine.dll"))
budget={"budget":"6"}.get(which,"50"); base["YOMI_TURN_BUDGET"]=budget
if which=="cap": base["YOMI_MAX_MOVES"]="60"
if which in("sampled","self","budget","cap") and games>64: sys.exit("sampled games: at most 64, all in flight in both, or the draws fall differently")
nets={"learner":[S+"/net-X.bin","1"],"b":[S+"/net-W.bin","1"],"c":[S+"/net-U.bin","1"]}
if which in("sampled","budget","cap"): specs=[["net","net",games,700001,0,"b"]]; greedy=False; chunk=0
elif which=="self": specs=[["net","net",games,710001,-1,None]]; greedy=False; chunk=0
elif which=="hard": specs=[["net","builtin",games//2,740001,0,None],["builtin","net",games//2,760001,1,None]]; greedy=True; chunk=16
elif which=="aug": specs=[["net","net",games,770001,-1,None,0.5,6]]; greedy=True; chunk=16
else: specs=[["net","net",games,720001,-1,None],["net","net",games,730001,0,"b"],["net","builtin",games//4,740001,0,None],["net","net",games,750001,1,"c",0.0,0,"--c0 5 --g0 2"],["builtin","net",games//4,760001,1,None]]; greedy=True; chunk=16
def run(on):
    env=dict(base, YOMI_ENGINE=on); tag=f"{which}-{on}"; rows=f"{S}/hub-{tag}.rows"
    p=subprocess.Popen([exe,"selfplay-hub","--backend","cpu"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(f"{S}/hub-{tag}.err","w"),env=env,cwd="D:/Projects/yomi2",text=True)
    ready=json.loads(p.stdout.readline())
    out=[]
    for call in range(2):
        t=time.time(); p.stdin.write(json.dumps({"cmd":"play","nets":nets,"specs":[s[:3]+[s[3]+call*100000]+s[4:] for s in specs],"k":64,"record":True,"feature_limit":2521,"record_feature_limit":0,"greedy":greedy,"seed":5+call,"rows":rows,"gather_frac":0.5,"gather_ms":0.5,"chunk":chunk})+"\n"); p.stdin.flush()
        r=json.loads(p.stdout.readline())
        if "error" in r: print(tag,r["error"][:1500]); p.kill(); sys.exit(1)
        b=open(rows,"rb").read(); out.append((r["results"],b,r["prof"],time.time()-t))
    p.stdin.write('{"cmd":"quit"}\n'); p.stdin.flush(); p.wait(30); return out
def split(b):   # rows by (game, place in the game), as frames of several workers arrive in any order
    n,nf,na=np.frombuffer(b,"<i4",3); o=12; key=np.frombuffer(b,"<i8",n,o); o+=8*n; cols=[]
    for t in("<i4","<i4","<f4","<f4","<i4"): cols.append(np.frombuffer(b,t,n,o)); o+=4*n
    actor,act,lp,v,nnz=cols; m=int(nnz.sum()); col=np.frombuffer(b,"<u2",m,o); o+=2*m; val=np.frombuffer(b,"<f4",m,o); o+=4*m; mb=(na+7)//8; mask=np.frombuffer(b,"u1",n*mb,o).reshape(n,mb); assert o+n*mb==len(b)
    at=np.concatenate([[0],np.cumsum(nnz)]); d={}
    for i in range(n): d.setdefault(int(key[i]),[]).append((int(actor[i]),int(act[i]),round(float(lp[i]),4),round(float(v[i]),4),col[at[i]:at[i+1]].tobytes(),val[at[i]:at[i+1]].tobytes(),mask[i].tobytes()))
    return n,d
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(2) as ex: a,b=ex.map(run,["0","1"])
for (ra,ba,pa,ta),(rb,bb,pb,tb) in zip(a,b):
    same=sorted(ra)==sorted(rb); na,da=split(ba); nb,db=split(bb)
    bad=[k for k in da if da[k]!=db.get(k)]
    print(f"{which}: {len(ra)} games {len(rb)}; results {'equal' if same else 'DIFFER'}; rows {na} {nb}, bytes {'equal' if ba==bb else 'not equal'}, games whose rows differ {len(bad)+len(set(db)-set(da))}; {ta:.1f} s and {tb:.1f} s; winners {sorted(set(r[3] for r in ra))}")
    for k in bad[:3]:
        x,y=da[k],db.get(k,[]); i=next((i for i in range(min(len(x),len(y))) if x[i]!=y[i]),None); print("  game",k,"rows",len(x),len(y),"first difference at",i, None if i is None else [j for j in range(7) if x[i][j]!=y[i][j]])
for on in "01": print(on, open(f"{S}/hub-{which}-{on}.err").read()[-300:].replace("\n"," | ") if which not in("cap","budget") else [l for l in open(f"{S}/hub-{which}-{on}.err")][:0])
if which in("cap","budget"):
    x,y=[sorted(re.sub(r', (turn \d+|after \d+ moves a turn) past \d+( moves)?( \(phase [^)]*\))?:', ':', l) for l in open(f"{S}/hub-{which}-{on}.err") if l.startswith("capped")) for on in "01"]; print("capped lines",len(x),len(y),"equal" if x==y else "DIFFER"); 
    if x!=y: print([l[:300] for l in x if l not in y][:3],[l[:300] for l in y if l not in x][:3])
