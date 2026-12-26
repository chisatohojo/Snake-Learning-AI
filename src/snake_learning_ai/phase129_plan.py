"""Paired replacement plans. No student trajectories or teacher queries are generated."""
from time import perf_counter
from collections import Counter,defaultdict
from statistics import mean
import numpy as np
from . import phase128_run as old
from .phase128_mix import OFFSET,pool,fresh,spatial,cohorts,materialize
from .phase127_data import npz
from .phase123_data import inputs
from .phase121_label import replay,masks,NEXT,TURNS
from .phase113_search import BITS,spaces,spatial as route
from .phase129 import ROOT,PUBLIC,NEW,guarded
from .phase128_run import (bc,digest,LABELS,read,save,sha,write_table,replace_result)

ALL = ("V0","V1","V2","V3")
TRIALS = [m+"-"+l for l in LABELS for m in ALL[1:]]
BINS = (3,30,40,50,60,70,80)
MULT = (1.,1.25,1.5,2.)


def rows(key):
    return read(PUBLIC/(key+".json"))


def table(key,data):
    PUBLIC.mkdir(exist_ok=True,parents=True)
    write_table(ROOT/key,data)
    for ext in (".csv",".json"):
        replace_result(ROOT/(key+ext),PUBLIC/(key+ext))


def classes(y):
    safe,tail = y["legal"],y["tails"]
    assert not (tail&~safe).any()
    s,t = 1<<y["student"],1<<y["act"]
    mixed = (tail>0)&(tail!=safe)
    drop = mixed&((safe&s)>0)&((tail&s)==0)
    kept = mixed&((tail&s)>0)
    same = s==t
    focus = drop&(y["outcome"]==0)&~same&((t&safe)>0)&((t&tail)>0)
    return mixed,drop,kept,focus,kept&same


def recount(game):
    # First test only the student's own post-move route. For a safe
    # departure without a route, check all alternatives for a retained path.
    total = 0
    for i,b,d,f,h,free,a in replay(game):
        x = NEXT[b[0]][(d+TURNS[a])%4]
        if x<0 or not (free&BITS[x] or x==b[-1]):
            continue
        eat = x==f
        space = (free if eat else free|BITS[b[-1]])&~BITS[x]
        if not route(x,b[-1 if eat else -2],space,x)[1]:
            total += int(bool(masks(b,d,f,free)[1]))
    return total


def audit(p):
    p.stage("aggregation",detail="U2とU3の元ラベル・履歴照合",evaluated=0,total_evaluations=30720)
    assert read(ROOT/"preflight.json")["matches"]==[]
    assert not set(NEW)&set(old.NEW)
    tables = {k:old.rows(k) for k in ("collections","frequency","flags","draws")}
    record = []
    start = perf_counter()
    for j,stat in enumerate(tables["collections"]):
        key = stat["key"]
        name,r = key[:4],int(key[-1])
        folder = old.archive(key)
        guarded(p)
        with np.load(folder/"labels.npz") as ar:
            y,b,flags = ar["rows"],ar["body"],ar["flags"]
        assert [digest(v) for v in (y,b,flags)]==[stat[u] for u in ("labels","bodies","flags")]
        mixed,drop,kept,focus,_ = classes(y)
        assert np.array_equal(flags[:,:3],np.stack((mixed,drop,kept),axis=1))
        assert np.array_equal(y["agree"],y["act"]==y["student"])
        # Rebuild legal masks on queried mixed states, including rejected labels.
        for i,(body,d,f,_) in enumerate(inputs(y,b)):
            if mixed[i]:
                assert masks(body,d,f,spaces(body))==(y[i]["legal"],y[i]["tails"])
        valid = y["outcome"]==0
        assert drop.sum()==stat["query_B"] and (valid&drop).sum()==stat["valid_B"]
        assert len(y)==stat["queries"] and valid.sum()==stat["valid"]
        if name.startswith("U2"):
            games = read(folder/"roll.json")["rows"]
            assert [g["seed"] for g in games]==read(folder/"seeds.json")
            actual = 0
            for k in range(0,len(games),128):
                guarded(p)
                block = ROOT/"counts"/f"{key}-{k}.json"
                if not block.exists():
                    save(block,dict(count=sum(map(recount,games[k:k+128]))))
                actual += read(block)["count"]
                p.update(detail=f"{key} 全軌跡から安全な退路喪失を検算",evaluated=j*1024+k+128)
            assert actual==stat["all_B"]
        idx,labels,coords = materialize(name,r)
        a = next(x for x in tables["draws"] if x["name"]==name and x["round"]==r)
        assert [digest(x) for x in (idx,labels,coords)]==[a[k] for k in ("draws","labels","bodies")]
        z = labels[idx[:,248:].ravel()-OFFSET]
        A,B,C,T,_ = classes(z)
        freq = next(x for x in tables["frequency"] if x["name"]==name and x["round"]==r and x["source"]=="online")
        assert A.sum()==freq["mixed"] and (A&(z["agree"]==0)).sum()==freq["mixed_disagree"]
        for letter,mask in zip("ABC",(A,B,C)):
            ref = next(x for x in tables["flags"] if x["name"]==name and x["round"]==r and x["flag"]==letter)
            assert (mask.sum(),(mask&~z["agree"].astype(bool)).sum())==(ref["draws"],ref["disagree"])
        record.append(dict(name=name,round=r,A=int(A.sum()),disagree=freq["mixed_disagree"],B=int(B.sum()),
                    C=int(C.sum()),focus=int(T.sum()),generated=stat["all_B"],queried=int(drop.sum()),
                    valid=int((drop&valid).sum()),supply=int(focus.sum()),identity=stat["identity"]))
        rate = (j+1)*1024/(perf_counter()-start)
        p.update(evaluated=(j+1)*1024,speed=rate,remaining_s=(29-j)*1024/rate)
    for m,expect in [("U2",[87866,30869,30076,57610,27934,27233,27226]),("U3",[122880,23733,22552,100189])]:
        assert [sum(x[k] for x in record if x["name"].startswith(m))
                for k in ("A","disagree","B","C","generated","queried","valid")[:len(expect)]]==expect
    table("historical",record)
    past = [x for x in old.rows("branches") if x["model"].startswith("U2")
            and x["legal"]&~x["tails"]&(1<<x["student"]) and x["tails"]&(1<<x["teacher"])]
    summary = []
    for arm,n in [("student",52),("teacher",64)]:
        a = [x for x in past if x["action"]==x[arm]]
        assert len(a)==68 and sum(x["alive100"] for x in a)==n
        summary.append(dict(arm=arm,n=len(a),alive100=n,gain=mean(x["gain"] for x in a)))
    table("prior_branches",summary)
    return {(x["name"][-1],x["round"]):x["focus"] for x in record if x["name"].startswith("U2")}


def apportion(base,multiple):
    # Largest remainders preserve both per-cell rounding and the grand total.
    scaled = {k:v*multiple for k,v in base.items()}
    targets = {k:int(v) for k,v in scaled.items()}
    remainder = round(sum(scaled.values()))-sum(targets.values())
    for k in sorted(scaled,key=lambda k:(targets[k]-scaled[k],k))[:remainder]:
        targets[k] += 1
    return targets


def source(l,r):
    idx,y,b = materialize("U2-"+l,r)
    with np.load(old.ROOT/"common"/f"{l}-{r}.npz") as f:
        shared = f["hashes"][:,:248].copy()
    n = len(pool(l,3)[0])
    return idx,y,b,n,shared


def metadata(l,r,y):
    ids,wall,meal = [],[],[]
    for k in range(1,r+1):
        folder = old.archive(f"U2-{l}-{k}")
        with np.load(folder/"labels.npz") as ar:
            q = ar["rows"]
            sel = q["outcome"]==0
            ids.append(np.full(sel.sum(),k,dtype=np.int8))
            wall.append(ar["flags"][sel,5])
            meal.append(q["duration"][sel]==1)
    assert len(y)==sum(map(len,ids))
    return tuple(map(np.concatenate,(ids,wall,meal)))


def nested(ids,keys,shared,focus,control,bands,features,amount,seed):
    """One deterministic sequence of replacements shared by all doses."""
    rng = np.random.default_rng(seed)
    out = ids.copy()
    used = np.bincount(ids.ravel(),minlength=len(keys))
    donors = defaultdict(list)
    for i in rng.permutation(np.flatnonzero(control[ids].ravel())):
        source_id = ids.flat[i]
        donors[(bands[source_id],*features[source_id])].append(int(i))
    changes = []
    candidates = np.flatnonzero(focus)
    for level in range(8):
        for v in rng.permutation(candidates):
            if len(changes)==amount:
                return changes
            if used[v]!=level:
                continue
            groups = [g for g in donors if donors[g] and g[0]==bands[v]]
            groups.sort(key=lambda g:(sum(a!=b for a,b in zip(g[1:],features[v])),g[1]!=features[v,0]))
            for g in groups:
                sites = donors[g]
                for j in reversed(range(len(sites))):
                    i = sites[j]
                    batch = i//ids.shape[1]
                    if keys[v] not in shared[batch] and keys[v] not in keys[out[batch]]:
                        sites[j],sites[-1] = sites[-1],sites[j]
                        sites.pop()
                        out.flat[i] = v
                        used[v] += 1
                        changes.append((i,int(v)))
                        break
                else:
                    continue
                break
    if len(changes)!=amount:
        raise ValueError("insufficient matched observations under repetition cap")
    return changes


def plan(p):
    base = audit(p)
    goals = [apportion(base,q) for q in MULT]
    p.stage("aggregation",detail="抽出列・供給可能性を全件検査",evaluated=0,total_evaluations=60)
    original = bc.dataset(bc.TRAIN)[0]["key"].copy()
    draws,hist,supply = [],[],[]
    start = perf_counter()
    for l,r in sorted(base):
        guarded(p)
        idx,y,b,n,shared = source(l,r)
        assert (idx[:,:240]<len(original)).all()
        full_keys = spatial(y,b)
        assert np.array_equal(shared[:,:240],original[idx[:,:240]])
        assert np.array_equal(shared[:,240:],full_keys[idx[:,240:248]-OFFSET])
        offset = OFFSET+n
        ids = idx[:,248:]-offset
        z,keys = y[n:],full_keys[n:]
        assert ids.min()>=0 and ids.max()<len(z) and (z["outcome"]==0).all()
        A,B,C,T,control = classes(z)
        bands = cohorts(z)
        rounds,wall,meal = metadata(l,r,z)
        features = np.column_stack((rounds,wall,meal))
        capacity = sum(min(int(np.sum(control[ids]&(bands[ids]==j))),
                          int(8*np.sum(T&(bands==j))-np.sum(T[ids]&(bands[ids]==j)))) for j in range(7))
        required = goals[-1][l,r]-base[l,r]
        assert capacity>=required
        supply.append(dict(letter=l,round=r,base=base[l,r],available=len(z),eligible=int(T.sum()),
                           matched_capacity=capacity,required=required))
        swaps = nested(ids,keys,shared,T,control,bands,features,required,[129,LABELS[l],r])
        for method,goal in zip(ALL,goals):
            name = method+"-"+l
            updated = ids.copy()
            for i,v in swaps[:goal[l,r]-base[l,r]]:
                updated.flat[i] = v
            changed = ids!=updated
            assert np.array_equal(bands[ids],bands[updated])
            assert np.array_equal(A[ids],A[updated])
            assert T[updated].sum()==goal[l,r]
            assert control[ids[changed]].all() and T[updated[changed]].all()
            draw = idx.copy()
            draw[:,248:] = updated+offset
            assert not (np.diff(np.sort(np.column_stack((shared,keys[updated])),axis=1),axis=1)==0).any()
            assert np.bincount(draw.ravel()).max()<=8
            times = np.bincount(updated.ravel(),minlength=len(z))
            observed = Counter()
            target = Counter()
            for i,state in enumerate(inputs(z,b[int(y[:n]["length"].sum()):])):
                if times[i]:
                    observed[state] += int(times[i])
                    if T[i]:
                        target[state] += int(times[i])
            record = dict(name=name,round=r,base=base[l,r],focus=int(T[updated].sum()),
                          mixed=int(A[updated].sum()),multiplier=float(T[updated].sum()/base[l,r]),
                          disagree=int((z["agree"][updated]==0).sum()),
                          both_keep_disagree=int((C[updated]&~control[updated]&((z["tails"][updated]&(1<<z["act"][updated]))>0)).sum()),
                          draws=updated.size,unique=len(observed),unique_target=len(target),
                          unique_rows=int((times>0).sum()),avg_repeat=updated.size/int((times>0).sum()),
                          avg_target=int(T[updated].sum())/int((times[T]>0).sum()),peak=int(times.max()),
                          changed=int(changed.sum()),same_round=int((rounds[ids[changed]]==rounds[updated[changed]]).sum()),
                          same_wall=int((wall[ids[changed]]==wall[updated[changed]]).sum()),
                          same_eat=int((meal[ids[changed]]==meal[updated[changed]]).sum()),
                          sha256=digest(draw),original=digest(draw[:,:240]),j2=digest(draw[:,240:248]),
                          labels=digest(y),body=digest(b))
            draws.append(record)
            for axis,values,levels in (("length",bands,range(7)),("origin",rounds,range(1,r+1))):
                for j in levels:
                    g = values[updated]==j
                    hist.append(dict(name=name,round=r,axis=axis,level=BINS[j] if axis=="length" else j,
                                 n=int(g.sum()),mixed=int(A[updated][g].sum()),focus=int(T[updated][g].sum()),
                                 disagree=int((z["agree"][updated][g]==0).sum())))
            npz(ROOT/"draws"/f"{name}-{r}.npz",idx=draw)
            rate = len(draws)/(perf_counter()-start)
            p.update(evaluated=len(draws),detail=f"{name} R{r} 訂正 {record['focus']}件",speed=rate,
                     remaining_s=(60-len(draws))/rate)
    table("capacity",supply)
    table("draws",draws)
    table("composition",hist)
    assert len(draws)==60
    print("targets",[sum(x.values()) for x in goals],flush=True)
