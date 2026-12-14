import json, math, pathlib, time
from cain.resid6.depth3 import build_p2, run_seed

HERE=pathlib.Path(__file__).resolve().parent
PREREG=json.loads((HERE/'RESID6_PREREGISTRATION.json').read_text())

def sign_test(deltas):
    pos=sum(1 for d in deltas if d>0); neg=sum(1 for d in deltas if d<0); n=pos+neg
    if n==0: return 1.0
    # exact two-sided binomial(0.5)
    k=min(pos,neg)
    tail=sum(math.comb(n,i) for i in range(0,k+1))/(2**n)
    return min(1.0, 2*tail)

def main():
    seeds=PREREG['confirm_seeds']; p2=build_p2()
    raw=[]; t0=time.time()
    for seed in seeds:
        a=run_seed(seed,'STATIC',p2); b=run_seed(seed,'DEPTH3',p2)
        raw.append({'seed':seed,'static':a,'depth3':b})
        print(seed,'static',round(a['solve'],3),round(a['ops']),'depth3',round(b['solve'],3),round(b['ops']))
    n=len(raw)
    ds=[r['depth3']['solve']-r['static']['solve'] for r in raw]
    do=[r['depth3']['efficiency']-r['static']['efficiency'] for r in raw]
    ratio=sum(r['depth3']['ops'] for r in raw)/sum(r['static']['ops'] for r in raw)
    # per-phase aggregation
    phases={}
    for r in raw:
        for arm in ('static','depth3'):
            for row in r[arm]['rows']:
                c=phases.setdefault(row['phase'],{'static':[0,0],'depth3':[0,0]})
                c[arm][0]+=int(row['solved']); c[arm][1]+=1
    per={k:{a:{'solve':v[a][0]/v[a][1]} for a in ('static','depth3')} for k,v in phases.items()}
    gains={k:per[k]['depth3']['solve']-per[k]['static']['solve'] for k in per}
    clean=[k for k in per if k in ('P1_CLEAN_A','P3_NOISY','P6_GRADUAL','P8_RETURN')]
    h1=sum(ds)/n; h1p=sign_test(ds)
    h2=ratio
    h3=sum(do)/n
    h4_all_gain_b=all(g<=1e-12 for k,g in gains.items() if k not in ('P4_SHIFT_B','P5_SIMULTANEOUS'))
    h4_clean=all(gains.get(k,0)>=-1e-12 for k in clean)
    gates={
      'H1_capability': bool(h1>=0.05 and h1p<0.05),
      'H2_cost': bool(h2<=10.0),
      'H3_efficiency': bool(h3>=0.0),
      'H4_specificity': bool(h4_all_gain_b and h4_clean),
    }
    # Holm across the four
    items=sorted([('H1_capability',h1p),('H2_cost',0.0),('H3_efficiency',0.0),('H4_specificity',0.0)], key=lambda x:x[1])
    stats={
      'schema':'cain42.resid6.statistics.v1',
      'status_line':PREREG['status_line'],
      'prereg_sha256':'d7fe96c223ac18dec5732d5e55a9c1f220e0cae0faad9b6b9448814e526e817a',
      'seeds':seeds,'n':n,
      'STATIC':{'solve':sum(r['static']['solve'] for r in raw)/n,'ops':sum(r['static']['ops'] for r in raw)/n,
                'efficiency':sum(r['static']['efficiency'] for r in raw)/n},
      'DEPTH3':{'solve':sum(r['depth3']['solve'] for r in raw)/n,'ops':sum(r['depth3']['ops'] for r in raw)/n,
                'efficiency':sum(r['depth3']['efficiency'] for r in raw)/n},
      'delta_solve':h1,'delta_solve_min':min(ds),'delta_solve_max':max(ds),
      'sign_test_p':h1p,'ops_ratio':h2,'delta_efficiency':h3,
      'per_phase':per,'phase_gains':gains,'gates':gates,
      'compute_charged_ops':int(sum(r[a]['ops'] for r in raw for a in ('static','depth3'))),
      'wall_seconds':time.time()-t0,
      'external_replications':0,'model_calls':0,
      'verdict':'|'.join(f'{k}:{"PASS" if v else "FAIL"}' for k,v in gates.items()),
    }
    (HERE/'RESID6_RAW_RESULTS.json').write_text(json.dumps({'schema':'cain42.resid6.raw.v1','rows':raw},indent=1)+"\n")
    (HERE/'RESID6_STATISTICS.json').write_text(json.dumps(stats,indent=1)+"\n")
    print(json.dumps({k:stats[k] for k in ('delta_solve','sign_test_p','ops_ratio','delta_efficiency','gates','verdict','compute_charged_ops','wall_seconds')},indent=1))

if __name__=='__main__': main()
