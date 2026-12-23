"""Evaluate paired forecasts and estimate confidence intervals by resampling forecast dates and monitoring points."""
from train import *
from digits import fmt
from collections import defaultdict,Counter
import math
D=O/'evaluation'
TT=['LSTM','Transformer'];PC='PC-STAF'
M={'mean3':'Mean-3','last_rate':'Last Rate','calendar_ols':'Calendar OLS','holt':'Holt','llt':'LLT','ridge':'Ridge','svr':'SVR','extra_trees':'ExtraTrees','random_forest':'RF','GPR':'GPR','GRU-gap':'GRU-gap'}
codes=['actual','paired','mask','daily','gap','hy']
titles=['All observed origins','Common origins','Simulated gaps','Daily monitoring','Resumed monitoring','Huangyan external validation']
testsname=dict(zip(codes[:3],titles[:3]))
fields=['r2','mae','mse','rmse','mape','level_r2']
def load(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def seedlist(m):return S if m in TT+['ExtraTrees','RF','GRU-gap'] else [-1]
def flip(x):
    def sums(u):
        t=np.zeros(1)
        for q in u:t=np.r_[t-q,t+q]
        return t
    threshold=max(0.,abs(sum(x))-1e-12)
    a,b=np.array_split(x,2)
    u,v=sums(a),np.sort(sums(b))
    total=2**len(x)
    count=int(np.sum(np.searchsorted(v,-threshold-u,side='right')+len(v)-np.searchsorted(v,threshold-u,side='left'))) if threshold else total
    return count/total,count,total
def holm(p):
    order=np.argsort(p)
    take=np.array(p)[order]*np.arange(len(p),0,-1)
    out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(take))
    return out
def key(r):
    return r['point'],r['origin'],r['target_date'],r.get('sc','actual'),r.get('start','2021-02-04'),int(r['h'])
def mk(n,h):
    return n['point'],n['origin'],add(n['origin'],h),n['mode'],n['left'],h
def collect():
    check()
    audit={'script':sha(__file__),'date':dt.datetime.now().astimezone().isoformat()}
    packs={};allids=None
    for model in ['GRU_replay']+TT:
        path=O/model
        checkmark=load(path/'sealed.json')
        assert sha(R/'train.py')==checkmark['script'] and sha(I/'integrity.json')==checkmark['inputmanifest']
        assert sha(path/'issued.npz')==checkmark['issued'] and sha(path/'inputs.csv')==checkmark['keys']
        assert checkmark['max_target_date']=='2026-03-19' and checkmark['n_targets']==[102,86]
        b=rows(path/'inputs.csv');assert allids is None or b==allids
        allids=b;z=np.load(path/'issued.npz')
        assert z['seeds'].tolist()==S and z['pred'].shape==(10,794,2)
        packs[model]=dict(pred=z['pred'],alerts=z['alerts'])
    base=defaultdict(dict)
    for f in ['city_bench','hy_bench']:
        for row in rows(I/(f+'.csv')):
            k=key(row);mid=M[row['model']],int(row['seed'])
            assert mid not in base[k];base[k][mid]=float(row['prediction'])
    assert len(base)==1588 and all(len(x)==38 for x in base.values())
    eps=0.;issued=[]
    for i,b in enumerate(allids):
        assert int(b['jid'])==i
        for j,h in enumerate(H):
            k=mk(b,h);assert k in base
            obs=dict(**b,h=h,target_date=k[2])
            for idx,seed in enumerate(S):
                delta=abs(packs['GRU_replay']['pred'][idx,i,j]-base[k]['GRU-gap',seed])
                eps=max(eps,delta)
                for mod in TT:
                    piece=packs[mod]['pred'][idx,i,j]
                    base[k][mod,seed]=piece
                    obs[mod+'_'+str(seed)]=piece
            issued.append(obs)
    audit['GRU_max_abs_error_15880']=float(eps)
    print('GRU replay 15880 values:',fmt(eps),flush=True)
    assert eps<1e-10,eps
    save(D/'issued_all.csv',issued)
    data=rows(I/'paired.csv')
    assert len(data)==1156
    joined=[]
    for a in data:
        h=int(a['h']);b=allids[int(a['jid'])]
        assert mk(a,h)==mk(b,h) and mk(a,h)[2]==a['target'] and int(a['segment'])==int(b['segment'])
        assert abs(float(a['current'])-float(b['current']))<1e-9
        assert abs(float(a['observed'])-float(a['current'])-float(a['actual']))<1.e-10
        t=dict(**issued[int(a['jid'])*2+H.index(h)],actual=a['actual'],observed=a['observed'],**{PC:a['direction']})
        joined.append(t)
    save(D/'matched.csv',joined)
    return base,data,audit,packs
def score(base,data,audit):
    known={(t['scene'],int(t['h']),t['model']):t for t in rows(I/'metrics.csv')}
    tests0={(t['Scenario'],int(t['Horizon (days)']),t['Baseline']):t for t in rows(I/'tests11.csv')}
    A=[r for r in data if r['mode']=='real'];mask=[r for r in data if r['mode']=='mask']
    dct=Counter(r['jid'] for r in A)
    groups=[A,[r for r in A if dct[r['jid']]==2],mask,[r for r in A if int(r['gap'])==1],[r for r in A if int(r['gap'])>1],[r for r in data if r['place']=='hy']]
    assert list(map(len,groups))==[196,142,932,174,22,28]
    allrows=[];seeds=[];tests=[];interval=[];checks=[];pcheck=[]
    rng=np.random.default_rng(27932)
    for scene,group in zip(codes,groups):
        for h in H:
            sub=sorted([r for r in group if int(r['h'])==h],key=lambda r:int(r['jid']))
            tkeys=[(a['point'],a['segment'],a['origin'],h) for a in sub]
            targets=list(dict.fromkeys(tkeys));mp={t:i for i,t in enumerate(targets)}
            ti=np.array([mp[x] for x in tkeys]);counts=np.bincount(ti)
            wt=1/counts[ti]/len(targets)
            assert abs(sum(wt)-1)<1.e-11
            y=np.array([float(t['actual']) for t in sub])
            lv=np.array([float(t['observed']) for t in sub])
            nz=abs(y)>1e-10;var=wt@(y-wt@y)**2;varl=wt@(lv-wt@lv)**2
            d,di=np.unique([t[2] for t in targets],return_inverse=True)
            pts,pi=np.unique([t[0] for t in targets],return_inverse=True)
            assert len(targets)==int(known[scene,h,PC]['targets'])
            meta=dict(scene=scene,h=h,n=len(sub),targets=len(targets),mape_n=round(wt[nz].sum()*len(targets)),days=len(d),points=len(pts))
            def pool(z):
                out=np.zeros((len(targets),z.shape[1]))
                np.add.at(out,ti,z)
                return out/counts[:,None]
            if scene in codes[:3]:
                u=rng.multinomial(len(d),np.full(len(d),1/len(d)),size=11000)[:,di]
                u*=rng.multinomial(len(pts),np.full(len(pts),1/len(pts)),size=11000)[:,pi]
                u=u[u.sum(axis=1)>0][:9999];u=u/u.sum(axis=1,keepdims=True)
                assert len(u)==9999
            groupresults=[];stests=[]
            for m in [PC]+list(M.values())+TT:
                sid=seedlist(m)
                pred=np.array([[float(r['direction'])] if m==PC else [base[mk(r,h)][m,s] for s in sid] for r in sub])
                diff=pred-y[:,None]
                mse=wt@diff**2
                val=dict(mae=wt@np.abs(diff),mse=mse,rmse=np.sqrt(mse),mape=(wt[nz]@abs(diff[nz]/y[nz,None]))/wt[nz].sum(),r2=1-mse/var,level_r2=1-mse/varl)
                rec=dict(**meta,model=m,num_seeds=len(sid))
                for f in fields:
                    rec[f]=float(val[f].mean())
                    rec[f+'_sd']=float(val[f].std(ddof=1)) if len(sid)>1 else ''
                    if m not in TT:checks.append(abs(rec[f]-float(known[scene,h,m][f])))
                for j,seed in enumerate(sid):
                    seeds.append(dict(**meta,model=m,seed=seed,**{f:val[f][j] for f in fields}))
                groupresults.append(rec)
                if scene in codes[:3]:
                    sq=pool(diff**2);ae=pool(abs(diff))
                    av=sq.mean(axis=1)
                    ci=dict(**meta,model=m)
                    for k,z in [('mae',u@ae),('rmse',np.sqrt(u@sq))]:
                        ci[k+'_lo'],ci[k+'_hi']=np.quantile(z.mean(axis=1),[.025,.975])
                    interval.append(ci)
                    if m==PC:reference=av
                    else:
                        delta=av-reference
                        assert abs(delta.mean()-(rec['mse']-groupresults[0]['mse']))<1.e-10
                        p0,tail,total=flip(np.bincount(di,weights=delta))
                        if m not in TT:pcheck.append(abs(p0-float(tests0[testsname[scene],h,m]['Unadjusted two-sided p'])))
                        stests.append(dict(**meta,benchmark=m,delta_mse=float(delta.mean()),raw_p=p0,tail=tail,total=total))
            if stests:
                assert len(stests)==13
                for t,adj in zip(stests,holm([t['raw_p'] for t in stests])):
                    t['holm_p_13']=float(adj);t['lower_and_significant']=int(t['delta_mse']>0 and adj<.05)
                tests.extend(stests)
            for r in groupresults:
                for k in fields:
                    sign=1 if k in ['r2','level_r2'] else -1
                    r[k+'_rank']=1+sum((j[k]-r[k])*sign>1e-12 for j in groupresults)
                allrows.append(r)
    assert len(checks)==864 and max(checks)<1e-9 and len(pcheck)==66 and max(pcheck)<1e-12,(len(checks),max(checks),len(pcheck),max(pcheck))
    audit.update(reference_values=len(checks),max_metric_difference=max(checks),pvalues=len(pcheck),max_p_difference=max(pcheck),extended_holm_sig=sum(t['lower_and_significant'] for t in tests))
    for name,rr in [('metrics',allrows),('seeds',seeds),('paired_tests',tests),('bootstrap',interval)]:save(D/(name+'.csv'),rr)
def warning(packs,audit):
    cfg=load(I/'alarm/candidate.json')
    source=load(I/'alarm/issued.json')
    assert cfg['choices']=={'L':'near_pace_3','R':'hold_PI_1.0'}
    assert sha(I/'alarm/issued.npz')==source['sha']
    X=rows(I/'alarm/origins.csv');Z=rows(I/'alarm/paths.csv');hist=history('rear.csv')
    raw=np.vstack((np.load(I/'alarm/pc.npy')[None],np.load(I/'alarm/issued.npz')['pred'],*[packs[m]['alerts'] for m in TT]))
    ids=[(PC,-1)]+[(M[q['model']],int(q['seed'])) for q in source['series']]+[(m,s) for m in TT for s in S]
    assert raw.shape==(59,100,24,2) and len(set(ids))==59
    eps=max(float(abs(packs['GRU_replay']['alerts'][i]-raw[ids.index(('GRU-gap',seed))]).max()) for i,seed in enumerate(S))
    print('GRU alert delta',fmt(eps))
    assert eps<1.e-9
    audit['GRU_alarm_max_delta_48000']=eps
    a=[]
    for x,z in zip(X,Z,strict=True):
        b=hist[x['point'],int(x['segment'])];t=x['anchor']
        a.append([round(10*b[add(t,-j)]) if add(t,-j) in b else np.nan for j in [3,2,1]]+[int(z['d'+str(i)]) for i in range(25)])
    a=np.array(a);dt=np.diff(a,axis=1)
    def crossing(y):return np.where(y.any(axis=1),1+y.argmax(axis=1),0)
    realL=crossing(abs(a[:,4:])>=450)
    realR=crossing((dt[:,1:-2]>30)&(dt[:,2:-1]>30)&(dt[:,3:]>30))
    assert Counter(zip(realL>0,realR>0))==Counter({(p,q):25 for p in [0,1] for q in [0,1]})
    p=raw[:,:,:,0];q=raw[:,:,:,1];x=a[None,:,3:-1]/10;u=dt[None,:,2:-1];v=dt[None,:,1:-2]
    margin=cfg['half_width_mm'];sign=np.sign(x+q);two=(u>30)&(v>30)
    one=abs(x+p)>=45
    close=~two|(sign*(x+p)-margin>=45-cfg['proximity_mm'])
    slow=np.where(np.isfinite(u+v),np.maximum(0,sign*(v-u)/10),0.)
    long=close&(abs(x+q)-45>=cfg['slowing_multiplier']*slow)
    long[:,:,22:]=False
    rate=two&((p>3.)|((u>=v)&(p+margin>3.)))
    old={(i['event'],{'ET':'ExtraTrees'}.get(i['model'],i['model'])):i for i in rows(I/'alarm/scores.csv')}
    alerts=[];bys=[];paired=[];checks=[]
    for ev,cross,bit in [('L',realL,one|long),('R',realR,rate)]:
        offset=cross[None,:,None]-np.arange(24)
        valid=(one&(offset==1))|(long&(offset>0)&(offset<=3)) if ev=='L' else rate&(offset==1)
        lead=np.where(valid,offset,0).max(-1)
        fp=(bit.any(-1)&(cross==0)).sum(1)
        tp=(lead>0).sum(1)
        for i,(m,seed) in enumerate(ids):
            bys.append(dict(event=ev,model=m,seed=seed,tp=tp[i],fp=fp[i],fn=50-tp[i],F1=2*tp[i]/(50+tp[i]+fp[i]),lead=lead[i].sum()/tp[i] if tp[i] else ''))
            if m in TT:
                for k in range(100):
                    paired.append(dict(event=ev,model=m,seed=seed,id=X[k]['id'],point=X[k]['point'],anchor=X[k]['anchor'],event_day=cross[k],lead=lead[i,k],false_alarm=int(cross[k]==0 and bit[i,k].any())))
        group=[]
        for m in [PC]+list(M.values())+TT:
            ii=[j for j,(k,sd) in enumerate(ids) if k==m]
            good=[lead[i].sum()/tp[i] for i in ii if tp[i]]
            t=tp[ii];f=fp[ii]
            z=dict(event=ev,model=m,nseeds=len(ii),tp=t.mean(),fn=50-t.mean(),fp=f.mean(),fnr=(50-t.mean())/50,fpr=f.mean()/50,lead=float(np.mean(good)) if good else '',F1=(2*t/(50+t+f)).mean(),d2plus=(lead[ii]>=2).sum(1).mean())
            if m not in TT:
                oldrow=old[ev,m]
                for vname in ['tp','fp','fnr','fpr','lead','F1']:
                    if z[vname]=='':assert oldrow[vname]==''
                    else:checks.append(abs(z[vname]-float(oldrow[vname])))
            group.append(z)
        for t in group:
            t['F1_rank']=1+sum(s['F1']>t['F1']+1.e-12 for s in group)
            alerts.append(t)
    assert max(checks)<1e-10,(len(checks),max(checks))
    audit['max_reference_alarm_delta']=max(checks)
    save(D/'alarm.csv',alerts);save(D/'alarm_seeds.csv',bys);save(D/'alarm_cases.csv',paired)
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    base,data,audit,packs=collect()
    score(base,data,audit)
    warning(packs,audit)
    audit['csvs']={f.name:sha(f) for f in D.glob('*.csv')}
    js(D/'verification.json',audit)
    print('PASS', audit['reference_values'], 'checks,', audit['extended_holm_sig'], 'significant comparisons. See verification.json for details.')
