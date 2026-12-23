"""Recompute forecasts for 11 baseline models using the observation history at each monitoring point."""
from pathlib import Path
import os,sys,ast,json,time,argparse
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
from scipy.linalg import cho_solve,cho_factor


from input.tiny_gru import fit,forward
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
R=Path(__file__).resolve().parent;D=R/'input'
PTS=['DS'+str(i) for i in (1,2,3,4,5,6,7,17,18,19)]
C='2026-03-20'
H=np.array([1.,3.])
KEY=['point','origin','target_date','h']
BASIC=['rate0','rate1','rate2','span_rate3','median3','log_gap','age_days']
GAP=BASIC+['short_mean','short_median','before_current_short_mean','long_gap','recovery_reference']
def read(p):return pd.read_csv(p,encoding='utf-8-sig',float_precision='round_trip',keep_default_na=False)
def features(ds,y):
    t=np.array(ds,dtype='datetime64[D]');d=np.diff(t).astype(float);r=np.diff(y)/d
    prev=r[:-1][d[:-1]<=3]
    short=r[d<=3];long=d[-1]>max(7.,3.*np.median(d[:-1]))
    row=dict(rate0=r[-1],rate1=r[-2],rate2=r[-3],span_rate3=(y[-1]-y[-4])/d[-3:].sum(),
        median3=np.median(r[-3:]),log_gap=np.log1p(d[-1]),age_days=d.sum(),short_mean=short.mean() if len(short) else r[-1],
        short_median=np.median(short) if len(short) else r[-1],before_current_short_mean=prev.mean() if len(prev) else r[-1],
        long_gap=float(long),recovery_reference=prev.mean() if long and len(prev)>=4 else r[-1])
    return row,np.c_[r[-7:],np.log1p(d[-7:])]
def train(x):
    a=[];hist={}
    pre=x[x.date<C]
    for (pt,seg),g in pre.groupby(['point','segment']):
        ds=g.date.tolist();y=g.value.to_numpy();db=dict(zip(ds,y))
        for i in range(7,len(g)):
            key=len(hist)
            row,seq=features(ds[:i+1],y[:i+1])
            for h in (1,3):
                td=str(np.datetime64(ds[i])+np.timedelta64(h,'D'))
                if td not in db:continue
                a.append(dict(idx=key,origin=ds[i],point=pt,h=h,target_date=td,actual=db[td]-y[i],**row))
                hist[key]=seq
    a=pd.DataFrame(a)
    assert len(a)==188 and a.target_date.max()<C and len(hist)==a.idx.nunique()
    return a,hist
def predict_visible(task):
    sid,sc,p,ds,y=task
    info,seq=features(ds,y)
    t=np.asarray(ds,dtype='datetime64[D]')
    
    z=t.astype(float)
    def kernel(a,b):return np.exp(-.5*(np.abs(a[:,None]-b[None,:])/28.)**2)
    m=kernel(z,z);m[np.diag_indices_from(m)]+=.1
    beta=cho_solve(cho_factor(m,lower=True),y-y.mean())
    gp=y.mean()+kernel(z[-1]+H,z)@beta-y[-1]
    hw=holt(ds,y,8,False)['inc'];ll=local_linear(ds,y,8)['inc']
    ols=H*np.polyfit((t-t[-1]).astype(float),y,1)[0]
    a=[]
    for j,h in enumerate([1,3]):
        a.append(dict(sid=sid,sc=sc,point=p,origin=ds[-1],start=ds[-2],h=h,target_date=str(t[-1]+np.timedelta64(h,'D')),
            mean3=H[j]*seq[-3:,0].mean(),last_rate=H[j]*seq[-1,0],GPR=gp[j],
            holt=hw[j],llt=ll[j],calendar_ols=ols[j],**info))
    return a,seq
def design(t,cols):
    return np.column_stack([t[cols].to_numpy(),*[t.point.eq(pt).to_numpy(float) for pt in PTS]])
def supervised(g,s,d,v,cfg):
    key=KEY+['sc','start']
    parts=[]
    def store(t,name,seed,z):
        o=t[key].copy();o['model']=name;o['seed']=seed;o['prediction']=z;parts.append(o)
    for name in ('last_rate','mean3','calendar_ols','holt','llt','GPR'):store(d,name,-1,d[name].to_numpy())
    for name in ('ridge','svr','extra_trees','random_forest'):
        parsed=json.loads(cfg[name])
        cols=BASIC if parsed['view']=='basic' else GAP
        for h in (1,3):
            a=g[g.h==h];b=d[d.h==h];X=design(a,cols);Y=a.actual.to_numpy()/h
            weights=a.point.map(lambda p:len(a)/(a.point.nunique()*a.point.value_counts()[p])).to_numpy()
            for seed in ([42,0,1,2,3,4,5,6,7,8] if name in ('extra_trees','random_forest') else [-1]):
                kw=parsed['parameters']
                if name in ['ridge','svr']:
                    mod=Ridge(**kw) if name=='ridge' else SVR(kernel='rbf',gamma='scale',**kw)
                    model=make_pipeline(StandardScaler(),mod)
                    model.fit(X,Y,**{name+'__sample_weight':weights})
                else:
                    cls=RandomForestRegressor if name=='random_forest' else ExtraTreesRegressor
                    model=cls(n_estimators=100,n_jobs=1,random_state=seed,**kw).fit(X,Y,sample_weight=weights)
                store(b,name,seed,model.predict(design(b,cols))*h)
    ids=np.sort(g.idx.unique());X=np.stack([s[idx] for idx in ids]);mu=X.mean(axis=(0,1));sd=np.maximum(X.std(axis=(0,1)),1e-8)
    trainX=(X-mu)/sd;testX=(np.stack([v[i] for i in d.sid])-mu)/sd
    lookup={k:i for i,k in enumerate(ids)}
    center=[];spread=[]
    for h in [1,3]:
        q=g.loc[g.h==h,'actual']/h;center.append(q.mean());spread.append(max(q.std(ddof=0),1e-8))
    y=np.zeros((len(ids),2));wt=np.zeros_like(y);groups=list(g.groupby(['point','h']))
    for (_,h),sub in groups:
        j=int(h==3)
        for t in sub.itertuples():
            i=lookup[t.idx];y[i,j]=(t.actual/h-center[j])/spread[j];wt[i,j]=1/(len(groups)*len(sub))
    for seed in [42,0,1,2,3,4,5,6,7,8]:
        model=fit(trainX,y,wt,seed)
        pred=(forward(model,testX)[0]*spread+center)*H
        store(d,'GRU-gap',seed,pred[np.arange(len(d)),d.h.eq(3).to_numpy().astype(int)])
    return pd.concat(parts,ignore_index=True)

def llt_filter(theta,y,dt):
    q,r=np.exp(theta);x=np.array([y[0],0.]);p=np.diag([r,1.]);loss=0.
    for yy,d in zip(y[1:],dt):
        f=np.array([[1.,d],[0.,1.]]);qq=np.array([[d**3/3,d*d/2],[d*d/2,d]])
        x=f@x;p=f@p@f.T+q*qq;err=yy-x[0];s=p[0,0]+r;loss+=.5*(np.log(2*np.pi*s)+err*err/s)
        k=p[:,0]/s;x=x+k*err;a=np.eye(2);a[:,0]-=k;p=a@p@a.T+r*np.outer(k,k)
    return loss,x

def local_linear(dates,y,window):
    t=np.asarray(dates,dtype='datetime64[D]')[-window:];y=np.asarray(y)[-window:];dt=np.diff(t).astype(float)
    bounds=[(np.log(1e-6),np.log(10.)),(np.log(.0025),0.)];fits=[]
    for initial in [[.001,.01],[.0001,.0025],[.01,.0025],[.1,.01]]:
        fit=minimize(lambda theta:llt_filter(theta,y,dt)[0],np.log(initial),method='L-BFGS-B',bounds=bounds,options={'maxiter':500,'maxls':50})
        if fit.success:fits.append(fit)
    if not fits:raise RuntimeError('Local linear trend likelihood fit failed')
    fit=min(fits,key=lambda z:z.fun);_,x=llt_filter(fit.x,y,dt)
    return dict(level=float(x[0]),inc=np.array([x[1],3*x[1]]),q=float(np.exp(fit.x[0])),r=float(np.exp(fit.x[1])),successful_starts=len(fits))

def holt_filter(theta,y,damped):
    a,b=theta[:2];phi=theta[2] if damped else 1.;offset=3 if damped else 2
    level,slope=theta[offset:offset+2];loss=0.
    for value in y:
        pred=level+phi*slope;loss+=(value-pred)**2
        old=level;level=a*value+(1-a)*pred;slope=b*(level-old)+(1-b)*phi*slope
    return loss,level,slope,phi

def holt(dates,y,window,damped):
    t=np.asarray(dates,dtype='datetime64[D]')[-window:];y=np.asarray(y)[-window:]
    days=(t-t[0]).astype(float);daily=np.interp(np.arange(int(days[-1])+1),days,y)
    initial_slope=float((y[1]-y[0])/(days[1]-days[0]));fits=[]
    bounds=[(.001,.999),(.001,.999)]+([(.8,1.)] if damped else [])+[(None,None),(None,None)]
    for a,b in [(.2,.1),(.5,.3),(.8,.1)]:
        initial=[a,b]+([.95] if damped else [])+[float(y[0]-initial_slope),initial_slope]
        fit=minimize(lambda th:holt_filter(th,daily,damped)[0],initial,method='L-BFGS-B',bounds=bounds,options={'maxiter':400,'maxls':40})
        if fit.success:fits.append(fit)
    if not fits:raise RuntimeError('Holt fit failed')
    fit=min(fits,key=lambda z:z.fun);loss,level,slope,phi=holt_filter(fit.x,daily,damped)
    inc=np.array([slope*sum(phi**i for i in range(1,h+1)) for h in [1,3]])
    return dict(level=float(level),inc=inc,alpha=float(fit.x[0]),beta=float(fit.x[1]),phi=float(phi),daily_training_n=len(daily),successful_starts=len(fits))

def tasks():
    from train import history, rows, add
    x = history('rear.csv')
    for a in rows(D / 'origins.csv'):
        point, seg = a['point'], int(a['segment'])
        y = x[point,seg]
        dates = sorted(t for t in y if t <= a['start'] or t == a['origin'])
        assert dates[-8:] == a['dates'].split('|')
        yield a['scene'], point, dates, np.array([y[t] for t in dates])
    for (point,seg),y in sorted(history('asof.csv').items()):
        dates = sorted(y)
        yield 'actual', point, dates, np.array([y[t] for t in dates])
    for a,b in zip(rows(D/'alarm/origins.csv'),rows(D/'alarm/paths.csv'),strict=True):
        point, seg, date = a['point'], int(a['segment']), a['anchor']
        y = {t:v for t,v in x[point,seg].items() if t <= date}
        assert a['id']==b['id'] and y[date]==int(b['d0'])/10
        for j in range(24):
            y[add(date,j)] = int(b['d'+str(j)])/10
            dates = sorted(y)
            yield 'warning', point, dates, np.array([y[t] for t in dates])

def main(workers, alarms):
    prefix=read(D/'prefix.csv').sort_values(['point','date'])
    g,s=train(prefix)
    cfg=read(R/'frozen_configurations.csv')
    assert cfg.latest_selection_target.max()<C and g.target_date.max()<C
    data=[(i,*a) for i,a in enumerate(tasks()) if alarms or a[0]!='warning']
    assert len(data)==(3194 if alarms else 794)
    with ProcessPoolExecutor(workers) as ex:
        values=list(ex.map(predict_visible,data,chunksize=4))
    z=pd.DataFrame([row for items,_ in values for row in items])
    seqs={i:v for i,(_,v) in enumerate(values)}
    out=supervised(g,s,z,seqs,cfg.set_index('model').config.to_dict())
    assert len(out)==len(z)*38 and np.isfinite(out.prediction).all()
    for f in ('city_bench','hy_bench'):
        expected=read(D/(f+'.csv'))
        is_hy=f=='hy_bench'
        ix=KEY+['model','seed']+([] if is_hy else ['sc','start'])
        view=out[out.sc.eq('actual') if is_hy else out.sc.isin(['real','mask'])]
        result=view.set_index(ix).prediction.reindex(expected.set_index(ix).index)
        error=abs(result.to_numpy()-expected.prediction.to_numpy())
        print(f,len(result),'maximum absolute difference',error.max(),flush=True)
        assert len(result)==len(view) and np.isfinite(error).all() and error.max()<1e-8
    if alarms:
        labels=json.loads((D/'alarm/issued.json').read_text(encoding='utf-8-sig'))['series']
        a=out.loc[out.sc=='warning'].copy()
        expected=np.load(D/'alarm/issued.npz')['pred']
        # Pair the two forecast horizons for each trajectory and forecast date.
        def by_horizon(k):
            g = a.loc[(a.model==k["model"]) & (a.seed==k["seed"])]
            return np.column_stack([g.loc[g.h==h, "prediction"].to_numpy() for h in [1,3]])
        p=np.stack([by_horizon(k) for k in labels])
        diff=np.abs(p.reshape(expected.shape)-expected)
        print('warning',diff.size,'maximum absolute difference',diff.max())
        assert diff.max()<1e-8

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--alarms',action='store_true')
    args=ap.parse_args()
    main(args.workers,args.alarms)
