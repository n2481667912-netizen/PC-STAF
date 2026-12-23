"""Evaluate the archived model weights, weighted error metrics, paired tests and simulated warnings."""
from train import *
from digits import fmt
import math,statistics as st
D=O/'evaluation'
def jfile(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def direct(n,k,x):
    par=np.load(O/n/('weights_'+str(k)+'.npz'))
    def linear(z,key):
        return z@par[key+'.weight'].T+par[key+'.bias']
    if n=='LSTM':
        ht=np.zeros((len(x),4));cell=ht.copy()
        def logistic(v):return 1./(1.+np.exp(-v))
        for i in range(7):
            a=x[:,i,:]@par['core.weight_ih_l0'].T+par['core.bias_ih_l0'] + ht@par['core.weight_hh_l0'].T+par['core.bias_hh_l0']
            ing,fg,gg,out=np.split(a,4,axis=1)
            cell=logistic(fg)*cell+logistic(ing)*np.tanh(gg)
            ht=logistic(out)*np.tanh(cell)
        return linear(ht,'head')
    pos=par['pos'];src=linear(x,'emb')+pos
    fused=src@par['core.self_attn.in_proj_weight'].T+par['core.self_attn.in_proj_bias']
    q,k,v=(w.reshape(len(x),7,2,4).transpose(0,2,1,3) for w in np.split(fused,3,axis=-1))
    scores=q[:,:,-1:,:]@k.transpose(0,1,3,2)/2.
    e=np.exp(scores-scores.max(axis=-1,keepdims=True))
    h=(e/e.sum(axis=-1,keepdims=True)@v).reshape(len(x),8)
    def ln(z,i):
        return (z-z.mean(-1,keepdims=True))/np.sqrt(z.var(-1,keepdims=True)+1.e-5)*par['core.norm%d.weight'%i]+par['core.norm%d.bias'%i]
    o=ln(src[:,-1,:]+linear(h,'core.self_attn.out_proj'),1)
    f=linear(np.maximum(0.,linear(o,'core.linear1')),'core.linear2')
    return linear(ln(o+f,2),'head')
def checkrun():
    check();out={}
    labels=rows(I/'paired.csv')
    ph=history('rear.csv');hy=history('asof.csv')
    y={(z['point'],z['segment'],z['target_date']):float(z['observed']) for z in rows(I/'truth.csv')}
    for z in labels:
        p=z['point'];sg=int(z['segment']);td=z['target']
        if z['place']=='city':obs=ph[p,sg][td]
        else:obs=y[p,z['segment'],td]
        assert obs==float(z['observed']) and abs(obs-float(z['current'])-float(z['actual']))<1e-10
    ids,xx,aa=testsets()
    x=np.vstack([xx,aa])
    results=rows(D/'metrics.csv');seeds=rows(D/'seeds.csv')
    assert len(results)==168
    archive=jfile(D/'verification.json')
    for nm,h in archive['csvs'].items():assert sha(D/nm)==h
    errors=[]
    for n in ['LSTM','Transformer']:
        meta=jfile(O/n/'sealed.json')
        state=np.load(O/n/'issued.npz')
        pred=state['pred'];alarm=state['alerts']
        assert pred.shape==(10,794,2)
        worst=0
        for j,k in enumerate(S):
            raw=direct(n,k,(x-meta['mu'])/meta['sd'])
            actual=(raw*meta['scale']+meta['center'])*np.array([1,3])
            ref=np.vstack([pred[j],alarm[j].reshape(2400,2)])
            worst=max(worst,float(np.max(abs(actual-ref))))
        print(n,'NumPy check passed. Maximum daily prediction',fmt(alarm[:,:,:,0].max()))
        assert worst<1e-9
        out[n+'_max_abs_forward']=worst
        out[n+'_max_1d_in_simulations']=float(alarm[:,:,:,0].max())
        for sc in ('actual','paired','mask','daily','gap','hy'):
            for h in (1,3):
                j=0 if h==1 else 1
                real={z['jid'] for z in labels if z['mode']=='real' and int(z['h'])==4-h}
                sub=[]
                for z in labels:
                    if int(z['h'])!=h:continue
                    if sc=='hy':take=z['place']=='hy'
                    elif sc=='mask':take=z['mode']=='mask'
                    else:
                        take=z['mode']=='real'
                        if sc=='paired':take=take and z['jid'] in real
                        if sc=='daily':take=take and z['left']==add(z['origin'],-1)
                        if sc=='gap':take=take and z['left']<add(z['origin'],-1)
                    if take:sub.append(z)
                gruplist=defaultdict(list)
                for z in sub:gruplist[(z['point'],z['segment'],z['origin'])].append(z)
                g=list(gruplist.values())
                vv=st.pvariance(float(v[0]['actual']) for v in g)
                vlev=st.pvariance(float(v[0]['observed']) for v in g)
                def metrics(idx):
                    loss=[];l1=[];ape=[]
                    for grp in g:
                        ys=float(grp[0]['actual'])
                        err=[pred[idx,int(z['jid']),j]-ys for z in grp]
                        loss.append(sum(u*u for u in err)/len(err));l1.append(sum(abs(u) for u in err)/len(err))
                        if abs(ys)>1e-10:ape.append(l1[-1]/abs(ys))
                    mse=sum(loss)/len(g)
                    return {'r2':1-mse/vv,'mae':sum(l1)/len(g),'mse':mse,'rmse':math.sqrt(mse),'mape':sum(ape)/len(ape),'level_r2':1-mse/vlev}
                for i,seed in enumerate(S):
                    row=next(r for r in seeds if r['scene']==sc and r['h']==str(h) and r['model']==n and int(r['seed'])==seed)
                    for m,a in metrics(i).items():errors.append(abs(a-float(row[m])))
    assert len(errors)==1440 and max(errors)<1e-9
    out['metric_count']=len(errors);out['max_abs_rescore']=float(max(errors))
    changes=[]
    tests=rows(D/'paired_tests.csv');old=rows(I/'tests11.csv')
    for scene,title in [('actual','All observed origins'),('paired','Common origins'),('mask','Simulated gaps')]:
        for h in '13':
            given=[r for r in tests if r['scene']==scene and r['h']==h]
            for r in given:
                p=float(r['raw_p'])
                expected=min(1,max(sum(float(t['raw_p'])>=q for t in given)*q for q in [float(t['raw_p']) for t in given] if q<=p))
                assert abs(expected-float(r['holm_p_13']))<1.e-14
                a=next((v for v in old if v['Scenario']==title and v['Horizon (days)']==h and v['Baseline']==r['benchmark']),None)
                if a and ((float(a['Holm-adjusted p'])<.05)!=(expected<.05)):
                    changes.append(dict(scene=scene,h=h,model=r['benchmark'],old=float(a['Holm-adjusted p']),new=expected))
    out['changes']=changes
    # Evaluate both warning criteria in chronological order for each simulated trajectory.
    cases=rows(D/'alarm_cases.csv')
    reference={(r['event'],r['model'],int(r['seed']),int(r['id'])):r for r in cases}
    assert len(reference)==len(cases)==4000
    m=jfile(I/'alarm/candidate.json')['half_width_mm']
    xhist=rows(I/'alarm/origins.csv');pat=rows(I/'alarm/paths.csv')
    for model in ['LSTM','Transformer']:
        forever=np.load(O/model/'issued.npz')['alerts']
        for index,seed in enumerate(S):
            for ix,(anchor,path) in enumerate(zip(xhist,pat)):
                history0=ph[anchor['point'],int(anchor['segment'])]
                z={j:round(history0[add(anchor['anchor'],j)]*10) for j in [-2,-1] if add(anchor['anchor'],j) in history0}
                z.update({j:int(path['d'+str(j)]) for j in range(25)})
                d={i:z[i]-z[i-1] for i in z if i-1 in z}
                firstL=next((j for j in range(1,25) if abs(z[j])>=450),0)
                firstR=next((j for j in range(1,25) if min(d.get(t,0) for t in (j,j-1,j-2))>30),0)
                lflag=[];rflag=[]
                for t,(p,q) in enumerate(forever[index,ix]):
                    a=z[t]/10+p;b=z[t]/10+q
                    if abs(a)>=45:lflag.append((t,t+1))
                    both=d.get(t,0)>30 and d.get(t-1,0)>30
                    sign=1 if b>=0 else -1
                    decel=max(0,sign*(d[t-1]-d[t])/10) if t-1 in d and t in d else 0
                    if t<=21 and abs(b)-45>=3*decel and (not both or sign*a-m>=42.5):lflag.append((t,t+3))
                    if both and (p>3 or (d[t]>=d[t-1] and p+m>3)):rflag.append((t,t+1))
                for e,ev,flags in [('L',firstL,lflag),('R',firstR,rflag)]:
                    cr=reference[e,model,seed,ix+1]
                    assert int(cr['event_day'])==ev
                    assert int(cr['lead'])==max([ev-t for t,u in flags if t<ev<=u]+[0])
                    assert int(cr['false_alarm'])==int(ev==0 and len(flags)>0)
    out['alert_cases_verified']=len(cases)
    js(D/'crosscheck.json',out)
    print('PASS',len(errors),'checks,',len(cases),'warning evaluations. See crosscheck.json for details.')
if __name__=='__main__':checkrun()
