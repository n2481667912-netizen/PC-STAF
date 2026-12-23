"""Evaluate the fitted models using monitoring records from Chengbei and Huangyan."""
from train import *
from verify import direct
from digits import fmt

def save_site(path, data):
    raw = path.parent / 'raw'
    raw.mkdir(exist_ok=True)
    save(raw / path.name, data)


from concurrent.futures import ThreadPoolExecutor
import statistics as st, math
def main():
    dest=R/'TwoSites';dest.mkdir(exist_ok=True)
    check()
    names=['LSTM','Transformer']
    md={n:json.loads((O/n/'sealed.json').read_text()) for n in names}
    for n in names:
        assert md[n]['max_target_date']=='2026-03-19' and md[n]['params']['seeds']==S
        assert md[n]['script']==sha(R/'train.py') and md[n]['issued']==sha(O/n/'issued.npz')
        assert md[n]['inputmanifest']==sha(I/'integrity.json')
    def seqraw(src,site):
        for (pt,sg),v in sorted(src.items()):
            ds=sorted(v)
            for j,t in enumerate(ds):
                if j<7:continue
                if site=='city' and t<C:continue
                if site=='hy' and t!='2021-03-03':continue
                d=ds[j-7:j+1]
                assert max(d)==t
                X=[[(v[b]-v[a])/(day(b)-day(a)).days,math.log1p((day(b)-day(a)).days)] for a,b in zip(d,d[1:])]
                yield (site,pt,sg,t,d[-2],v[t]),X
    city=history('rear.csv');hy=history('asof.csv')
    origins,x=zip(*(list(seqraw(city,'city'))+list(seqraw(hy,'hy'))))
    assert len(origins)==200 and sum(l[0]=='hy' for l in origins)==14
    x=np.asarray(x)
    def model_run(item):
        n,seed=item;a=md[n]
        pred=direct(n,seed,(x-np.array(a['mu']))/a['sd'])
        return (pred*np.array(a['scale'])+a['center'])*[1.,3.]
    items=[(n,k) for n in names for k in S]
    with ThreadPoolExecutor(max_workers=4) as pool:pred=dict(zip(items,pool.map(model_run,items)))
    old={(r['point'],int(r['segment']),r['origin'],int(r['h'])):r for r in rows(O/'evaluation/matched.csv') if r['mode']!='mask'}
    truth={(r['point'],int(r['segment']),r['target_date']):float(r['observed']) for r in rows(I/'truth.csv')}
    diff=[];summary=[];groups=defaultdict(list);details=defaultdict(list)
    for i,(site,pt,sg,t,left,cur) in enumerate(origins):
        for j,h in enumerate(H):
            tar=add(t,h)
            obs=city[pt,sg].get(tar) if site=='city' else truth.get((pt,sg,tar))
            if obs is None:continue
            r=old.pop((pt,sg,t,h));actual=obs-cur
            assert r['target_date']==tar and r['left']==left and abs(float(r['actual'])-actual)<1e-10
            a={'Monitoring point':pt,'Segment':sg,'Previous observation date':left,'Forecast origin':t,'Horizon (days)':h,'Target date':tar,'Observed displacement at origin (mm)':cur,'Observed displacement at target (mm)':obs,'Observed increment (mm)':actual,'PC-STAF increment (mm)':r['PC-STAF']}
            for n in names:
                preds=[float(pred[n,k][i,j]) for k in S]
                for k,u in zip(S,preds):
                    diff.append(abs(u-float(r[n+'_'+str(k)])))
                a[n+' mean increment (mm)']=st.mean(preds)
                a[n+' increment SD (mm)']=st.stdev(preds)
                a[n+' mean cumulative displacement (mm)']=cur+st.mean(preds)
            for n,k in items:a[n+' seed '+str(k)+' increment (mm)']=float(pred[n,k][i,j])
            details[site].append(a);groups[site,h].append((i,actual,float(r['PC-STAF'])))
    assert not old and len(diff)==4480 and max(diff)<1.e-10
    assert [len(groups[s,h]) for s in ('city','hy') for h in H]==[117,79,14,14]
    scores=rows(O/'evaluation/metrics.csv')
    for site in ('city','hy'):
        sn='Chengbei evaluation period' if site=='city' else 'Huangyan external validation'
        save_site(dest/(site+'.csv'),sorted(details[site],key=lambda r:(r['Forecast origin'],int(r['Monitoring point'][2:]),r['Horizon (days)'])))
        for j,h in enumerate(H):
            sub=groups[site,h];y=np.asarray([t[1] for t in sub])
            valid=abs(y)>1e-10
            tab=[t for t in scores if t['scene']==('actual' if site=='city' else 'hy') and int(t['h'])==h]
            assert len(tab)==14
            for row in sorted(tab,key=lambda r:int(r['r2_rank'])):
                n=row['model']
                if n in names+['PC-STAF']:
                    p=np.array([[pred[n,k][i,j] for k in S] if n in names else [pc] for i,_,pc in sub])
                    err=p-y[:,None];mse=np.mean(err**2,axis=0)
                    z=dict(r2=1-mse.mean()/np.var(y),mae=abs(err).mean(),mse=mse.mean(),rmse=np.sqrt(mse).mean(),mape=abs(err[valid]/y[valid,None]).mean())
                    assert all(abs(v-float(row[q]))<1e-9 for q,v in z.items())
                summary.append({'Scope':sn,'Horizon (days)':h,'Samples':len(y),'MAPE targets':int(valid.sum()),'Model':n,'Increment R²':row['r2'],'MAE (mm)':row['mae'],'MSE (mm²)':row['mse'],'RMSE (mm)':row['rmse'],'MAPE (%)':100*float(row['mape']),'Cumulative R²':row['level_r2'],'Increment R² rank':row['r2_rank'],'RMSE rank':row['rmse_rank'],'Runs':row['num_seeds']})
    save_site(dest/'both.csv',summary)
    js(dest/'check.json',dict(evaluated=dt.datetime.now().astimezone().isoformat(),source_sha256=sha(Path(__file__)),max_training_target=md['LSTM']['max_target_date'],city=len(details['city']),hy=len(details['hy']),compared=len(diff),max_delta=max(diff)))
if __name__=='__main__':main()
