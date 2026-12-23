"""Fit the GRU-gap, LSTM and Transformer models and generate rolling displacement forecasts."""
from pathlib import Path
from collections import defaultdict,Counter
import datetime as dt, csv,sys,os,json,platform,hashlib,time
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
R=Path(__file__).resolve().parent
I=R/'input'
O=R/'results'
S=[42,0,1,2,3,4,5,6,7,8]
H=[1,3]
C='2026-03-20'
spec=dict(seeds=S,epochs=200,device='cpu',dtype='float64',input_channels=['mm/day','log1p(interval_days)'],steps=7,
          target='Standardize daily displacement, invert scaling and multiply by the horizon (1 or 3 days).',
          loss='Half weighted squared error, zero weight for missing labels, equal weights across point and horizon groups.',
          optimizer='Adam betas=(0.9,0.999),eps=1e-8,full batch',lr=0.01,L2_on_matrices=0.01,
          LSTM='1 layer, 4 hidden units, final hidden vector, linear head 4->2',
          Transformer='linear 2->8, fixed sinusoidal positions, one post-norm encoder layer, 2 heads, FFN 16, ReLU, dropout=0, final input token, linear 8->2. All tokens observed at issue time.',
          selection='Fixed settings across all seeds.')
day=dt.date.fromisoformat
def add(t,h):return (day(t)+dt.timedelta(days=h)).isoformat()
def rows(f):
    with Path(f).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def save(f,l):
    with Path(f).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(l[0]));w.writeheader();w.writerows(l)
def js(f,x):Path(f).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def check(names=None):
    h=json.loads((I/'integrity.json').read_text())
    for f in names if names else h:
        assert h[f]==sha(I/f),f
def history(fl):
    d=defaultdict(dict)
    for i in rows(I/fl):
        key=(i['point'],int(i['segment']))
        assert i['date'] not in d[key]
        d[key][i['date']]=float(i['value'])
    return d
def features(ds,v):
    ds=list(ds)[-8:]
    assert len(ds)==8 and sorted(set(ds))==ds
    gaps=np.diff(np.array(ds,dtype='datetime64[D]')).astype('float64')
    rates=np.diff([v[z] for z in ds])/gaps
    return np.column_stack([rates,np.log1p(gaps)])
def fitset():
    check(['prefix.csv'])
    hist=history('prefix.csv')
    assert sum(map(len,hist.values()))==169 and max(max(i) for i in hist.values())=='2026-03-19'
    ex=[];labs=[]
    for (p,k),v in sorted(hist.items()):
        ds=sorted(v)
        for a,t in enumerate(ds[7:],7):
            labels=[(add(t,h),h,j) for j,h in enumerate(H) if add(t,h) in v]
            if not labels:continue
            ex.append(features(ds[:a+1],v))
            for td,h,j in labels:
                assert td<C
                labs.append((len(ex)-1,p,k,t,td,j,(v[td]-v[t])/h))
    X=np.stack(ex);mu=X.mean((0,1));sd=np.maximum(X.std((0,1)),1e-8)
    assert X.shape==(105,7,2) and Counter(q[-2] for q in labs)=={0:102,1:86}
    centers=[];scales=[]
    for j in [0,1]:
        vals=np.array([a[-1] for a in labs if a[-2]==j])
        centers.append(vals.mean());scales.append(max(vals.std(ddof=0),1e-8))
    sizes=Counter((u[1],u[-2]) for u in labs)
    y=np.zeros((len(X),2));w=np.zeros_like(y)
    for i,p,sg,t,td,j,r in labs:
        y[i,j]=(r-centers[j])/scales[j];w[i,j]=1/(len(sizes)*sizes[p,j])
    assert np.isclose(w.sum(),1) and (w>0).sum()==188 and max(t[4] for t in labs)=='2026-03-19'
    return (X-mu)/sd,y,w,mu,sd,np.array(centers),np.array(scales),labs
def testsets():
    check(['rear.csv','origins.csv','asof.csv','alarm/origins.csv','alarm/paths.csv','alarm/visible.csv'])
    h=history('rear.csv')
    assert sum(map(len,h.values()))==377
    assert {k:{d:y for d,y in v.items() if d<C} for k,v in h.items() if min(v)<C}==history('prefix.csv')
    seq=[];ids=[]
    for r in rows(I/'origins.csv'):
        ds=r['dates'].split('|'); t=r['origin']; k=(r['point'],int(r['segment']));v=h[k]
        assert int(r['jid'])==len(seq) and max(ds)==t and t>=C and ds[-2]==r['start']
        assert ds==sorted(d for d in v if d<=r['start'] or d==t)[-8:]
        if r['scene']=='real':assert ds==sorted(d for d in v if d<=t)[-8:]
        else:assert r['scene']=='mask' and any(ds[-2]<q<t for q in v)
        ids.append(dict(jid=len(ids),point=k[0],segment=k[1],origin=t,left=ds[-2],mode=r['scene'],current=v[t]))
        seq.append(features(ds,v))
    assert len(seq)==780 and sum(i['mode']=='mask' for i in ids)==594
    hy=history('asof.csv')
    assert len(hy)==14 and sum(map(len,hy.values()))==1339
    for (p,k),v in sorted(hy.items()):
        ds=sorted(v);assert ds[-2:]==['2021-02-04','2021-03-03']
        ids.append(dict(jid=len(ids),point=p,segment=k,origin=ds[-1],left=ds[-2],mode='actual',current=v[ds[-1]]))
        seq.append(features(ds,v))
    aw=[];vis=rows(I/'alarm/visible.csv')
    for r,w in zip(rows(I/'alarm/origins.csv'),rows(I/'alarm/paths.csv'),strict=True):
        assert r['id']==w['id']
        pt,sg,t=r['point'],int(r['segment']),r['anchor']
        v={d:a for d,a in h[pt,sg].items() if d<=t}
        assert v[t]==int(w['d0'])/10
        for j in range(24):
            today=add(t,j)
            if j:v[today]=int(w['d'+str(j)])/10
            meta=vis[len(aw)]
            assert meta['origin']==today==max(v) and float(meta['last_reading'])==v[today] and meta['point']==pt and int(meta['count'])==len(v) and meta['id']==r['id'] and int(meta['t'])==j
            aw.append(features(sorted(v),v))
    assert len(aw)==2400 and len(seq)==794
    return ids,np.stack(seq),np.stack(aw)
def main(which):
    assert __debug__ and which in ['LSTM','Transformer','GRU_replay']
    when=dt.datetime.now().astimezone().isoformat()
    O.mkdir(exist_ok=True)
    dest=O/which
    if dest.exists():
        raise FileExistsError(f"Move {dest} out of the results directory before retraining {which}.")
    dest.mkdir()
    x,y,w,mu,sd,c,s,labs=fitset()
    desc=dict(start=when,model=which,script=sha(Path(__file__)),inputmanifest=sha(I/'integrity.json'),python=platform.python_version(),numpy=np.__version__,params=spec,
        n_train=len(x),n_targets=(w>0).sum(0).tolist(),max_target_date=max(i[4] for i in labs),mu=mu.tolist(),sd=sd.tolist(),center=c.tolist(),scale=s.tolist())
    print(which,'train',x.shape,len(labs),flush=True)
    if which=='GRU_replay':
        check(['tiny_gru.py'])
        sys.path.insert(0,str(I))
        import tiny_gru as B
        models=[B.fit(x,y,w,seed) for seed in S]
        def apply(model,v):return B.forward(model,v)[0]
    else:
        import torch
        from torch import nn
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.set_default_dtype(torch.float64)
        desc['torch']=str(torch.__version__)
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                if which=='LSTM':
                    self.core=nn.LSTM(2,4,batch_first=True)
                    self.head=nn.Linear(4,2)
                else:
                    self.emb=nn.Linear(2,8)
                    pos=torch.arange(7,dtype=torch.float64)[:,None]
                    basis=torch.exp(torch.arange(0,8,2,dtype=torch.float64)*(-np.log(10000.)/8))
                    pe=torch.zeros(7,8);pe[:,0::2]=torch.sin(pos*basis);pe[:,1::2]=torch.cos(pos*basis)
                    self.register_buffer('pos',pe)
                    self.core=nn.TransformerEncoderLayer(d_model=8,nhead=2,dim_feedforward=16,dropout=0.,activation='relu',batch_first=True,norm_first=False)
                    self.head=nn.Linear(8,2)
            def forward(self,b):
                if which=='LSTM': h,_=self.core(b)
                else:h=self.core(self.emb(b)+self.pos)
                return self.head(h[:,-1,:])
        tx,ty,tw=[torch.from_numpy(a) for a in (x,y,w)]
        models=[];stats=[]
        for seed in S:
            torch.manual_seed(seed)
            mdl=Net()
            opt=torch.optim.Adam(mdl.parameters(),lr=.01,betas=(.9,.999),eps=1e-8,foreach=False)
            for j in range(200):
                opt.zero_grad(set_to_none=True)
                yhat=mdl(tx)
                fit=.5*(tw*(yhat-ty).square()).sum()
                reg=.005*sum(z.square().sum() for z in mdl.parameters() if z.ndim>1)
                loss=fit+reg
                loss.backward();opt.step()
                if j in [0,49,99,149,199]:
                    stats.append(dict(seed=seed,epoch=j+1,loss_before_step=loss.item(),data_loss=fit.item(),regularizer=reg.item()))
            assert np.isfinite(loss.item())
            mdl.eval()
            np.savez_compressed(dest/('weights_'+str(seed)+'.npz'),**{k:v.detach().numpy() for k,v in mdl.state_dict().items()})
            models.append(mdl)
        desc['parameters']=sum(a.numel() for a in mdl.parameters());save(dest/'training.csv',stats)
        def apply(model,v):
            with torch.no_grad():return model(torch.from_numpy(v)).detach().numpy()
    # Record the end of training and prepare the input sequences for rolling forecasts.
    desc['training_complete']=dt.datetime.now().astimezone().isoformat()
    ids,targets,warn=testsets()
    def pred(z):return np.stack([(apply(m,(z-mu)/sd)*s+c)*np.array(H) for m in models])
    fore=pred(targets);alerts=pred(warn).reshape(len(S),100,24,2)
    assert fore.shape==(10,794,2) and np.isfinite(fore).all() and np.isfinite(alerts).all()
    fn=dest/'issued.npz';np.savez_compressed(fn,pred=fore,alerts=alerts,seeds=S)
    save(dest/'inputs.csv',ids)
    if which=='LSTM':
        save(dest/'training_rows.csv',[dict(idx=i,point=p,segment=k,origin=t,target_date=td,h=H[j],actual=r*H[j],weight=w[i,j]) for i,p,k,t,td,j,r in labs])
    desc.update(end=dt.datetime.now().astimezone().isoformat(),issued=sha(fn),keys=sha(dest/'inputs.csv'),issued_shape=list(fore.shape),alarm_shape=list(alerts.shape))
    js(dest/'sealed.json',desc)
    print('issued',which,sha(fn),flush=True)
if __name__=='__main__':main(sys.argv[1])
