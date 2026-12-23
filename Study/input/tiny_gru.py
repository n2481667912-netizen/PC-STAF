"""Small GRU with explicit elapsed-time input and masked 1-/3-day squared loss."""
import numpy as np
from scipy.special import expit

def init_params(seed, size=4):
    rng=np.random.default_rng(seed)
    weights={}
    for gate in ("z","r","g"):
        weights["W"+gate]=rng.normal(0,1/np.sqrt(size+2),(2,size))
        weights["U"+gate]=rng.normal(0,1/np.sqrt(size+2),(size,size))
        weights["b"+gate]=np.zeros(size)
    weights["V"]=rng.normal(0,1/np.sqrt(size),(size,2))
    weights["c"]=np.zeros(2)
    return weights

def forward(w,x):
    prev=np.zeros((len(x),len(w["bz"])))
    steps=[]
    for u in x.transpose(1,0,2):
        z=expit(u@w["Wz"]+prev@w["Uz"]+w["bz"])
        r=expit(u@w["Wr"]+prev@w["Ur"]+w["br"])
        g=np.tanh(u@w["Wg"]+(r*prev)@w["Ug"]+w["bg"])
        nxt=(1-z)*prev+z*g
        steps.append((u,prev,z,r,g))
        prev=nxt
    return prev@w["V"]+w["c"],prev,steps

def loss_grad(w,x,y,weight):
    pred,last,steps=forward(w,x)
    err=pred-y
    loss=.5*np.sum(weight*err**2)
    delta=weight*err
    grad={key:np.zeros_like(a) for key,a in w.items()}
    grad["V"]=last.T@delta;grad["c"]=delta.sum(axis=0)
    dh=delta@w["V"].T
    for u,old,z,r,g in reversed(steps):
        dg=dh*z*(1-g*g)
        dz=dh*(g-old)*z*(1-z)
        temp=dg@w["Ug"].T
        dr=temp*old*r*(1-r)
        for gate,d,hidden in [("g",dg,r*old),("r",dr,old),("z",dz,old)]:
            grad["W"+gate]+=u.T@d
            grad["U"+gate]+=hidden.T@d
            grad["b"+gate]+=d.sum(axis=0)
        dh=dh*(1-z)+temp*r+dr@w["Ur"].T+dz@w["Uz"].T
    for key in w:
        if key.startswith(("W","U","V")):
            loss+=.005*(w[key]**2).sum()
            grad[key]+=.01*w[key]
    return loss,grad

def fit(x,y,weights,seed):
    w=init_params(seed)
    v={k:np.zeros_like(a) for k,a in w.items()}
    s={k:np.zeros_like(a) for k,a in w.items()}
    for i in range(1,201):
        _,gr=loss_grad(w,x,y,weights)
        for k,d in gr.items():
            v[k]=.9*v[k]+.1*d;s[k]=.999*s[k]+.001*d*d
            w[k]-=.01*(v[k]/(1-.9**i))/(np.sqrt(s[k]/(1-.999**i))+1e-8)
    return w

def gradient_check():
    rng=np.random.default_rng(12);x=rng.normal(size=(3,7,2));y=rng.normal(size=(3,2))
    m=np.array([[.1,.3],[.2,.3],[0,.1]])
    w=init_params(5);_,g=loss_grad(w,x,y,m)
    for key in w:
        idx=(0,)*w[key].ndim;stored=w[key][idx];eps=1e-6
        w[key][idx]=stored+eps;p=loss_grad(w,x,y,m)[0]
        w[key][idx]=stored-eps;q=loss_grad(w,x,y,m)[0]
        w[key][idx]=stored
        assert abs((p-q)/(2*eps)-g[key][idx])<1e-7,key
