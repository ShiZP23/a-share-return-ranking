"""Fixed split, 15 sessions per stock, one predicted log return per stock and day."""
from pathlib import Path
import sys, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from src.data import load_prices, build_daily_news_table
from src.features import NEWS_DAILY_COLS
OUT=ROOT/'outputs/sprint13'
OUT.mkdir(exist_ok=True)
N=308
KEYS=['date','clean_ticker']
SEEDS=[42,1024]
TRIALS=['soft','matched','gaussian','masked','news','pair','joint','pearson']
torch.set_num_threads(5)


def panel(final=False):
    p=load_prices(['train','val','test'] if final else ['train','val'])
    news=build_daily_news_table(p)
    p=p.merge(news[news.date<=p.date.max()],on=KEYS,how='left',validate='1:1')
    p=p.sort_values(KEYS).reset_index(drop=True)
    assert p.groupby('date').size().eq(N).all()
    return p


def tensorize(p):
    def col(k):
        return p[k].fillna(0).to_numpy(float).reshape(-1,N)
    def ratio(x,y):
        return np.log(x.clip(1e-6)/y.clip(1e-6)).clip(-.23,.23)
    def norm(a):
        return ((a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+1e-7)).clip(-4,4)
    def avg(a,w):
        out=a.copy()
        for i in range(1,w):
            out[i:]+=a[:-i]
        return out/np.minimum(w,np.arange(1,len(out)+1))[:,None]
    c,o,h,l,v=[col(k) for k in ['close','open','high','low','vwap']]
    r=np.log1p(col('close_return').clip(-.2,.25))
    day=ratio(c,o)
    gap=r-day
    late=ratio(c,v)
    width=ratio(h,l)
    pos=(c-l)/(h-l+1e-7)-.5
    vol=np.log1p(col('vol'))
    price=np.log(col('close_nr').clip(.5))
    amount=vol+price
    daily=[r,day,gap,late,ratio(v,o),width,pos,vol,amount,price,
           ratio(h,np.maximum(o,c)),ratio(np.minimum(o,c),l)]
    std=np.maximum(avg(r*r,15)-avg(r,15)**2,0)**.5
    styles=[std,avg(amount,15),price,avg(r,15)]
    fixed=styles+[vol-avg(vol,15),width,abs(r),r/(std+.007)]
    for x in [r,day,gap,late,pos,width]:
        fixed.extend([x,avg(x,3),avg(x,15),x-avg(x,15)])
    def stack(cols):
        return torch.from_numpy(np.stack([norm(a) for a in cols],axis=2).astype('f'))
    news=[np.log1p(col('news_cnt')),col('news_wsent_mean'),col('news_rel_max'),
          col('news_intraday_wsent'),col('news_overnight_wsent'),col('news_pol_mean'),
          col('news_pol_std'),np.log1p(col('news_rel_sum'))]
    x=stack(daily)
    n=stack(news)
    misc=stack(fixed)
    # Each row ends at t. No rolling indicator goes through a second temporal window.
    def patches(d):
        return d.unfold(0,15,1).permute(0,1,3,2).reshape(len(d)-14,N,3,-1).contiguous()
    valid=col('is_valid_target').astype(bool)
    y=col('target_log_ret')
    train_mask=valid & (abs(y)<.23)
    valid_y=np.where(train_mask,y,np.nan)
    ranks=rankdata(valid_y,axis=1,nan_policy='omit')
    ranks=np.nan_to_num((ranks-.5)/train_mask.sum(1,keepdims=True).clip(1)-.5)
    split=p.split.to_numpy().reshape(-1,N)[:,0]
    indices=np.arange(14,len(split))
    days={k:torch.tensor(indices[(split[14:]==k)]) for k in ['train','val','test']}
    days['train']=days['train'][train_mask[days['train'].numpy()].sum(1)>N*.9]
    return dict(x=patches(x),news=patches(n),misc=misc,days=days,
                mask=torch.tensor(train_mask,dtype=torch.float32),
                y=torch.tensor(y,dtype=torch.float32),rank=torch.tensor(ranks,dtype=torch.float32),
                valid=valid)


class Patch(nn.Module):
    def __init__(self,news=False):
        super().__init__()
        self.news=news
        self.proj=nn.Linear(60,24)
        self.pos=nn.Parameter(torch.randn(1,1,3,24)*.03)
        self.att=nn.Linear(24,72)
        self.norm=nn.LayerNorm(24)
        self.ff=nn.Sequential(nn.Linear(24,32),nn.GELU(),nn.Dropout(.12),nn.Linear(32,24))
        self.decoder=nn.Linear(24,60)
        if news:
            self.cross=nn.Linear(40,48)
        self.top=nn.Sequential(nn.Linear(56,32),nn.SiLU(),nn.Dropout(.25),nn.Linear(32,2))
        self.skip=nn.Linear(32,1,bias=False)

    def encode(self,x):
        z=self.proj(x)+self.pos
        q,k,v=self.att(z).chunk(3,-1)
        w=torch.softmax((q*k[:, :, -1:]).sum(-1,keepdim=True)/24**.5,dim=2)
        context=self.norm(z[:,:,-1]+(w*v).sum(2))
        return context+self.ff(context)

    def forward(self,x,m,n):
        z=self.encode(x)
        if self.news:
            key,value=self.cross(n).chunk(2,-1)
            weights=torch.softmax((key*z.unsqueeze(2)).sum(-1,keepdim=True)/24**.5,dim=2)
            z=z+(weights*value).sum(2)
        score,logsd=self.top(torch.cat([z,m],dim=-1)).unbind(-1)
        return score+self.skip(m).squeeze(-1),logsd


def normalize(x,mask):
    den=mask.sum(1,keepdim=True).clamp_min(1)
    centered=x-(mask*x).sum(1,keepdim=True)/den
    return centered/(((centered**2)*mask).sum(1,keepdim=True)/den+1e-6).sqrt()


def partners(data):
    out=torch.zeros((len(data['mask']),N,32),dtype=torch.int32)
    for i in data['days']['train'].split(32):
        styles=data['misc'][i,:,:3]
        dist=torch.cdist(styles,styles)
        dist+=torch.eye(N)[None]*100
        out[i]=dist.topk(32,dim=2,largest=False).indices.int()
    return out


def gather(a,index):
    return torch.gather(a,1,index.flatten(1)).reshape(index.shape)


def loss_fn(name,s,logsd,m,y,r,near):
    z=normalize(s,m)
    tr=normalize(r,m)
    yy=y/.02
    def ic(a,b):
        return -((normalize(a,m)*normalize(b,m)*m).sum(1)/m.sum(1)).mean()
    def mse(a):
        return (((a-yy)**2)*m).sum()/m.sum()
    if name=='pearson':
        return ic(s,y)+.12*mse(.045*z)
    b=len(z)
    j=torch.randint(0,N,(b,N,24))
    pair_mask=m[:,:,None]*gather(m,j)
    def rank_loss(a):
        # Monte Carlo estimate of smooth rank over the other stocks of the same day.
        diff=a.unsqueeze(2)-gather(a,j)
        u=(torch.sigmoid(diff/.4)*pair_mask).sum(2)/pair_mask.sum(2).clamp_min(1)
        return ic(u,r)
    def pair_loss(ids):
        diff=(z.unsqueeze(2)-gather(z,ids))*.2
        sign=torch.sign(r.unsqueeze(2)-gather(r,ids))
        ok=m[:,:,None]*gather(m,ids)*(sign!=0)
        return ((F.softplus(-sign*diff)-np.log(2))*ok).sum()/ok.sum().clamp_min(1)
    if name=='gaussian':
        mu=.10*s
        sigma=.18+F.softplus(logsd)
        nll=(m*(torch.log(sigma)+.5*((yy-mu)/sigma)**2)).sum()/m.sum()
        sd=(sigma[:,:,None]**2+gather(sigma,j)**2).sqrt()
        prob=.5*(1+torch.erf((mu[:,:,None]-gather(mu,j))/(sd*2**.5)))
        win=(prob*pair_mask).sum(2)/pair_mask.sum(2).clamp_min(1)
        return ic(win,tr)+.35*nll+.12*mse(mu)
    if name=='pair':
        return 10*pair_loss(j)+.12*mse(.045*z)
    if name in ['matched','joint']:
        close=near.gather(2,torch.randint(0,32,(b,N,24))).long()
        both=5*(pair_loss(close)+pair_loss(j))
        if name=='matched':
            return both+.12*mse(.045*z)
        return .55*rank_loss(z)+.30*both+.15*ic(z,y)+.12*mse(.045*z)
    return .85*rank_loss(z)+.15*ic(z,y)+.12*mse(.045*z)


def get(data,i):
    return data['x'][i-14],data['misc'][i],data['news'][i-14]


@torch.no_grad()
def infer(model,data,ix,kind):
    model.eval()
    parts=[]
    for i in ix.split(32):
        s,l=model(*get(data,i))
        if kind=='gaussian':
            sd=.18+F.softplus(l)
            p=(s[:,:,None]-s[:,None,:])*.10/(sd[:,:,None]**2+sd[:,None,:]**2).sqrt()
            s=torch.erf(p/2**.5).mean(2)
        parts.append(normalize(s,torch.ones_like(s)).numpy())
    return np.vstack(parts).astype(float)


def train(data,kind,seed,nearest):
    torch.manual_seed(seed)
    model=Patch(kind in ['news','joint'])
    idx=data['days']['train']
    if kind in ['masked','joint']:
        opt=torch.optim.AdamW(model.parameters(),lr=.003)
        for _ in range(3):
            for i in idx[torch.randperm(len(idx))].split(32):
                x=data['x'][i-14]
                mask=torch.rand_like(x)<.22
                rep=model.encode(x.masked_fill(mask,0.))
                error=(model.decoder(rep)-x[:,:,-1])**2
                loss=(error*mask[:,:,-1]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.02)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=12,eta_min=.0004)
    for epoch in range(1,13):
        model.train()
        for i in idx[torch.randperm(len(idx))].split(24):
            s,l=model(*get(data,i))
            loss=loss_fn(kind,s,l,data['mask'][i],data['y'][i],data['rank'][i],
                         nearest[i] if kind in ['matched','joint'] else None)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        sched.step()
        if epoch in [4,8,12]:
            torch.save(model.state_dict(),OUT/f'{kind}_{seed}_{epoch}.pt')
    return model


if __name__=='__main__':
    data=tensorize(panel(False))
    print('Training days',len(data['days']['train']),'Validation days',len(data['days']['val']),flush=True)
    near=partners(data)
    for seed in SEEDS:
        for name in TRIALS:
            if (OUT/f'{name}_{seed}_12.pt').exists():
                continue
            t=time.time()
            train(data,name,seed,near)
            print(name,seed,round(time.time()-t,2),'seconds',flush=True)
