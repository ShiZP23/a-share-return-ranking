"""Full 15-session multi-task Transformer with a monthly robustness objective."""
from engine import *
from experts import prepare
from research.models_nn import TemporalTransformerCrossStock

AUX=['split','robust','within']
EPOCH=[3,6,9]


def create():
    m=TemporalTransformerCrossStock(12,lookback=15,hidden_dim=24,n_heads=3,dropout=.25,market_gate=True)
    m.head[-1]=nn.Linear(48,4)
    return m


def rank_label(x,mask):
    r=rankdata(np.where(mask,x,np.nan),axis=1,nan_policy='omit')
    return torch.tensor(np.nan_to_num((r-.5)/mask.sum(1)[:,None].clip(1)-.5),dtype=torch.float32)


def fit(data,p):
    prepare(data,p)
    g=p.groupby(['split','clean_ticker'])
    day=np.log(g.close.shift(-1)/g.open.shift(-1)).fillna(0.).to_numpy().reshape(-1,N)
    mask=data['mask'].numpy().astype(bool)
    day=rank_label(day,mask)
    idx=data['days']['train']
    month=p.date.iloc[::N].dt.strftime('%Y%m').to_numpy()
    for seed in SEEDS:
        for name in AUX:
            if (OUT/f'{name}_{seed}_9.pt').exists():
                continue
            start=time.time()
            torch.manual_seed(seed)
            model=create()
            opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.04)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=9,eta_min=.0002)
            for epoch in range(1,10):
                model.train()
                if name=='robust':
                    months=[idx[month[idx.numpy()]==k] for k in np.unique(month[idx.numpy()])]
                    batches=[months[j] for j in torch.randperm(len(months))]
                else:
                    batches=idx[torch.randperm(len(idx))].split(28)
                for i in batches:
                    m=data['mask'][i]
                    out=model(data['x'][i-14].reshape(len(i),N,15,12))
                    def daily(a,b):
                        return (normalize(a,m)*normalize(b,m)*m).sum(1)/m.sum(1)
                    ric=daily(out[:,:,0],data['rank'][i])
                    ric_mean=daily(out[:,:,0],data['y'][i])
                    roi=daily(out[:,:,1],data['gap'][i])
                    rday=daily(out[:,:,2],day[i])
                    rs=daily(out[:,:,3],data['neutral'][i])
                    if name=='within':
                        reward=.20*ric+.35*roi+.05*rday+.4*rs
                    else:
                        reward=.35*ric+.10*ric_mean+.35*roi+.10*rday+.10*rs
                    loss=-reward.mean()
                    if name=='robust':
                        loss=loss+2.*(reward.mean()-.065).clamp_max(0.)**2
                    loss+=.002*(out**2).mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    opt.step()
                sched.step()
                if epoch in EPOCH:
                    torch.save(model.state_dict(),OUT/f'{name}_{seed}_{epoch}.pt')
            print(name,seed,round(time.time()-start,1),'seconds',flush=True)


@torch.no_grad()
def predict(data,split):
    result={}
    model=create().eval()
    for task in AUX:
        values=[]
        for seed in SEEDS:
            for e in EPOCH:
                model.load_state_dict(torch.load(OUT/f'{task}_{seed}_{e}.pt',weights_only=True,map_location='cpu'))
                chunks=[]
                for i in data['days'][split].split(28):
                    out=model(data['x'][i-14].reshape(len(i),N,15,12))
                    out=(out-out.mean(1,keepdim=True))/(out.std(1,keepdim=True)+1e-7)
                    chunks.append(out.numpy().reshape(-1,4))
                values.append(np.vstack(chunks))
        a=np.mean(values,axis=0,dtype=float)
        for j,k in enumerate(['total','gap','intr','style']):
            result[task+'_'+k]=a[:,j]
        result[task]=a@np.array([.35,.35,.1,.20])
    return pd.DataFrame(result)


if __name__=='__main__':
    p=panel()
    fit(tensorize(p),p)
