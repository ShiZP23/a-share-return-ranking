"""Small dual-axis encoders. Train on original train only and preserve all checkpoints."""
from engine import *
from research.models_nn import TemporalTransformerCrossStock

EXPERTS=['soft_dual','pair_dual','gap_dual','neutral_dual','ordinal_dual','return_dual','news_dual']
STEPS=[2,4,6]
class Dual(nn.Module):
    def __init__(self,task):
        super().__init__()
        self.task=task
        self.core=TemporalTransformerCrossStock(12,lookback=5,hidden_dim=16,n_heads=2,
                          dropout=.25,market_gate=True)
        self.project=nn.Linear(36,12)
        if task=='news_dual':
            self.nk=nn.Linear(24,12)
            self.nv=nn.Linear(24,12)
        if task=='ordinal_dual':
            self.core.head[-1]=nn.Linear(32,7)

    def forward(self,x,n):
        b=len(x)
        x=x.reshape(b,N,5,3,12)
        z=.5*x.mean(3)+.5*x[:,:,:,2]+.25*self.project(x.flatten(3))
        if self.task=='news_dual':
            news=n.reshape(b,N,5,24)
            key,value=self.nk(news),self.nv(news)
            weight=torch.softmax((z@key.transpose(-2,-1))/12**.5,dim=-1)
            z=z+.35*(weight@value)
        return self.core(z)


def prepare(data,p):
    labels=p.groupby(['split','clean_ticker']).open.shift(-1)
    gap=np.log(labels/p.close).fillna(0.).to_numpy().reshape(-1,N).clip(-.23,.23)
    mask=data['mask'].numpy().astype(bool)
    lst=rankdata(np.where(mask,gap,np.nan),axis=1,nan_policy='omit')
    data['gap']=torch.tensor(np.nan_to_num((lst-.5)/mask.sum(1)[:,None].clip(1)-.5),dtype=torch.float32)
    st=data['misc'][:,:,:4]
    z=st.transpose(1,2)
    beta=torch.linalg.solve(z@st+torch.eye(4)*.1,z@data['rank'].unsqueeze(-1))
    data['neutral']=data['rank']-.8*(st@beta).squeeze(-1)


def train_task(data,name,seed,near):
    torch.manual_seed(seed)
    model=Dual(name)
    idx=data['days']['train']
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.03)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=6,eta_min=.0003)
    for epoch in range(1,7):
        model.train()
        for i in idx[torch.randperm(len(idx))].split(32):
            x,_,n=get(data,i)
            pred=model(x,n)
            m,y,r=data['mask'][i],data['y'][i],data['rank'][i]
            def ic(score,target):
                return -(normalize(score,m)*normalize(target,m)*m).sum()/m.sum()
            if name=='ordinal_dual':
                thresholds=torch.linspace(-.375,.375,7)
                target=(r[:,:,None]>thresholds).float()
                logits=pred+torch.logit(.5-thresholds)
                bce=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
                loss=(bce.mean(2)*m).sum()/m.sum()+.08*ic(logits.sigmoid().mean(2),r)
            elif name=='neutral_dual':
                loss=ic(pred,data['neutral'][i])
            elif name=='gap_dual':
                loss=.75*ic(pred,data['gap'][i])+.25*ic(pred,r)
            elif name=='return_dual':
                loss=ic(pred,y)+50*((pred-y)**2*m).sum()/m.sum()
            else:
                loss=loss_fn('matched' if name=='pair_dual' else 'soft',pred,None,m,y,r,
                             near[i] if name=='pair_dual' else None)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        sched.step()
        if epoch in STEPS:
            torch.save(model.state_dict(),OUT/f'{name}_{seed}_{epoch}.pt')


@torch.no_grad()
def score(data,split):
    result={}
    for name in EXPERTS:
        model=Dual(name)
        values=[]
        for epoch in STEPS:
            for seed in SEEDS:
                model.load_state_dict(torch.load(OUT/f'{name}_{seed}_{epoch}.pt',weights_only=True,map_location='cpu'))
                model.eval()
                parts=[]
                for i in data['days'][split].split(32):
                    x,_,n=get(data,i)
                    a=model(x,n)
                    if name=='ordinal_dual':
                        a=(a+torch.logit(.5-torch.linspace(-.375,.375,7))).sigmoid().mean(2)
                    parts.append(normalize(a,torch.ones_like(a)).numpy())
                values.append(np.vstack(parts).ravel().astype(float))
        for e,epoch in enumerate(STEPS):
            result[name+str(epoch)]=np.mean(values[2*e:2*e+2],axis=0)
        result[name]=np.mean(values,axis=0)
    return pd.DataFrame(result)


if __name__=='__main__':
    p=panel()
    data=tensorize(p)
    prepare(data,p)
    near=partners(data)
    for seed in SEEDS:
        for task in EXPERTS:
            if (OUT/f'{task}_{seed}_6.pt').exists():
                continue
            start=time.time()
            train_task(data,task,seed,near)
            print(task,seed,round(time.time()-start,1),'seconds',flush=True)
