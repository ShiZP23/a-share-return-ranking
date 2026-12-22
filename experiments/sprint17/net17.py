"""Factorial graph, differentiable episodic adaptation and distributionally robust objectives."""
import itertools, time, json
import torch
from torch import nn
import numpy as np
from inputs17 import OUT,HERE,FIELDS,N,panel,prepare,targets,digest,threadpool_limits
CELLS=['plain','graph','meta','dro','graph_meta','graph_dro','meta_dro','graph_meta_dro']
SEEDS=[47,923]
SAVE=(5,12)
WEIGHTS=OUT/'weights'
WEIGHTS.mkdir(exist_ok=True)
def batch(a,i):return {k:v[i] for k,v in a.items()}

class EpisodeNet(nn.Module):
    def __init__(self,cell):
        super().__init__()
        self.graph='graph' in cell
        self.meta='meta' in cell
        self.encoder=nn.Sequential(nn.Linear(59,32),nn.LayerNorm(32),nn.SiLU(),nn.Linear(32,24),nn.SiLU())
        self.messages=nn.Sequential(nn.Linear(72,24),nn.SiLU(),nn.Linear(24,24))
        self.key=nn.Linear(10,10,bias=False)
        self.query=nn.Linear(10,10,bias=False)
        self.age=nn.Parameter(torch.linspace(-.6,.6,14))
        self.steps=nn.Parameter(torch.full((12,4),-1.))
        self.gate=nn.Sequential(nn.Linear(30,16),nn.SiLU(),nn.Linear(16,4))
        self.head=nn.Sequential(nn.Linear(24,16),nn.SiLU(),nn.Dropout(.08),nn.Linear(16,4))
        self.skip=nn.Linear(59,4,bias=False)
        nn.init.normal_(self.skip.weight,std=.004)
        nn.init.normal_(self.head[-1].weight,std=.025)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,a,ablate=''):
        x,s=a['x'],a['s']
        h=self.encoder(x)
        if self.graph and ablate!='edges':
            W=h.new_zeros(len(h),N,N).scatter_(2,a['edge'],a['w'])
            if ablate=='rotate':
                W=W.roll(shifts=(97,97),dims=(1,2))
            neighbors=W@h
            h=h+self.messages(torch.cat([h,neighbors,h-neighbors],dim=-1))
        pred=self.head(h)+self.skip(x)
        if self.meta and ablate!='adapt':
            # Learned attention matches support markets to t. Support ridge coefficients
            # are computed before training. Meta-parameters learn relevance and update size.
            similarity=(self.key(s[:,:-1])*self.query(s[:,-1:])).sum(-1)/np.sqrt(10)
            prob=torch.softmax(similarity+self.age,dim=-1)
            coef=(prob[:,:,None,None]*a['beta']).sum(1)
            gate=torch.sigmoid(self.gate(torch.cat([s[:,-1],s[:,-4:].mean(1),s.mean(1)],-1)))
            pred=pred+(x[:,:,:12]@(coef*torch.sigmoid(self.steps)))*gate[:,None,:]
        return pred-pred.mean(1,keepdim=True)

def measures(pred,y,mask):
    # Zero forecast is subtracted from square loss to remove irreducible scale differences.
    regret=((pred**2-2*pred*y)*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clip(min=1)
    return (regret*regret.new_tensor([.45,.10,.15,.30])).sum(1)

def train_one(cell,seed,a,y,mask):
    torch.manual_seed(seed)
    net=EpisodeNet(cell)
    optim=torch.optim.AdamW(net.parameters(),lr=.0022,weight_decay=.03)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=max(SAVE),eta_min=.00025)
    groups=a['group'][:len(y)]
    count=torch.bincount(groups,minlength=8).float()
    assert count.min()>=8
    probs=count/count.sum()
    robust='dro' in cell
    log_weight=torch.zeros_like(count)
    history=[]
    for epoch in range(1,max(SAVE)+1):
        net.train()
        weight=log_weight.softmax(0) if robust else probs
        obs=torch.empty(len(y))
        for i in torch.randperm(len(y)).split(16):
            optim.zero_grad(set_to_none=True)
            raw=measures(net(batch(a,i)),y[i],mask[i])
            obs[i]=raw.detach()
            loss=(raw*(weight/probs)[groups[i]]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),.5)
            optim.step()
        sched.step()
        risk=torch.zeros_like(count).scatter_add_(0,groups,obs)/count
        if robust:
            # Discounted exponentiated ascent on group excess losses. Cap log-ratios.
            log_weight=.85*log_weight+35*(risk-risk.mean())
            log_weight=log_weight.clamp(-1.25,1.25)
        history.append(dict(epoch=epoch,regret=risk.tolist(),weight=weight.tolist()))
        if epoch in SAVE:
            torch.save(net.state_dict(),WEIGHTS/f'{cell}_{seed}_{epoch}.pt')
    return history

def training():
    assert not (OUT/'freeze.json').exists()
    p=panel()
    p=p[p.date.dt.year<=2023]
    a=prepare(p[FIELDS])
    y,mask=targets(p)
    log={'counts':torch.bincount(a['group'][:-1]).tolist(),'examples':int(mask.sum()),'by_model':{}}
    print('Train only',log,flush=True)
    for cell,seed in itertools.product(CELLS,SEEDS):
        begin=time.time()
        log['by_model'][f'{cell}_{seed}']=train_one(cell,seed,a,y,mask)
        print(cell,seed,round(time.time()-begin,2),flush=True)
        (OUT/'train.json').write_text(json.dumps(log))
    (OUT/'training_source.json').write_text(json.dumps({f:digest(HERE/f) for f in ['inputs17.py','net17.py']}))

@torch.inference_mode()
def infer(a,ids,cell,ablate=''):
    ids=torch.as_tensor(ids,dtype=torch.long)
    predictions=[]
    for seed,epoch in itertools.product(SEEDS,SAVE):
        net=EpisodeNet(cell)
        net.load_state_dict(torch.load(WEIGHTS/f'{cell}_{seed}_{epoch}.pt',map_location='cpu',weights_only=True))
        net.eval()
        predictions.append(torch.cat([net(batch(a,i),ablate) for i in ids.split(16)]).numpy())
    return np.mean(predictions,axis=0).astype(float)

if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):training()
