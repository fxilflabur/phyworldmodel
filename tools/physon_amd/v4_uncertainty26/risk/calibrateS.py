"""One calibration setting for all seeds and both transfer panels."""
import numpy as np
import torch
from baseS import HOME,SEEDS,boot,sha,jsonwrite
from fitS import dataset,model
from ruleS import state_grid,event_grid


@torch.no_grad()
def predict(net,x):
    from riskS import KEYS
    logits,cost=net(*(x[k].half().float() for k in KEYS))
    return logits.sigmoid().cpu().numpy().astype(np.float64),cost.cpu().numpy().astype(np.float64)


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    boot((101,),"cpu")
    d,proof=dataset("tune","cpu")
    predictions=[]
    for j,row in enumerate(proof.values()):
        ids=slice(j*128,j*128+128)
        net=model(row["seed"],device="cpu")
        predictions.append(predict(net,{k:v[ids] for k,v in d.items()}))
    pr,cost=[np.concatenate(x) for x in zip(*predictions)]
    y={k:v.cpu().numpy().astype(np.float64) for k,v in d.items()}
    risk,events=event_grid(y,y["votes"],pr)
    state,policies=state_grid(y,cost)
    report=dict(event_rule=risk,physical_rule=state,event_grid=events,state_grid=policies,tune=proof)
    jsonwrite(HOME/"selection.json",report)
    print("CHOSEN",risk,state,events["trials"],flush=True)


if __name__=="__main__":
    main()
