"""Run aligned controls in a single larger physics batch, never pairing a teacher with a student."""
import torch
from actions19 import mount,action
from mechanics20 import run_volume
from interior19 import default,paired

BRANCHES=("prior","paired","field")


def hypotheses(m,p,z,policy):
    return {"field":z,"paired":paired(z),
            "prior":default(m,len(p["x"]),policy["prior"],policy["decode"])}


def combined(m,cut,p,items,net,key,include):
    g,prior,z=mount(m,cut,p,items["field"],key)
    if tuple(include)==("field",):
        return {"field":run_volume(g,prior,z,net,key)}
    n=len(prior["x"])
    public={k:torch.cat([v]*len(include)) for k,v in prior.items()}
    choice={k:torch.cat([items[arm][k] for arm in include]) for k in z}
    volume=key in ("strike","notch")
    if volume:
        out=run_volume(g,public,choice,net,key)
    else:
        out=action(g,public,choice,net,key)
    data={}
    for i,arm in enumerate(include):
        data[arm]={k:v if k in ("finite","violations","residual") else v[i*n:(i+1)*n] for k,v in out.items()
                   if arm=="field" or k not in ("pair","loss")}
    return data


def sequential(m,cut,p,items,net,key,include):
    g,prior,_=mount(m,cut,p,items["field"],key)
    volume=key in ("strike","notch")
    return {k:(run_volume(g,prior,items[k],net,key) if volume and k=="field" else
               action(g,prior,items[k],net,key)) for k in include}
