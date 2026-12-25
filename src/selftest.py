"""Synthetic boundary tests only. No solver, model or real trajectories."""
import numpy as np
from metrics import decide,measure,coverage,evt,FIELDS,direction
from design import *
def main():
    np.testing.assert_array_equal(direction(np.array([-.11,-.10,0.,.10,.11])),[-1,0,0,0,1])
    raw,d=evt(np.array([0,-1,88,-1]),np.array([-1,9,40,-1]));assert raw.tolist()==[6000,6000,50,0]
    y=np.zeros((2,23,144,7));s=np.full((2,23,2),-1);p=y.copy()
    for j in range(16):
        if (j//4+j%4)%2:
            y[:,j,71:,6]=1;y[:,j,71:,4]=2;s[:,j,1]=2880
    s[:,21:,0]=2840
    assert coverage(y,s)['ok']
    p[:,:,:,-2:]=-3;p[:,:,:,6]=6*y[:,:,:,6]-3;p[:,:,:,4]=y[:,:,:,4]
    a=measure(p,y,s);assert a['direction']['pairs']==32 and not a['direction']['incorrect']
    p[:,:,:,4]*=-1;assert measure(p,y,s)['direction']['incorrect']==32
    learning={};rec={}
    for a in ARMS:
        for n in SIZES:
            for w in WIDTHS:
                for seed in SEEDS:
                    tag=job(a,n,w,seed);learning[tag]=[{'brier':.2},{'brier':.1}]
                    rec[tag]=dict(by_source={k:[.1 if a=='K'and w==320 and n==768 else .2]*192 for k in FIELDS})
    r=np.array([.5]*192)
    assert decide(rec,r,True,learning)['verdict']=='CONTINUE'
    for seed in SEEDS:rec[job('K',768,320,seed)]['by_source']['lid']=[.4]*192
    assert decide(rec,r,True,learning)['verdict']=='STOP'
    for seed in SEEDS:
        rec[job('K',768,320,seed)]['by_source']['lid']=[.2]*192
        rec[job('K',768,320,seed)]['by_source']['brier']=[.2]*192
    test=decide(rec,r,True,learning);assert test['verdict']=='STOP'and not test['gates']['control']
    print('PASS: mixed outcomes, time, direction, pairing, zero CI boundary, regression veto')
if __name__=='__main__':main()
