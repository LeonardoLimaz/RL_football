"""Train on paired simulated alternatives and freeze the threshold on validation games."""
import argparse
import csv
import gzip
import json
from itertools import product

import numpy as np
import torch
from torch import nn
from core.checkpoint import latest_checkpoint_path,load_checkpoint,save_checkpoint
from core.file_io import atomic_write_json
from scripts.collect_pass_selector import ROOT,REPORT,SPLITS,SIDES,OPP
from scripts.db5_runtime import sha
from scripts.pass_selector_runtime import Predictor
from scripts.run_opponent_study import read
from scripts.summarize_pressure_pass import write_table

EPOCHS=80
SEED=179
QUANTILES=(.50,.70,.80,.90,.95,.98)


def goal(outcome):
    return int(outcome['end']=='goal_for')-int(outcome['end']=='goal_against')


def label(base,alt):
    if goal(alt)!=goal(base):
        return int(goal(alt)>goal(base))
    saves=base['loss']-alt['loss']
    progress=alt['advanced']-base['advanced']
    return int((saves>0 and alt['retained'] and progress>=0) or (saves>=0 and progress>0))


def bank(split):
    rows=[]
    for seed,side,opp in product(SPLITS[split],SIDES,OPP):
        data=read(ROOT/'data'/split/f'{seed}-{side}-{opp}.json')
        if (data['split'],data['seed'],data['side'],data['opponent'],data['steps'])!=(split,seed,side,opp,3001):
            raise ValueError('Wrong case bank')
        for case in data['cases']:
            rows.append(dict(split=split,seed=seed,side=side,opponent=opp,
                             label=label(case['original'],case['pass']),**case))
    return rows


def local(rows,probs,threshold):
    picked=probs>=threshold
    y=np.array([r['label'] for r in rows],dtype=bool)
    saved=introduced=gained=regressed=goals=retained=0
    for use,r in zip(picked,rows):
        if not use:
            continue
        a,b=r['original'],r['pass']
        change=a['loss']-b['loss']
        progress=b['advanced']-a['advanced']
        saved+=max(change,0)
        introduced+=max(-change,0)
        gained+=max(progress,0)
        regressed+=max(-progress,0)
        goals+=goal(b)-goal(a)
        retained+=b['retained']-a['retained']
    return dict(n=len(rows),positives=int(y.sum()),chosen=int(picked.sum()),
                true_positive=int((picked & y).sum()),saved=saved,introduced=introduced,
                net_saves=saved-introduced,advanced_gained=gained,advanced_lost=regressed,
                net_progress=gained-regressed,net_goals=goals,net_retained=retained)


def fit(train,val):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    x=np.array([r['features'] for r in train],dtype=np.float32)
    y=torch.tensor([r['label'] for r in train],dtype=torch.float32)
    if len(y.unique())!=2:
        raise ValueError('Training bank lacks either positive or negative cases')
    mean=x.mean(0)
    scale=x.std(0)
    scale[scale<1e-5]=1
    inputs=torch.from_numpy(np.clip((x-mean)/scale,-6.,6.))
    model=nn.Sequential(nn.Linear(x.shape[1],16),nn.Tanh(),nn.Linear(16,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
    folder=ROOT/'training'
    folder.mkdir(exist_ok=True)
    marker=folder/'protocol.json'
    spec=dict(script=sha(__file__),seed=SEED,epochs=EPOCHS,features=x.shape[1],train=len(train),validation=len(val),
              data={p.name:sha(p) for split in ('train','validation') for p in sorted((ROOT/'data'/split).glob('*.json'))})
    if marker.exists() and spec!=read(marker):
        raise ValueError('Training inputs changed')
    atomic_write_json(marker,spec)
    ck=latest_checkpoint_path(folder)
    history=[]
    if ck:
        saved=load_checkpoint(ck)['algorithm']
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        history=saved['history']
    valx=torch.tensor(np.clip((np.array([r['features'] for r in val],np.float32)-mean)/scale,-6.,6.))
    valy=torch.tensor([r['label'] for r in val],dtype=torch.float32)
    lossfn=nn.BCEWithLogitsLoss()
    for epoch in range(len(history)+1,EPOCHS+1):
        opt.zero_grad()
        loss=lossfn(model(inputs).flatten(),y)
        loss.backward()
        opt.step()
        with torch.no_grad():
            history.append(dict(epoch=epoch,train_bce=float(lossfn(model(inputs).flatten(),y)),
                                validation_bce=float(lossfn(model(valx).flatten(),valy))))
        if epoch%10==0:
            save_checkpoint(folder,epoch,dict(model=model.state_dict(),optimizer=opt.state_dict(),history=history),
                            checkpoints_to_keep=3)
            write_table(REPORT/'training_curve.csv',history)
    weights=dict(mean=mean.tolist(),scale=scale.tolist(),w1=model[0].weight.detach().tolist(),
                 b1=model[0].bias.detach().tolist(),w2=model[2].weight.detach().flatten().tolist(),
                 b2=model[2].bias.item(),threshold=.5)
    predict=Predictor(weights)
    tr=predict.probability(x)
    va=predict.probability(np.asarray([r['features'] for r in val],np.float32))
    choices=[]
    for q in QUANTILES:
        t=float(np.quantile(tr,q))
        result=local(val,va,t)
        choices.append(dict(quantile=q,threshold=t,**result))
    viable=[r for r in choices if r['chosen']>=8]
    if not viable:
        raise ValueError('Too few validation interventions at every preselected cutoff')
    passed=[r for r in viable if r['net_saves']>0 and r['net_progress']>=0 and r['net_goals']>=0]
    def order(r):
        return (r['net_goals'],r['net_saves']+r['net_progress'],r['net_saves'],r['threshold'])
    choice=max(passed or viable,key=order)
    weights['threshold']=choice['threshold']
    atomic_write_json(folder/'selector.json',weights)
    atomic_write_json(REPORT/'selection.json',dict(validation_gate=bool(passed),selected=choice,choices=choices,
                      fallback='Exploratory nonzero selector when no cutoff passes validation'))
    return weights


def report_local(weights):
    predict=Predictor(weights)
    results,table=[],[]
    with gzip.open(REPORT/'counterfactuals.jsonl.gz','wt',encoding='utf8') as stream:
        for split in SPLITS:
            all_rows=bank(split)
            for r in all_rows:
                stream.write(json.dumps(r,separators=(',',':'))+'\n')
            rows=[r for r in all_rows if r['verified']]
            probs=predict.probability(np.asarray([r['features'] for r in rows],np.float32))
            for r,p in zip(rows,probs):
                table.append(dict(split=split,seed=r['seed'],side=r['side'],opponent=r['opponent'],step=r['step'],
                    label=r['label'],probability=float(p),chosen=int(p>=predict.threshold),
                    original_loss=r['original']['loss'],pass_loss=r['pass']['loss'],
                    original_advanced=r['original']['advanced'],pass_advanced=r['pass']['advanced']))
            for group in ('all',*OPP):
                mask=np.array([group=='all' or r['opponent']==group for r in rows])
                subset=[r for r,keep in zip(rows,mask) if keep]
                p=probs[mask]
                y=np.array([r['label'] for r in subset],bool)
                auc=None
                if y.any() and (~y).any():
                    diff=p[y,None]-p[~y][None,:]
                    auc=float(np.mean((diff>0)+.5*(diff==0)))
                for rule,t in [('selector',predict.threshold),('always_pass',-1),('always_keep',2)]:
                    results.append(dict(split=split,opponent=group,rule=rule,auc=auc if rule=='selector' else None,
                        failed_replays=sum(not r['verified'] for r in all_rows if group=='all' or r['opponent']==group),
                        **local(subset,p,t)))
    write_table(REPORT/'local_cases.csv',table)
    atomic_write_json(REPORT/'local_results.json',results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test',action='store_true',help='Score the already frozen selector, including unseen local-test seeds')
    args=p.parse_args()
    REPORT.mkdir(parents=True,exist_ok=True)
    if args.test:
        report_local(read(ROOT/'training/selector.json'))
    else:
        fit(*([r for r in bank(s) if r['verified']] for s in ('train','validation')))


if __name__=='__main__':
    main()
