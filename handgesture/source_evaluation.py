"""Account for rejected source samples and pair bootstrap draws by person."""
from itertools import combinations

import numpy as np
import pandas as pd


def join_source_predictions(source_test, accepted_ids, predictions):
    required={'sample_id','user_id','class_id'}
    if required-set(source_test) or not source_test.sample_id.is_unique or source_test.empty:
        raise ValueError('Invalid source test IDs or schema')
    if source_test[list(required)].isna().any().any() or not set(source_test.class_id).issubset(range(6)):
        raise ValueError('Missing subject or invalid source labels')
    if source_test.user_id.astype(str).str.strip().eq('').any():
        raise ValueError('Missing user_id')
    accepted_list=list(accepted_ids);accepted=set(accepted_list)
    if len(accepted)!=len(accepted_list) or not accepted.issubset(set(source_test.sample_id)):
        raise ValueError('Invalid accepted IDs')
    result=source_test[['sample_id','user_id','class_id']].sort_values('sample_id').copy()
    truth=result.set_index('sample_id').class_id
    result['accepted']=result.sample_id.isin(accepted)
    if not predictions:raise ValueError('No model predictions')
    for name,p in predictions.items():
        if not name.isidentifier() or not {'sample_id','y_true','y_pred'}.issubset(p):
            raise ValueError('Invalid prediction schema')
        if not p.sample_id.is_unique or set(p.sample_id)!=accepted:
            raise ValueError('Prediction IDs differ from accepted source test IDs')
        if not np.array_equal(p.y_true,truth.loc[p.sample_id].to_numpy()):
            raise ValueError('Prediction truth differs from source')
        if p.y_pred.isna().any() or not set(p.y_pred).issubset(range(6)):
            raise ValueError('Invalid predicted labels')
        result['pred_'+name]=result.sample_id.map(p.set_index('sample_id').y_pred).fillna(-1).astype(int)
    return result.reset_index(drop=True)


def _fraction(numerator, denominator, missing=0.):
    numerator,denominator=np.broadcast_arrays(numerator,denominator)
    return np.divide(numerator,denominator,out=np.full(numerator.shape,missing,dtype=float),where=denominator!=0)


def _metrics(counts):
    conditional=counts[...,1:]
    true_source=counts.sum(axis=-1)
    true_accepted=conditional.sum(axis=-1)
    predicted=conditional.sum(axis=-2)
    tp=np.diagonal(conditional,axis1=-2,axis2=-1)
    correct=tp.sum(axis=-1);source=true_source.sum(axis=-1);accepted=true_accepted.sum(axis=-1)
    return dict(coverage=_fraction(accepted,source),
                accuracy_conditional=_fraction(correct,accepted,missing=np.nan),
                macro_f1_conditional=_fraction(2*tp,true_accepted+predicted).mean(axis=-1),
                success_source=_fraction(correct,source),
                macro_recall_source=_fraction(tp,true_source).mean(axis=-1))


def _person_counts(joined, model, inverse, people):
    values=np.zeros((people,6,7),dtype=np.int64)
    np.add.at(values,(inverse,joined.class_id.to_numpy(),joined['pred_'+model].to_numpy()+1),1)
    return values


def summarize_source(joined):
    result={}
    _,inverse=np.unique(joined.user_id,return_inverse=True)
    for model in sorted(c[5:] for c in joined if c.startswith('pred_')):
        counts=_person_counts(joined,model,inverse,len(set(inverse))).sum(axis=0)
        metrics=_metrics(counts)
        correct=int(np.diag(counts[:,1:]).sum())
        result[model]={**{k:float(v) if np.isfinite(v) else None for k,v in metrics.items()},
                       'source_samples':len(joined),'accepted_samples':int(joined.accepted.sum()),'correct':correct,
                       'source_recall_by_class':{str(c):float(_fraction(counts[c,c+1],counts[c].sum())) for c in range(6)}}
    return result


def bootstrap_source(joined,n_bootstrap=2000,seed=42):
    if n_bootstrap<1 or joined.empty:raise ValueError('Need positive bootstrap count and source data')
    people,inverse=np.unique(joined.user_id,return_inverse=True)
    rng=np.random.default_rng(seed)
    # The same person multiplicities are used for every model and metric.
    weights=rng.multinomial(len(people),np.ones(len(people))/len(people),size=n_bootstrap).astype(float)
    samples={}
    for model in sorted(c[5:] for c in joined if c.startswith('pred_')):
        counts=_person_counts(joined,model,inverse,len(people))
        draws=(weights@counts.reshape(len(people),-1)).reshape(n_bootstrap,6,7)
        samples[model]=_metrics(draws)
    def interval(values):
        finite=values[np.isfinite(values)]
        if not len(finite):return dict(lower=None,upper=None)
        lower,upper=np.percentile(finite,[2.5,97.5])
        return dict(lower=float(lower),upper=float(upper))
    return dict(resampling_unit='user_id',people=len(people),bootstrap_samples=n_bootstrap,seed=seed,
                confidence_level=.95,
                models={m:{k:interval(v) for k,v in values.items()} for m,values in samples.items()},
                differences={a+'_minus_'+b:{k:interval(samples[a][k]-samples[b][k]) for k in samples[a]}
                             for a,b in combinations(samples,2)},
                caveat='Conditional accuracy intervals omit draws with no accepted samples; fixed six-class macro metrics use zero for undefined class scores. Group IDs do not establish session independence.')
