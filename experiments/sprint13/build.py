"""Measure checkpoints on development data. Test access is gated by a saved selection."""
import sys
from scores import *
import experts
import distribution


def build(split):
    if split=='test':
        from evaluation import lock
        lock()
    p=panel(split=='test')
    data=tensorize(p)
    data_anchor=get_anchors(p,split)
    tiny=neural(data,split)
    dual=experts.score(data,split)
    trees=distribution.scores(data,split)
    pred=pd.concat([data_anchor,tiny,dual,trees],axis=1)
    assert len(pred)==len(p[p.split.eq(split)]) and pred.select_dtypes('number').notna().all().all()
    pred.to_parquet(OUT/f'features_{split}.parquet',index=False)
    if split=='val':
        q=eligible(p,pred)
        cols=list(tiny)+list(dual)+list(trees)
        results=summary(daily_scores(q,cols),cols)
        results[['ic']].to_csv(OUT/'checkpoint_ic.csv')
        print(results.loc[list(dual)+list(trees),['ic']].round(6))


if __name__=='__main__':
    build('test' if '--test' in sys.argv else 'val')
