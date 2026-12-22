"""Small headline corrections to the original and equal-weight anchors."""
import sys
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from setup_data import OUT, DEV, TEST, KEYS, N, std, old, panel
from headlines import SAVE
from blend import scored,table

LOCK=SAVE/'selection.json'
MODELS=['RM','equal','close','overnight','both','equal_text']


def fingerprint():
    return {f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ['headlines.py','text_model.py','stable.py']}


def validate_rule():
    spec=json.loads(LOCK.read_text())
    assert spec['code']==fingerprint()
    return spec


def run(final):
    if final:
        spec=validate_rule()
    part='test' if final else 'dev'
    q=pd.read_parquet(OUT/'stable'/(part+'_predictions.parquet'))[KEYS+['fold','RM','equal']]
    texts=pd.concat([pd.read_parquet(SAVE/(f['name']+'.parquet')) for f in (TEST if final else DEV)],ignore_index=True)
    assert q[KEYS].equals(texts[KEYS])
    paired=std((texts.text_close+texts.text_gap).to_numpy().reshape(-1,N)).ravel()
    q['close']=q.RM+.00006*texts.text_close
    q['overnight']=q.RM+.00006*texts.text_gap
    q['both']=q.RM+.00006*paired
    q['equal_text']=q.equal+.00006*paired
    s=scored(q,panel(final))
    d=old.daily_scores(s,MODELS)
    tab,ms=table(d,MODELS)
    if not final:
        safe=(tab.monthly_sd<=tab.loc['RM','monthly_sd'])&(tab.without_best>=tab.loc['RM','without_best'])
        score=.65*tab.ic+.20*tab.without_best+.15*tab.bottom_quarter-.08*tab.monthly_sd
        spec=dict(code=fingerprint(),chosen=score[safe].idxmax(),scores=score.to_dict())
        if LOCK.exists():
            assert validate_rule()==spec
        else:
            LOCK.write_text(json.dumps(spec,indent=2))
    print('Historical choice',spec['chosen'])
    print(tab.to_string(float_format='%.8f'))
    tab.to_csv(SAVE/f'{part}.csv')
    d.to_csv(SAVE/f'{part}_daily.csv')
    ms.to_csv(SAVE/f'{part}_months.csv')
    q.to_parquet(SAVE/f'{part}_predictions.parquet',index=False)


if __name__=='__main__':
    run('--test' in sys.argv)
