"""Regenerate full price-only model scores, independently of the test eligibility mask."""
import sys, json, importlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.runner import SharedDatasetCache, _run_nn, _run_ridge, _save_split_predictions
from research.schemas import ExperimentSpec
from src.config import OUTPUT_DIR,PROJECT_DIR
import torch
wf = importlib.import_module("05_walk_forward")
out = OUTPUT_DIR / "revised"

def main():
    torch.set_num_threads(6)
    cache=SharedDatasetCache()
    for prefix,fn in [('s1_02',_run_ridge),('s4_03',_run_nn)]:
        spec=next(x for f in sorted((PROJECT_DIR/'research/queues').glob('*.json'))
                  for x in json.loads(f.read_text()) if x['exp_id'].startswith(prefix))
        print('Training',spec['exp_id'],flush=True)
        pred,_=fn(ExperimentSpec.from_dict(spec),cache)
        dest=out/prefix
        _save_split_predictions(cache.df,pred,dest)
        (dest/'spec.json').write_text(json.dumps(spec,indent=2))
        print('Saved',dest,flush=True)
    del cache
    panel,_=wf.build_continuous_panel()
    wf.run_wf_dual_transformer(panel,[42,1024],full_output=out/'tf_full')

if __name__ == '__main__':
    main()
