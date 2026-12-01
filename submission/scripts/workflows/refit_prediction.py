"""Refit a logged validation-selected recipe and predict, without stored weights or planner calls."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def refit(args):
    import joblib
    from superagent.common.json_io import write_json, event
    from superagent.governance.frozen_bundle import runtime_fingerprint
    from superagent.preprocessing.datasets import read_csv, file_hash
    from superagent.runtime.orchestrator import run_worker
    import subprocess
    import os
    from superagent.models.cache import text_cache_root, torch_cache_root

    run = args.run.resolve()
    manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
    profile = json.loads((run/'profile.json').read_text(encoding='utf-8'))
    source = run/'source_snapshot'
    if runtime_fingerprint(source) != manifest['source_sha256']:
        raise ValueError('Recorded source snapshot hash mismatch')
    trials = [json.loads(line) for line in (run/'trials.jsonl').read_text(encoding='utf-8').splitlines()]
    chosen = next(t for t in trials if t['trial'] == summary['selected_trial'])
    if chosen['status'] != 'success':
        raise ValueError('Selected logged trial is not successful')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = dict(manifest['config'])
    converter = None
    if args.numpy_input:
        spec = importlib.util.spec_from_file_location('task_conversion', ROOT/'scripts/data/convert_numpy_task.py')
        converter = importlib.util.module_from_spec(spec); spec.loader.exec_module(converter)
        directory = output/'converted';directory.mkdir()
        train_path, val_path, test_path = [directory/f'{s}.csv' for s in ('train','val','test')]
        converter.convert_split(args.numpy_input.resolve(), 'train', train_path)
        converter.convert_split(args.numpy_input.resolve(), 'val', val_path)
    else:
        if not all((args.train, args.validation, args.test)):
            raise ValueError('Supply --train, --validation and --test, or --numpy-input')
        train_path, val_path, test_path = [p.resolve() for p in (args.train,args.validation,args.test)]
    if len({p.resolve() for p in (train_path,val_path,test_path)}) != 3:
        raise ValueError('Fitting and designated test paths must be distinct')
    config.update(train_csv=str(train_path), validation_csv=str(val_path), test_csv=str(test_path),
                  llm_mode='disabled')
    # Existing CLI workers only fit; disabling planning does not change model parameters.
    data = {'train':read_csv(train_path,config.get('id_column'),config['target_column']),
            'validation':read_csv(val_path,config.get('id_column'),config['target_column'])}
    split = output/'_fit.joblib';joblib.dump(data,split)
    metadata = {'schema_version':1,'profile':profile,'config':config,
                'candidate':chosen['candidate'],'source_sha256':manifest['source_sha256'],
                'selected_training_resources':chosen.get('training_resources'),
                'data_sha256':{'train_csv':file_hash(train_path),'validation_csv':file_hash(val_path)},
                'purpose':'Refit recorded recipe; no planner API calls or new search',
                'submission':manifest.get('submission',{})}
    event(output,'recorded_recipe_selected',trial=chosen['trial'],candidate=chosen['candidate'])
    request={'config':config,'profile':profile,'candidate':chosen['candidate'],
             'code_root':str(source),'data_path':str(split),'metadata':metadata,
             'mode':'final','model_path':str(output/'model.joblib')}
    try:
        result=run_worker(request,output/'fit',args.timeout,config['threads'])
        write_json(output/'refit_result.json',result)
        if result['status'] != 'success':
            raise RuntimeError('Refit failed; inspect fit/result.json and worker logs')
        event(output,'refit_completed_before_test')
        if converter:
            converter.convert_split(args.numpy_input.resolve(),'test',test_path)
        env=os.environ.copy();env['SUPERAGENT_MODEL_CACHE']=str(text_cache_root());env['TORCH_HOME']=str(torch_cache_root())
        subprocess.run([sys.executable,str(source/'main.py'),'predict','--model',str(output/'model.joblib'),
                        '--input',str(test_path),'--output',str(output/'predictions.csv')],
                       cwd=source,env=env,check=True,timeout=args.timeout)
    finally:
        split.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True,help='Recorded agent directory containing manifest/profile/summary/trials/source_snapshot')
    p.add_argument('--train',type=Path);p.add_argument('--validation',type=Path);p.add_argument('--test',type=Path)
    p.add_argument('--numpy-input',type=Path,help='Original supplied train/val/test NumPy task directory')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--timeout',type=float,default=21600)
    args=p.parse_args()
    if args.timeout<=0:p.error('--timeout must be positive')
    if args.numpy_input and any((args.train,args.validation,args.test)):p.error('Use NumPy input OR CSV inputs')
    refit(args)

if __name__=='__main__':main()
