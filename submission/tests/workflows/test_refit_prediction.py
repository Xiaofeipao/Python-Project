"""A weight-free recorded recipe must rebuild preprocessing and produce predictions."""
import argparse
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from superagent.config import TaskConfig
from superagent.governance.frozen_bundle import program_files, runtime_fingerprint

ROOT=Path(__file__).resolve().parents[2]

class RefitSolutionContract(unittest.TestCase):
    def test_csv_recipe_refits_without_existing_model(self):
        spec=importlib.util.spec_from_file_location('refit_solution',ROOT/'scripts/workflows/refit_prediction.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);run=base/'record';source=run/'source_snapshot';source.mkdir(parents=True)
            for original in program_files(ROOT):
                target=source/original.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(original,target)
            config=TaskConfig(train_csv='unused',target_column='label',id_column='id',data_type='tabular',enable_torch=False)
            (run/'manifest.json').write_text(json.dumps({'config':config.to_dict(),'source_sha256':runtime_fingerprint(source)}))
            (run/'summary.json').write_text(json.dumps({'selected_trial':1}))
            (run/'profile.json').write_text(json.dumps({'data_type':'tabular','features':['x'],'numeric_columns':['x'],'categorical_columns':[]}))
            (run/'trials.jsonl').write_text(json.dumps({'trial':1,'status':'success','candidate':{'family':'dummy'}})+'\n')
            for split in ('train','val','test'):
                pd.DataFrame({'id':range(8),'x':range(8),'label':['a','b']*4}).to_csv(base/f'{split}.csv',index=False)
            args=argparse.Namespace(run=run,output=base/'refit',numpy_input=None,
                train=base/'train.csv',validation=base/'val.csv',test=base/'test.csv',timeout=60)
            module.refit(args)
            self.assertTrue((base/'refit/model.joblib').is_file())
            self.assertEqual(len(pd.read_csv(base/'refit/predictions.csv')),8)
            self.assertFalse((base/'refit/_fit.joblib').exists())

if __name__=='__main__':unittest.main()
