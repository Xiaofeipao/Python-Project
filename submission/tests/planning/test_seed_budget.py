"""Budget-aware seed averaging stays independent of task identity and test data."""
import unittest
from superagent.planning.search.allocation import allocate_candidates
from superagent.planning.search.candidates import next_candidate
from superagent.config import TaskConfig
from superagent.models.factory import build_model

class SeedBudgetContracts(unittest.TestCase):
    def test_default_seed_blend_anchor_is_in_candidate_pool(self):
        config = TaskConfig(train_csv='unused', target_column='label')
        self.assertEqual(config.seed_blend_variant, 'oof75')
        profile = {'data_type': 'text', 'text_columns': ['left', 'right'],
                   'class_counts': {'0': 10, '1': 10}, 'text_encoder_available': True,
                   'torch_available': True, 'compute_profile': 'gpu_large'}
        candidate, _ = next_candidate(profile, [{'candidate': {'family': 'dummy'},
                                                 'status': 'success', 'score': .5}], 'accuracy')
        self.assertEqual(candidate['family'], 'pairwise_semantic_mlp_seed_blend')
        self.assertEqual(candidate['mlp_seeds'], 3)
        self.assertTrue(candidate['swap_tta'])

    def test_more_seeds_require_more_remaining_time(self):
        profile={'data_type':'text','rows':100,'remaining_search_seconds':100,
                 'trial_timeout_seconds':100}
        base={'family':'pairwise_semantic_mlp_seed_blend','mlp_seeds':3}
        history=[{'candidate':base,'status':'success','score':.6,'elapsed_seconds':50}]
        self.assertEqual(allocate_candidates([base,dict(base,mlp_seeds=5)],profile,history),[base])
        profile['remaining_search_seconds']=profile['trial_timeout_seconds']=150
        self.assertEqual(len(allocate_candidates([base,dict(base,mlp_seeds=5)],profile,history)),2)

    def test_seed_count_reaches_ensemble_without_download(self):
        p={'data_type':'text','text_columns':['left','right']}
        m=build_model(p,{'family':'pairwise_semantic_mlp_seed_blend','mlp_seeds':5,
                         'swap_tta':False},TaskConfig(train_csv='unused',target_column='label'))
        blend=m.named_steps['classifier']
        self.assertEqual(blend.estimators[2].named_steps['classifier'].size,5)

if __name__=='__main__':unittest.main()
