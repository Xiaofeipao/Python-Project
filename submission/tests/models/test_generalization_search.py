"""Training-only generalization extensions with small synthetic inputs."""
import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from unittest.mock import patch
from superagent.config import TaskConfig
from superagent.models.factory import build_model
from superagent.models.tabular import ProbabilityBlend
from superagent.planning.proposals import apply_proposal
from superagent.evaluation.nested_cv import grouped_diagnostic

class GeneralizationContracts(unittest.TestCase):
    def setUp(self):
        self.X=pd.DataFrame({'x':np.linspace(-2,2,60),'z':np.arange(60)%3})
        self.y=pd.Series(np.where(self.X.x>0,'a','b'))
        self.p={'data_type':'tabular','features':['x','z'],'numeric_columns':['x','z'],
                'categorical_columns':[],'class_counts':{'a':30,'b':30}}
        self.c=TaskConfig(train_csv='unused',target_column='label',threads=1)
    def test_new_numeric_models_produce_multiclass_probabilities(self):
        y=np.array(['a','b','c']*20)
        for family in ('hist_boost','numeric_knn'):
            m=build_model(self.p,{'family':family,'iterations':5},self.c).fit(self.X,y)
            np.testing.assert_allclose(m.predict_proba(self.X).sum(axis=1),1)
    def test_oof_stack_wraps_full_preprocessing(self):
        blend=Pipeline([('preprocess',StandardScaler()),('classifier',ProbabilityBlend([
            LogisticRegression(C=.1),LogisticRegression(C=1.)]))])
        with patch('superagent.models.factory._build_model',return_value=blend):
            m=build_model(self.p,{'family':'cross_boost_blend','fusion_mode':'oof_stack'},self.c)
        stack=m.named_steps['classifier']
        self.assertIsInstance(stack.estimators[0][1].named_steps['preprocess'],StandardScaler)
        m.fit(self.X,self.y);np.testing.assert_allclose(m.predict_proba(self.X).sum(axis=1),1)
    def test_oof_probability_weights_are_convex_and_serializable(self):
        import pickle
        from superagent.models.fusion import OOFProbabilityBlend
        m=OOFProbabilityBlend([Pipeline([('scale',StandardScaler()),('linear',LogisticRegression(C=c))])
                              for c in (.1,1.)]).fit(self.X,self.y)
        self.assertTrue((m.weights_>=0).all());self.assertAlmostEqual(m.weights_.sum(),1.)
        np.testing.assert_allclose(m.predict_proba(self.X),pickle.loads(pickle.dumps(m)).predict_proba(self.X))
    def test_group_diagnostic_uses_training_rows(self):
        self.c.nested_cv_folds=2
        frame=self.X.copy();frame['label']=self.y
        result=grouped_diagnostic(frame,self.p,{'family':'logistic','C':1.},self.c)
        self.assertEqual(result['status'],'completed');self.assertEqual(result['rows'],60)
    def test_image_alternative_constructs_without_download(self):
        m=build_model({'data_type':'image','image_column':'image'},
                      {'family':'frozen_image_extra_trees'},self.c)
        self.assertEqual(m.named_steps['classifier'].min_samples_leaf,3)
    def test_planner_can_adjust_diverse_tree_parameters(self):
        c=apply_proposal({'family':'cross_boost_blend'},{'cat_depth':6,'cat_l2':10.},self.p)
        m=build_model(self.p,c,self.c).named_steps['classifier']
        self.assertEqual(m.estimators[0].depth,6);self.assertEqual(m.estimators[0].l2_leaf_reg,10.)

if __name__=='__main__':unittest.main()
