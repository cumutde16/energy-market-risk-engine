import unittest
import numpy as np
from risk_engine import generate, prepare, choose_threshold, backtest, FEATURES

class RiskTests(unittest.TestCase):
    def test_seed(self):
        self.assertTrue(generate(100).equals(generate(100)))
    def test_target(self):
        raw=generate(100); data=prepare(raw)
        self.assertTrue((data.target.astype(bool)==(raw.price.shift(-1).loc[data.index]>=115)).all())
        self.assertNotIn(raw.index[-1],data.index)
    def test_causal_features(self):
        raw=generate(200); changed=raw.copy(); changed.iloc[100:]=999
        a,b=prepare(raw),prepare(changed)
        self.assertTrue(a.loc[:raw.index[99],FEATURES].equals(b.loc[:raw.index[99],FEATURES]))
    def test_threshold(self):
        self.assertGreaterEqual(choose_threshold([0,0,1,1],np.array([.1,.2,.7,.9])),.2)
    def test_backtest(self):
        folds=backtest(prepare(generate()))
        self.assertTrue(folds)
        self.assertTrue(all(a['test_end']<b['test_start'] for a,b in zip(folds,folds[1:])))
