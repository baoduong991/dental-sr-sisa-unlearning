import unittest
import numpy as np
from run_experiment import Sharded
class Tests(unittest.TestCase):
 def test_exact_local_retrain_and_singletons(self):
  rng=np.random.default_rng(42); X=np.vstack([rng.normal(c,0.5,(12,4)) for c in (1,2,3,4)]);y=np.repeat([1,2,3,4],12)
  groups=[[1,2],[3,4]]
  local=Sharded(groups).fit(X,y);old=local.experts[1];local.delete_class(X,y,2)
  self.assertIs(local.experts[1],old)
  ref=Sharded(groups).fit(X[y!=2],y[y!=2]);self.assertTrue(np.allclose(local.predict_proba(X),ref.predict_proba(X),atol=1e-10))
  self.assertTrue(np.allclose(local.predict_proba(X).sum(1),1))
  self.assertNotIn(2,local.classes())
 def test_empty_shard(self):
  X=np.array([[0.],[1.],[2.],[3.]]);y=np.array([1,1,2,2]);m=Sharded([[1],[2]]).fit(X,y);m.delete_class(X,y,1)
  self.assertEqual(m.classes(),[2]);self.assertTrue(np.allclose(m.predict_proba(X),1))
if __name__=='__main__':unittest.main()
