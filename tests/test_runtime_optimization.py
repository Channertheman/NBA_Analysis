import importlib.util
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import funcs
from threadpoolctl import threadpool_limits

spec=importlib.util.spec_from_file_location('legacy_runtime',Path(__file__).parent/'fixtures/legacy_runtime.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)


class RuntimeTests(unittest.TestCase):
    def test_grid_exact_for_unsorted_ids_duplicates_and_invalid_coordinates(self):
        rng=np.random.default_rng(42)
        d=pd.DataFrame(dict(possession_number=rng.choice([4,2,8,1],100),scored=rng.integers(2,size=100),
                            x_bin=rng.integers(-2,22,100).astype(float),y_bin=rng.integers(-2,12,100).astype(float)))
        d.loc[0,'x_bin']=np.nan;d.loc[1,'x_bin']=1.5
        a,y,D=legacy.grid(d);b,z,E=funcs.grid(d)
        np.testing.assert_array_equal(a.toarray(),b.toarray());np.testing.assert_array_equal(y,z);np.testing.assert_array_equal(D,E)
        self.assertEqual(a.dtype,b.dtype)

    def test_projection_content_key_and_solver_equivalence(self):
        rng=np.random.default_rng(3)
        with threadpool_limits(limits=1):
            D=funcs._fixed_tv_matrix();P=funcs._tv_projection(D)
            np.testing.assert_allclose(P,np.linalg.pinv(D)@D,atol=1e-12,rtol=0)
            self.assertIs(P,funcs._tv_projection(D.copy()))
            changed=D.copy();changed[0,0]=-2
            self.assertIsNot(P,funcs._tv_projection(changed))
            np.testing.assert_allclose(funcs._tv_projection(changed),np.linalg.pinv(changed)@changed,atol=1e-12,rtol=0)
            X=(rng.random((40,200))<.05).astype(float);y=rng.integers(2,size=40)
            _,old=legacy.solve_infinity_norm(y,X,D,project_grad_h=True)
            _,new=funcs.solve_infinity_norm(y,X,D,project_grad_h=True)
            self.assertAlmostEqual(old,new,places=10)


if __name__=='__main__':unittest.main()
