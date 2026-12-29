import unittest
import numpy as np
import pandas as pd
from scripts.simulation_factorial import threat_catalog, balanced_source


class ThreatSamplingTests(unittest.TestCase):
    def test_dwell_uses_repeated_frames_positive_only_and_inclusive_threshold(self):
        data=pd.DataFrame(dict(game_id=[1]*10, possession_number=[1]*5+[2]*5,
                               x_bin=[0,1,1,1,1,0,0,1,2,2], y_bin=[0]*10))
        effects=np.zeros((20,10)); effects[0,0]=.04; effects[2,0]=-.05
        c=threat_catalog(data,effects)
        self.assertEqual(c.threat_time_share.tolist(),[.2,.4])
        self.assertEqual(c.high_threat.tolist(),[True,True])
        self.assertAlmostEqual(c.observed_seconds.iloc[0],.2)
        effects[0,0]=0
        self.assertFalse(threat_catalog(data,effects).high_threat.any())

    def test_unique_reproducible_quotas_and_alternation(self):
        source=pd.DataFrame(dict(game_id=[1]*400,possession_number=np.repeat(np.arange(200),2)))
        catalog=pd.DataFrame(dict(game_id=[1]*200,possession_number=range(200),high_threat=[True]*100+[False]*100))
        totals=0
        for i in range(100):
            x=balanced_source(source,catalog,25,i,142+i)
            keys=x[['game_id','possession_number']].drop_duplicates()
            self.assertEqual(len(keys),25)
            high=int((keys.possession_number<100).sum()); totals+=high
            self.assertEqual(high,13 if i%2==0 else 12)
            pd.testing.assert_frame_equal(x,balanced_source(source,catalog,25,i,142+i))
        self.assertEqual(totals,1250)
        for n in [100,200]:
            x=balanced_source(source,catalog,n,0,142).drop_duplicates('possession_number')
            self.assertEqual((x.possession_number<100).sum(),n//2)
        with self.assertRaisesRegex(ValueError,'needs'):
            balanced_source(source,catalog,202,0,142)

    def test_bootstrap_keeps_ordinary_unrestricted_draws(self):
        from funcs import iter_bootstrapped_datasets
        source=pd.DataFrame(dict(possession_number=[0,1],scored=[0,1],high_threat=[True,False]))
        boot=next(iter_bootstrapped_datasets(source,n_bootstraps=1,n_possessions_per_bootstrap=20,
                  samples_per_possession=1,min_samples_required=1,seed=0,show_progress=False))
        expected=int((np.random.default_rng(0).integers(2,size=20)==0).sum())
        self.assertEqual(boot.high_threat.sum(),expected)
        self.assertNotEqual(expected,10)


if __name__=='__main__': unittest.main()
