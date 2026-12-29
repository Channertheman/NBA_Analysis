import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.resume_simulation_queue import collect_results


class ResumeTests(unittest.TestCase):
    def completion(self, root, number):
        folder = root / 'simulations' / f'sim_{number:03d}' / 'setting' / f'simulation_{number:03d}'
        for condition in ('null', 'actual'):
            out = folder / 'splines' / condition
            out.mkdir(parents=True)
            np.savez(out / 'results.npz', beta_samples=np.zeros((1, 20, 10)))
        record = dict(simulation=number, result_directory=str(folder / 'splines'))
        pd.DataFrame([record]).to_csv(folder / 'completed.csv', index=False)
        return dict(status='complete', simulation=number, records=[record])

    def checkpoint(self, root, item):
        path = root / 'checkpoints' / f"sim_{item['simulation']:03d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(item))

    def test_resume_keeps_successes_failures_and_recovers_final_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.checkpoint(root, self.completion(root, 1))
            self.checkpoint(root, dict(status='failed', simulation=2, error='known nonconvergence'))
            attempt = root / 'resume_attempts' / 'first'
            self.checkpoint(attempt, self.completion(attempt, 3))
            self.completion(attempt, 4)  # Power failed after export but before checkpoint.
            (attempt / 'simulations/sim_005').mkdir()  # Interrupted work stays pending.
            saved = collect_results(root, 6)
            self.assertEqual(sorted(saved), [1, 2, 3, 4])
            self.assertEqual(saved[2]['status'], 'failed')
            self.assertEqual([n for n in range(1, 7) if n not in saved], [5, 6])
            self.assertIn('recovered_from', saved[4])

    def test_duplicate_checkpoints_are_not_silently_counted_twice(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            item = dict(status='failed', simulation=1, error='failure')
            self.checkpoint(root, item)
            self.checkpoint(root / 'resume_attempts' / 'first', item)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                collect_results(root, 2)


if __name__ == '__main__':
    unittest.main()
