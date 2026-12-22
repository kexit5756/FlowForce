import unittest
import torch
from .benchmark import load, signal, reference
from .sample import sample_many


class CacheEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model, cls.args = load('emg')

    def test_training_rejected(self):
        m = self.model.train()
        try:
            with self.assertRaises(ValueError):
                sample_many(m, signal('emg', 77))
        finally:
            m.eval()

    def test_invalid_counts(self):
        for d,k in ((0,1),(1,0),(-1,4),(True,1),(1,2.2)):
            with self.assertRaises(ValueError):
                sample_many(self.model, signal('emg', 77), d, k)

    @torch.inference_mode()
    def test_batch_and_changed_window(self):
        m=self.model
        for seed in [71,72]:
            x=signal('emg',seed,3)
            torch.manual_seed(887)
            expected=reference(m,x,self.args,4,3)
            state=torch.get_rng_state()
            torch.manual_seed(887)
            actual=sample_many(m,x,4,3)
            self.assertTrue(torch.equal(torch.get_rng_state(),state))
            self.assertTrue(torch.equal(actual,expected))
            self.assertFalse(torch.equal(actual[0],actual[1]))
