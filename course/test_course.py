import unittest
from unittest.mock import patch
import numpy as np
from course.agent.search import search, tokens
from course.check_metrics import scores

class Retrieval(unittest.TestCase):
    def test_synonym(self):
        self.assertEqual(tokens('肌电'),tokens('sEMG'))
    def test_prior_art_stop(self):
        r=search('EMG hand force flow matching',6,target='FG')
        self.assertIn('P1',r['full'])
        self.assertEqual(len(r['steps']),1)
    def test_fallback(self):
        with patch('course.agent.search.online',side_effect=TimeoutError('offline')):
            r=search('肌电 通道故障',3,['crossref'])
        self.assertTrue(r['steps'][0]['errors'])
        self.assertTrue(r['records'])
    def test_no_false_positive(self):
        with patch('course.agent.search.online',return_value=[('EMG hand force shared noise','https://example.org')]*2):
            r=search('EMG hand force',3,['crossref'])
        self.assertEqual(len(r['fetched']),1)
        self.assertFalse(r['full'])
        self.assertLessEqual(len(r['steps']),3)
        self.assertEqual(r['fetched'][0][-1],[])
    def test_path(self):
        r=search('sEMG hand force estimation channel fault',7)
        self.assertTrue(all(s['parent']<s['id'] for s in r['steps']))
        self.assertEqual(len(set(s['query'] for s in r['steps'])),len(r['steps']))

class Metrics(unittest.TestCase):
    def test_both_r2(self):
        y=np.array([[0,1],[1,2]])
        np.testing.assert_allclose(scores(y,y+.5),[20,50,0])
    def test_constant(self):
        self.assertTrue(np.isnan(scores(np.ones((4,3)),np.zeros((4,3)))[1:]).all())
    def test_invalid(self):
        with self.assertRaises(ValueError): scores(np.zeros((3,2)),np.zeros((3,1)))

if __name__=='__main__':unittest.main()
