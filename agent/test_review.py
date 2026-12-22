import unittest
from .review import render
from .run import HERE, ROOT, explore, read


class EvidenceTests(unittest.TestCase):
    def test_replay(self):
        rows=read(HERE/'sources.json')+read(HERE/'extra.json')
        actual=explore(rows)
        self.assertEqual(actual,read(HERE/'trace.json'))
        self.assertEqual(render(read(HERE/'response.json'),actual).encode(),
                         (ROOT/'related_work.md').read_bytes())

    def test_unseen_reference(self):
        a=read(HERE/'response.json')
        a['sections'][0]['paragraphs'][0]['refs']=['NOT_IN_INDEX']
        with self.assertRaises(ValueError):
            render(a,read(HERE/'trace.json'))

    def test_duplicate_ids(self):
        rows=read(HERE/'sources.json')
        with self.assertRaises(ValueError):
            explore(rows+rows)
