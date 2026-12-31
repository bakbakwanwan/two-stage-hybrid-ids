import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from hybrid_ids.common import FIELDS
from hybrid_ids.pipeline import inputs
from hybrid_ids.fast_gate.deferral import calibrate, masks
from hybrid_ids.deep_guard.domain import DomainExtractor, fit_reference
from hybrid_ids.deep_guard.retrieval import BM25
from hybrid_ids.deep_guard.prompts import resolve
from hybrid_ids.data.split import stratify
from hybrid_ids.evaluation.metrics import export

class TestReport(unittest.TestCase):
    def test_ties(self):
        scores = np.ones(400)
        scores[:3] = [.5,.51,.51]
        self.assertEqual(calibrate(scores),0)
        ids = np.arange(len(scores))
        a = masks('chronological',ids,scores,0)
        b = masks('chronological',ids[::-1],scores[::-1],0)
        self.assertEqual(a['confidence'].sum(),1)
        self.assertEqual(a['random'].sum(),2)
        np.testing.assert_array_equal(a['random'],b['random'][::-1])

    def test_split(self):
        y = np.repeat([0,1],100)
        role = stratify(y,np.ones(len(y),bool),42)
        self.assertEqual(np.bincount(role).tolist(),[0,128,32,40])

    def test_fallback(self):
        for value in ('{"label":"UNKNOWN"}','{"label":"BENIGN","label":"ATTACK"}','invalid'):
            self.assertEqual(resolve(value,1)['final'],1)
        self.assertEqual(resolve('{"label":"BENIGN"}',1)['final'],0)

    def test_retrieval(self):
        ref = DomainExtractor(fit_reference(np.zeros((120,82))))
        flow = dict.fromkeys(FIELDS,0)
        flow.update({'Protocol':6,'Total Fwd Packet':120,'SYN Flag Count':120})
        docs = {'x':dict(doc_id='x',title='Example',text='SYN flags')}
        index = BM25()
        index.build(list(docs.values()))
        base,cti = inputs(flow,ref,index,docs)
        self.assertNotIn('cti',json.loads(base[1][0]['content']))
        self.assertEqual(json.loads(cti[1][0]['content'])['cti'],list(docs.values()))

    def test_export(self):
        with TemporaryDirectory() as tmp:
            answers = {(0,key):dict(final=value,status='VALID',provided=value,ms=2.)
                       for key,value in [('llm_only',0),('cti_augmented',1)]}
            export(Path(tmp),np.array([1,0]),np.array([False,False]),np.array([True,False]),answers)
            self.assertIn('llm_only,1,0,1',(Path(tmp)/'paired.csv').read_text())
