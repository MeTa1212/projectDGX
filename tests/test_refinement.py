import unittest
import numpy as np
import pandas as pd
from experiments.refine_data import collapse
from experiments.calibrate_refiners import sweep,guard_classes
from experiments.refiner import decide
from predict_refined import transform
from shared.schema import FEATURES


class RefinementTests(unittest.TestCase):
    def test_group_multiplicity_includes_labels(self):
        X=np.array([[1,2],[1,2],[1,2],[3,4],[3,4]],dtype="f4")
        y=np.array([1,1,2,1,1],dtype="u1")
        first,counts=collapse(X,y)
        np.testing.assert_array_equal(first,[0,2,3])
        np.testing.assert_array_equal(counts,[2,1,2])

    def test_sweep_matches_direct_ties(self):
        classes=np.array([0,2,7])
        y=np.array([0,7,2,2,0])
        logits=np.array([[0,0,0],[0,2,1],[1,1,0],[0,1,0],[3,1,1]],dtype="f4")
        blocked=np.array([False,True,False,False,False])
        w=np.array([1,2,3,4,5])
        offsets=np.array([-1.,0.,1.])
        for index in range(3):
            scores=logits.copy()
            scores[:,index]=0
            for t,cm in zip(offsets,sweep(y,scores,classes,index,w,blocked,offsets)):
                other=scores.copy()
                other[:,index]=t
                pred=classes[other.argmax(1)]
                pred[blocked]=0
                expected=np.zeros((10,10))
                np.add.at(expected,(y,pred),w)
                np.testing.assert_array_equal(cm,expected)

    def test_confirmation_rule(self):
        y=np.array([0,0,0,2])
        c=np.array([0,2,7])
        s=np.eye(3)[[1,1,2,0]]
        g=np.eye(10)[[0,3,0,0]]
        guarded=guard_classes(y,c[s.argmax(1)],np.ones(4))
        self.assertEqual(guarded,[2])
        policy=dict(guarded=guarded,offsets=[0,0,0],benign_if_confirmed=0)
        np.testing.assert_array_equal(decide(s,g,c,policy),[0,2,7,0])

    def test_labels_and_ports_not_features(self):
        scale=dict(features=FEATURES,mean=[0]*39,scale=[1]*39)
        data=pd.DataFrame([{k:i for i,k in enumerate(FEATURES)}])
        ref=transform(data,scale)
        data["Attack"]="test"
        data["L4_SRC_PORT"]=443
        np.testing.assert_array_equal(ref,transform(data[data.columns[::-1]],scale))
        with self.assertRaises(ValueError):
            transform(data.drop(columns=[FEATURES[2]]),scale)
