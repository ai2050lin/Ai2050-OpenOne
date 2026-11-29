"""Cross-color protocol and 3D adapter checks. Fixtures stay in memory."""
from collections import Counter
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import color_cross_14b as cross
from deploy import workspace_study_replay as replay


class TestCross(unittest.TestCase):
    def test_material_is_the_same_question_and_position(self):
        plan=cross.read(cross.OUT/"plan.json")
        rows=cross.lines(cross.OUT/"questions.jsonl")
        old={q["case_id"]:q for q in cross.lines(cross.PARENT/"questions.jsonl")}
        self.assertEqual(len(rows),768)
        self.assertEqual(set(Counter(r["family_id"] for r in rows).values()),{12})
        self.assertEqual(cross.file_sha(cross.OUT/"questions.jsonl"),plan["dataset"]["content_sha256"])
        self.assertEqual(cross.lineage(),plan["analysis"]["selection"]["parent_receipts"])
        for q in rows:
            src=old[q["parent_case"]]
            a,b=q["token"],src["token"]
            self.assertEqual((a["read"],a["regions"],a["slots"]),(b["read"],b["regions"],b["slots"]))
            self.assertTrue(all(i in a["slots"] for i,(x,y) in enumerate(zip(a["ids"],b["ids"],strict=True)) if x!=y))
            self.assertEqual(q["expected"],q["assigned"][q["target"]])
            if q["palette"]=="红蓝":
                self.assertEqual(q["prompt"],src["prompt"])
        red=[q for q in rows if q["palette"]=="红蓝" and q["split"]==cross.FRAMES[0]]
        archived,_=cross.behavior(None,red,"engineering-readback")
        self.assertTrue(all(r["reused_behavior_run"] for r in archived))

    def test_missing_is_not_zero_and_donor_cannot_drift(self):
        sites={"B26/H36":[26,[36]],"B36/group":[36,[1526]],"B39/group":[39,[8578]]}
        plan={"analysis":{"selection":{"sites":sites}}}
        q=dict(case_id="q-0-绿黄",parent_case="q-0",family_id="f",split="x",target=0,palette="绿黄",
               expected="绿",choices={"绿":[10],"黄":[11]},prompt="q",token={"read":0,"ids":[9]})
        score=dict(case_id=q["case_id"],family_id="f",run_id="r",input="q",palette="绿黄",target="绿",
                   free_text="黄",effects={},missing="行为未过门")
        report=dict(behavior={"x绿黄":{"passed":False}},numeric={})
        args=(None,plan,{"run_id":"r"},{"head_dim":128,"n_heads":40,"n_layers":40,"d_ff":17408},q,score,report)
        rows,sha,s=replay.cross_color_fields(*args,None)
        self.assertEqual(rows[0]["blocks"],{})
        self.assertIsNone(sha)
        self.assertEqual(s["missing"],"行为未过门")
        raw=dict(case_ids=np.array([q["case_id"],"q-1-绿黄"]),mass=np.array([[.25,.5],[.5,.25]]),
                 head=np.ones((2,128),np.float32),rerouted_head=np.zeros((2,128),np.float32),
                 b36=np.arange(6,dtype=np.float32).reshape(2,3,1),b39=np.ones((2,3,1),np.float32))
        score.update(native_file="native.npz",native_row=0,missing=None)
        with patch.object(replay,"receipt_object",return_value=("memory","hash")),patch.object(replay,"arrays",return_value=raw):
            rows,_,_=replay.cross_color_fields(*args,("clean",26))
            self.assertEqual(rows[0]["blocks"]["26"]["partialHead"],36)
            self.assertEqual(len(rows[0]["blocks"]["26"]["fields"]["head_z"]),344)
            rows,_,_=replay.cross_color_fields(*args,("donor",36))
            import base64
            self.assertEqual(np.frombuffer(base64.b64decode(rows[1]["blocks"]["36"]["fields"]["mlp_gate"]),'<f4')[0],3.)
            raw["case_ids"][1]="bad"
            with self.assertRaises(ValueError):
                replay.cross_color_fields(*args,None)

    def test_single_color_specificity_needs_matched_rival_and_equivalence(self):
        rows=[]
        numeric={f+p:{"passed":True} for f in cross.FRAMES for p in cross.PALETTES}
        site="B26/H36"
        for f in cross.FRAMES:
            for p in cross.PALETTES:
                for target in p:
                    for i in range(24):
                        arm=dict(matched=True,dose=1.,edit=0.,control=float(target=="绿"))
                        rows.append(dict(split=f,palette=p,target=target,rival=next(x for x in p if x!=target),
                                         family_id=str(i),effects={site:arm}))
        def classify():
            with patch.dict(cross.SITES,{site:(26,[36])},clear=True):
                return cross.classify(rows,numeric)[site]
        data=classify()
        self.assertTrue(data["specific"]["绿"]["passed"])
        self.assertFalse(data["shared_all_four"])
        for row in rows:
            if row["target"]=="绿":
                row["effects"][site]["dose"]=3.
        self.assertFalse(classify()["specific"]["绿"]["passed"])
        for row in rows:
            row["effects"][site]["control"]=1.
        self.assertTrue(classify()["shared_all_four"])
        numeric[cross.FRAMES[0]+"绿黄"]["passed"]=False
        self.assertFalse(classify()["shared_all_four"])


if __name__=="__main__":
    unittest.main()
