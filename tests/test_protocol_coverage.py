import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from sadfl import experiments as exp

TASK = "hopper-medium-v2"

class PaperProtocolTests(unittest.TestCase):
    def test_explicit_table2c_options_remain_in_plan(self):
        s = {"defaults":{"hard_endpoint":{"endpoint_threshold":.6}},
             "overrides":[{"task":TASK,"variant":"hard_endpoint","seed":2,
                           "options":{"endpoint_threshold":.7}}]}
        p = exp.make_plan("table2c", range(10), [TASK], ["full","hard_endpoint"], s)
        self.assertEqual(len(p),20)
        self.assertEqual(exp.planned_run(p,11)["options"],{"endpoint_threshold":.6})
        self.assertEqual(exp.planned_run(p,12)["options"],{"endpoint_threshold":.7})
        with self.assertRaises(ValueError):
            exp.planned_run([dict(p[0],eval_episodes=100)],0)
        with self.assertRaises(ValueError):
            exp.attach_plan_options(p, {"overrides":s["overrides"]*2})

    def test_plan_row_drives_released_cli_without_running_training(self):
        @dataclass
        class Cfg:
            task: str
        p = exp.make_plan("table2c", range(10), [TASK], ["full","hard_endpoint"],
                          {"defaults":{"hard_endpoint":{"endpoint_threshold":.6}}})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"paper-plan.json"
            path.write_text(json.dumps(p))
            with patch.object(exp,"configure_run",return_value=Cfg(TASK)) as builder:
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(exp.main(["run","--plan",str(path),"--index","12",
                                               "--device","cpu"]),0)
                builder.assert_called_once_with(TASK,2,"hard_endpoint",
                                                {"endpoint_threshold":.6},
                                                device="cpu",save_root="logs")
                self.assertEqual(json.loads(out.getvalue())["task"],TASK)

    def test_diagnostic_cli_keeps_research_inputs_explicit(self):
        argv = ["diagnose","--task",TASK,"--seed","5","--checkpoint","local.pt",
                "--rows","40","--sample-seed","45","--fine-steps","80","--trace","exact"]
        with patch.object(exp,"diagnose_checkpoint",return_value={"rows":40}) as diag:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(exp.main(argv),0)
            diag.assert_called_once_with(TASK,5,"local.pt",rows=40,fine_steps=80,
                                        trace_mode="exact",sample_seed=45,device="cpu")
            self.assertEqual(json.loads(out.getvalue())["rows"],40)

    def test_diagnostic_pooling_uses_rows_and_rejects_unmatched_settings(self):
        one = dict(task=TASK,seed=0,sample_seed=41,rows=10,coarse_steps=10,
                   fine_steps=50,trace_mode="exact",log_score_mae=.3,gate_mae=.1)
        two = dict(one,seed=1,rows=30,trace_mode="hutch-rade",log_score_mae=.7,gate_mae=.3)
        result = exp.summarize_diagnostics([one,two])
        self.assertEqual(result["pooled"]["rows"],40)
        self.assertAlmostEqual(result["pooled"]["log_score_mae"],.6)
        self.assertAlmostEqual(result["pooled"]["gate_mae"],.25)
        self.assertEqual(result["per_trace_mode"]["exact"]["rows"],10)
        with self.assertRaises(ValueError):
            exp.summarize_diagnostics([one,dict(two,fine_steps=40)])
        with self.assertRaises(ValueError):
            exp.summarize_diagnostics([one,one])
        with self.assertRaises(ValueError):
            exp.summarize_diagnostics([dict(one,gate_mae=1.1)])

if __name__ == "__main__":
    unittest.main()
