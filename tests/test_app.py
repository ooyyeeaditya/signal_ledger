import tempfile,os,unittest
from unittest.mock import patch
import httpx
from pathlib import Path
from fastapi.testclient import TestClient
from backend.app import db
from backend.app.main import app

class AppTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.original=db.DB
        db.DB=Path(self.temp.name)/"test.sqlite3"
        self.client=TestClient(app)
        self.client.__enter__()
    def tearDown(self):
        self.client.__exit__(None,None,None)
        db.DB=self.original
        self.temp.cleanup()
    def test_queue_and_links(self):
        result=self.client.get("/api/cases").json()
        self.assertEqual(result["summary"]["total"],18)
        self.assertGreater(result["summary"]["high"],0)
        c=self.client.get("/api/cases/SL-1042").json()
        self.assertEqual(c["case"]["shared_device_accounts"],5)
        self.assertEqual(c["case"]["shared_destination_accounts"],4)
        self.assertEqual(len(c["linked"]),5)
        self.assertTrue(0<=c["case"]["score"]<=1)
    def test_review_audit(self):
        payload={"disposition":"Reviewed","note":"Checked order record."}
        self.assertEqual(self.client.post("/api/cases/SL-1042/review",json=payload).status_code,200)
        data=self.client.get("/api/cases/SL-1042").json()
        self.assertEqual(data["case"]["disposition"],"Reviewed")
        self.assertEqual(data["audit"][0]["note"],payload["note"])
    def test_rag(self):
        r=self.client.post("/api/cases/SL-1042/ask",json={"question":"What evidence is needed for a dispute?"}).json()
        self.assertIn("PB-05",[s["id"] for s in r["sources"]])
        self.assertIn("[PB-05]",r["answer"])
        self.assertFalse(r["model_used"])
        self.assertEqual(len(r["trace"]),4)
    def test_import_atomic(self):
        sample=Path("data/import_example.csv").read_text()
        r=self.client.post("/api/import",json={"csv_text":sample})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(self.client.get("/api/cases?source=import").json()["summary"]["total"],4)
        self.assertEqual(self.client.post("/api/import",json={"csv_text":sample}).status_code,409)
        self.assertEqual(self.client.get("/api/cases?source=import").json()["summary"]["total"],4)
        malformed=sample.replace("IMP-01","NEW-01").replace(",12,6,1",",12,20,1")
        self.assertEqual(self.client.post("/api/import",json={"csv_text":malformed}).status_code,422)
        self.assertEqual(self.client.get("/api/cases?source=import").json()["summary"]["total"],4)
    def test_model_metrics_and_404(self):
        r=self.client.get("/api/metrics").json()
        self.assertEqual(r["test_rows"],2500)
        self.assertGreater(r["logistic_regression"]["roc_auc"],.5)
        self.assertEqual(self.client.get("/api/cases/missing").status_code,404)
    def test_no_guess_on_external_failure(self):
        r=self.client.post("/api/cases/SL-1042/ask",json={"question":"What is a review limitation?","use_llm":True}).json()
        self.assertFalse(r["model_used"])
        self.assertIn("local guidance",r["trace"][-1]["detail"])
    def test_out_of_scope_abstention(self):
        r=self.client.post("/api/cases/SL-1042/ask",json={"question":"How to cook pasta primavera?"}).json()
        self.assertEqual(r["sources"],[])
        self.assertIn("could not find relevant",r["answer"])
    def test_mocked_agent_calls_and_validation(self):
        first={"choices":[{"message":{"content":None,"tool_calls":[
            {"id":"tc1","type":"function","function":{"name":"retrieve_review_playbook","arguments":"{}"}},
            {"id":"tc2","type":"function","function":{"name":"inspect_relationships","arguments":"{}"}}
        ]}}],"usage":{"total_tokens":100}}
        second={"choices":[{"message":{"content":"Check the transaction reference and order confirmation [PB-05]."}}],"usage":{"total_tokens":120}}
        request=httpx.Request("POST","https://example.invalid/v1/chat/completions")
        mocked=[httpx.Response(200,json=x,request=request) for x in (first,second)]
        with patch.dict(os.environ,{"ENABLE_EXTERNAL_LLM":"1","LLM_API_KEY":"test-key"}), patch("backend.app.llm.httpx.post",side_effect=mocked) as call:
            result=self.client.post("/api/cases/SL-1042/ask",json={"question":"What evidence do I gather for a dispute?","use_llm":True}).json()
        self.assertTrue(result["model_used"])
        self.assertEqual(result["provider_reported_tokens"],220)
        self.assertEqual(call.call_count,2)
        self.assertEqual(call.call_args_list[1].kwargs["json"]["messages"][-1]["role"],"tool")
        self.assertNotIn("SL-1042",str(call.call_args_list[1].kwargs["json"]))
    def test_static_frontend(self):
        self.assertEqual(self.client.get("/").status_code,200)
        self.assertEqual(self.client.get("/assets/app.js").status_code,200)

if __name__=="__main__": unittest.main()
