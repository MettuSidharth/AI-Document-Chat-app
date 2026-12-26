import unittest
from BACKEND.structured import normalize_layout,sentence_ranges,structured_chunks,structured_answer,StemmedIndex
from BACKEND.span_qa import best_span,contextual_span

class LayoutTests(unittest.TestCase):
    def test_factual_rows_separate(self):
        raw="Mars-5: U.S.; launched 2021; returned 12 photos\nMars-6: U.S.; launched 2022; returned 42 photos\n"
        text=normalize_layout(raw)
        self.assertEqual(len(text.splitlines()),2)
        self.assertIn("U.S.",text)
        idx=StemmedIndex(structured_chunks([(1,text)]))
        q="How many photos did Mars-6 return?"
        ret=structured_answer(q,idx.rank(q,5))
        self.assertEqual(ret["status"],"evidence")
        self.assertIn("42 photos",ret["answer"])
        self.assertNotIn("12 photos",ret["answer"])
    def test_preserve_abbreviations(self):
        s="Launch: July 30 at 7:50 a.m. EDT. Landing: next week."
        spans=[s[a:b] for a,b in sentence_ranges(s)]
        self.assertIn("7:50 a.m. EDT",spans[0])
        self.assertEqual(len(spans),2)
    def test_hyphenated_line_join(self):
        self.assertIn("development",normalize_layout("The develop-\nment team met."))
    def test_chunk_bounds_and_pages(self):
        chunks=structured_chunks([(1," ".join(["token"]*800)),(2,"another page")])
        self.assertTrue(all(0<len(c.text.split())<=155 for c in chunks))
        self.assertEqual(chunks[-1].page,2)
        self.assertTrue(all("another" not in c.text for c in chunks[:-1]))
    def test_missing_relation(self):
        idx=StemmedIndex(structured_chunks([(1,"Cedar observatory collected 18 samples.")]))
        q="Who funded the Cedar observatory?"
        self.assertEqual(structured_answer(q,idx.rank(q,5))["status"],"abstained")
class SpanTests(unittest.TestCase):
    def test_mask_question_and_token_order(self):
        span=best_span([0,100,3,1],[0,100,0,4],[(0,0),(0,4),(0,3),(4,8)],[None,0,1,1])
        self.assertEqual((span.start,span.end,span.margin),(0,8,7))
    def test_null_margin_negative(self):
        s=best_span([4,1],[4,2],[(0,0),(0,1)],[None,1])
        self.assertEqual(s.margin,-5)
    def test_empty_context(self):
        self.assertIsNone(best_span([0,1],[0,1],[(0,0),(0,1)],[None,0]))
    def test_context_quote_is_literal(self):
        src={"page":2,"chunk_id":0,"text":"A workshop has 23 bays. A cafeteria has 17 tables."}
        a=contextual_span("How many workshop bays?",[(10,0,"23",src,15,17)],5)
        self.assertEqual(a["status"],"evidence")
        self.assertEqual(a["answer_span"],"23")
        self.assertIn(a["answer"],src["text"])
    def test_low_margin_refusal(self):
        self.assertEqual(contextual_span("How many workshop bays?",[(1,0,"23",{"page":2,"chunk_id":0,"text":"A workshop has 23 bays."},15,17)],5)["status"],"abstained")


class StructuredApiTests(unittest.TestCase):
    def test_structured_upload_and_citation(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from BACKEND import app as api
        from test_document_chat import pdf
        with patch.dict("os.environ",{"DOCCHAT_RETRIEVAL":"lexical","DOCCHAT_ANSWER_MODE":"structured"}):
            api.store.clear();client=TestClient(api.app)
            data=client.post("/index_pdf",files={"file":("sample.pdf",pdf("The archive deadline is 18 April."),"application/pdf")}).json()
            self.assertEqual(data["answer_mode"],"structured")
            ans=client.post("/ask",json={"document_id":data["document_id"],"question":"What is the archive deadline?"}).json()
            self.assertEqual(ans["answer_mode"],"structured")
            self.assertIn("18 April",ans["answer"])
            self.assertIn(ans["answer"],ans["sources"][0]["text"])
    def test_span_fallback_fail_closed(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from BACKEND import app as api
        from test_document_chat import pdf
        with patch.dict("os.environ",{"DOCCHAT_RETRIEVAL":"lexical","DOCCHAT_ANSWER_MODE":"span_fallback"}):
            api.store.clear();client=TestClient(api.app)
            data=client.post("/index_pdf",files={"file":("sample.pdf",pdf("The archive deadline is 18 April."),"application/pdf")}).json()
            with patch.object(api,"get_span_reader",side_effect=RuntimeError("unavailable")):
                ans=client.post("/ask",json={"document_id":data["document_id"],"question":"Who funded the archive?"})
                self.assertEqual(ans.status_code,503)
    def test_invalid_mode(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from BACKEND import app as api
        with patch.dict("os.environ",{"DOCCHAT_ANSWER_MODE":"unknown"}):
            self.assertEqual(TestClient(api.app).get("/").status_code,503)

if __name__=="__main__":unittest.main()
