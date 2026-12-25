import os,unittest
from io import BytesIO
from reportlab.pdfgen import canvas
from fastapi.testclient import TestClient
from BACKEND.retrieval import chunk_pages,DocumentIndex,answer_from_evidence,InvalidPDF,extract_pdf
from BACKEND import app as api

def pdf(*pages):
    b=BytesIO();c=canvas.Canvas(b)
    for page in pages:
        t=c.beginText(40,780)
        for line in page.split("\n"):t.textLine(line)
        c.drawText(t);c.showPage()
    c.save();return b.getvalue()
class TestDocumentAPI(unittest.TestCase):
    def setUp(self):
        os.environ["DOCCHAT_RETRIEVAL"]="lexical"
        api.store.clear()
        self.client=TestClient(api.app)
    def upload(self,content,name="same.pdf"):
        r=self.client.post("/index_pdf",files={"file":(name,content,"application/pdf")})
        self.assertEqual(r.status_code,200,r.text);return r.json()["document_id"]
    def ask(self,doc,question):
        return self.client.post("/ask",json={"document_id":doc,"question":question})
    def test_page_citation(self):
        d=self.upload(pdf("The archive closes at noon.","The audit deadline is 18 April."))
        a=self.ask(d,"What is the audit deadline?").json()
        self.assertEqual(a["status"],"evidence");self.assertEqual(a["sources"][0]["page"],2);self.assertIn("18 April",a["answer"])
        self.assertIn(a["answer"],a["sources"][0]["text"])
    def test_same_filename_separate_documents(self):
        old=self.upload(pdf("The ferry fee is 24 rupees."))
        new=self.upload(pdf("The ferry fee is 63 rupees."))
        self.assertNotEqual(old,new)
        self.assertIn("24",self.ask(old,"What is the ferry fee?").json()["answer"])
        self.assertIn("63",self.ask(new,"What is the ferry fee?").json()["answer"])
    def test_cross_document_abstains(self):
        a=self.upload(pdf("The ferry fee is 24 rupees."))
        self.upload(pdf("The choir rehearsal is on Tuesday."))
        self.assertEqual(self.ask(a,"When is the choir rehearsal?").json()["status"],"abstained")
    def test_filename_not_path(self):
        d=self.upload(pdf("Review deadline 5 June."),"../../outside.pdf")
        self.assertIn(d,api.store)
    def test_malformed_file(self):
        r=self.client.post("/index_pdf",files={"file":("bad.pdf",b"invalid","application/pdf")});self.assertEqual(r.status_code,422)
    def test_empty_pdf(self):
        r=self.client.post("/index_pdf",files={"file":("empty.pdf",pdf(""),"application/pdf")});self.assertEqual(r.status_code,422)
    def test_unknown_document(self):
        self.assertEqual(self.ask("a"*32,"What is the audit deadline?").status_code,404)
    def test_delete(self):
        d=self.upload(pdf("The ferry fee is 24 rupees."))
        self.assertEqual(self.client.delete("/documents/"+d).status_code,200)
        self.assertEqual(self.ask(d,"What is the ferry fee?").status_code,404)
    def test_invalid_question_and_k(self):
        d=self.upload(pdf("The ferry fee is 24 rupees."))
        self.assertEqual(self.ask(d," ").status_code,422)
        self.assertEqual(self.client.post("/ask",json={"document_id":d,"question":"valid","top_k":100}).status_code,422)
    def test_single_chunk_no_duplicate(self):
        d=self.upload(pdf("The ferry fee is 24 rupees."))
        r=self.client.post("/search",json={"document_id":d,"question":"ferry fee","top_k":10}).json()
        self.assertEqual(len(r["results"]),1)
    def test_lru_capacity(self):
        from unittest.mock import patch
        with patch.object(api,"MAX_DOCUMENTS",2):
            a=self.upload(pdf("The ferry fee is 24 rupees."));b=self.upload(pdf("The ferry fee is 25 rupees."))
            self.ask(a,"ferry fee")
            c=self.upload(pdf("The ferry fee is 26 rupees."))
            self.assertIn(a,api.store);self.assertIn(c,api.store);self.assertNotIn(b,api.store)
    def test_expired(self):
        d=self.upload(pdf("The ferry fee is 24 rupees."))
        idx,t=api.store[d];api.store[d]=(idx,t-7200)
        self.assertEqual(self.ask(d,"ferry fee").status_code,404)
class TestRetrieval(unittest.TestCase):
    def test_page_boundaries(self):
        pages=[(1," ".join(["one"]*400)),(2,"two")]
        chunks=chunk_pages(pages)
        self.assertEqual([c.page for c in chunks],[1,1,1,2])
        self.assertNotIn("two",chunks[0].text)
        self.assertEqual(chunks[-1].text,"two")
    def test_invalid_overlap(self):self.assertRaises(ValueError,chunk_pages,[(1,"some text")],30,30)
    def test_literal_evidence_and_no_match(self):
        index=DocumentIndex(chunk_pages([(1,"The archive opens at 9 AM."),(2,"The workshop contains 12 bays.")]))
        a=answer_from_evidence("How many workshop bays?",index.rank("How many workshop bays?"))
        self.assertEqual(a["sources"][0]["page"],2)
        b=answer_from_evidence("What is the winning cricket score?",index.rank("What is the winning cricket score?"))
        self.assertEqual(b["status"],"abstained")
    def test_entity_overlap_abstains_when_relation_absent(self):
        idx=DocumentIndex(chunk_pages([(1,"The Cedar glacier survey used a radar telescope."),(2,"The Cedar glacier survey collected 180 readings.")]))
        question="Who funded the Cedar glacier survey?"
        self.assertEqual(answer_from_evidence(question,idx.rank(question))["status"],"abstained")
    def test_inflection_matching(self):
        idx=DocumentIndex(chunk_pages([(1,"The Cedar glacier survey collected 180 readings."),(2,"The Cedar glacier survey used a radar telescope.")]))
        question="How many readings did the Cedar glacier survey collect?"
        answer=answer_from_evidence(question,idx.rank(question))
        self.assertIn("180 readings",answer["answer"])
    def test_pdf_extraction(self):
        pages=extract_pdf(pdf("First page","Second page"));self.assertEqual(pages,[(1,"First page"),(2,"Second page")])
if __name__=="__main__":unittest.main()
