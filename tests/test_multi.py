import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from BACKEND import app as api
from BACKEND.multi import numeric_template,possible_differences
from test_document_chat import pdf

class MultiAPI(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict('os.environ',{'DOCCHAT_RETRIEVAL':'lexical','DOCCHAT_ANSWER_MODE':'structured'})
        self.env.start();self.addCleanup(self.env.stop)
        api.store.clear();self.client=TestClient(api.app)
    def upload(self,name,*pages):
        response=self.client.post('/index_pdf',files={'file':(name,pdf(*pages),'application/pdf')})
        self.assertEqual(response.status_code,200,response.text)
        return response.json()['document_id']
    def ask(self,ids,q='What is the ferry fee?',**kwargs):
        return self.client.post('/ask_many',json={'document_ids':ids,'question':q,**kwargs})
    def test_two_same_name_files_keep_ids_and_pages(self):
        a=self.upload('report.pdf','The ferry departure is at noon.','The ferry fee is 24 rupees.')
        b=self.upload('report.pdf','The ferry fee is 63 rupees.')
        data=self.ask([b,a]).json();self.assertEqual(data['documents_with_evidence'],2)
        self.assertEqual([g['document_id'] for g in data['documents']],[b,a])
        for g,expected,page in zip(data['documents'],['63 rupees','24 rupees'],[1,2]):
            src=g['sources'][0];self.assertEqual(src['page'],page);self.assertEqual(src['filename'],'report.pdf')
            self.assertEqual(src['document_id'],g['document_id']);self.assertIn(expected,src['quote']);self.assertIn(src['quote'],src['text'])
        self.assertEqual(len(data['comparison_flags']),1)
    def test_unselected_document_never_seen(self):
        a=self.upload('one.pdf','The ferry fee is 24 rupees.');self.upload('secret.pdf','The ferry fee is 99 rupees.')
        data=self.ask([a]).json();self.assertEqual(data['documents_searched'],1);self.assertNotIn('99 rupees',str(data));self.assertFalse(data['comparison_flags'])
    def test_partial_and_absent(self):
        a=self.upload('ferry.pdf','The ferry fee is 24 rupees.');b=self.upload('music.pdf','The choir rehearsal begins on Tuesday.')
        data=self.ask([a,b]).json();self.assertEqual(data['documents_with_evidence'],1);self.assertEqual(data['documents'][1]['sources'],[])
        self.assertEqual(self.ask([a,b],'Who funded the museum restoration?').json()['status'],'abstained')
    def test_agreement_does_not_flag(self):
        a=self.upload('a.pdf','The ferry fee is 24 rupees.');b=self.upload('b.pdf','The ferry fee is 24 rupees.')
        self.assertFalse(self.ask([a,b]).json()['comparison_flags'])
    def test_different_units_not_comparable(self):
        a=self.upload('a.pdf','The ferry fee is 24 rupees.');b=self.upload('b.pdf','The ferry fee is 10 dollars.')
        self.assertFalse(self.ask([a,b]).json()['comparison_flags'])
    def test_delete_fails_entire_selection(self):
        a=self.upload('a.pdf','The ferry fee is 24 rupees.');b=self.upload('b.pdf','The ferry fee is 12 rupees.')
        self.client.delete('/documents/'+b)
        with patch.object(api,'retrieve_index',wraps=api.retrieve_index) as mocked:
            self.assertEqual(self.ask([a,b]).status_code,404);mocked.assert_not_called()
    def test_expired_fails_entire_selection(self):
        a=self.upload('a.pdf','The ferry fee is 24 rupees.');b=self.upload('b.pdf','The ferry fee is 12 rupees.')
        idx,t=api.store[b];api.store[b]=(idx,t-7200)
        self.assertEqual(self.ask([a,b]).status_code,404)
    def test_invalid_selection_and_question(self):
        a=self.upload('a.pdf','The ferry fee is 24 rupees.')
        for ids in [[],[a,a],['bad'],[a]*9]:self.assertEqual(self.ask(ids).status_code,422)
        self.assertEqual(self.ask([a],'    ').status_code,422)
        self.assertEqual(self.ask([a],top_k=11).status_code,422)
    def test_path_filename_display_only(self):
        a=self.upload('C:\\folder\\report.pdf','The ferry fee is 24 rupees.')
        self.assertEqual(self.ask([a]).json()['documents'][0]['filename'],'report.pdf')
    def test_search_rank_per_document_and_provenance(self):
        a=self.upload('a.pdf','The ferry fee is 24 rupees.','The ferry fee is unchanged.')
        b=self.upload('b.pdf','The ferry fee is 12 rupees.','The ferry fee changed.')
        r=self.client.post('/search_many',json={'document_ids':[a,b],'question':'ferry fee','top_k':1}).json()
        self.assertEqual(r['top_k_scope'],'per_document');self.assertEqual(len(r['documents']),2)
        for g in r['documents']:
            self.assertEqual(len(g['results']),1);self.assertEqual(g['results'][0]['document_id'],g['document_id'])
    def test_single_api_backward_compatible(self):
        a=self.upload('a.pdf','The ferry fee is 24 rupees.')
        old=self.client.post('/ask',json={'document_id':a,'question':'What is the ferry fee?'}).json()
        new=self.ask([a]).json()['documents'][0]
        self.assertEqual(old['answer'],new['answer']);self.assertEqual(old['sources'][0]['page'],new['sources'][0]['page'])
    def test_per_document_answer_mode_retained(self):
        a=self.upload('a.pdf','The ferry fee is 24 rupees.')
        with patch.dict('os.environ',{'DOCCHAT_ANSWER_MODE':'legacy'}):b=self.upload('b.pdf','The ferry fee is 12 rupees.')
        self.assertEqual([g['answer_mode'] for g in self.ask([a,b]).json()['documents']],['structured','legacy'])
    def test_fallback_error_not_silent_partial(self):
        a=self.upload('a.pdf','The ferry fee is 24 rupees.')
        with patch.dict('os.environ',{'DOCCHAT_ANSWER_MODE':'span_fallback'}):b=self.upload('b.pdf','A choir rehearses every Tuesday.')
        # Dense-like candidate from an unrelated chunk, then an unavailable reader.
        with patch.object(api,'retrieve_index',side_effect=[([{'text':'The ferry fee is 24 rupees.','page':1,'chunk_id':0}], 'structured'),([{'text':'A choir rehearses every Tuesday.','page':1,'chunk_id':0}], 'span_fallback')]),patch.object(api,'get_span_reader',side_effect=RuntimeError('offline')):
            self.assertEqual(self.ask([a,b]).status_code,503)

class NumericTests(unittest.TestCase):
    def test_trailing_punctuation_and_decimal(self):
        self.assertEqual(numeric_template('The allocated amount is 1,500.00.'),numeric_template('The allocated amount is 1500.'))
    def test_multi_number_ambiguous(self):
        self.assertIsNone(numeric_template('The duration in 2025 was 7 days.'))
    def test_different_sentence_not_comparable(self):
        self.assertNotEqual(numeric_template('The ferry fee is 24 rupees.')[0],numeric_template('The ferry fee was 12 rupees.')[0])

if __name__=='__main__':unittest.main()
