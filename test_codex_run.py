import unittest
from codex_run import extract

class EventFilter(unittest.TestCase):
    def setUp(self):
        self.events = [
            {'type':'thread.started'},
            {'type':'item.completed','item':{'type':'error','severity':'warning'}},
            {'type':'turn.started'},
            {'type':'item.completed','item':{'type':'agent_message','phase':'final_answer','text':'[1]'}},
            {'type':'turn.completed'}]

    def test_allowed(self):
        self.assertEqual(extract(self.events),'[1]')

    def test_unexpected(self):
        for kind in ['command_execution','mcp_tool_call','web_search','file_change','other']:
            events=self.events.copy()
            events.insert(3,dict(type='item.completed',item=dict(type=kind)))
            self.assertIsNone(extract(events))
        self.assertIsNone(extract(self.events[:-1]))
        self.assertIsNone(extract(self.events+self.events))
