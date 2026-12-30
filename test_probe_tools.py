import unittest

from probe_tools import declarations


class ToolDeclarationsTest(unittest.TestCase):
    def test_both_locations_and_nested_namespaces(self):
        request = {
            "tools": [{"type": "web_search"}],
            "input": [
                {"type": "message", "content": "A tool name in text is irrelevant."},
                {"type": "additional_tools", "tools": [
                    {"type": "namespace", "name": "functions", "tools": [
                        {"type": "function", "name": "exec"}
                    ]}
                ]}
            ]
        }
        self.assertEqual(declarations(request), ["functions.exec", "web_search"])

    def test_missing_tools(self):
        self.assertEqual(declarations({"input": []}), [])
