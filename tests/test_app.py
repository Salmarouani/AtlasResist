"""Streamlit UI smoke test. Does not require browser or server."""
import unittest
from streamlit.testing.v1 import AppTest
from pathlib import Path

class TestApp(unittest.TestCase):
    def test_all_pages(self):
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=45).run()
        self.assertEqual(len(app.exception),0)
        for page in ["Resistance atlas","Morocco populations","AI laboratory","Data exchange","Subscriptions","Evidence & methodology"]:
            app.radio[0].set_value(page).run()
            self.assertEqual(len(app.exception),0,page)

if __name__ == "__main__":
    unittest.main()
