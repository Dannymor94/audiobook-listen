import unittest
from stress_review_pack import bounds
class BoundsTests(unittest.TestCase):
    def test_context(self):
        r={"words":[{"word":"старый","start":.5,"end":.9},{"word":"замок,","start":.9,"end":1.3},{"word":"где","start":1.4,"end":1.6}]}
        a,b,mode=bounds(r,"за́мок",48000)
        self.assertAlmostEqual(a/24000,.3,places=3);self.assertAlmostEqual(b/24000,1.8,places=3);self.assertEqual(mode,"CONTEXT_EXCERPT")
    def test_ambiguous(self):
        w={"word":"замок","start":.2,"end":.5}
        self.assertEqual(bounds({"words":[w,w]},"замок",24000),(0,24000,"FULL_CHUNK"))
    def test_invalid(self):
        self.assertEqual(bounds({"words":[{"word":"замок","start":.8,"end":.5}]},"замок",24000),(0,24000,"FULL_CHUNK"))
