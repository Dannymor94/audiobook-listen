import tempfile,unittest,wave
from pathlib import Path
import numpy as np
from lexical_qc import compare,decode_pcm
class LexicalTests(unittest.TestCase):
    def test_normalization(self):
        self.assertTrue(compare("На холме стоял за́мок.","На холме стоял замок.")["exact_match"])
        self.assertFalse(compare("На холме стоял замок.","Замок.")["exact_match"])
        self.assertEqual(compare("На холме стоял замок.","Замок.")["wer"],.75)
    def test_resample(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"tone.wav"
            x=(np.sin(2*np.pi*440*np.arange(24000)/24000)*12000).astype("<i2")
            with wave.open(str(p),"wb") as w:
                w.setparams((1,2,24000,24000,"NONE","none"));w.writeframes(x.tobytes())
            y=decode_pcm(p)
            self.assertEqual(y.shape,(16000,))
            self.assertEqual(y.dtype,np.float32)
            self.assertTrue(np.isfinite(y).all())
            self.assertAlmostEqual(float(np.sqrt(np.mean(y*y))),12000/32768/np.sqrt(2),places=3)
    def test_truncated_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.wav"
            with wave.open(str(p),"wb") as w:
                w.setparams((1,2,24000,2400,"NONE","none"));w.writeframes(b"\0"*4800)
            p.write_bytes(p.read_bytes()[:-2])
            with self.assertRaises(ValueError):decode_pcm(p)
