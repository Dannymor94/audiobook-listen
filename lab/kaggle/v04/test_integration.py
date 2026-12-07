import tempfile,unittest,subprocess,sys,os
from pathlib import Path
from build_script import build
from launch import contract
class Integration(unittest.TestCase):
    def test_contract(self):
        c=contract();self.assertEqual(c["gpu_count"],2);self.assertEqual(c["worker_gpu_count"],1)
        self.assertLess(c["child_timeout"],c["provider_timeout"]);self.assertFalse(c["release_ready"])
    def test_deterministic_embedded_script(self):
        root=Path(__file__).parent;a=build(root);self.assertEqual(a,build(root))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"pilot.py";p.write_text(a)
            r=subprocess.run([sys.executable,str(p)],capture_output=True,text=True,timeout=10)
            self.assertEqual(r.returncode,0,r.stderr);self.assertIn("V04_AUDIT",r.stdout)
    def test_default_no_gpu(self):
        r=subprocess.run([sys.executable,str(Path(__file__).parent/"launch.py")],capture_output=True,text=True,timeout=10)
        self.assertEqual(r.returncode,0);self.assertIn("V04_AUDIT",r.stdout)
    def test_gpu_disabled(self):
        env=dict(os.environ);env.pop("AUDIOBOOK_PUBLIC_GPU_ENTRY",None)
        r=subprocess.run([sys.executable,str(Path(__file__).parent/"launch.py"),"--mode","public-gpu"],env=env,capture_output=True,text=True,timeout=10)
        self.assertNotEqual(r.returncode,0);self.assertIn("SUBMISSION_DISABLED",r.stderr)
if __name__=="__main__":unittest.main()
