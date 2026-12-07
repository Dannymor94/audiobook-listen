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
    def test_worker_entry_disabled(self):
        env=dict(os.environ);env.pop("AUDIOBOOK_PUBLIC_GPU_ENTRY",None)
        r=subprocess.run([sys.executable,str(Path(__file__).parent/"launch.py"),"--mode","worker","--tmp","/tmp","--out","/tmp/unused"],env=env,capture_output=True,text=True,timeout=10)
        self.assertNotEqual(r.returncode,0);self.assertIn("SUBMISSION_DISABLED",r.stderr)
    @unittest.skipUnless(sys.platform=="linux","Linux process group test")
    def test_descendant_killed_on_parent_exit(self):
        from core import bounded
        import time
        with tempfile.TemporaryDirectory() as d:
            marker=Path(d)/"unexpected"
            child="import time;from pathlib import Path;time.sleep(0.5);Path("+repr(str(marker))+").write_text('leaked')"
            parent="import subprocess,sys;subprocess.Popen([sys.executable,'-c',"+repr(child)+"])"
            bounded([sys.executable,"-c",parent],5)
            time.sleep(0.8)
            self.assertFalse(marker.exists())
    @unittest.skipUnless(sys.platform=="linux","Linux process group test")
    def test_descendant_killed_on_timeout(self):
        from core import bounded
        import time
        with tempfile.TemporaryDirectory() as d:
            marker=Path(d)/"unexpected"
            child="import time;from pathlib import Path;time.sleep(1.0);Path("+repr(str(marker))+").write_text('leaked')"
            parent="import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',"+repr(child)+"]);time.sleep(10)"
            with self.assertRaises(TimeoutError):bounded([sys.executable,"-c",parent],0.3)
            time.sleep(1.0)
            self.assertFalse(marker.exists())
if __name__=="__main__":unittest.main()
