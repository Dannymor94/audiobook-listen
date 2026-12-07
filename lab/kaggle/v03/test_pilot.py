import tempfile,unittest,sys,time,wave,os
from pathlib import Path
from core import *
from controller import proposed_command
from prepare_cpu import ensure_speaker,stage_root
from supervisor import supervise
import fcntl
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.out=self.root/"checkpoint"
        self.plan=plan_for("a"*64,"b"*64,{"test":True},"float32")
        transaction(self.out,"plan",{"plan.json":lambda p:write_json(p,self.plan)},identity(self.plan,"plan"))
    def tearDown(self):self.tmp.cleanup()
    def voice(self):
        transaction(self.out,"voice",{"voice.pt":lambda p:p.write_bytes(b"synthetic-test")},identity(self.plan,"voice"))
        return sha(self.out/"voice/voice.pt")
    def chunk(self):
        v=self.voice()
        def wav(p):
            with wave.open(str(p),"wb") as w:w.setparams((1,2,24000,2400,"NONE","not compressed"));w.writeframes(b"\x01\x00"*2400)
        transaction(self.out,"0001",{"audio.wav":wav,"metrics.json":lambda p:write_json(p,{"frames":2400,"elapsed":1.0,"text_sha256":self.plan["phrases"][0]["sha256"]})},identity(self.plan,"chunk","0001",v))
    def test_resume_restore(self):
        self.chunk();d=self.root/"new";restore(self.out,d,self.plan,digest(inventory(self.out)));self.assertEqual(scan(self.out,self.plan),scan(d,self.plan))
    def test_partial_is_not_committed(self):
        def fail(p):p.write_bytes(b"half");raise RuntimeError("interrupt")
        with self.assertRaises(RuntimeError):transaction(self.out,"voice",{"voice.pt":fail},identity(self.plan,"voice"))
        self.assertEqual(scan(self.out,self.plan),(None,{}));self.voice();self.assertIsNotNone(scan(self.out,self.plan)[0])
    def test_corruption(self):
        self.chunk();(self.out/"0001/audio.wav").write_bytes(b"broken")
        with self.assertRaises(ValueError):scan(self.out,self.plan)
    def test_wrong_checkpoint(self):
        self.chunk()
        with self.assertRaises(ValueError):restore(self.out,self.root/"new",self.plan,"0"*64)
    def test_changed_dtype(self):
        self.chunk()
        with self.assertRaises(ValueError):scan(self.out,plan_for("a"*64,"b"*64,{"test":True},"float16"))
    def test_no_overwrite(self):
        self.voice()
        with self.assertRaises(ValueError):self.voice()
    def test_symlink(self):
        (self.out/"rogue").symlink_to(self.out/"plan")
        with self.assertRaises(ValueError):inventory(self.out)
    def test_unexpected_entry(self):
        (self.out/"other").mkdir()
        with self.assertRaises(ValueError):scan(self.out,self.plan)
    def test_timeout(self):
        with self.assertRaises(TimeoutError):bounded([sys.executable,"-c","import time;time.sleep(30)"],.15)
    def test_api_block(self):
        with self.assertRaises(ValueError):proposed_command(".", "NvidiaTeslaT4",600,{"allowed":True,"reserved_seconds":1200})
        with self.assertRaises(ValueError):proposed_command(".", "NvidiaL4X1",600,{"allowed":False})
    def test_api_timeout(self):
        with self.assertRaises(ValueError):proposed_command(".", "NvidiaL4X1",601,{"allowed":True,"reserved_seconds":601})
        self.assertEqual(proposed_command(".", "NvidiaL4X1",600,{"allowed":True,"reserved_seconds":600})[-2:],["--timeout","600"])
    def test_bundle_rejects_replaced_fixture(self):
        b=self.root/"bundle";b.mkdir();(b/"model").mkdir();(b/"model/config.json").write_text("{}");(b/"model/a.safetensors").write_bytes(b"test");(b/"reference.wav").write_bytes(b"fixture")
        m={"policy":POLICY,"model":MODEL,"revision":REV,"ref_text_sha256":digest(REF_TEXT),"files":inventory(b)}
        write_json(b/"bundle.json",m);h=sha(b/"bundle.json");verify_bundle(b,h);(b/"reference.wav").write_bytes(b"other")
        with self.assertRaises(ValueError):verify_bundle(b,h)
    def test_partial_restore(self):
        self.chunk();partial=self.out/".partial-0002-test";partial.mkdir();(partial/"audio.wav").write_bytes(b"partial")
        d=self.root/"restored";restore(self.out,d,self.plan,digest(inventory(self.out)))
        self.assertEqual(len(scan(d,self.plan)[1]),1);self.assertFalse((d/partial.name).exists());self.assertTrue(partial.exists())
    def test_supervisor_timeout_receipt(self):
        self.chunk()
        def fake(argv,seconds):raise TimeoutError()
        r=supervise([],self.out,1,runner=fake)
        self.assertEqual(r["worker_state"],"WORKER_TIMEOUT");self.assertFalse(r["provider_stopped"]);self.assertEqual(r["committed_chunks"],1)
    def test_supervisor_lock(self):
        with (self.root/"checkpoint.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(ValueError):supervise([],self.out,1,runner=lambda a,b:None)
    def test_supervisor_bound(self):
        with self.assertRaises(ValueError):supervise([],self.out,541,runner=lambda a,b:None)
    def test_traversal_filename(self):
        with self.assertRaises(ValueError):transaction(self.out,"voice",{"..":lambda p:None},identity(self.plan,"voice"))
    def test_existing_speaker_no_install(self):
        def fail(*a,**k):self.fail("unexpected installation")
        self.assertEqual(ensure_speaker(which=lambda x:"/usr/bin/espeak" if x=="espeak" else None,run=fail),"/usr/bin/espeak")
    def test_missing_speaker_bounded_install(self):
        calls=[]
        def which(x):
            if x=="apt-get":return "/usr/bin/apt-get"
            if x=="espeak-ng" and len(calls)==2:return "/usr/bin/espeak-ng"
        def run(argv,**kw):calls.append((argv,kw))
        self.assertEqual(ensure_speaker(which=which,run=run,euid=lambda:0),"/usr/bin/espeak-ng")
        self.assertEqual(len(calls),2);self.assertEqual(calls[1][0][-1],"espeak-ng")
        self.assertTrue(all(k["timeout"]==120 and k["check"] for a,k in calls))
    def test_missing_speaker_no_privilege(self):
        with self.assertRaises(ValueError):ensure_speaker(which=lambda x:"/usr/bin/apt-get" if x=="apt-get" else None,euid=lambda:1000)
    def test_preserve_old_partial_bundle(self):
        old=self.root/"public-bundle-v03";old.mkdir();(old/"proof").write_text("preserve")
        stage,final=stage_root(self.root)
        self.assertEqual(final,old);self.assertFalse(old.exists());self.assertTrue(stage.is_dir())
        self.assertEqual(list(self.root.glob(".failed-bundle-v03-*/proof"))[0].read_text(),"preserve")
    def test_numpy_abi_pin(self):
        self.assertEqual(numpy_pin((3,11,9)),"1.26.4")
        self.assertEqual(numpy_pin((3,12,1)),"1.26.4")
        self.assertEqual(numpy_pin((3,13,2)),"2.2.6")
        with self.assertRaises(ValueError):numpy_pin((3,14,0))
if __name__=="__main__":unittest.main()
