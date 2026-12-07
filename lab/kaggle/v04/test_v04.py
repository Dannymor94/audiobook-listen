import tempfile,unittest,wave,zipfile
from pathlib import Path
from core import *
from checkpoint import pack,unpack,verify_archive
from api_plan import prepare,output_command
from model_fetch import git_blob,verify
class V04(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.plan=plan_for("a"*64,"b"*64,{"test":True},"float32")
        self.src=self.root/"source"
        transaction(self.src,"plan",{"plan.json":lambda p:write_json(p,self.plan)},identity(self.plan,"plan"))
        transaction(self.src,"voice",{"voice.pt":lambda p:p.write_bytes(b"synthetic fixture")},identity(self.plan,"voice"))
        v=sha(self.src/"voice/voice.pt")
        def w(p):
            with wave.open(str(p),"wb") as f:f.setparams((1,2,24000,2400,"NONE","none"));f.writeframes(b"\x01\x00"*2400)
        transaction(self.src,"0001",{"audio.wav":w,"metrics.json":lambda p:write_json(p,{"frames":2400,"elapsed":1.0,"text_sha256":self.plan["phrases"][0]["sha256"]})},identity(self.plan,"chunk","0001",v))
    def tearDown(self):self.tmp.cleanup()
    def test_checkpoint_roundtrip(self):
        arc=self.root/"checkpoint.zip";r=pack(self.src,arc,self.plan)
        dst=self.root/"restored";unpack(arc,r,self.plan,dst)
        self.assertEqual(inventory(dst),inventory(self.src))
    def test_tampered_checkpoint(self):
        arc=self.root/"checkpoint.zip";r=pack(self.src,arc,self.plan)
        with arc.open("ab") as f:f.write(b"x")
        with self.assertRaises(ValueError):unpack(arc,r,self.plan,self.root/"restored")
    def test_partial_not_exported(self):
        (self.src/".partial-0002").mkdir();(self.src/".partial-0002/a").write_bytes(b"partial")
        r=pack(self.src,self.root/"checkpoint.zip",self.plan)
        self.assertFalse(any(k.startswith(".partial") for k in r["files"]))
    def test_archive_path(self):
        a=self.root/"bad.zip"
        with zipfile.ZipFile(a,"w") as z:z.writestr("../escape",b"x")
        with self.assertRaises(ValueError):verify_archive(a,{"../escape":hashlib.sha256(b"x").hexdigest()})
    def test_model_digest(self):
        p=self.root/"model";p.mkdir();f=p/"config.json";f.write_text("{}")
        e={"config.json":{"size":2,"kind":"git_blob","digest":git_blob(f)}}
        self.assertEqual(verify(p,e)["config.json"]["sha256"],sha(f))
        f.write_text("[]")
        with self.assertRaises(ValueError):verify(p,e)
    def test_api_plan_no_execution(self):
        s=self.root/"script.py";s.write_text("print('synthetic')")
        r={"state":"SUBMITTING","account":"demo","slug":"audiobook-public-v04-a","data_class":"public_fixture","code_sha256":sha(s),"accelerator":"NvidiaTeslaT4","timeout_seconds":600,"reserved_seconds":1200,"ledger_tip":"a"*64}
        d=prepare(self.root/"job","demo",r["slug"],s,sha(s),r)
        self.assertFalse(d["execution_enabled"]);self.assertEqual(d["command"][-2:],["--timeout","600"])
        self.assertTrue(read_json(self.root/"job/kernel-metadata.json")["is_private"])
    def test_unversioned_output_rejected(self):
        with self.assertRaises(ValueError):output_command("demo/test",self.root/"out")
    def test_export_fixture(self):
        # CI transport only; an independent job verifies and restores the archive.
        target=Path(os.environ["ROUNDTRIP_DIR"]) if "ROUNDTRIP_DIR" in os.environ else self.root/"export"
        target.mkdir(exist_ok=True)
        r=pack(self.src,target/"checkpoint.zip",self.plan)
        write_json(target/"checkpoint-receipt.json",r);write_json(target/"plan.json",self.plan)
if __name__=="__main__":unittest.main()
