import tempfile,unittest,wave,zipfile
from pathlib import Path
from core import *
from checkpoint import pack,unpack,verify_archive
from api_plan import prepare,output_command,verify_download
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
    def test_voice_only_checkpoint_roundtrip(self):
        shutil.rmtree(self.src/"0001")
        arc=self.root/"checkpoint.zip";r=pack(self.src,arc,self.plan)
        self.assertEqual(r["committed_chunks"],0)
        self.assertEqual(r["voice_sha256"],sha(self.src/"voice/voice.pt"))
        dst=self.root/"restored";unpack(arc,r,self.plan,dst)
        self.assertEqual(scan(dst,self.plan),(r["voice_sha256"],{}))
        self.assertEqual(inventory(dst),inventory(self.src))
    def test_plan_without_voice_not_exported(self):
        shutil.rmtree(self.src/"0001");shutil.rmtree(self.src/"voice")
        with self.assertRaisesRegex(ValueError,"NO_COMMITTED_VOICE"):
            pack(self.src,self.root/"checkpoint.zip",self.plan)
        self.assertFalse((self.root/"checkpoint.zip").exists())
    def test_failed_first_chunk_exports_voice(self):
        from launch import export_checkpoint
        shutil.rmtree(self.src/"0001")
        target=self.root/"download";target.mkdir()
        e=export_checkpoint(self.src,target,{"worker_state":"WORKER_FAILED","committed_chunks":0,"provider_stopped":False})
        self.assertEqual(e["export_state"],"EXPORTED")
        self.assertEqual(e["worker_state"],"WORKER_FAILED")
        result=verify_download(target,digest(self.plan),self.root/"restored")
        self.assertEqual(result["committed_chunks"],0)
        self.assertEqual(sha(self.root/"restored/voice/voice.pt"),sha(self.src/"voice/voice.pt"))
    def test_export_failure_preserves_receipt_and_source(self):
        from launch import export_checkpoint
        from unittest.mock import patch
        target=self.root/"download";target.mkdir();original=inventory(self.src)
        with patch("launch.pack",side_effect=OSError("fixture disk failure")):
            with self.assertRaises(OSError):
                export_checkpoint(self.src,target,{"worker_state":"WORKER_FAILED","committed_chunks":1,"provider_stopped":False})
        self.assertEqual(inventory(self.src),original)
        receipt=read_json(target/"supervisor-receipt.json")
        self.assertEqual(receipt["export_state"],"EXPORT_FAILED")
        self.assertFalse(receipt["provider_stopped"])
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
    def test_predict_model_receipt_without_weight_download(self):
        from types import SimpleNamespace
        from model_fetch import predict_receipt,receipt_for
        names=["config.json","model.safetensors","speech_tokenizer/model.safetensors"]+[f"small-{i}.json" for i in range(8)]
        raw=b"{}";blob=hashlib.sha1(b"blob 2\0"+raw).hexdigest()
        rows=[];expected_files={};calls=[]
        for name in names:
            if name.endswith(".safetensors"):
                rows.append(SimpleNamespace(rfilename=name,size=4*1024**3,lfs={"sha256":"a"*64},blob_id=None))
                expected_files[name]={"size":4*1024**3,"sha256":"a"*64}
            else:
                rows.append(SimpleNamespace(rfilename=name,size=2,lfs=None,blob_id=blob))
                expected_files[name]={"size":2,"sha256":hashlib.sha256(raw).hexdigest()}
        info=SimpleNamespace(sha=REV,siblings=rows)
        def read_small(name,size):
            calls.append(name);return raw
        self.assertEqual(predict_receipt(info,read_small),receipt_for(expected_files))
        self.assertEqual(set(calls),set(names)-{"model.safetensors","speech_tokenizer/model.safetensors"})
        with self.assertRaisesRegex(ValueError,"METADATA_GIT_BLOB_MISMATCH"):
            predict_receipt(info,lambda n,s:b"[]")
        rows[0].size=32*1024**2
        with self.assertRaisesRegex(ValueError,"METADATA_READ_BOUND"):
            predict_receipt(info,lambda n,s:self.fail("must reject before download"))
    def test_api_plan_no_execution(self):
        s=self.root/"script.py";s.write_text("print('synthetic')")
        r={"state":"SUBMITTING","account":"demo","slug":"audiobook-public-v04-a","data_class":"public_fixture","code_sha256":sha(s),"accelerator":"NvidiaTeslaT4","timeout_seconds":600,"reserved_seconds":1200,"ledger_tip":"a"*64}
        d=prepare(self.root/"job","demo",r["slug"],s,sha(s),r)
        self.assertFalse(d["execution_enabled"]);self.assertEqual(d["command"][-2:],["--timeout","600"])
        self.assertTrue(read_json(self.root/"job/kernel-metadata.json")["is_private"])
    def test_unversioned_output_rejected(self):
        with self.assertRaises(ValueError):output_command("demo/test",self.root/"out")
    def _download_fixture(self,target):
        target.mkdir(exist_ok=True)
        r=pack(self.src,target/"checkpoint.zip",self.plan)
        write_json(target/"checkpoint-receipt.json",r);write_json(target/"plan.json",self.plan)
        write_json(target/"supervisor-receipt.json",{"committed_chunks":r["committed_chunks"],"worker_state":"WORKER_EXIT_OK","provider_stopped":False})
        return target
    def test_download_pattern_exact_files(self):
        pattern=output_command("demo/test/1",self.root/"out")[-1]
        for name in ("checkpoint.zip","checkpoint-receipt.json","supervisor-receipt.json","plan.json"):
            self.assertIsNotNone(re.fullmatch(pattern,name))
        for name in ("plan.json.bak","model.safetensors","x/plan.json"):
            self.assertIsNone(re.fullmatch(pattern,name))
    def test_verify_download(self):
        folder=self._download_fixture(self.root/"download")
        result=verify_download(folder,digest(self.plan),self.root/"restored")
        self.assertEqual(result["committed_chunks"],1)
        self.assertFalse(result["provider_terminal_verified"])
        self.assertEqual(inventory(self.root/"restored"),inventory(self.src))
    def test_missing_download_plan(self):
        folder=self._download_fixture(self.root/"download")
        (folder/"plan.json").unlink()
        with self.assertRaisesRegex(ValueError,"DOWNLOAD_INVENTORY"):
            verify_download(folder,digest(self.plan),self.root/"restored")
        self.assertFalse((self.root/"restored").exists())
    def test_independent_plan_mismatch(self):
        folder=self._download_fixture(self.root/"download")
        with self.assertRaisesRegex(ValueError,"EXPECTED_PLAN_MISMATCH"):
            verify_download(folder,"f"*64,self.root/"restored")
        self.assertFalse((self.root/"restored").exists())
    def test_mismatched_supervisor_count(self):
        folder=self._download_fixture(self.root/"download")
        p=folder/"supervisor-receipt.json";p.unlink()
        write_json(p,{"committed_chunks":0})
        with self.assertRaisesRegex(ValueError,"SUPERVISOR_COUNT_MISMATCH"):
            verify_download(folder,digest(self.plan),self.root/"restored")
        self.assertFalse((self.root/"restored").exists())
    def test_export_fixture(self):
        # CI transport only; an independent job verifies and restores the archive.
        target=Path(os.environ["ROUNDTRIP_DIR"]) if "ROUNDTRIP_DIR" in os.environ else self.root/"export"
        self._download_fixture(target)
if __name__=="__main__":unittest.main()
