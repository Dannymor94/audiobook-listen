import tempfile,unittest,subprocess,sys,os
from pathlib import Path
from build_script import build
from launch import contract
class Integration(unittest.TestCase):
    def test_resume_public_fixture_and_worker_arguments(self):
        from test_v04 import V04
        from launch import prepare_resume,worker_command
        from core import digest,inventory,sha,write_json
        fixture=V04();fixture.setUp()
        try:
            root=fixture.root/"input";root.mkdir()
            mount=fixture._download_fixture(root/"checkpoint-source")
            tmp=fixture.root/"tmp";tmp.mkdir()
            archive_sha=sha(mount/"checkpoint.zip")
            tree_sha,count=prepare_resume(root,tmp,"checkpoint-source",digest(fixture.plan),archive_sha)
            self.assertEqual(count,1)
            self.assertEqual(tree_sha,digest(inventory(tmp/"verified-resume")))
            write_json(tmp/"model-path.json",{"path":"/tmp/model"})
            args=worker_command(Path(__file__).parent,tmp,tmp/"next",tree_sha)
            self.assertEqual(args[-4:],["--restore",str(tmp/"verified-resume"),"--restore-sha",tree_sha])
        finally:fixture.tearDown()
    def test_resume_reject_unpinned_or_extra_inputs(self):
        from test_v04 import V04
        from launch import prepare_resume
        from core import digest,sha
        fixture=V04();fixture.setUp()
        try:
            root=fixture.root/"input";root.mkdir()
            tmp=fixture.root/"tmp";tmp.mkdir()
            self.assertEqual(prepare_resume(root,tmp),(None,0))
            mount=fixture._download_fixture(root/"checkpoint-source")
            with self.assertRaisesRegex(ValueError,"NO_INPUTS"):
                prepare_resume(root,tmp)
            with self.assertRaisesRegex(ValueError,"RESUME_PINS_REQUIRED"):
                prepare_resume(root,tmp,"checkpoint-source")
            with self.assertRaisesRegex(ValueError,"RESUME_ARCHIVE_MISMATCH"):
                prepare_resume(root,tmp,"checkpoint-source",digest(fixture.plan),"a"*64)
            (root/"unexpected").mkdir()
            with self.assertRaisesRegex(ValueError,"RESUME_INPUT_INVENTORY"):
                prepare_resume(root,tmp,"checkpoint-source",digest(fixture.plan),sha(mount/"checkpoint.zip"))
            self.assertFalse((tmp/"verified-resume").exists())
        finally:fixture.tearDown()
    def test_frozen_runtime_identity(self):
        from runtime_bundle import abi,verify_runtime
        from core import write_json,sha,inventory,digest,REF_TEXT,numpy_pin
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/"overlay").mkdir();(root/"overlay"/"fixture.py").write_text("x=1")
            (root/"reference.wav").write_bytes(b"synthetic");(root/"requirements.lock").write_text("fixture")
            base={"torch":"fixture","torchaudio":"fixture"}
            m={"scope":"public_fixture","abi":abi(),"base":base,"numpy":numpy_pin(sys.version_info),
               "ref_text_sha256":digest(REF_TEXT),"reference_sha256":sha(root/"reference.wav"),
               "lock_sha256":sha(root/"requirements.lock"),"overlay":inventory(root/"overlay")}
            write_json(root/"runtime.json",m);pin=sha(root/"runtime.json")
            kw={"base":base,"which":lambda n:"fixture"}
            self.assertEqual(verify_runtime(root,pin,**kw),m)
            import shutil
            with tempfile.TemporaryDirectory() as other:
                copy=Path(other)/"runtime";shutil.copytree(root,copy)
                self.assertEqual(verify_runtime(copy,pin,**kw),m)
                (copy/"overlay"/"fixture.py").write_text("x=2")
                with self.assertRaisesRegex(ValueError,"RUNTIME_INVENTORY"):verify_runtime(copy,pin,**kw)
            with self.assertRaisesRegex(ValueError,"RUNTIME_ABI"):verify_runtime(root,pin,actual_abi={},**kw)
            with self.assertRaisesRegex(ValueError,"RUNTIME_MANIFEST_MISMATCH"):verify_runtime(root,"a"*64,**kw)
            with self.assertRaisesRegex(ValueError,"SYSTEM_SOX_REQUIRED"):verify_runtime(root,pin,base=base,which=lambda n:None)
    def test_stage_budget(self):
        from launch import stage_budget,STAGE_CAPS,CHILD_TIMEOUT,PROVIDER_TIMEOUT
        self.assertLessEqual(sum(STAGE_CAPS.values())+20,CHILD_TIMEOUT)
        self.assertLess(CHILD_TIMEOUT,PROVIDER_TIMEOUT)
        self.assertEqual(stage_budget("runtime",0,lambda:0),60)
        self.assertEqual(stage_budget("worker",0,lambda:480),10)
        with self.assertRaisesRegex(ValueError,"STAGE_BUDGET_EXHAUSTED"):stage_budget("worker",0,lambda:491)
    def test_runtime_mount_only(self):
        from launch import prepare_resume
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);inputs=root/"input";inputs.mkdir();(inputs/"runtime").mkdir()
            self.assertEqual(prepare_resume(inputs,root,runtime_source="runtime"),(None,0))
            (inputs/"extra").mkdir()
            with self.assertRaisesRegex(ValueError,"NO_INPUTS"):prepare_resume(inputs,root,runtime_source="runtime")
    def _spec(self):
        return {"scope":"public_fixture","account":"demo","slug":"audiobook-public-v04-test",
                "runtime":{"dataset":"demo/runtime","mount":"runtime","manifest_sha256":"a"*64},
                "resume":None,"expected_plan_sha256":"b"*64,"model_receipt_sha256":"c"*64}
    def test_candidate_package_bound_to_reservation(self):
        from api_plan import prepare_candidate
        from core import digest,read_json
        import hashlib
        root=Path(__file__).parent;s=self._spec()
        code=build(root,s)
        self.assertEqual(code,build(root,s));self.assertNotEqual(code,build(root))
        r={"state":"SUBMITTING","account":s["account"],"slug":s["slug"],"data_class":"public_fixture",
           "plan_sha256":digest(s),"code_sha256":hashlib.sha256(code.encode()).hexdigest(),
           "model_sha256":s["model_receipt_sha256"],"accelerator":"NvidiaTeslaT4",
           "max_gpu_count":2,"timeout_seconds":600,"reserved_seconds":1200,"ledger_tip":"d"*64}
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/"job"
            with self.assertRaisesRegex(ValueError,"RESERVATION_UNVERIFIED"):
                prepare_candidate(folder,s,r,root,lambda r:False)
            self.assertFalse(folder.exists())
            with self.assertRaisesRegex(ValueError,"RESERVATION_PACKAGE_MISMATCH"):
                prepare_candidate(folder,s,dict(r,code_sha256="e"*64),root,lambda r:True)
            result=prepare_candidate(folder,s,r,root,lambda r:True)
            self.assertFalse(result["execution_enabled"])
            self.assertEqual(read_json(folder/"kernel-metadata.json")["dataset_sources"],["demo/runtime"])
            env=dict(os.environ);env.pop("AUDIOBOOK_PUBLIC_GPU_ENTRY",None)
            p=subprocess.run([sys.executable,str(folder/"pilot.py")],env=env,capture_output=True,text=True,timeout=10)
            self.assertNotEqual(p.returncode,0);self.assertIn("SUBMISSION_DISABLED",p.stderr)
    def test_job_spec_rejects_unpinned_resume(self):
        from job_spec import validate_spec
        s=self._spec();s["resume"]={"dataset":"demo/old","mount":"old","plan_sha256":"f"*64,"archive_sha256":"e"*64}
        with self.assertRaisesRegex(ValueError,"RESUME_PINS"):validate_spec(s)
    def test_worker_accepts_runtime_arg_but_requires_pins(self):
        from unittest.mock import patch
        from launch import main
        argv=["launch.py","--mode","worker","--tmp","/tmp/a","--out","/tmp/b",
              "--runtime-source","runtime","--runtime-sha","a"*64,"--expected-plan-sha","b"*64,"--model-receipt-sha","c"*64]
        with patch.object(sys,"argv",argv),patch.dict(os.environ,{"AUDIOBOOK_PUBLIC_GPU_ENTRY":"reviewed-controller-only"}),patch("launch.execute_pipeline") as run:
            main()
            run.assert_called_once_with(Path("/tmp/a"),Path("/tmp/b"),None,Path("/kaggle/input/runtime"),"a"*64,"b"*64,"c"*64)
    def test_pipeline_stage_failures_never_advance(self):
        from unittest.mock import patch
        from launch import execute_pipeline
        from core import write_json,digest
        from subprocess import TimeoutExpired
        for fail,expected in [("runtime_bundle.py",["runtime_bundle.py"]),
                              ("model_fetch.py",["runtime_bundle.py","model_fetch.py"]),
                              ("receipt",["runtime_bundle.py","model_fetch.py"]),
                              ("gpu_worker.py",["runtime_bundle.py","model_fetch.py","gpu_worker.py"])]:
            with self.subTest(fail=fail),tempfile.TemporaryDirectory() as d:
                tmp=Path(d);runtime=tmp/"runtime";runtime.mkdir();calls=[]
                receipt={"model":"public-fixture"}
                def run(argv,**kw):
                    name=Path(argv[1]).name;calls.append(name)
                    if name==fail:raise TimeoutExpired(argv,kw["timeout"])
                    if name=="model_fetch.py":
                        write_json(tmp/"model-receipt.json",receipt if fail!="receipt" else {"model":"wrong"})
                        write_json(tmp/"model-path.json",{"path":"/tmp/fixture-model"})
                original=Path.exists
                def exists(p):
                    if str(p) in ("/dev/nvidia0","/dev/nvidia1"):return True
                    return original(p)
                with patch.object(Path,"exists",exists),patch("launch.subprocess.run",side_effect=run),patch.dict(os.environ):
                    with self.assertRaises((TimeoutExpired,ValueError)):
                        execute_pipeline(tmp,tmp/"out",None,runtime,"a"*64,"b"*64,digest(receipt))
                self.assertEqual(calls,expected)
                self.assertFalse((tmp/"out").exists())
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
