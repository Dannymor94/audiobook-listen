"""Small immutable checkpoint transport. No weights, code, tokens or author materials."""
import json,zipfile,tempfile,os
from pathlib import Path,PurePosixPath
from core import *
MAX_BYTES=64*1024*1024
def pack(src,out,plan):
    src,out=Path(src),Path(out)
    require(plan["scope"]=="public_fixture","PUBLIC_ONLY")
    voice,done=scan(src,plan)
    require(voice is not None,"NO_COMMITTED_VOICE")
    original=inventory(src)
    files={k:v for k,v in original.items() if not k.startswith(".partial-")}
    require(sum((src/k).stat().st_size for k in files)<=MAX_BYTES,"CHECKPOINT_SIZE")
    require(not out.exists(),"ARCHIVE_EXISTS")
    tmp=out.with_suffix(".part")
    require(not tmp.exists(),"PARTIAL_ARCHIVE_EXISTS")
    with zipfile.ZipFile(tmp,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for k in sorted(files):z.write(src/k,k)
    require(inventory(src)==original,"SOURCE_CHANGED")
    verify_archive(tmp,files)
    os.replace(tmp,out);syncdir(out.parent)
    return {"archive_sha256":sha(out),"files":files,"plan_sha256":digest(plan),"committed_chunks":len(done),"voice_sha256":voice}
def verify_archive(path,files):
    with zipfile.ZipFile(path) as z:
        rows=z.infolist()
        require(len(rows)==len(files) and {r.filename for r in rows}==set(files),"ARCHIVE_INVENTORY")
        require(sum(r.file_size for r in rows)<=MAX_BYTES,"ARCHIVE_SIZE")
        for r in rows:
            p=PurePosixPath(r.filename)
            require(not p.is_absolute() and ".." not in p.parts and not r.is_dir() and (r.external_attr>>16)&0o170000!=0o120000,"ARCHIVE_PATH")
            require(hashlib.sha256(z.read(r)).hexdigest()==files[r.filename],"ARCHIVE_DIGEST")
def unpack(archive,receipt,plan,dst):
    archive,dst=Path(archive),Path(dst)
    require(sha(archive)==receipt["archive_sha256"] and digest(plan)==receipt["plan_sha256"],"RECEIPT_IDENTITY")
    require(not dst.exists(),"RESTORE_TARGET_EXISTS")
    verify_archive(archive,receipt["files"])
    tmp=Path(tempfile.mkdtemp(prefix=".restore-v04-",dir=dst.parent))
    with zipfile.ZipFile(archive) as z:
        for k in receipt["files"]:
            p=tmp/k;p.parent.mkdir(parents=True,exist_ok=True)
            with p.open("xb") as f:f.write(z.read(k));f.flush();os.fsync(f.fileno())
    require(inventory(tmp)==receipt["files"],"RESTORE_INVENTORY")
    voice,done=scan(tmp,plan)
    require(voice is not None and receipt.get("voice_sha256",voice)==voice,"RESTORE_VOICE")
    require(len(done)==receipt["committed_chunks"],"RESTORE_COUNT")
    require(not dst.exists(),"RESTORE_TARGET_EXISTS")
    os.rename(tmp,dst);syncdir(dst.parent)
