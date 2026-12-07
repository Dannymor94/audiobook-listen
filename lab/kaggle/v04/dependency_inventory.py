"""Record actual transitive dependency versions of the Qwen runtime in the overlay."""
import importlib.metadata as im
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import json
def closure():
    todo=["qwen-tts","transformers","torch","torchaudio","numpy","soundfile"]
    seen={}
    while todo:
        n=todo.pop();key=canonicalize_name(n)
        if key in seen:continue
        d=im.distribution(n);seen[key]=d.version
        for line in d.requires or []:
            r=Requirement(line)
            if r.marker and not r.marker.evaluate({"extra":""}):continue
            v=im.version(r.name)
            if r.specifier and not r.specifier.contains(v,prereleases=True):
                raise ValueError("DEPENDENCY_CONFLICT:"+r.name)
            todo.append(r.name)
    return dict(sorted(seen.items()))
if __name__=="__main__":print(json.dumps(closure(),sort_keys=True))
