"""Checks every companion file against SHA256SUMS.txt. Needs only Python's standard library.  Usage: python verify.py"""
import hashlib,pathlib,sys
root=pathlib.Path(__file__).resolve().parent; bad=0; n=0
for line in (root/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
    digest,name=line.split("  ",1); f=next((p for p in (root/"docs"/name,root/name) if p.is_file()),None); n+=1
    if f is None or hashlib.sha256(f.read_bytes()).hexdigest()!=digest: print("differs or missing:",name); bad+=1
print(n,"files checked,",bad,"problems"); sys.exit(bool(bad))
