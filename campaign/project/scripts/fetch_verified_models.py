"""Resume official pretrained downloads and verify fixed-commit Git blob hashes."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
directory = json.loads((ROOT/'environment/trained-models-directory.json').read_text())
output = ROOT/'models'
output.mkdir(exist_ok=True)
manifest = []
names = ['ad01.h5','ad01.h5.md5','ad01_fp32.tflite','ad01_fp32.tflite.md5',
         'ad01_int8.tflite','ad01_int8.tflite.md5']
for name in names:
    entry = next(e for e in directory if e['name']==name)
    path = output/name
    temporary = path.with_name(path.name+'.part')
    if not path.exists():
        subprocess.run(['curl','--fail','--location','--silent','--show-error',
                        '--connect-timeout','10','--max-time','120','--continue-at','-',
                        entry['download_url'],'--output',str(temporary)],check=True)
        data = temporary.read_bytes()
    else:
        data = path.read_bytes()
    blob_sha = hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
    if len(data)!=entry['size'] or blob_sha!=entry['sha']:
        raise ValueError(f'Fixed-commit Git blob verification failed: {name}')
    if not path.exists():
        temporary.replace(path)
    item = dict(name=name,bytes=len(data),git_blob_sha1=blob_sha,
                sha256=hashlib.sha256(data).hexdigest(),source_url=entry['download_url'],
                source_commit='4addd0fa08d216e20637637874e084895f289da4',verified=True)
    manifest.append(item)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(item),flush=True)
for name in ['ad01.h5','ad01_fp32.tflite','ad01_int8.tflite']:
    expected = (output/(name+'.md5')).read_text().split()[0]
    if hashlib.md5((output/name).read_bytes()).hexdigest()!=expected:
        raise ValueError(f'Official MD5 verification failed: {name}')
print('All three official models verified against fixed Git blob hashes and MD5 files.',flush=True)
