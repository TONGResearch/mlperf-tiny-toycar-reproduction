"""Verify both official training archives and build a resumable FP32 mmap."""
import collections
import contextlib
import hashlib
import importlib.metadata
import json
import mmap
import os
import re
import sys
import time
import zipfile
from pathlib import Path
_project=Path(__file__).resolve().parents[1]
if Path(sys.prefix).resolve()!=(_project/'.venv').resolve():
    interpreter=_project/'.venv'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    if not interpreter.exists(): raise SystemExit('Project .venv is required.')
    print('Re-executing feature builder in the isolated project environment.',flush=True)
    os.execv(str(interpreter),[str(interpreter),str(Path(__file__).resolve())])
import numpy as np
from streaming_core import atomic_json,sha256_file

root=Path(__file__).resolve().parents[1]
cache_dir=root/'data/features';cache_dir.mkdir(parents=True,exist_ok=True)
source=root/'upstream_tiny/benchmark/training/anomaly_detection'
os.environ.update(MPLCONFIGDIR=str(root/'cache/matplotlib'),NUMBA_CACHE_DIR=str(root/'cache/numba'))
working=root/'cache/feature_build';working.mkdir(parents=True,exist_ok=True)
os.chdir(working);sys.path.insert(0,str(source))
import common

extra=json.loads((root/'environment/training-record-3727685.json').read_text())
extra_file=next(x for x in extra['files'] if x['key']=='eval_data_train_ToyCar.zip')
archives=[]
for name,record,expected_size,expected_md5 in [
    ('dev_data_ToyCar.zip','3678171',1816443231,'4dec75ca8d9f666aa9e4c1894a740501'),
    ('eval_data_train_ToyCar.zip','3727685',extra_file['size'],extra_file['checksum'].split(':')[1])]:
    path=root/'data'/name
    if not path.exists():
        part=path.with_name(path.name+'.part')
        if not part.exists() or part.stat().st_size!=expected_size:
            raise RuntimeError(f'Archive download is not complete: {name}')
        candidate=part
    else: candidate=path
    md5=hashlib.md5();digest=hashlib.sha256()
    with candidate.open('rb') as stream:
        while chunk:=stream.read(8*1024*1024): md5.update(chunk);digest.update(chunk)
    if candidate.stat().st_size!=expected_size or md5.hexdigest()!=expected_md5:
        raise ValueError(f'Official archive verification failed: {name}')
    if candidate!=path: candidate.replace(path)
    archives.append({'archive':name,'source_record':record,'bytes':expected_size,
                     'official_md5_verified':True,'md5':expected_md5,'sha256':digest.hexdigest()})
atomic_json(root/'data/full_training_archives.json',archives)

entries=[]
with contextlib.ExitStack() as stack:
    opened={a['archive']:stack.enter_context(zipfile.ZipFile(root/'data'/a['archive'])) for a in archives}
    for a in archives:
        for info in opened[a['archive']].infolist():
            if '/train/' not in info.filename or not info.filename.endswith('.wav'): continue
            match=re.fullmatch(r'ToyCar/train/normal_id_(\d\d)_(\d{8})\.wav',info.filename)
            if not match: raise ValueError(f'Unexpected training audio {info.filename}')
            entries.append({'archive':a['archive'],'source_record':a['source_record'],
                            'archive_member':info.filename,'recording_id':Path(info.filename).name,
                            'machine_id':match.group(1),'split':'train','label':0,
                            'zip_member_crc32':info.CRC,'zip_member_bytes':info.file_size})
    entries.sort(key=lambda x:x['recording_id'])
    if len(entries)!=7000 or len({x['recording_id'] for x in entries})!=7000:
        raise ValueError('Expected 7000 unique normal recordings.')
    if collections.Counter(x['machine_id'] for x in entries)!={f'{i:02d}':1000 for i in range(1,8)}:
        raise ValueError('Unexpected training ID counts.')
    spec={'archives':archives,'entries':entries,'source_common_sha256':sha256_file(source/'common.py'),
          'feature_parameters':{'n_mels':128,'frames':5,'n_fft':1024,'hop_length':512,'power':2.0,'crop':[50,250]},
          'rows_per_recording':196,'cache_dtype':'float32',
          'versions':{n:importlib.metadata.version(n) for n in ['numpy','librosa','scipy','soundfile']}}
    spec_hash=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    atomic_json(root/'data/full_training_source_manifest.json',spec)
    ready=cache_dir/'toycar_train_fp32.json'
    final=cache_dir/'toycar_train_fp32.npy'
    part=cache_dir/'toycar_train_fp32.npy.part'
    checkpoint=cache_dir/'build_progress.json'
    shape=(7000*196,640)
    if ready.exists():
        record=json.loads(ready.read_text())
        if record['source_spec_sha256']!=spec_hash or sha256_file(final)!=record['cache_sha256']:
            raise ValueError('Different or corrupt existing feature cache.')
        print('Verified existing complete training cache.',flush=True)
        raise SystemExit(0)
    if checkpoint.exists():
        progress=json.loads(checkpoint.read_text())
        if progress['source_spec_sha256']!=spec_hash: raise ValueError('Cache resume source mismatch.')
    else:
        if part.exists() or final.exists(): raise ValueError('Untracked cache exists; inspect it first.')
        progress={'source_spec_sha256':spec_hash,'next_recording':0,'audio_sha256':[]}
        atomic_json(checkpoint,progress)
    array_path=part if part.exists() else final if final.exists() else part
    array=np.lib.format.open_memmap(array_path,mode='r+' if array_path.exists() else 'w+',dtype=np.float32,shape=shape)
    if array.shape!=shape or array.dtype!=np.float32: raise ValueError('Unexpected cache format.')
    started=time.perf_counter()
    for index in range(progress['next_recording'],7000):
        item=entries[index]
        payload=opened[item['archive']].read(item['archive_member'])
        current=working/'current_normal.wav';current.write_bytes(payload)
        feature=common.file_to_vector_array(str(current),n_mels=128,frames=5,n_fft=1024,hop_length=512,power=2.0)
        if feature.shape!=(196,640) or feature.dtype!=np.float64 or not np.isfinite(feature).all():
            raise ValueError(f'Invalid reference features: {item["recording_id"]}')
        array[index*196:(index+1)*196]=feature.astype(np.float32)
        progress['audio_sha256'].append(hashlib.sha256(payload).hexdigest())
        if (index+1)%100==0 or index==6999:
            array.flush()
            with array_path.open('r+b') as stream: os.fsync(stream.fileno())
            progress['next_recording']=index+1;atomic_json(checkpoint,progress)
            if hasattr(array._mmap,'madvise'):
                try: array._mmap.madvise(mmap.MADV_DONTNEED)
                except OSError: pass  # Optional residency hint; values are already flushed.
            print(json.dumps({'recordings':index+1,'total':7000,'elapsed_seconds':time.perf_counter()-started}),flush=True)
    array.flush();del array
    if part.exists(): part.replace(final)
    manifest=[dict(item,sha256=checksum,row_start=i*196,row_stop=(i+1)*196)
              for i,(item,checksum) in enumerate(zip(entries,progress['audio_sha256']))]
    atomic_json(root/'data/full_training_manifest.json',manifest)
    boundary=int(shape[0]*.9)
    result={'status':'complete','source_spec_sha256':spec_hash,'cache_sha256':sha256_file(final),
            'cache_file':final.relative_to(root).as_posix(),'shape':list(shape),'dtype':'float32',
            'cache_array_bytes':int(np.prod(shape))*4,'n_recordings':7000,'n_test_recordings':0,
            'train_row_stop':boundary,'validation_row_start':boundary,
            'validation_protocol':'same_final_10_percent_array_rows_as_reference',
            'train_recording_count':boundary//196,'validation_recording_count':(shape[0]-boundary)//196,
            'last_train_recording':entries[boundary//196-1]['recording_id'],
            'first_validation_recording':entries[boundary//196]['recording_id'],
            'training_manifest_sha256':sha256_file(root/'data/full_training_manifest.json')}
    atomic_json(ready,result)
    print(json.dumps(result,indent=2),flush=True)
