"""Verify the official ToyCar development ZIP and extract the full test split."""
import hashlib
import json
import re
import subprocess
import wave
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
record=json.loads((ROOT/'data/zenodo_3678171.json').read_text())
item=next(x for x in record['files'] if x['key']=='dev_data_ToyCar.zip')
archive=ROOT/'data'/item['key']
temporary=archive.with_name(archive.name+'.part')
if not archive.exists():
    subprocess.run(['curl','--fail','--location','--silent','--show-error',
                    '--connect-timeout','15','--max-time','1200','--continue-at','-',
                    'https://zenodo.org/records/3678171/files/dev_data_ToyCar.zip?download=1',
                    '--output',str(temporary)],check=True)
    candidate=temporary
else:
    candidate=archive
md5,sha256=hashlib.md5(),hashlib.sha256()
with candidate.open('rb') as stream:
    while chunk:=stream.read(8*1024*1024):
        md5.update(chunk);sha256.update(chunk)
if candidate.stat().st_size!=item['size'] or md5.hexdigest()!=item['checksum'].split(':')[1]:
    raise ValueError('Complete archive size/official MD5 mismatch; do not extract.')
if candidate!=archive:
    candidate.replace(archive)
provenance={'source_record':'3678171','archive':item['key'],'bytes':archive.stat().st_size,
            'official_md5':md5.hexdigest(),'official_md5_verified':True,
            'sha256':sha256.hexdigest(),'sha256_kind':'locally_recorded_after_verified_download'}
(ROOT/'data/development_archive_manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')
print(json.dumps(provenance),flush=True)
manifest=[]
with zipfile.ZipFile(archive) as z:
    names=sorted(n for n in z.namelist() if '/test/' in n and n.endswith('.wav'))
    if len(names)!=2459:
        raise ValueError(f'Unexpected test split size: {len(names)}')
    # One separate normal training recording for numerical diagnostics only.
    training='ToyCar/train/normal_id_01_00000000.wav'
    for index,name in enumerate(names+[training]):
        parts=Path(name).parts
        if len(parts)!=3 or parts[0]!='ToyCar' or parts[1] not in ('test','train'):
            raise ValueError(f'Unexpected ZIP path: {name}')
        output=ROOT/'data/dev_data'/name
        output.parent.mkdir(parents=True,exist_ok=True)
        data=z.read(name)  # Checks the selected member CRC.
        checksum=hashlib.sha256(data).hexdigest()
        if output.exists() and hashlib.sha256(output.read_bytes()).hexdigest()!=checksum:
            raise ValueError(f'Different existing file: {output}')
        if not output.exists():
            output.write_bytes(data)
        with wave.open(str(output),'rb') as w:
            info={'sample_rate':w.getframerate(),'channels':w.getnchannels(),
                  'n_frames':w.getnframes(),'sample_width':w.getsampwidth()}
        if (info['sample_rate'],info['channels'],info['sample_width'])!=(16000,1,2):
            raise ValueError(f'Unexpected WAV format: {name}')
        info.update(file_path=output.relative_to(ROOT).as_posix(),archive_member=name,
                    source_record='3678171',archive_checksum=item['checksum'],
                    archive_checksum_verified=True,member_crc_verified=True,sha256=checksum,
                    split=parts[1],purpose='development_pretrained_evaluation' if parts[1]=='test' else 'training_side_numerical_probe',
                    machine_id=re.search(r'id_(\d\d)',parts[2]).group(1),
                    label=int(parts[2].startswith('anomaly')))
        manifest.append(info)
        if (index+1)%250==0:
            print(f'Extracted and hashed {index+1} recordings',flush=True)
(ROOT/'data/development_test_manifest.json').write_text(json.dumps(manifest[:-1],indent=2)+'\n')
(ROOT/'data/training_probe_manifest.json').write_text(json.dumps(manifest[-1:],indent=2)+'\n')
print('Ready: 2459 test recordings and one separate training-side diagnostic recording.',flush=True)
