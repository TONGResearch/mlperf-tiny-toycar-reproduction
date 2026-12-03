"""Fetch selected official ToyCar ZIP members using verified HTTP byte ranges.

No full-archive MD5 verification is claimed for a partial download. zipfile
checks each member CRC; SHA256 and archive metadata are stored for each WAV.
Requires curl but no third-party Python packages.
"""
import argparse
import hashlib
import io
import json
import re
import subprocess
import wave
import zipfile
from pathlib import Path


class RangedZip(io.RawIOBase):
    def __init__(self, url, size, cache):
        self.url, self.size, self.position = url, size, 0
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.requests = []

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position+offset if whence == 1 else self.size+offset
        if self.position < 0:
            raise ValueError('Negative file position.')
        return self.position

    def read(self, n=-1):
        if n < 0:
            n = self.size-self.position
        n = min(n, self.size-self.position)
        if n <= 0:
            return b''
        if n > 4*1024*1024:
            raise ValueError('Unexpectedly large ZIP metadata/member read.')
        start, end = self.position, self.position+n-1
        path = self.cache/f'{start}-{end}.bin'
        header = path.with_suffix('.headers')
        expected = f'bytes {start}-{end}/{self.size}'
        valid = (path.exists() and path.stat().st_size == n and header.exists()
                 and expected in header.read_text().lower())
        if not valid:
            temporary = path.with_suffix('.part')
            command = ['curl', '--fail', '--location', '--silent', '--show-error',
                       '--connect-timeout', '12', '--max-time', '45', '--max-filesize', str(n),
                       '--range', f'{start}-{end}', '--dump-header', str(header),
                       self.url, '--output', str(temporary)]
            subprocess.run(command, check=True)
            headers = header.read_text().lower()
            if not re.search(r'content-range:\s*'+re.escape(expected)+r'\s', headers):
                raise RuntimeError('Server did not honor the requested byte range.')
            if temporary.stat().st_size != n:
                raise RuntimeError('Truncated range response.')
            temporary.replace(path)
        data = path.read_bytes()
        self.requests.append({'start':start, 'end':end, 'bytes':n, 'cache_file':str(path)})
        self.position += len(data)
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    metadata = json.loads((args.root/'data/zenodo_3678171.json').read_text())
    archive = next(x for x in metadata['files'] if x['key']=='dev_data_ToyCar.zip')
    remote = RangedZip('https://zenodo.org/records/3678171/files/dev_data_ToyCar.zip?download=1',
                       archive['size'], args.root/'cache/toycar_ranges')
    output = args.root/'data/smoke'
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    with zipfile.ZipFile(remote) as z:
        available = z.namelist()
        (args.root/'data/toycar_archive_members.json').write_text(json.dumps(available,indent=2))
        selected = []
        for machine_id in ('01','02','03','04'):
            for prefix in ('normal','anomaly'):
                candidates = sorted(n for n in available if '/test/' in n and Path(n).name.startswith(f'{prefix}_id_{machine_id}_') and n.endswith('.wav'))
                if not candidates:
                    raise ValueError(f'Missing expected test group {machine_id}/{prefix}')
                selected.append(candidates[0])
        for name in selected:
            data = z.read(name)  # ZIP member CRC is checked by zipfile.
            path = output/Path(name).name
            if path.exists() and path.read_bytes() != data:
                raise ValueError(f'Refusing to overwrite different audio: {path}')
            path.write_bytes(data)
            with wave.open(str(path),'rb') as wav:
                info = {'sample_rate':wav.getframerate(),'channels':wav.getnchannels(),
                        'n_frames':wav.getnframes(),'sample_width':wav.getsampwidth()}
            info.update(file_path=path.relative_to(args.root).as_posix(),archive_member=name,
                        source_record='3678171',archive_checksum=archive['checksum'],
                        archive_checksum_verified=False,member_crc_verified=True,
                        sha256=hashlib.sha256(data).hexdigest(),split='test',
                        purpose='smoke_only_not_complete_evaluation',
                        machine_id=re.search(r'id_(\d\d)',path.name).group(1),
                        label=int(path.name.startswith('anomaly')))
            manifest.append(info)
            print(json.dumps(info),flush=True)
    (args.root/'data/smoke_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (args.root/'data/range_download_log.json').write_text(json.dumps(remote.requests,indent=2)+'\n')


if __name__ == '__main__':
    main()
