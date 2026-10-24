"""Bounded public tensor sampling for the conversion's ambiguous source metadata."""

import hashlib
import json
import struct
import urllib.request

from .runtime import ROOT, save, sha256, timestamp, verified_model


def byte_range(url, start, length):
    if not 0 < length <= 2 * 1024 ** 2 or start < 0:
        raise ValueError('Invalid bounded range')
    end = start + length - 1
    request = urllib.request.Request(f'{url}?core1_range={start}-{end}', headers={'Range': f'bytes={start}-{end}'})
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-{end}/'):
            raise ValueError('Server did not honor the bounded byte range')
        data = response.read(length + 1)
    if len(data) != length:
        raise ValueError('Incomplete or oversized tensor range')
    return data


def values(data, dtype):
    import numpy as np
    if dtype == 'BF16':
        return (np.frombuffer(data, dtype='<u2').astype(np.uint32) << 16).view(np.float32)
    if dtype == 'F32':
        return np.frombuffer(data, dtype='<f4')
    raise ValueError(f'Unsupported sample dtype: {dtype}')


def rounded_bf16(value):
    import numpy as np
    bits = value.astype(np.float32).view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


def run():
    import numpy as np
    specification = ROOT / 'configs/experiment-009.json'
    spec = json.loads(specification.read_text())
    model_path = verified_model() / 'model.safetensors'
    with model_path.open('rb') as model_file:
        header_length = struct.unpack('<Q', model_file.read(8))[0]
        local_header = json.loads(model_file.read(header_length))
        local = {}
        for name in spec['tensors']:
            entry = local_header['language_model.' + name]
            start, end = entry['data_offsets']
            model_file.seek(8 + header_length + start)
            local[name] = (entry, model_file.read(end - start))
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-provenance-009')
    run_dir.mkdir(parents=True)
    report = {'status': 'running', 'run': str(run_dir), 'specification': spec,
              'specification_sha256': sha256(specification), 'source_sha256': sha256(__file__),
              'model_manifest_sha256': sha256(ROOT / 'artifacts/model-manifest.json'), 'comparisons': {}}
    save(run_dir / 'summary.json', report)
    print(f'Provenance audit: {run_dir}', flush=True)
    try:
        for repo, revision in spec['sources'].items():
            url = f'https://huggingface.co/{repo}/resolve/{revision}/{spec["file"]}'
            length = struct.unpack('<Q', byte_range(url, 0, 8))[0]
            header_data = byte_range(url, 8, length)
            header = json.loads(header_data)
            comparisons = {'header_sha256': hashlib.sha256(header_data).hexdigest(), 'tensors': {}}
            report['comparisons'][repo] = comparisons
            for name in spec['tensors']:
                upstream_name = 'model.language_model.' + name.removeprefix('model.')
                entry = header[upstream_name]
                start, end = entry['data_offsets']
                data = byte_range(url, 8 + length + start, end - start)
                local_entry, local_data = local[name]
                if entry['shape'] != local_entry['shape']:
                    raise ValueError('Tensor sample shape mismatch')
                actual, source = values(local_data, local_entry['dtype']), values(data, entry['dtype'])
                shifts = [0.0, 1.0] if name.endswith('norm.weight') else [0.0]
                results = []
                for shift in shifts:
                    expected = source + shift
                    if local_entry['dtype'] == 'BF16':
                        expected = rounded_bf16(expected)
                    differences = np.abs(actual - expected)
                    results.append({'shift': shift, 'exact': bool(np.array_equal(actual, expected)),
                                    'exact_elements': int(np.sum(actual == expected)), 'elements': len(actual),
                                    'mean_absolute_difference': float(np.mean(differences)),
                                    'max_absolute_difference': float(np.max(differences))})
                comparisons['tensors'][name] = {'source_key': upstream_name, 'source_dtype': entry['dtype'],
                    'source_sha256': hashlib.sha256(data).hexdigest(), 'local_sha256': hashlib.sha256(local_data).hexdigest(), 'comparisons': results}
                save(run_dir / 'summary.json', report)
            print(json.dumps({repo: comparisons}), flush=True)
        report['status'] = 'complete'
    except Exception as error:
        report.update({'status': 'failed', 'failure': str(error)})
        raise
    finally:
        report['finished_at'] = timestamp()
        save(run_dir / 'summary.json', report)


if __name__ == '__main__':
    run()
