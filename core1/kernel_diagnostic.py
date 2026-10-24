"""Read bounded quantized tensor slices and compare MLX with a NumPy oracle."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import struct
import sys
import time

from .inference_diagnostic import verify_inputs
from .precision_diagnostic import artifact_reference, verify_artifact
from .provenance_audit import rounded_bf16
from .runtime import GIB, ROOT, config, doctor, save, sha256, timestamp, verified_model, verify_dependencies
from .supervisor import monitor

SPEC = ROOT / 'configs/experiment-016.json'


def read_header(path, maximum):
    with path.open('rb') as source:
        prefix = source.read(8)
        if len(prefix) != 8:
            raise ValueError('Truncated safetensors header length')
        length = struct.unpack('<Q', prefix)[0]
        if not 0 < length <= maximum:
            raise ValueError('Safetensors header exceeds bounded read')
        data = source.read(length)
    if len(data) != length:
        raise ValueError('Truncated safetensors header')
    return json.loads(data), 8 + length


def read_rows(path, header, data_start, key, start, count, maximum):
    import numpy as np
    entry = header[key]
    shape, dtype = entry['shape'], entry['dtype']
    sizes = {'U32': 4, 'BF16': 2, 'F32': 4}
    if dtype not in sizes or len(shape) != 2 or min(shape) <= 0:
        raise ValueError('Unsupported tensor slice type or shape')
    if start < 0 or count <= 0 or start + count > shape[0]:
        raise ValueError('Slice rows outside tensor')
    begin, end = entry['data_offsets']
    row_bytes = shape[1] * sizes[dtype]
    length = count * row_bytes
    if begin < 0 or end - begin != shape[0] * row_bytes or length > maximum:
        raise ValueError('Invalid tensor offsets or oversized slice')
    if data_start + end > path.stat().st_size:
        raise ValueError('Tensor extends beyond file')
    with path.open('rb') as source:
        source.seek(data_start + begin + start * row_bytes)
        data = source.read(length)
    if len(data) != length:
        raise ValueError('Truncated tensor slice')
    array = np.frombuffer(data, dtype={'U32': '<u4', 'BF16': '<u2', 'F32': '<f4'}[dtype])
    if dtype == 'BF16':
        array = (array.astype(np.uint32) << 16).view(np.float32)
    return array.reshape(count, shape[1]).copy(), {'key': key, 'dtype': dtype, 'row_start': start,
        'rows': count, 'shape': shape, 'bytes_read': length, 'sha256': hashlib.sha256(data).hexdigest()}


def unpack_affine(packed, scales, biases, group_size=64):
    import numpy as np
    if packed.dtype != np.uint32 or packed.ndim != 2 or scales.shape != biases.shape:
        raise ValueError('Invalid affine packed tensors')
    width = packed.shape[1] * 8
    if group_size <= 0 or width % group_size or scales.shape != (packed.shape[0], width // group_size):
        raise ValueError('Affine group dimensions do not match')
    integers = ((packed[..., None] >> np.arange(0, 32, 4, dtype=np.uint32)) & 15).reshape(packed.shape[0], width)
    return integers.astype(np.float32) * np.repeat(scales, group_size, axis=1) + np.repeat(biases, group_size, axis=1)


def make_inputs(width, batch, dtype):
    import numpy as np
    random = np.random.default_rng(17).standard_normal(width).astype(np.float32)
    if batch == 1:
        values = random[None]
    elif batch == 4:
        values = np.stack([np.ones(width, dtype=np.float32),
            np.where(np.arange(width) % 2 == 0, 1., -1.).astype(np.float32),
            np.linspace(-1, 1, width, dtype=np.float32), random])
    else:
        raise ValueError('Undeclared input batch size')
    if dtype not in ('float32', 'bfloat16'):
        raise ValueError('Undeclared operand dtype')
    return rounded_bf16(values) if dtype == 'bfloat16' else values


def error_metrics(actual, reference, tolerance):
    import numpy as np
    if actual.shape != reference.shape:
        raise ValueError('Numerical comparison shapes differ')
    finite = bool(np.isfinite(actual).all() and np.isfinite(reference).all())
    if not finite:
        return {'finite': False, 'flagged': True}
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    maximum = float(np.max(np.abs(delta)))
    normalized = maximum / max(1., float(np.max(np.abs(reference))))
    return {'finite': True, 'max_absolute_error': maximum,
        'rms_error': float(np.sqrt(np.mean(delta * delta))), 'normalized_max_error': normalized,
        'flagged': normalized > tolerance}


def json_finite(value):
    if isinstance(value, dict):
        return {key: json_finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def worker(run_dir):
    import numpy as np
    import mlx.core as mx
    metadata = json.loads((run_dir / 'metadata.json').read_text())
    verify_inputs(metadata)
    verify_dependencies()
    spec, settings = metadata['specification'], metadata['config']
    mx.set_memory_limit(int(settings['mlx_memory_limit_gib'] * GIB))
    mx.set_cache_limit(32 * 1024 ** 2)
    paths = {'qwen3_5_2b': verified_model(), 'qwen3_1_7b': verify_artifact(metadata['candidate_artifact'])}
    results, samples = [], []
    with (run_dir / 'probes.jsonl').open('w') as output:
        for name, modules in spec['models'].items():
            path = paths[name] / 'model.safetensors'
            model_config = json.loads((paths[name] / 'config.json').read_text())
            quant = model_config['quantization']
            if quant['bits'] != 4 or quant['group_size'] != 64 or quant.get('mode', 'affine') != 'affine':
                raise ValueError('Unexpected checkpoint quantization')
            header, offset = read_header(path, spec['max_read_bytes'])
            for module in modules:
                rows = header[module + '.weight']['shape'][0]
                count = spec['rows_per_slice']
                for start in (0, rows // 2, rows - count):
                    tensors = {}
                    hashes = []
                    for suffix in ('weight', 'scales', 'biases'):
                        value, record = read_rows(path, header, offset, module + '.' + suffix, start, count, spec['max_read_bytes'])
                        tensors[suffix] = value
                        hashes.append(record)
                    if any(record['dtype'] != 'BF16' for record in hashes[1:]):
                        raise ValueError('Expected stored BF16 scale/bias values')
                    packed, scales, biases = (tensors[key] for key in ('weight', 'scales', 'biases'))
                    weights = unpack_affine(packed, scales, biases)
                    samples.append({'model': name, 'module': module, 'start': start, 'tensors': hashes})
                    save(run_dir / 'slices.json', samples)
                    for dtype in spec['dtypes']:
                        native_dtype = mx.float32 if dtype == 'float32' else mx.bfloat16
                        tolerance = spec['flags'][dtype + '_normalized_max_error_over']
                        for batch in spec['batch_sizes']:
                            inputs = make_inputs(weights.shape[1], batch, dtype)
                            reference = inputs @ weights.T
                            row = {'model': name, 'module': module, 'start': start, 'dtype': dtype, 'batch': batch,
                                'input_sha256': hashlib.sha256(inputs.tobytes()).hexdigest(), 'reference': reference.tolist(), 'devices': {}}
                            for device_name in spec['devices']:
                                device = mx.cpu if device_name == 'cpu' else mx.gpu
                                mx.set_default_device(device)
                                with mx.stream(mx.new_stream(device)):
                                    q = mx.array(packed)
                                    s, b = mx.array(scales).astype(native_dtype), mx.array(biases).astype(native_dtype)
                                    x = mx.array(inputs).astype(native_dtype)
                                    mx.eval(q, s, b, x)
                                    started = time.perf_counter()
                                    actual = mx.quantized_matmul(x, q, s, b, transpose=True, group_size=64, bits=4)
                                    mx.eval(actual)
                                    seconds = time.perf_counter() - started
                                    actual_np = np.array(actual.astype(mx.float32))
                                    dequantized = np.array(mx.dequantize(q, s, b, group_size=64, bits=4).astype(mx.float32))
                                expected_weights = weights if dtype == 'float32' else rounded_bf16(weights)
                                exact = bool(np.array_equal(dequantized, expected_weights))
                                row['devices'][device_name] = {'output': actual_np.tolist(),
                                    **error_metrics(actual_np, reference, tolerance), 'matmul_seconds': seconds,
                                    'dequantization_exact': exact,
                                    'dequantization_max_absolute_error': float(np.max(np.abs(dequantized - expected_weights))),
                                    'packing_flagged': dtype == 'float32' and not exact}
                                del q, s, b, x, actual
                                mx.clear_cache()
                            row['cpu_vs_metal'] = error_metrics(np.array(row['devices']['cpu']['output']),
                                np.array(row['devices']['gpu']['output']), tolerance)
                            results.append(row)
                            output.write(json.dumps(json_finite(row), allow_nan=False) + '\n')
                            output.flush()
                    print(f'{name}: {module}, rows {start}:{start + count} complete', flush=True)
    summary = {'status': 'complete', 'slices': len(samples), 'cases': len(results), 'device_evaluations': 2 * len(results),
        'groups': {}, 'peak_mlx_gib': mx.get_peak_memory() / GIB,
        'peak_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GIB}
    for dtype in spec['dtypes']:
        for device in spec['devices']:
            group = [row['devices'][device] for row in results if row['dtype'] == dtype]
            summary['groups'][dtype + '_' + device] = {'cases': len(group),
                'arithmetic_flags': sum(item['flagged'] for item in group),
                'packing_flags': sum(item['packing_flagged'] for item in group),
                'dequantization_exact_cases': sum(item['dequantization_exact'] for item in group),
                'max_normalized_error': max(item.get('normalized_max_error', 0) for item in group),
                'matmul_seconds_sum': sum(item['matmul_seconds'] for item in group)}
    summary['probes_sha256'] = sha256(run_dir / 'probes.jsonl')
    summary['slices_sha256'] = sha256(run_dir / 'slices.json')
    save(run_dir / 'result.json', summary)


def run():
    verify_dependencies()
    spec = json.loads(SPEC.read_text())
    settings = {**config(), **spec['resources']}
    artifact = artifact_reference(json.loads((ROOT / 'configs/experiment-014.json').read_text()))
    verified_model()
    verify_artifact(artifact)
    machine = doctor()
    run_dir = ROOT / 'runs' / (timestamp().replace(':', '-') + '-kernel-016')
    run_dir.mkdir(parents=True)
    paths = list((ROOT / 'core1').glob('*.py')) + [SPEC, ROOT / 'configs/experiment-014.json',
        ROOT / 'configs/baseline.json', ROOT / 'requirements.lock.txt',
        ROOT / 'artifacts/model-manifest.json', ROOT / artifact['manifest']]
    metadata = {'status': 'running', 'started_at': timestamp(), 'config': settings, 'specification': spec,
        'candidate_artifact': artifact, 'hardware_before': machine,
        'input_hashes': {str(path.relative_to(ROOT)): sha256(path) for path in paths}}
    save(run_dir / 'metadata.json', metadata)
    print(f'Bounded kernel probes: {run_dir}', flush=True)
    monitor([sys.executable, '-m', 'core1.kernel_diagnostic', '_worker', str(run_dir)], run_dir, settings, machine)
    report = json.loads((run_dir / 'result.json').read_text())
    resources = json.loads((run_dir / 'resources.json').read_text())
    report.update({'run': str(run_dir), 'claim': spec['limits'],
        'peak_positive_swap_growth_mib': max(0, max(row['swap_used_mib'] for row in resources) - machine['swap_used_mib'])})
    save(run_dir / 'summary.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['run', '_worker'])
    parser.add_argument('run_dir', nargs='?', type=Path)
    args = parser.parse_args()
    if args.command == 'run':
        run()
    elif args.run_dir:
        worker(args.run_dir)
    else:
        parser.error('_worker requires a run directory')
