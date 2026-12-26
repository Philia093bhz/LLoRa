#!/usr/bin/env python3
"""Edit a fresh copy using the historical GGUF bakers; the source is read-only."""
import argparse, hashlib, os, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()

def run_transaction(source, output, edit):
    source, output = Path(source).absolute(), Path(output).absolute()
    if source.is_symlink() or not source.is_file(): raise ValueError('source must be a regular file, not a symlink')
    if output.exists() or output.is_symlink(): raise FileExistsError('output already exists')
    if not output.parent.is_dir(): raise ValueError('output parent does not exist')
    # Allocate a complete model copy plus potentially large tensor backups.
    need = source.stat().st_size * 2
    if shutil.disk_usage(output.parent).free < need: raise OSError('insufficient free space: need at least twice source size')
    with tempfile.TemporaryDirectory(prefix='.fda-', dir=output.parent) as tmp:
        work = Path(tmp) / 'model.gguf'
        before = digest(source)
        shutil.copyfile(source, work)
        if digest(work) != before or digest(source) != before: raise RuntimeError('source changed while copying')
        edit(work, Path(tmp))
        if digest(source) != before: raise RuntimeError('source changed during editing; output discarded')
        after = digest(work)
        if after == before: raise RuntimeError('edit produced no byte changes; output discarded')
        with open(work, 'rb') as f: os.fsync(f.fileno())
        # hard-link publication is atomic and fails rather than overwriting an existing file.
        os.link(work, output)
        return before, after

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True); p.add_argument('--output', required=True)
    p.add_argument('--basis', required=True); p.add_argument('--write-alpha', type=float, default=1.8)
    p.add_argument('--read-alpha', type=float, default=1.8); p.add_argument('--read-mode', choices=['none','light','full'], default='none')
    a = p.parse_args()
    basis = Path(a.basis).resolve(strict=True)
    def edit(work, tmp):
        groups = [('bake_gguf.py', 'write', a.write_alpha, [])]
        if a.read_mode != 'none': groups.append(('bake_read_side.py', 'read', a.read_alpha, ['--mode', a.read_mode]))
        for script, name, alpha, extra in groups:
            backup = tmp / (name + '.bak')
            base = [sys.executable, str(HERE/script), '--gguf', str(work), '--backup', str(backup), *extra]
            subprocess.run(base + ['--action', 'backup'], check=True)
            subprocess.run(base + ['--action', 'bake', '--safetensors', str(basis), '--alpha', str(alpha)], check=True)
    before, after = run_transaction(a.source, a.output, edit)
    print(f'Source SHA-256: {before}\nOutput SHA-256: {after}\nOutput: {a.output}')

if __name__ == '__main__': main()
