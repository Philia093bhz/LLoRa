import hashlib
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def gguf(path, name, cols, rows, typ, payload):
    name = name.encode()
    h = struct.pack('<4sIQQ', b'GGUF', 3, 1, 0)
    h += struct.pack('<Q', len(name)) + name
    h += struct.pack('<IQQIQ', 2, cols, rows, typ, 0)
    h += bytes((-len(h)) % 32)
    path.write_bytes(h + payload)
    return h

class TestRestore(unittest.TestCase):
    def check_editor(self, script, name, cols, rows, typ, payload, extra):
        with tempfile.TemporaryDirectory() as d:
            model, backup = Path(d)/'test.gguf', Path(d)/'backup.bin'
            header = gguf(model, name, cols, rows, typ, payload)
            original = hashlib.sha256(model.read_bytes()).hexdigest()
            def run(action):
                return subprocess.run([sys.executable, str(ROOT/'src'/script), '--gguf', str(model), '--backup', str(backup), '--action', action, *extra], capture_output=True, text=True)
            self.assertEqual(run('backup').returncode, 0)
            model.write_bytes(header + bytes([7])*len(payload))
            self.assertEqual(run('restore').returncode, 0)
            self.assertEqual(hashlib.sha256(model.read_bytes()).hexdigest(), original)
            model.write_bytes(header + bytes([7])*len(payload))
            before = model.read_bytes()
            backup.write_bytes(backup.read_bytes()[:-1])
            result = run('restore')
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertEqual(model.read_bytes(), before)
            self.assertNotEqual(run('bake').returncode, 0)
            self.assertEqual(model.read_bytes(), before)

    def test_write_side(self):
        self.check_editor('bake_gguf.py', 'blk.0.attn_output.weight', 32, 2, 2, bytes(range(36)), [])

    def test_read_side(self):
        self.check_editor('bake_read_side.py', 'blk.0.ffn_gate_inp.weight', 2048, 1, 0, bytes(8192), ['--mode','light'])

if __name__ == '__main__': unittest.main()
