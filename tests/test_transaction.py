import importlib.util
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('tx',Path(__file__).resolve().parents[1]/'src/transactional_edit.py')
tx=importlib.util.module_from_spec(spec);spec.loader.exec_module(tx)
class TestTransaction(unittest.TestCase):
 def test_copy_and_no_overwrite(self):
  with tempfile.TemporaryDirectory() as d:
   a,b=Path(d)/'a',Path(d)/'b';a.write_bytes(b'original')
   tx.run_transaction(a,b,lambda p,t:p.write_bytes(b'changed'))
   self.assertEqual(a.read_bytes(),b'original');self.assertEqual(b.read_bytes(),b'changed')
   with self.assertRaises(FileExistsError):tx.run_transaction(a,b,lambda p,t:None)
 def test_failure_does_not_publish(self):
  with tempfile.TemporaryDirectory() as d:
   a,b=Path(d)/'a',Path(d)/'b';a.write_bytes(b'original')
   def fail(p,t):p.write_bytes(b'broken');raise RuntimeError('failed')
   with self.assertRaises(RuntimeError):tx.run_transaction(a,b,fail)
   self.assertEqual(a.read_bytes(),b'original');self.assertFalse(b.exists())
 def test_source_changed_is_detected(self):
  with tempfile.TemporaryDirectory() as d:
   a,b=Path(d)/'a',Path(d)/'b';a.write_bytes(b'original')
   def edit(p,t):a.write_bytes(b'external change')
   with self.assertRaises(RuntimeError):tx.run_transaction(a,b,edit)
   self.assertFalse(b.exists())
if __name__=='__main__':unittest.main()

class TestEditorIntegration(unittest.TestCase):
 def test_small_write_side_gguf(self):
  import json,struct,subprocess,sys
  with tempfile.TemporaryDirectory() as d:
   d=Path(d); source=d/'a.gguf';out=d/'b.gguf';basis=d/'basis.safetensors'
   name=b'blk.0.attn_output.weight';h=struct.pack('<4sIQQ',b'GGUF',3,1,0)+struct.pack('<Q',len(name))+name+struct.pack('<IQQIQ',2,32,32,2,0);h+=bytes((-len(h))%32)
   payload=(struct.pack('<e',1.0)+bytes([0x99]*16))*32;source.write_bytes(h+payload);original=source.read_bytes()
   vals=[1.0]+[0.0]*31;raw=struct.pack('<32f',*vals);meta={'model.layers.0.self_attn.out_proj.B':{'dtype':'F32','shape':[32,1],'data_offsets':[0,len(raw)]}};hdr=json.dumps(meta).encode();basis.write_bytes(struct.pack('<Q',len(hdr))+hdr+raw)
   proc=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'src/transactional_edit.py'),'--source',str(source),'--output',str(out),'--basis',str(basis),'--write-alpha','1'],capture_output=True,text=True)
   self.assertEqual(proc.returncode,0,proc.stderr);self.assertEqual(source.read_bytes(),original);self.assertTrue(out.exists());self.assertNotEqual(out.read_bytes(),original)
