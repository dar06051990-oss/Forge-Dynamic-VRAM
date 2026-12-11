import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import weakref
import torch

ROOT=Path(__file__).resolve().parents[1]

def bridge(layers, device):
    tree=ast.parse((ROOT/'runtime.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='clip_token_bridge')
    ns={'LAYERS':layers,'DEVICE':device}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'runtime.py','exec'),ns)
    return ns['clip_token_bridge']

class TestClipDevice(unittest.TestCase):
    def setUp(self):
        self.embedding=torch.nn.Embedding(128,16,dtype=torch.float16)
        self.clip=SimpleNamespace(transformer=SimpleNamespace(get_input_embeddings=lambda:self.embedding))
        self.layers=weakref.WeakKeyDictionary()
        self.target=torch.device('cuda:0')
        self.calls=[]
        def original(instance,tokens,device):
            self.calls.append((instance,tokens,device))
            return tokens,device
        self.process=bridge(self.layers,self.target)(original)

    def test_staged_embedding_redirects_tokens_without_moving_weight(self):
        self.layers[self.embedding]=object()
        tokens=[[1,4,8]]
        ptr=self.embedding.weight.data_ptr()
        self.assertEqual(self.process(self.clip,tokens,self.embedding.weight.device),(tokens,self.target))
        self.assertEqual(self.embedding.weight.device.type,'cpu')
        self.assertEqual(self.embedding.weight.data_ptr(),ptr)
        self.assertEqual(len(self.calls),1)

    def test_unmanaged_embedding_preserves_original_device(self):
        self.assertEqual(self.process(self.clip,[[1]],torch.device('cpu'))[1],torch.device('cpu'))

    def test_release_removes_redirect(self):
        self.layers[self.embedding]=object()
        self.assertEqual(self.process(self.clip,[[1]],torch.device('cpu'))[1],self.target)
        self.layers.pop(self.embedding)
        self.assertEqual(self.process(self.clip,[[1]],torch.device('cpu'))[1],torch.device('cpu'))

    def test_token_identity_and_original_return_preserved(self):
        self.layers[self.embedding]=object()
        tokens=[[1,2]]
        out=self.process(self.clip,tokens,torch.device('cpu'))
        self.assertIs(out[0],tokens)
        self.assertIs(self.calls[0][0],self.clip)
        self.assertIs(self.calls[0][1],tokens)

if __name__=='__main__': unittest.main()
