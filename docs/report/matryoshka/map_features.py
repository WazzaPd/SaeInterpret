"""Run the existing mapping method with an equivalent activation-only forward pass."""
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from qwen3_civilcomments.model import QwenSAE
from qwen3_civilcomments.all_labels import main

original_forward=QwenSAE.forward
@torch.inference_mode()
def activation_only(self,ids,transform=None):
 if transform is not None:raise ValueError('Activation-only pass does not support interventions')
 class Captured(Exception):pass
 hidden=[]
 def capture(h):
  hidden.append(h.detach())
  raise Captured()
 tokens=torch.tensor([ids],dtype=torch.long,device=self.device)
 try:
  with self.hook(capture):self.model(input_ids=tokens,use_cache=False)
 except Captured:pass
 if len(hidden)!=1:raise RuntimeError('Expected one target-layer activation')
 if not getattr(self,'_capture_checked',False):
  _,reference=original_forward(self,ids)
  torch.testing.assert_close(hidden[0],reference,rtol=0,atol=0)
  self._capture_checked=True
  print('Verified activation-only capture equals full model output exactly',flush=True)
 return None,hidden[0]
QwenSAE.forward=activation_only
main()
