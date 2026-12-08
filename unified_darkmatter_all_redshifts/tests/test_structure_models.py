import unittest

import torch

from dmbench.structure_losses import StructureObjective
from dmbench.structure_models import DetailModel, model_for


class StructureModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_f3_stays_at_native_resolution_and_starts_at_identity(self):
        model = DetailModel((100,100),gated=False)
        seen = []
        hooks = [layer.register_forward_hook(lambda module, inp, out: seen.append(tuple(out.shape[-2:])))
                 for layer in model.local_branch.modules() if isinstance(layer,torch.nn.Conv2d)]
        correction, (low,detail) = model.outputs(torch.randn(2,2,100,100))
        self.assertEqual(len(seen),8)
        self.assertTrue(all(shape==(100,100) for shape in seen))
        self.assertEqual(tuple(correction.shape),(2,3,100,100))
        torch.testing.assert_close(correction,low+detail,rtol=0,atol=0)
        self.assertEqual(torch.count_nonzero(correction).item(),0)
        for hook in hooks:
            hook.remove()

    def test_f5_identity_gate_bounds_and_gradients(self):
        model = DetailModel((24,24),gated=True)
        source = torch.randn(2,2,24,24)
        correction, (_,_,gate) = model.outputs(source)
        self.assertEqual(torch.count_nonzero(correction).item(),0)
        torch.testing.assert_close(gate,torch.ones_like(gate),rtol=0,atol=0)
        (correction-torch.randn_like(correction)).abs().mean().backward()
        for grad in (model.local_branch[-1].weight.grad[:3],model.local_branch[-1].weight.grad[3:]):
            self.assertTrue(torch.isfinite(grad).all() and torch.count_nonzero(grad))
        with torch.no_grad():
            model.local_branch[-1].bias[:3] = torch.tensor([-12.,0.,12.])
        gate = model.outputs(source)[1][-1]
        self.assertTrue((gate>0).all() and (gate<2).all())

    def test_bfloat16_autocast_with_float32_loss_and_finite_gradients(self):
        for variant in ('B0','F3b','F5c'):
            with self.subTest(variant=variant):
                model = model_for(dict(stage4_variant=variant,stage4_shape=[24,24]))
                obj = StructureObjective(variant,(24,24))
                x = torch.randn(2,2,24,24)
                targets = torch.from_numpy(obj.prepare(torch.randn(2,3,24,24).numpy(),None,None))
                obj.ready('cpu')
                with torch.autocast('cpu',dtype=torch.bfloat16):
                    prediction, components = obj.forward(model,x)
                loss,_,_ = obj.loss(prediction,targets,components)
                self.assertEqual(loss.dtype,torch.float32)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
