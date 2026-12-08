"""Early validation of the Kuma L40S runtime in every GPU job."""
import os
from pathlib import Path
import sys

import torch


def verify_gpu():
    python = Path(sys.executable)
    print(f'python={python} torch={torch.__version__} path={torch.__file__}',flush=True)
    expected = os.environ.get('DM_PYTHON')
    if expected and python.absolute()!=Path(expected).absolute():
        raise RuntimeError('The GPU job did not use DM_PYTHON')
    if not Path(torch.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError('PyTorch resolved outside the selected virtual environment')
    if torch.__version__!='2.3.1+cu121' or not torch.cuda.is_available():
        raise RuntimeError('Expected the existing Kuma PyTorch 2.3.1+cu121 with available CUDA')
    gpu = torch.cuda.get_device_name()
    capability = torch.cuda.get_device_capability()
    bf16 = capability[0]>=8 and torch.cuda.is_bf16_supported()
    print(f'cuda_available=True gpu={gpu} capability={capability} native_bf16={bf16}',flush=True)
    if 'L40S' not in gpu or capability!=(8,9) or not bf16:
        raise RuntimeError('Stage 4 GPU jobs require an L40S sm_89 with native BF16')
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        layer = torch.nn.Conv2d(2,3,3,padding=1).cuda()
        sample = torch.ones((2,2,16,16),device='cuda',requires_grad=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            prediction = layer(sample)
        prediction.float().abs().mean().backward()
        torch.cuda.synchronize()
        if prediction.dtype!=torch.bfloat16 or not torch.isfinite(layer.weight.grad).all():
            raise RuntimeError('A CUDA BF16 convolution failed forward/backward verification')
    print('CUDA BF16 convolution forward/backward succeeded',flush=True)


if __name__=='__main__':
    verify_gpu()
