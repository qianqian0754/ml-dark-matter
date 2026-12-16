"""Portable, atomic neural state serialization."""
import uuid
import torch


def save_checkpoint(path,state):
    temp=path.with_suffix(f'.{uuid.uuid4().hex}.tmp')
    try:
        torch.save(state,temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
