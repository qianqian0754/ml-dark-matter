"""Immutable scientific outputs and source identities."""
from contextlib import contextmanager
import csv
import fcntl
from pathlib import Path
import tempfile

from .. import PROJECT
from ..io import digest, fingerprint, read_json, write_json

PUBLISHED = (PROJECT/'results', PROJECT/'pretrained')



@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def publish_directory(destination):
    """A missing destination is either published whole or left untouched."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.publication-') as temporary:
        work = Path(temporary)/'output'
        work.mkdir()
        yield work
        if destination.exists():
            raise FileExistsError(destination)
        work.replace(destination)


def csv_records(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def verify_output(path):
    done = read_json(path/'completion.json')
    files = {str(p.relative_to(path)) for p in path.rglob('*') if p.is_file()}
    if (done['protocol_id'] != fingerprint(done['identity']) or
            files != set(done['artifacts']) | {'completion.json'} or
            any(digest(path/name) != sha for name, sha in done['artifacts'].items())):
        raise ValueError(f'Output inventory or SHA-256 changed at {path}')
    return done


@contextmanager
def publication(path, identity, *, scope='development_oof', heldout_scored=False):
    """Verified reuse of a completed result, or atomic publication to a new path."""
    path = path.resolve()
    if any(path.is_relative_to(root) or root.is_relative_to(path) for root in PUBLISHED):
        raise ValueError('Use an output directory outside the shipped results and pretrained artifacts')
    path.parent.mkdir(parents=True, exist_ok=True)
    identity = dict(identity, heldout_scored=heldout_scored, scope=scope)
    with locked(path.parent/f'.{path.name}.lock'):
        if path.exists():
            if verify_output(path)['identity'] != identity:
                raise ValueError(f'The completed result at {path} has different inputs. Use a new output path')
            yield None
        else:
            with publish_directory(path) as temporary:
                yield temporary
                artifacts = {str(p.relative_to(temporary)): digest(p)
                             for p in sorted(temporary.rglob('*')) if p.is_file()}
                if not artifacts:
                    raise ValueError('Empty output cannot be published')
                write_json(temporary/'completion.json', dict(identity=identity, artifacts=artifacts,
                                                            protocol_id=fingerprint(identity)))


def implementation(*paths):
    return {p.name: digest(p) for p in map(Path, paths)}


