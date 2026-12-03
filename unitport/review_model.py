"""Materialize and independently verify the current model for ABI-aware review."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import tempfile
from urllib.parse import urlparse
import xml.etree.ElementTree as ET

from . import convert
from .errors import RunError
from .robot_usd import MAX_USD_BYTES
from .remote_payload.application.training import policy_interface as abi


def _inside(root, relative):
    rel = convert._safe_rel(relative)
    if rel != relative or any(part in ('', '.') for part in rel.split('/')):
        raise RunError('policy_model_source_path: expected a canonical package-relative name')
    target = (root / rel).resolve()
    if not target.is_relative_to(root.resolve()):
        raise RunError('policy_model_source_path: file escapes review source package')
    return target


def _facts(root):
    rows = []
    for file in sorted(root.rglob('*')):
        if file.is_symlink() or not file.resolve().is_relative_to(root.resolve()):
            raise RunError('policy_model_source_path: package contains a link outside its boundary')
        if file.is_file():
            rows.append(dict(path=file.relative_to(root).as_posix(), sha256=convert._sha256(file), bytes=file.stat().st_size))
    return rows


def _native_mjcf(root, provenance):
    if provenance['source_format'].lower() != 'mjcf':
        raise RunError('policy_model_format_unsupported: verified native MJCF source is required for this player')
    base = PurePosixPath(provenance['source_root'])
    relative = PurePosixPath(provenance['source_path']).relative_to(base).as_posix()
    model = _inside(root, relative)
    if not model.is_file():
        raise RunError('policy_model_source_missing: native model entry is absent')
    visited = set()
    def inspect(path):
        if path in visited:
            return
        visited.add(path)
        tree = ET.parse(path)
        for element in tree.iter():
            for attribute in ('file', 'meshdir', 'texturedir', 'assetdir'):
                value = element.get(attribute)
                if value:
                    candidate = (path.parent / value).resolve()
                    if Path(value).is_absolute() or ':' in value or not candidate.is_relative_to(root.resolve()):
                        raise RunError('policy_model_source_path: MJCF dependency escapes its verified package')
                    if element.tag == 'include' and attribute == 'file':
                        inspect(candidate)
    inspect(model)
    return model


def _execution(raw):
    if not isinstance(raw, str):
        raise RunError('policy_model_ira_invalid: canonical execution JSON text is required')
    plan = json.loads(raw)
    if abi.ira_execution_json(plan) != raw:
        raise RunError('policy_model_ira_invalid: execution JSON is not canonical')
    return plan


def verify_materialized(receipt, provenance):
    """Read current bytes again in the player process, not a sender's hashes."""
    receipt = Path(receipt).resolve()
    data = json.loads(receipt.read_text(encoding='utf-8'))
    if set(data) != {'ira_execution_json', 'schema'} or data['schema'] != 'unitport.review_model@1':
        raise RunError('policy_model_review_receipt_invalid')
    plan = _execution(data['ira_execution_json'])
    root = receipt.parent / 'source'
    if root.is_symlink() or not root.resolve().is_relative_to(receipt.parent):
        raise RunError('policy_model_source_path: receipt source directory escapes its attempt')
    facts = _facts(root)
    measured = abi.verify_model_provenance(provenance, source_files=facts,
        ira_execution_sha256=abi.ira_execution_fingerprint(plan))
    model = _native_mjcf(root, provenance)
    return model, measured, plan


def stage(source, provenance, run_dir, *, note=None):
    """Use the existing signed-object transport in a fresh run-owned attempt."""
    abi.validate_model_provenance(provenance)
    if not isinstance(source, dict) or set(source) != {'files', 'ira_execution_json'}:
        raise RunError('policy_model_source_unverified: current files and IRA execution are required')
    plan = _execution(source['ira_execution_json'])
    files = source['files']
    if not isinstance(files, list) or not files:
        raise RunError('policy_model_source_files_missing')
    supplied = []
    for row in files:
        if not isinstance(row, dict) or set(row) != {'path', 'url', 'sha256', 'bytes'}:
            raise RunError('policy_model_source_file_invalid')
        if type(row['bytes']) is not int or row['bytes'] < 0:
            raise RunError('policy_model_source_size_invalid')
        if not isinstance(row['url'], str):
            raise RunError('policy_model_source_url_invalid')
        parsed = urlparse(row['url'])
        if parsed.scheme != 'https' or not parsed.netloc or parsed.username or parsed.password:
            raise RunError('policy_model_source_url_invalid')
        supplied.append({key:row[key] for key in ('path', 'sha256', 'bytes')})
    abi.verify_model_provenance(provenance, source_files=supplied,
        ira_execution_sha256=abi.ira_execution_fingerprint(plan))
    if sum(row['bytes'] for row in files) > MAX_USD_BYTES:
        raise RunError('policy_model_source_size_exceeded')
    run = Path(run_dir).resolve()
    parent = run / '_review' / 'source'
    if not parent.resolve().is_relative_to(run):
        raise RunError('policy_model_source_path: review directory escapes this run')
    parent.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='attempt-', dir=parent))
    root = attempt / 'source'
    root.mkdir()
    for row in files:
        dest = _inside(root, row['path'])
        dest.parent.mkdir(parents=True, exist_ok=True)
        convert._download(row['url'], dest, what='review model '+row['path'], note=note, max_bytes=row['bytes'])
    receipt = attempt / 'receipt.json'
    receipt.write_text(json.dumps(dict(schema='unitport.review_model@1', ira_execution_json=source['ira_execution_json'])), encoding='utf-8')
    model, _, _ = verify_materialized(receipt, provenance)
    return model, receipt
