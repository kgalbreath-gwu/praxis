"""Durable provider Batch API transport for ontology induction v1.12.

No prompts or scientific transformations live here. One process owns a manifest.
Provider submissions are never automatically retried after an ambiguous outcome.
"""
from __future__ import annotations
import atexit
import concurrent.futures as futures
import hashlib
import json
import os
from pathlib import Path
import queue
import threading
import time
import uuid


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    if os.name == 'posix':
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def plain(value):
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json', by_alias=True, exclude_none=True)
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


def ordered_map(fn, items, executor):
    """Preserve original iteration order and serial behavior by default.

    Nested maps use separate pools: a parent waiting for its subject passes cannot
    starve those passes. Transport limits remain global to the run.
    """
    if executor is None:
        return [fn(item) for item in items]
    with futures.ThreadPoolExecutor(max_workers=executor.workers) as pool:
        return list(pool.map(fn, items))


def request_body(provider, model, system_prompt, user_prompt, response_schema,
                 max_output_tokens, reasoning_effort, sanitize_anthropic):
    schema = response_schema.get('schema', response_schema)
    if provider == 'openai':
        body = dict(model=model, max_output_tokens=max_output_tokens,
                    text={'format': response_schema}, input=[
                        {'role': 'system', 'content': system_prompt},
                        {'role': 'user', 'content': user_prompt}])
        if model in {'gpt-5.5', 'gpt-6.1-sol', 'gpt-6.1-terra', 'gpt-6-luna', 'o3'}:
            body['reasoning'] = {'effort': reasoning_effort}
        return body
    if provider == 'anthropic':
        return dict(model=model, max_tokens=max_output_tokens, system=system_prompt,
                    messages=[{'role': 'user', 'content': user_prompt}],
                    output_config={'effort': 'low', 'format': {
                        'type': 'json_schema', 'schema': sanitize_anthropic(schema)}})
    if provider == 'google':
        return {'system_instruction': {'parts': [{'text': system_prompt}]},
                'contents': [{'role': 'user', 'parts': [{'text': user_prompt}]}],
                'generation_config': {
                    'thinking_config': {'thinking_level': 'low'},
                    'max_output_tokens': max_output_tokens,
                    'response_mime_type': 'application/json',
                    'response_json_schema': schema}}
    raise ValueError(f'Unsupported provider Batch API: {provider}')


class BatchFailure(RuntimeError):
    pass


class AmbiguousSubmission(BatchFailure):
    pass


class Adapter:
    """Native SDK APIs; Google uses keyed JSONL, never positional matching."""
    def __init__(self, provider, client, model):
        self.provider, self.client, self.model = provider, client, model

    def row(self, key, body):
        if self.provider == 'openai':
            return {'custom_id': key, 'method': 'POST', 'url': '/v1/responses', 'body': body}
        if self.provider == 'anthropic':
            return {'custom_id': key, 'params': body}
        return {'key': key, 'request': body}

    def submit(self, rows, path, save_input):
        c = self.client
        if self.provider == 'anthropic':
            return c.messages.batches.create(requests=rows).id
        # File upload is persisted separately; repeating an upload cannot repeat inference.
        input_id = save_input(None)
        if not input_id:
            if self.provider == 'openai':
                with path.open('rb') as stream:
                    input_id = c.files.create(file=stream, purpose='batch').id
            else:
                input_id = c.files.upload(file=str(path), config={'mime_type': 'jsonl'}).name
            save_input(input_id)
        if self.provider == 'openai':
            return c.batches.create(input_file_id=input_id, endpoint='/v1/responses',
                                    completion_window='24h').id
        return c.batches.create(model=self.model, src=input_id,
                                config={'display_name': path.stem,
                                        'http_options': {'retry_options': {'attempts': 1}}}).name

    def get(self, job_id):
        if self.provider == 'anthropic':
            return plain(self.client.messages.batches.retrieve(job_id))
        if self.provider == 'openai':
            return plain(self.client.batches.retrieve(job_id))
        return plain(self.client.batches.get(name=job_id))

    def status(self, job):
        if self.provider == 'anthropic':
            return job['processing_status'], {'ended'}
        if self.provider == 'openai':
            return job['status'], {'completed', 'failed', 'expired', 'cancelled'}
        state = job.get('state', '')
        if hasattr(state, 'value'):
            state = state.value
        return state, {'JOB_STATE_SUCCEEDED', 'JOB_STATE_FAILED', 'JOB_STATE_CANCELLED', 'JOB_STATE_EXPIRED'}

    def results(self, job, job_id):
        if self.provider == 'anthropic':
            return [plain(row) for row in self.client.messages.batches.results(job_id)]
        if self.provider == 'openai':
            rows = []
            for name in ('output_file_id', 'error_file_id'):
                if job.get(name):
                    response = self.client.files.content(job[name])
                    text = response.text
                    rows.extend(json.loads(line) for line in text.splitlines() if line.strip())
            return rows
        dest = job.get('dest', {})
        filename = dest.get('fileName') or dest.get('file_name')
        if not filename:
            return []
        data = self.client.files.download(file=filename)
        if isinstance(data, bytes):
            data = data.decode('utf-8')
        return [json.loads(line) for line in data.splitlines() if line.strip()]

    def decode(self, row):
        if self.provider == 'openai':
            if row.get('error') or row.get('response', {}).get('status_code') != 200:
                raise BatchFailure(canonical(row))
            response = row['response']['body']
            if response.get('status') != 'completed':
                raise BatchFailure('OpenAI incomplete/refused response: ' + canonical(response))
            text = ''.join(block.get('text', '') for item in response.get('output', [])
                           for block in item.get('content', []) if block.get('type') == 'output_text')
        elif self.provider == 'anthropic':
            result = row['result']
            if result.get('type') != 'succeeded':
                raise BatchFailure(canonical(result))
            response = result['message']
            if response.get('stop_reason') != 'end_turn':
                raise BatchFailure('Anthropic incomplete response: ' + canonical(response))
            text = ''.join(b['text'] for b in response.get('content', []) if b.get('type') == 'text').strip()
        else:
            if row.get('error') or row.get('status'):
                raise BatchFailure(canonical(row))
            response = row.get('response', {})
            candidates = response.get('candidates', [])
            if len(candidates) != 1 or candidates[0].get('finishReason', candidates[0].get('finish_reason')) != 'STOP':
                raise BatchFailure('Google blocked/incomplete response: ' + canonical(response))
            text = ''.join(p.get('text', '') for p in candidates[0].get('content', {}).get('parts', [])
                           if not p.get('thought')).strip()
        try:
            payload = json.loads(text)
        except (ValueError, TypeError) as exc:
            raise BatchFailure(f'Invalid JSON: {exc}; raw response retained') from exc
        if not isinstance(payload, dict):
            raise BatchFailure('Expected an ontology JSON object')
        return [True, payload, text, None]


class BatchExecutor:
    def __init__(self, root, *, workers=16, max_requests=100, max_bytes=20_000_000,
                 poll_seconds=30, wait_seconds=90000, gather_seconds=0.1, notifications=None):
        if min(workers, max_requests, max_bytes, poll_seconds, wait_seconds) <= 0:
            raise ValueError('Batch limits must be positive')
        self.notifications = notifications
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.workers, self.max_requests, self.max_bytes = workers, max_requests, max_bytes
        self.poll_seconds, self.wait_seconds, self.gather_seconds = poll_seconds, wait_seconds, gather_seconds
        # OS lock releases on crash; avoids two coordinators submitting the same work.
        import fcntl
        self.lock_file = (self.root / 'coordinator.lock').open('a+')
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.lock_file.close()
            raise BatchFailure('Another coordinator owns this run') from exc
        self.path = self.root / 'manifest.json'
        self.manifest = json.loads(self.path.read_text()) if self.path.exists() else {
            'format_version': 1, 'requests': {}, 'jobs': {}}
        if self.manifest.get('format_version') != 1:
            raise BatchFailure('Unsupported manifest format')
        self.queue = queue.Queue()
        self.guard = threading.Lock()
        self.pending = {}
        self.closed = False
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        atexit.register(self.close)

    def close(self):
        if not self.closed:
            self.closed = True
            self.queue.put(None)
            self.thread.join(timeout=1)
            # Never release ownership while a transport operation is still running.
            if not self.thread.is_alive():
                self.lock_file.close()

    def save(self):
        atomic_json(self.path, self.manifest)

    def bind_configuration(self, args, prompts, gold_dir):
        ignored = {'resume_run_dir', 'dry_run', 'notes', 'batch_workers',
                   'provider_batch_size', 'provider_batch_max_bytes', 'batch_poll_seconds',
                   'batch_wait_seconds', 'patent_selection_file', 'email_to', 'email_progress_hours'}
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ignored}
        paths = list(prompts) + sorted(p for p in Path(gold_dir).rglob('*') if p.is_file())
        if not Path(gold_dir).is_dir() or not any(Path(gold_dir).rglob('*')):
            raise BatchFailure('Frozen gold directory missing/empty')
        config['file_hashes'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        snapshot_root = self.root.parent
        for prompt in prompts:
            snapshot = snapshot_root / 'prompt_snapshot' / Path(prompt).name
            if snapshot.exists() and snapshot.read_bytes() != Path(prompt).read_bytes():
                raise BatchFailure('Existing frozen prompt snapshot differs from current prompt')
        old_gold = snapshot_root / 'ontology_snapshot' / Path(gold_dir).name
        if old_gold.exists():
            def tree_hashes(root):
                return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in root.rglob('*') if p.is_file()}
            if tree_hashes(old_gold) != tree_hashes(Path(gold_dir)):
                raise BatchFailure('Existing frozen gold snapshot differs; refusing overwrite')
        old = self.manifest.get('configuration')
        if old is not None and old != config:
            raise BatchFailure('Resume configuration, prompts, or frozen gold changed; use a new run')
        self.manifest['configuration'] = config
        self.save()

    def bind_corpus(self, selected_patents, patent_batches, patent_data_root):
        corpus = {'selected_patents': selected_patents, 'patent_batches': patent_batches,
                  'source_hashes': {pid: hashlib.sha256(
                      (Path(patent_data_root) / pid / 'source.json').read_bytes()).hexdigest()
                      for pid in selected_patents}}
        old = self.manifest.get('corpus')
        if old is not None and old != corpus:
            raise BatchFailure('Frozen corpus selection, batch assignment, or source files changed')
        self.manifest['corpus'] = corpus
        self.save()

    def call(self, *, provider, client, model, stage_name, **kwargs):
        adapter = Adapter(provider, client, model)
        body = request_body(provider, model, **kwargs)
        descriptor = {'provider': provider, 'model': model, 'stage': stage_name, 'body': body,
                      'prompt_hash': digest([kwargs['system_prompt'], kwargs['user_prompt']]),
                      'schema_hash': digest(kwargs['response_schema'])}
        key = digest(descriptor)
        with self.guard:
            if key not in self.pending:
                future = futures.Future()
                self.pending[key] = future
                self.queue.put((key, descriptor, adapter, future))
            future = self.pending[key]
        return tuple(future.result())

    def _worker(self):
        while True:
            first = self.queue.get()
            if first is None:
                return
            items = [first]
            until = time.monotonic() + self.gather_seconds
            while len(items) < self.max_requests:
                try:
                    item = self.queue.get(timeout=max(0, until-time.monotonic()))
                except queue.Empty:
                    break
                if item is None:
                    self.queue.put(None)
                    break
                items.append(item)
            try:
                self._process(items)
            except BaseException as exc:
                if self.notifications:
                    identity = next((self.manifest['requests'].get(i[0], {}).get('job') for i in items
                                     if self.manifest['requests'].get(i[0], {}).get('job')),
                                    '|'.join(sorted(i[0] for i in items)))
                    self.notifications.failure('Provider batch', identity, exc)
                for _, _, _, future in items:
                    if not future.done():
                        future.set_exception(exc)

    def _process(self, items):
        new = []
        jobs = set()
        for key, desc, adapter, future in items:
            record = self.manifest['requests'].get(key)
            if record:
                if record['descriptor'] != desc:
                    raise BatchFailure('Request hash collision')
                if record.get('state') == 'completed':
                    future.set_result(record['value'])
                    continue
                if record.get('state') == 'failed':
                    future.set_exception(BatchFailure(f'{key}: {record.get("error")}; see manifest; no automatic retry'))
                    continue
                jobs.add(record['job'])
            else:
                new.append((key, desc, adapter, future))
        # Recover saved jobs before submitting any new work.
        for job_key in sorted(jobs):
            job = self.manifest['jobs'][job_key]
            adapter = next(i[2] for i in items if i[0] in job['keys'])
            self._finish_job(job_key, adapter)
        groups = []
        for item in new:
            size = len((canonical(item[2].row(item[0], item[1]['body']))+'\n').encode())
            if size > self.max_bytes:
                item[3].set_exception(BatchFailure('Individual request exceeds --provider-batch-max-bytes; no truncation'))
                continue
            if not groups or groups[-1][0] != (item[1]['provider'], item[1]['model']) or groups[-1][1]+size > self.max_bytes:
                groups.append([(item[1]['provider'], item[1]['model']), 0, []])
            groups[-1][1] += size
            groups[-1][2].append(item)
        for _, _, group in groups:
            adapter = group[0][2]
            keys = [i[0] for i in group]
            job_key = uuid.uuid4().hex
            rows = [adapter.row(key, desc['body']) for key, desc, _, _ in group]
            input_path = self.root / f'{job_key}.input.jsonl'
            with input_path.open('w', encoding='utf-8') as stream:
                for row in rows:
                    stream.write(canonical(row)+'\n')
                stream.flush()
                os.fsync(stream.fileno())
            job = {'keys': keys, 'provider': adapter.provider, 'model': adapter.model,
                   'state': 'submitting', 'created_at': time.time(), 'input_path': input_path.name}
            self.manifest['jobs'][job_key] = job
            for key, desc, _, _ in group:
                self.manifest['requests'][key] = {'descriptor': desc, 'job': job_key, 'state': 'pending',
                    'prompt_hash': desc['prompt_hash'], 'schema_hash': desc['schema_hash']}
            self.save()  # Durable intent BEFORE any create call.
            def save_input(value):
                if value:
                    job['input_file_id'] = value
                    self.save()
                return job.get('input_file_id')
            # Disable SDK create retries: timeout may mean a job was created.
            original = adapter.client
            if adapter.provider in {'openai', 'anthropic'} and hasattr(original, 'with_options'):
                adapter.client = original.with_options(max_retries=0)
            try:
                job['job_id'] = adapter.submit(rows, input_path, save_input)
            except Exception as exc:
                job['submission_error'] = repr(exc)
                self.save()
                raise AmbiguousSubmission(f'Submission outcome unknown for {job_key}. Reconcile provider job ID; never resubmit blindly.') from exc
            finally:
                adapter.client = original
            job['state'] = 'submitted'
            self.save()
            self._finish_job(job_key, adapter)
        for key, _, _, future in items:
            if not future.done():
                record = self.manifest['requests'][key]
                if record['state'] == 'completed':
                    future.set_result(record['value'])
                else:
                    future.set_exception(BatchFailure(f'{key}: {record.get("error", "not completed")}'))

    def _finish_job(self, job_key, adapter):
        job = self.manifest['jobs'][job_key]
        if not job.get('job_id'):
            raise AmbiguousSubmission(f'{job_key} has no saved provider job ID. Reconcile before resuming.')
        if job.get('state') == 'completed':
            return
        deadline = time.monotonic() + self.wait_seconds
        delay = self.poll_seconds
        while True:
            try:
                state = adapter.get(job['job_id'])
            except Exception as exc:
                status_code = getattr(exc, 'status_code', getattr(exc, 'code', None))
                if status_code in {400, 401, 403, 404, 405, 422}:
                    raise BatchFailure(f'Cannot retrieve saved job {job["job_id"]}: {exc}') from exc
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'Polling timed out; resume job {job["job_id"]}')
                time.sleep(min(delay, max(0, deadline-time.monotonic())))
                delay = min(delay*2, 60)
                continue
            status, terminal = adapter.status(state)
            job['provider_status'] = status
            job['last_response'] = state
            self.save()
            if status in terminal:
                if status.lower() not in {'completed', 'ended', 'job_state_succeeded', 'succeeded'} and self.notifications:
                    self.notifications.failure('Provider batch', job_key, f'{status}: {state}')
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Wait limit reached; resume existing job {job["job_id"]}')
            time.sleep(min(self.poll_seconds, max(0, deadline-time.monotonic())))
        raw_path = self.root / f'{job_key}.results.json'
        if raw_path.exists():
            rows = json.loads(raw_path.read_text())
        else:
            rows = adapter.results(state, job['job_id'])
            atomic_json(raw_path, rows)  # Retain failures, usage, refusals, and provider IDs.
        indexed = {}
        for row in rows:
            key = row.get('custom_id', row.get('key'))
            if key not in job['keys'] or key in indexed:
                raise BatchFailure(f'Duplicate/unknown result ID {key!r}; refusing positional matching')
            indexed[key] = row
        for key in job['keys']:
            record = self.manifest['requests'][key]
            if record.get('state') == 'completed':
                continue
            try:
                if key not in indexed:
                    raise BatchFailure(f'Missing result in terminal job {status}')
                record['value'] = adapter.decode(indexed[key])
                record['state'] = 'completed'
            except Exception as exc:
                record['state'], record['error'] = 'failed', str(exc)
            self.save()  # Commit each request independently.
            if record.get('state') == 'failed' and self.notifications:
                self.notifications.failure('Provider batch', job_key, record['error'])
        job['state'] = 'completed'
        job['finished_at'] = time.time()
        self.save()


def maintain_manifest(root, *, attach=None, retry_failed=False, confirm_not_submitted=None):
    """Explicit local recovery, under the same exclusive lock as execution."""
    import fcntl
    root = Path(root)
    with (root / 'coordinator.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / 'manifest.json'
        manifest = json.loads(path.read_text())
        if attach:
            local_id, provider_id = attach
            job = manifest['jobs'][local_id]
            if job.get('job_id') and job['job_id'] != provider_id:
                raise BatchFailure('Refusing to replace a recorded provider job ID')
            if job.get('state') != 'submitting':
                raise BatchFailure('Only an ambiguous submitting job may be attached')
            job['job_id'], job['state'] = provider_id, 'submitted'
            job['reconciled_at'] = time.time()
        if confirm_not_submitted:
            job = manifest['jobs'][confirm_not_submitted]
            if job.get('state') != 'submitting' or job.get('job_id'):
                raise BatchFailure('Only an ambiguous job without a provider ID can be cleared')
            manifest.setdefault('submission_reconciliations', []).append({
                'job': confirm_not_submitted, 'confirmed_absent_at': time.time(),
                'reason': 'Operator explicitly confirmed no provider job was created'})
            for key in job['keys']:
                record = manifest['requests'][key]
                if record['job'] != confirm_not_submitted or record['state'] != 'pending':
                    raise BatchFailure('Unexpected request state; refusing reset')
            for key in job['keys']:
                del manifest['requests'][key]
            job['state'] = 'confirmed_not_submitted'
        if retry_failed:
            removed = []
            for key, record in list(manifest['requests'].items()):
                if record.get('state') == 'failed':
                    job = manifest['jobs'][record['job']]
                    if job.get('state') != 'completed':
                        raise BatchFailure('Finish retrieval of the original job before retrying failures')
                    manifest.setdefault('failed_attempts', []).append({'key': key, **record})
                    del manifest['requests'][key]
                    removed.append(key)
            print(f'Enabled explicit retry of {len(removed)} failed requests; completed requests retained.')
        if attach or retry_failed or confirm_not_submitted:
            atomic_json(path, manifest)
        counts = {}
        for record in manifest['requests'].values():
            counts[record['state']] = counts.get(record['state'], 0)+1
        print(canonical({'request_counts': counts, 'jobs': {
            k: {f: j.get(f) for f in ('provider', 'model', 'state', 'job_id', 'provider_status')}
            for k, j in manifest['jobs'].items()}}))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Inspect or explicitly reconcile a stopped batch run. No API calls.')
    parser.add_argument('manifest_directory', type=Path)
    parser.add_argument('--attach', nargs=2, metavar=('LOCAL_JOB_KEY', 'VERIFIED_PROVIDER_JOB_ID'))
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--confirm-not-submitted', metavar='LOCAL_JOB_KEY',
                        help='Only after independently verifying no provider job exists; allows a new submission')
    options = parser.parse_args()
    maintain_manifest(options.manifest_directory, attach=options.attach, retry_failed=options.retry_failed,
                      confirm_not_submitted=options.confirm_not_submitted)
