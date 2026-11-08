"""Best-effort msmtp alerts. One owner per run; durable at-most-once attempts.

Reservations are persisted BEFORE delivery: a crash can lose an alert, but resume
will not duplicate it. SMTP cannot guarantee exactly-once delivery.
"""
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from email.message import EmailMessage

LOG = logging.getLogger(__name__)


def validate_options(recipient, hours):
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError('--email-progress-hours must be finite and positive')
    if recipient and (recipient.startswith('-') or any(c in recipient for c in '\r\n') or '@' not in recipient):
        raise ValueError('--email-to must be an email address without header newlines')


class ExperimentNotifications:
    def __init__(self, root, recipient, hours=2, *, context=None, clock=time.time, sender=None):
        validate_options(recipient, hours)
        self.root, self.recipient = Path(root), recipient
        self.path = self.root / 'email_notifications.json'
        self.clock, self.hours = clock, hours
        self.context = context or {}
        self.sender = sender or self._send
        self.guard = threading.Lock()
        self.stop = threading.Event()
        self.queue = queue.Queue()
        self.enabled = bool(recipient)
        self.state = {'started_at': clock(), 'events': {}, 'last_progress': clock()}
        if not self.enabled:
            return
        try:
            if self.path.exists():
                self.state = json.loads(self.path.read_text())
                if not isinstance(self.state['events'], dict):
                    raise ValueError('Invalid notification events')
                float(self.state['started_at']); float(self.state['last_progress'])
        except Exception:
            LOG.exception('Cannot read notification state; disabling email to avoid duplicates')
            self.enabled = False
            return
        self.worker = threading.Thread(target=self._work, daemon=False)
        self.worker.start()
        self.timer = threading.Thread(target=self._tick, daemon=True)
        self.timer.start()

    def _save(self):
        tmp = self.path.with_suffix('.tmp')
        with tmp.open('w') as stream:
            json.dump(self.state, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, self.path)

    def emit(self, key, title, details=None):
        if not self.enabled:
            return
        try:
            with self.guard:
                if key in self.state['events']:
                    return
                now = self.clock()
                self.state['events'][key] = {'reserved_at': now, 'status': 'reserved'}
                if key.startswith('progress:'):
                    self.state['last_progress'] = now
                self._save()
                body = dict(self.context, output_directory=str(self.root),
                            elapsed_seconds=round(now-self.state['started_at'], 1), **(details or {}))
                self.queue.put((key, title, body))
        except Exception:
            LOG.exception('Cannot reserve email notification %s', key)

    def progress(self):
        if self.enabled and self.clock()-self.state['last_progress'] >= self.hours*3600:
            self.emit('progress:'+str(int(self.clock()//(self.hours*3600))), 'Experiment progress', self.snapshot())

    def snapshot(self):
        try:
            path = self.root / 'provider_batch' / 'manifest.json'
            if not path.exists():
                return {'stage': 'synchronous pipeline running'}
            manifest = json.loads(path.read_text())
            result = {'progress_basis': 'submitted requests, not overall experiment completion'}
            for section in ('jobs', 'requests'):
                records = list(manifest.get(section, {}).values())
                result[section] = {'total': len(records), **{s: sum(r.get('state') == s for r in records)
                    for s in ('completed', 'failed', 'pending', 'submitted')}}
            result['active_stages'] = sorted({r['descriptor']['stage'] for r in manifest.get('requests', {}).values()
                if r.get('state') == 'pending' and 'stage' in r.get('descriptor', {})})
            return result
        except Exception:
            LOG.exception('Cannot collect notification progress')
            return {'progress': 'unavailable; see logs'}

    def failure(self, scope, identity, error):
        digest = hashlib.sha256(str(identity).encode()).hexdigest()
        self.emit(f'{scope}_failure:{digest}', f'{scope} failure', {'error': str(error)})

    def _tick(self):
        while not self.stop.wait(min(30, self.hours*3600)):
            self.progress()

    def _send(self, title, body):
        message = EmailMessage()
        message['To'] = self.recipient
        message['Subject'] = 'Praxis: '+title
        message.set_content(json.dumps(body, indent=2, default=str))
        subprocess.run(['msmtp', '--', self.recipient], input=message.as_bytes(),
                       capture_output=True, check=True, timeout=20)

    def _work(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            key, title, body = item
            status = 'sent'
            try:
                self.sender(title, body)
            except Exception:
                status = 'error'
                LOG.exception('Email delivery failed for %s', key)
            try:
                with self.guard:
                    self.state['events'][key]['status'] = status
                    self._save()
            except Exception:
                LOG.exception('Cannot save email delivery status')

    def close(self):
        """Return immediately; pending delivery drains at interpreter shutdown.

        Each msmtp attempt has a 20-second timeout. No induction thread waits
        for email delivery; normal interpreter exit waits for the sender.
        """
        if self.enabled:
            self.stop.set()
            self.queue.put(None)
