"""Explicitly initialized LOCAL SQLite store. Read APIs do not mutate lifecycle.

All persisted changes are transactions. No production schema or DB is opened.
Existing foreign SQLite files are rejected by a dedicated application_id header.
"""
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
from threading import RLock

from .model import Atom, canonical, digest, identity

APP_ID=0x4D563131

class MemoryStore:
    def __init__(self,path,workspace):
        self.workspace=Path(workspace).resolve(strict=True)
        raw=Path(path)
        if not raw.is_absolute() or raw.suffix not in {'.sqlite3','.db'}:raise ValueError('Explicit local DB path required')
        # Resolve before creation, and reject every reparse/symlink component.
        destination=raw.resolve()
        if not destination.is_relative_to(self.workspace) or destination==self.workspace:raise ValueError('DB outside isolated workspace')
        for p in [raw,*raw.parents]:
            if p.exists() and (p.is_symlink() or getattr(p.lstat(),'st_file_attributes',0)&0x400):raise ValueError('DB path contains a link')
        if not raw.parent.is_dir():raise ValueError('DB parent must be explicitly created')
        if raw.exists():
            with raw.open('rb') as f:header=f.read(100)
            if len(header)<100 or header[:16]!=b'SQLite format 3\x00' or int.from_bytes(header[68:72],'big')!=APP_ID:
                raise ValueError('Refusing to open foreign database')
        self.path=destination;self._lock=RLock()
        self.db=sqlite3.connect(str(destination),check_same_thread=False,isolation_level=None,timeout=5)
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.execute('PRAGMA busy_timeout=5000')
        with self.transaction():
            self.db.execute('PRAGMA application_id='+str(APP_ID))
            for sql in (
                'CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v INTEGER NOT NULL)',
                'CREATE TABLE IF NOT EXISTS memories(id TEXT PRIMARY KEY, owner TEXT NOT NULL, slot TEXT NOT NULL, body TEXT NOT NULL)',
                'CREATE INDEX IF NOT EXISTS memories_owner_slot ON memories(owner,slot)',
                'CREATE TABLE IF NOT EXISTS versions(id TEXT NOT NULL,version INTEGER NOT NULL,body TEXT NOT NULL,reason TEXT NOT NULL,PRIMARY KEY(id,version))',
                'CREATE TABLE IF NOT EXISTS commands(owner TEXT NOT NULL,op TEXT NOT NULL,payload_hash TEXT NOT NULL,result TEXT NOT NULL,PRIMARY KEY(owner,op))',
                'CREATE TABLE IF NOT EXISTS requests(owner TEXT NOT NULL,session INTEGER NOT NULL,rid TEXT NOT NULL,fingerprint TEXT NOT NULL,closed INTEGER NOT NULL DEFAULT 0,PRIMARY KEY(owner,session,rid))',
                'CREATE TABLE IF NOT EXISTS receipts(id TEXT PRIMARY KEY,owner TEXT NOT NULL,session INTEGER NOT NULL,rid TEXT NOT NULL,versions TEXT NOT NULL,created TEXT NOT NULL)',
                'CREATE TABLE IF NOT EXISTS exposures(owner TEXT NOT NULL,event TEXT NOT NULL,at TEXT NOT NULL,PRIMARY KEY(owner,event))',
                'CREATE TABLE IF NOT EXISTS usage_acks(owner TEXT NOT NULL,session INTEGER NOT NULL,rid TEXT NOT NULL,event TEXT NOT NULL,PRIMARY KEY(owner,session,rid,event))',
                'CREATE TABLE IF NOT EXISTS usage(owner TEXT NOT NULL,event TEXT NOT NULL,count INTEGER NOT NULL,PRIMARY KEY(owner,event))',
            ):self.db.execute(sql)
            self.db.execute("INSERT OR IGNORE INTO meta(k,v) VALUES('revision',0)")

    @contextmanager
    def transaction(self):
        with self._lock:
            self.db.execute('BEGIN IMMEDIATE')
            try:yield;self.db.execute('COMMIT')
            except BaseException:self.db.execute('ROLLBACK');raise

    def close(self):
        with self._lock:self.db.close()

    def _save(self,atom:Atom,reason):
        body=canonical(atom.payload())
        self.db.execute('INSERT INTO versions VALUES(?,?,?,?)',(atom.id,atom.version,body,reason))
        self.db.execute('INSERT INTO memories VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body,slot=excluded.slot',(atom.id,atom.owner,atom.key,body))
        self.db.execute("UPDATE meta SET v=v+1 WHERE k='revision'")
        self.db.execute('INSERT INTO meta(k,v) VALUES(?,1) ON CONFLICT(k) DO UPDATE SET v=v+1',('owner:'+atom.owner,))

    def all(self,owner):
        identity(owner)
        with self._lock:return tuple(Atom.from_payload(json.loads(row[0])) for row in self.db.execute('SELECT body FROM memories WHERE owner=? ORDER BY id',(owner,)))

    @contextmanager
    def read_snapshot(self):
        db=sqlite3.connect(self.path.as_uri()+'?mode=ro',uri=True,timeout=5)
        try:
            db.execute('PRAGMA query_only=ON')
            db.execute('BEGIN')
            yield db
        finally:
            db.close()

    def find(self,owner,mid):
        with self._lock:
            row=self.db.execute('SELECT body FROM memories WHERE owner=? AND id=?',(owner,mid)).fetchone()
            return Atom.from_payload(json.loads(row[0])) if row is not None else None

    def get(self,owner,mid):
        atom=self.find(owner,mid)
        if atom is None:raise ValueError('Memory not owned or unknown')
        return atom

    def history(self,owner,mid):
        self.get(owner,mid)
        with self._lock:return tuple(Atom.from_payload(json.loads(r[0])) for r in self.db.execute('SELECT body FROM versions WHERE id=? ORDER BY version',(mid,)))

    def command(self,owner,op,payload,callback):
        identity(owner);identity(op);hashed=digest(payload)
        with self.transaction():
            previous=self.db.execute('SELECT payload_hash,result FROM commands WHERE owner=? AND op=?',(owner,op)).fetchone()
            if previous:
                if previous[0]!=hashed:raise ValueError('Operation identity reused with different input')
                return json.loads(previous[1])
            result=callback()
            self.db.execute('INSERT INTO commands VALUES(?,?,?,?)',(owner,op,hashed,canonical(result)))
            return result

    def revision(self):
        with self._lock:return self.db.execute("SELECT v FROM meta WHERE k='revision'").fetchone()[0]

    def owner_revision(self,owner):
        identity(owner)
        with self._lock:
            row=self.db.execute('SELECT v FROM meta WHERE k=?',('owner:'+owner,)).fetchone()
            return row[0] if row else 0

    def exposures(self,owner):
        with self._lock:return {event:datetime.fromisoformat(at) for event,at in self.db.execute('SELECT event,at FROM exposures WHERE owner=?',(owner,))}

    def history_injection(self,owner,at,ids):
        with self.transaction():
            self.db.executemany('INSERT INTO exposures VALUES(?,?,?) ON CONFLICT(owner,event) DO UPDATE SET at=MAX(at,excluded.at)',
                                [(owner,'history:'+mid,at.isoformat()) for mid in ids])

    def usage_counts(self,owner):
        with self._lock:return dict(self.db.execute('SELECT event,count FROM usage WHERE owner=?',(owner,)))

    def settle_history(self,owner,session,rid,assistant_id,reply_revision,outcomes):
        identity(owner);identity(rid)
        if any(outcome not in {'mentioned','unused'} for outcome in outcomes.values()):
            raise ValueError('Invalid historical reply outcome')
        # The existing transactional command journal keeps the deployed schema
        # and rollback readers compatible. Store IDs/hashes, never reply text.
        op=f'history-outcome:{session}:{assistant_id}:{reply_revision}:{rid}'
        return self.command(owner,op,outcomes,lambda:dict(outcomes))

    def history_mentions(self,owner,session,active_path):
        events=set()
        with self._lock:
            for mid,revision in active_path:
                prefix=f'history-outcome:{session}:{mid}:{revision}:'
                for raw, in self.db.execute('SELECT result FROM commands WHERE owner=? AND op>=? AND op<?',
                                           (owner,prefix,prefix+'\uffff')):
                    events.update(key for key,value in json.loads(raw).items() if value=='mentioned')
        return events

    def _bind_request(self,request,fingerprint):
        key=(request.owner_id,request.session_id,request.id)
        row=self.db.execute('SELECT fingerprint,closed FROM requests WHERE owner=? AND session=? AND rid=?',key).fetchone()
        if row and (row[0]!=fingerprint or row[1]):raise ValueError('Closed or changed request')
        if not row:self.db.execute('INSERT INTO requests(owner,session,rid,fingerprint) VALUES(?,?,?,?)',(*key,fingerprint))

    def request_open(self,request,fingerprint):
        with self._lock:
            row=self.db.execute('SELECT fingerprint,closed FROM requests WHERE owner=? AND session=? AND rid=?',(request.owner_id,request.session_id,request.id)).fetchone()
            if row and (row[0]!=fingerprint or row[1]):raise ValueError('Closed or changed request')

    def receipt_versions(self,owner,receipt):
        with self._lock:
            row=self.db.execute('SELECT versions FROM receipts WHERE owner=? AND id=?',(owner,receipt)).fetchone()
            if row is None:raise ValueError('Unknown owner receipt')
            return json.loads(row[0])

    def acknowledge(self,receipt,request,fingerprint,versions,events):
        with self.transaction():
            self._bind_request(request,fingerprint)
            # Corrections/forget invalidate old prepared results before exposure.
            for mid,version in versions.items():
                atom=self.get(request.owner_id,mid)
                if atom.version!=version or atom.status!='active':raise ValueError('Stale or no longer eligible memory')
            payload=canonical(versions)
            existing=self.db.execute('SELECT owner,session,rid,versions FROM receipts WHERE id=?',(receipt,)).fetchone()
            binding=(request.owner_id,request.session_id,request.id,payload)
            if existing and existing!=binding:raise ValueError('Receipt binding mismatch')
            if not existing:self.db.execute('INSERT INTO receipts VALUES(?,?,?,?,?,?)',(receipt,*binding,request.now.isoformat()))
            for event in events:
                self.db.execute('INSERT INTO exposures VALUES(?,?,?) ON CONFLICT(owner,event) DO UPDATE SET at=MAX(at,excluded.at)',(request.owner_id,event,request.now.isoformat()))

    def confirm(self,receipt,request,fingerprint,event_to_memory,events):
        with self.transaction():
            self._bind_request(request,fingerprint)
            row=self.db.execute('SELECT owner,session,rid,versions FROM receipts WHERE id=?',(receipt,)).fetchone()
            if row is None or row[:3]!=(request.owner_id,request.session_id,request.id):raise ValueError('Injection receipt required')
            versions=json.loads(row[3])
            if not set(events)<=set(event_to_memory):raise ValueError('Cannot use rejected or unrendered memory')
            for event in set(events):
                mid=event_to_memory[event]
                atom=self.get(request.owner_id,mid)
                if atom.status!='active' or versions.get(mid)!=atom.version:raise ValueError('Feedback invalidated this result')
                added=self.db.execute('INSERT OR IGNORE INTO usage_acks VALUES(?,?,?,?)',(request.owner_id,request.session_id,request.id,event)).rowcount
                if added:self.db.execute('INSERT INTO usage VALUES(?,?,1) ON CONFLICT(owner,event) DO UPDATE SET count=count+1',(request.owner_id,event))

    def finish(self,request,fingerprint):
        with self.transaction():
            row=self.db.execute('SELECT fingerprint,closed FROM requests WHERE owner=? AND session=? AND rid=?',(request.owner_id,request.session_id,request.id)).fetchone()
            if row and row==(fingerprint,1):return
            self._bind_request(request,fingerprint)
            self.db.execute('UPDATE requests SET closed=1 WHERE owner=? AND session=? AND rid=?',(request.owner_id,request.session_id,request.id))
