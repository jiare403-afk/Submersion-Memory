"""Read-only adapter for the audited chat_chunks column contract.

Input is explicitly marked SYNTHETIC and local. This is not a production client,
does not create schema/indexes and never calls the original module initializer.
"""
from datetime import datetime
import json
from pathlib import Path
import sqlite3

from recall.model import Memory
from .model import identity,utc

FIXTURE_APP_ID=0x4D563143

class LegacyChunkReader:
    def __init__(self,path,workspace,owner,source_timezone):
        self.path=Path(path)
        root=Path(workspace).resolve(strict=True)
        if not self.path.is_absolute() or not self.path.resolve().is_relative_to(root):raise ValueError('Chunk DB outside isolation')
        for p in [self.path,*self.path.parents]:
            if p.exists() and (p.is_symlink() or getattr(p.lstat(),'st_file_attributes',0)&0x400):raise ValueError('Chunk DB link')
        self.owner=identity(owner);self.timezone=source_timezone
        if source_timezone is None:raise ValueError('Explicit source timezone required')
        with self.path.open('rb') as stream:header=stream.read(100)
        if header[:16]!=b'SQLite format 3\x00' or int.from_bytes(header[68:72],'big')!=FIXTURE_APP_ID:raise ValueError('Synthetic marked chunk DB required')

    def records(self):
        connection=sqlite3.connect(self.path.as_uri()+'?mode=ro',uri=True)
        try:
            connection.execute('PRAGMA query_only=ON')
            row=connection.execute('SELECT owner FROM fixture_metadata').fetchone()
            if row is None or row[0]!=self.owner:raise ValueError('Chunk owner binding mismatch')
            connection.row_factory=sqlite3.Row
            result=[]
            for row in connection.execute('SELECT id,session_id,start_message_id,end_message_id,end_time,raw_text,topics,keywords,strength,importance FROM chat_chunks ORDER BY id LIMIT 4097'):
                if len(result)>=4096:raise ValueError('Chunk snapshot capacity')
                stamp=datetime.fromisoformat(row['end_time'])
                stamp=utc(stamp.replace(tzinfo=self.timezone) if stamp.tzinfo is None else stamp)
                entities=[]
                for field in ('topics','keywords'):
                    values=json.loads(row[field] or '[]')
                    if not isinstance(values,list) or any(not isinstance(v,str) for v in values):raise ValueError('Invalid chunk labels')
                    entities.extend(values)
                if not isinstance(row['raw_text'],str) or len(row['raw_text'])>20000:raise ValueError('Chunk text capacity')
                ref=f"legacy:{row['session_id']}:{row['start_message_id']}-{row['end_message_id']}"
                result.append(Memory('legacy:'+str(row['id']),'chunk',row['raw_text'],entities=tuple(dict.fromkeys(entities)),
                                     source_refs=(ref,),event_at=stamp,role='transcript',session_id=row['session_id'],
                                     end_message_id=row['end_message_id'],strength=float(row['strength']),importance=float(row['importance']),owner_id=self.owner))
            return tuple(result)
        finally:connection.close()
