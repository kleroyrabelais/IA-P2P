"""Autorité privée locale ADR-0020. Aucun secret de signature dans SQLite."""
from contextlib import closing, contextmanager
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
import time

from .errors import ErrorCode, ProtocolError
from .lan import CONTRIBUTOR, DAY, MEMBER, issue, revoke_list


def require(ok):
    if not ok:
        raise ProtocolError(ErrorCode.E_UNTRUSTED, "opération d'adhésion refusée")


def key(value):
    require(type(value) is bytes and len(value) == 32 and any(value))
    return value


class Authority:
    def __init__(self, path, signer):
        self.path = Path(path).resolve()
        self.signer = signer
        self.public = signer.public_key().public_bytes_raw()

    def initialize(self):
        with self.path.open("xb"):
            pass
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                CREATE TABLE state(ca BLOB, network BLOB, generation INTEGER, listing BLOB);
                CREATE TABLE invitations(digest BLOB PRIMARY KEY, peer BLOB, transport BLOB,
                                         role INTEGER, expires INTEGER);
                CREATE TABLE members(peer BLOB PRIMARY KEY, transport BLOB UNIQUE,
                                     role INTEGER, revoked INTEGER, expires INTEGER,
                                     certificate BLOB);
            """)
            db.execute("INSERT INTO state VALUES(?,?,0,NULL)", (self.public, os.urandom(32)))
            self._publish(db)

    @contextmanager
    def _transaction(self):
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            require(db.execute("SELECT ca FROM state").fetchone() == (self.public,))
            yield db

    def _publish(self, db):
        network, generation = db.execute("SELECT network,generation FROM state").fetchone()
        now = int(time.time())
        # Un certificat échu est déjà refusé par Route. Un jour de marge couvre les écarts
        # d'horloge, puis l'identité quitte la liste mais reste interdite de réemploi.
        revoked = [r[0] for r in db.execute(
            "SELECT peer FROM members WHERE revoked=1 AND expires>? LIMIT 4097", (now-DAY,))]
        listing = revoke_list(self.signer, network, generation+1, now-300, now+DAY-300, revoked)
        db.execute("UPDATE state SET generation=generation+1, listing=?", (listing,))

    def snapshot(self, *, refresh=False):
        with self._transaction() as db:
            if refresh:
                self._publish(db)
            return db.execute("SELECT network,generation,listing FROM state").fetchone()

    def _available(self, db, peer, transport):
        require(key(peer) != key(transport) and self.public not in (peer, transport))
        require(not db.execute("SELECT 1 FROM members WHERE peer IN (?,?) OR transport IN (?,?)",
                               (peer, transport, peer, transport)).fetchone())

    def invite(self, peer, transport, role, ttl=600):
        require(type(role) is int and role in (MEMBER, CONTRIBUTOR))
        require(type(ttl) is int and 1 <= ttl <= 3600)
        secret = os.urandom(32)
        with self._transaction() as db:
            self._available(db, peer, transport)
            now = int(time.time())
            db.execute("DELETE FROM invitations WHERE expires<=?", (now,))
            require(db.execute("SELECT count(*) FROM invitations").fetchone()[0] < 4096)
            db.execute("INSERT INTO invitations VALUES(?,?,?,?,?)",
                       (sha256(secret).digest(), peer, transport, role, now+ttl))
        return secret

    def _join(self, db, peer, transport, role):
        self._available(db, peer, transport)
        network, = db.execute("SELECT network FROM state").fetchone()
        now = int(time.time())
        expires = now + 7*DAY
        certificate = issue(self.signer, network, peer, transport, role, now, expires)
        db.execute("INSERT INTO members VALUES(?,?,?,0,?,?)",
                   (peer, transport, role, expires, certificate))
        db.execute("DELETE FROM invitations WHERE peer=? OR transport=?", (peer, transport))
        return certificate

    def redeem(self, secret):
        digest = sha256(key(secret)).digest()
        with self._transaction() as db:
            record = db.execute("SELECT peer,transport,role FROM invitations WHERE digest=? AND expires>?",
                                (digest, int(time.time()))).fetchone()
            require(record is not None)
            return self._join(db, *record)

    def certificate(self, peer):
        """Réexporte le certificat public d'un membre actif, par exemple après une écriture ratée."""
        with self._transaction() as db:
            row = db.execute("SELECT certificate FROM members WHERE peer=? AND revoked=0",
                             (key(peer),)).fetchone()
            require(row is not None)
            return row[0]

    def renew(self, peer):
        """Réémettre dans les 24 dernières heures, sans réactiver une identité échue."""
        with self._transaction() as db:
            row = db.execute("SELECT transport,role,expires,certificate FROM members "
                             "WHERE peer=? AND revoked=0", (key(peer),)).fetchone()
            now = int(time.time())
            require(row is not None and now < row[2])
            transport, role, expires, cert = row
            if expires - now > DAY:
                return cert
            network, = db.execute("SELECT network FROM state").fetchone()
            cert = issue(self.signer, network, peer, transport, role, now, now+7*DAY)
            db.execute("UPDATE members SET certificate=?, expires=? WHERE peer=?",
                       (cert, now+7*DAY, peer))
            return cert

    def _retire(self, db, peer):
        row = db.execute("SELECT role FROM members WHERE peer=? AND revoked=0", (key(peer),)).fetchone()
        require(row is not None)
        db.execute("UPDATE members SET revoked=1 WHERE peer=?", (peer,))
        self._publish(db)
        return row[0]

    def revoke(self, peer):
        with self._transaction() as db:
            self._retire(db, peer)

    def rotate(self, old, peer, transport):
        with self._transaction() as db:
            role = self._retire(db, old)
            return self._join(db, peer, transport, role)
