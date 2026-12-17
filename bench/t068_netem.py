"""T-068 : lien TCP soumis à netem, à lancer en root sous Linux ou WSL2 (bibliothèque standard seule).

Windows A --> port A | espace racine ==veth+netem== espace e3 | port B <-- Windows B
Le flux passe par une vraie connexion TCP entre deux espaces réseau : délais, débit et pertes sont
appliqués par le noyau dans les deux sens. Les ports n'écoutent que sur la boucle locale, commune à
Windows et à WSL2. Une commande JSON par ligne sur l'entrée standard.
La fermeture de l'entrée supprime l'espace réseau et l'interface.
"""
import fcntl
import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time

NS, DEV, PEER, ROOT_IP = "p2pinfer-e3", "e3root", "e3peer", "10.213.68.1"
NS_IP = "10.213.68.2"


def sh(*args, ns=False, check=True):
    cmd = (["ip", "netns", "exec", NS] if ns else []) + list(args)
    return subprocess.run(cmd, check=check, capture_output=True, text=True).stdout


def teardown():
    sh("ip", "link", "del", DEV, check=False)
    sh("ip", "netns", "del", NS, check=False)


def setup():
    teardown()
    sh("ip", "netns", "add", NS)
    sh("ip", "link", "add", DEV, "type", "veth", "peer", "name", PEER, "netns", NS)
    # Un segment par paquet : sinon netem retarde et perd des super-paquets de 64 Kio.
    for dev, ip, ns in ((DEV, ROOT_IP, False), (PEER, NS_IP, True)):
        sh("ip", "link", "set", dev, "gso_max_segs", "1", ns=ns)
        sh("ip", "addr", "add", ip + "/30", "dev", dev, ns=ns)
        sh("ip", "link", "set", dev, "up", ns=ns)


def shape(case):
    """``case`` vide : lien veth nu."""
    for dev, ns in ((DEV, False), (PEER, True)):
        sh("tc", "qdisc", "del", "dev", dev, "root", ns=ns, check=False)
        if case:
            sh("tc", "qdisc", "add", "dev", dev, "root", "netem", "limit", "100000",
               "delay", f"{case['rtt_ms'] * 500:.0f}us", "loss", f"{case['loss_percent']}%",
               "rate", f"{case['mbit']}mbit", ns=ns)


def counters():
    """Paquets émis et perdus par netem, sommés sur les deux sens."""
    text = sh("tc", "-s", "qdisc", "show", "dev", DEV) + sh("tc", "-s", "qdisc", "show", "dev", PEER, ns=True)
    found = re.findall(r"qdisc netem.*?Sent \d+ bytes (\d+) pkt \(dropped (\d+)", text, re.S)
    return {"packets": sum(int(a) for a, _ in found), "dropped": sum(int(b) for _, b in found)}


def nodelay(sock):
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


class Lab:
    def __init__(self):
        self.ns_fd = os.open(f"/run/netns/{NS}", os.O_RDONLY)
        self.home_fd = os.open("/proc/thread-self/ns/net", os.O_RDONLY)
        self.inner = socket.create_server((ROOT_IP, 0))
        self.lock = threading.Lock()
        self.rear = queue.Queue()

    def link(self):
        """Paire connectée : (extrémité racine, extrémité dans l'espace e3)."""
        with self.lock:
            os.setns(self.ns_fd, os.CLONE_NEWNET)  # propre au fil ; le socket garde son espace
            try:
                far = socket.socket()
            finally:
                os.setns(self.home_fd, os.CLONE_NEWNET)
            far.connect((ROOT_IP, self.inner.getsockname()[1]))
            near, _ = self.inner.accept()
        return nodelay(near), nodelay(far)

    def probe(self, bulk):
        near, far = self.link()
        with near, far:
            rtts = []
            for _ in range(20):
                start = time.perf_counter()
                near.sendall(b"x")
                far.recv(1)
                far.sendall(b"x")
                near.recv(1)
                rtts.append(1000 * (time.perf_counter() - start))
            out = {"rtt_ms_median": sorted(rtts)[10]}
            if bulk:
                size = 2 << 20
                sender = threading.Thread(target=near.sendall, args=(bytes(size),))
                sender.start()
                got = 0
                while got < size // 2:  # la seconde moitié évite le démarrage lent
                    got += len(far.recv(65536))
                start, half = time.perf_counter(), got
                while got < size:
                    got += len(far.recv(65536))
                out["mbit_measured"] = 8e-6 * (got - half) / (time.perf_counter() - start)
                sender.join()
            return out


def copy(src, dst):
    try:
        while data := src.recv(65536):
            dst.sendall(data)
    except OSError:
        pass
    for sock in (src, dst):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def serve(lab, front):
    while True:
        a = nodelay(front.accept()[0])
        b = lab.rear.get()
        near, far = lab.link()
        for src, dst in ((a, near), (near, a), (b, far), (far, b)):
            threading.Thread(target=copy, args=(src, dst), daemon=True).start()


def collect(lab, back):
    while True:
        lab.rear.put(nodelay(back.accept()[0]))


def main():
    def reply(obj):
        print(json.dumps(obj), flush=True)

    lock = open("/run/p2pinfer-e3.lock", "w")  # tenu jusqu'à la fin du processus
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:  # ne rien supprimer : l'interface appartient au banc en cours
        reply({"event": "error", "message": "un autre banc E3 utilise déjà l'espace réseau"})
        return
    try:
        setup()
        lab = Lab()
        front, back = (socket.create_server(("127.0.0.1", 0)) for _ in range(2))
        for target, sock in ((serve, front), (collect, back)):
            threading.Thread(target=target, args=(lab, sock), daemon=True).start()
        reply({"event": "ready", "front": front.getsockname()[1], "back": back.getsockname()[1],
               "kernel": os.uname().release,
               "congestion": open("/proc/sys/net/ipv4/tcp_congestion_control").read().strip()})
        for line in sys.stdin:
            cmd = json.loads(line)
            if cmd["op"] == "shape":
                shape(cmd["case"])
                reply({"event": "shaped", **lab.probe(bool(cmd["case"]) and not cmd["case"]["loss_percent"])})
            elif cmd["op"] == "counters":
                reply({"event": "counters", **counters()})
            else:
                raise ValueError("commande inconnue")
    except Exception as exc:  # les fils encore actifs imposent os._exit : rien d'autre ne l'afficherait
        detail = getattr(exc, "stderr", "") or str(exc)
        reply({"event": "error", "message": f"{type(exc).__name__}: {detail}"[:500]})
    finally:
        teardown()
        os._exit(0)


if __name__ == "__main__":
    main()
