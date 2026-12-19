//! Faux worker des tests de l'agent : parle le protocole de `python -m p2pinfer.worker` (ready, drain,
//! drained), sans modèle. Usage : `faux_worker -m p2pinfer.worker --mode <mode> [--temoin <adresse>]
//! [--cgroup sous|evade]` (Linux : crée un sous-cgroup, ou quitte le cgroup du worker).
//!
//! Le témoin est une connexion TCP tenue par le worker et par son descendant : sa coupure prouve au test
//! que le processus est mort.

use std::io::{stdin, BufRead, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::thread::sleep;
use std::time::Duration;

fn dire(ligne: &str) {
    println!("{ligne}");
    std::io::stdout().flush().unwrap();
}

/// Ne rend pas la main et ignore la fin de l'entrée standard. Borné : un test en échec ne laisse rien derrière lui.
fn figer() -> ! {
    sleep(Duration::from_secs(300));
    std::process::exit(1);
}

fn jouer_du_cgroup(action: &str) {
    let texte = std::fs::read_to_string("/proc/self/cgroup").unwrap();
    let courant = std::path::Path::new("/sys/fs/cgroup").join(texte.trim().strip_prefix("0::/").unwrap());
    match action {
        "sous" => std::fs::create_dir_all(courant.join("enfant/petit-enfant")).unwrap(),
        "evade" => std::fs::write(courant.with_file_name("p2pinfer-supervisor").join("cgroup.procs"), "0").unwrap(),
        _ => panic!("action inconnue"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let option = |nom: &str| args.iter().position(|a| a == nom).map(|i| args[i + 1].clone());
    let mode = option("--mode").unwrap_or_default();
    let mut temoin = option("--temoin").map(|a| TcpStream::connect(a).unwrap());
    if let Some(action) = option("--cgroup") {
        jouer_du_cgroup(&action);
    }
    match mode.as_str() {
        "descendant" | "jamais_pret" => figer(),
        "refus" => return dire(r#"{"event":"error","code":"E_LIMIT","message":"partition hors bornes"}"#),
        "hote_public" => dire(r#"{"event":"ready","host":"8.8.8.8","port":80,"partition":[0,1]}"#),
        _ => {}
    }
    let descendant = (mode == "fige").then(|| {
        Command::new(std::env::current_exe().unwrap())
            .args(["--mode", "descendant", "--temoin", &option("--temoin").unwrap()])
            .stdin(Stdio::null()).stdout(Stdio::null()).spawn().unwrap()
    });
    let ecoute = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = ecoute.local_addr().unwrap().port();
    dire(&format!(r#"{{"event":"ready","host":"127.0.0.1","port":{port},"partition":[0,4],"prive":"x"}}"#));
    if let Some(mut d) = descendant {
        d.wait().unwrap(); // figé : ne lit plus son entrée, ne voit pas la fin de l'agent
    }
    match mode.as_str() {
        "glouton" => {
            let mut blocs: Vec<Vec<u8>> = Vec::new();
            loop {
                let mut bloc = Vec::new();
                if bloc.try_reserve_exact(16 << 20).is_err() {
                    temoin.as_mut().unwrap().write_all(b"R").unwrap(); // allocation refusée, worker vivant
                    break;
                }
                bloc.resize(16 << 20, 1);
                blocs.push(bloc);
            }
        }
        "fige_seul" => figer(),
        "bavard" => (0..20_000).for_each(|_| dire("bruit")),
        _ => {}
    }
    for ligne in stdin().lock().lines() {
        if ligne.unwrap() == "drain" {
            let e = |n| format!(r#"{{"step":"{n}","ok":true,"duration_ms":0.1,"error":null}}"#);
            let etapes = ["close_admissions", "cancel_compute", "release_allocations"].map(e).join(",");
            dire(&format!(r#"{{"event":"drained","complete":true,"steps":[{etapes}],"sessions":0,"kv_reserved_bytes":0}}"#));
        }
    }
}
