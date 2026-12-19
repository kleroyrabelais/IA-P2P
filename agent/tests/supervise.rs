//! Tests du binaire `p2pinfer-agent supervise`, avec le faux worker de `examples/faux_worker.rs`.
//! Sous Linux, ils exigent un cgroup délégué (voir README).

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

/// Large : au premier lancement d'un exécutable neuf, un antivirus peut bloquer `CreateProcess` des secondes.
const PATIENCE: Duration = Duration::from_secs(60);
/// Un seul agent par hôte Windows : les tests de ce fichier passent l'un après l'autre.
static TOUR: Mutex<()> = Mutex::new(());

/// `target/<...>/debug/<nom>`, cherché à partir du test : `CARGO_BIN_EXE_*` donnerait un chemin Windows au
/// binaire Linux compilé sous Windows et lancé par WSL.
fn binaire(nom: &str) -> PathBuf {
    let nom = format!("{nom}{}", std::env::consts::EXE_SUFFIX);
    let test = std::env::current_exe().unwrap();
    let trouve = test.ancestors().map(|d| d.join(&nom)).find(|p| p.is_file());
    trouve.unwrap_or_else(|| panic!("{nom} non compilé"))
}

struct Agent {
    enfant: Child,
    entree: Option<ChildStdin>,
    lignes: Receiver<Value>,
    tour: Option<MutexGuard<'static, ()>>,
}

impl Agent {
    fn brut() -> Agent {
        let mut enfant = Command::new(binaire("p2pinfer-agent")).arg("supervise")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let (tx, lignes) = channel();
        let sortie = enfant.stdout.take().unwrap();
        thread::spawn(move || {
            for ligne in BufReader::new(sortie).lines().map_while(Result::ok) {
                let _ = tx.send(serde_json::from_str(&ligne).unwrap());
            }
        });
        Agent { entree: enfant.stdin.take(), enfant, lignes, tour: None }
    }

    /// Attend aussi la fin d'un agent lancé par une autre suite de tests en parallèle.
    fn new() -> Agent {
        let tour = TOUR.lock().unwrap_or_else(PoisonError::into_inner);
        let limite = Instant::now() + Duration::from_secs(120);
        loop {
            let mut a = Agent::brut();
            let v = a.lire();
            if v["event"] == "supervising" {
                a.tour = Some(tour);
                return a;
            }
            assert!(v["code"] == "E_INVALID_STATE" && Instant::now() < limite, "{v}");
            thread::sleep(Duration::from_millis(50));
        }
    }

    fn lire(&self) -> Value {
        self.lignes.recv_timeout(PATIENCE).expect("réponse de l'agent")
    }

    fn texte(&mut self, ligne: &str) {
        writeln!(self.entree.as_mut().unwrap(), "{ligne}").unwrap();
    }

    fn demander(&mut self, v: Value) -> Value {
        self.texte(&v.to_string());
        self.lire()
    }

    fn start(&mut self, id: &str, mode: &str, temoin: Option<&TcpListener>, quota: Value) -> Value {
        self.demander(start(id, mode, temoin, quota))
    }

    /// Ferme l'entrée standard, attend la fin et renvoie les derniers événements.
    fn finir(mut self) -> Vec<Value> {
        drop(self.entree.take());
        let restes: Vec<Value> = std::iter::from_fn(|| self.lignes.recv_timeout(PATIENCE).ok()).collect();
        assert!(self.enfant.wait().unwrap().success(), "{restes:?}");
        restes
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        let _ = self.enfant.kill();
        let _ = self.enfant.wait();
    }
}

fn start(id: &str, mode: &str, temoin: Option<&TcpListener>, quota: Value) -> Value {
    let mut args = vec!["--mode".to_string(), mode.into()];
    if let Some(t) = temoin {
        args.extend(["--temoin".into(), t.local_addr().unwrap().to_string()]);
    }
    let python = binaire("examples/faux_worker");
    json!({"cmd": "start", "id": id, "python": python, "args": args, "quota": quota})
}

fn ecoute() -> TcpListener {
    TcpListener::bind("127.0.0.1:0").unwrap()
}

/// Vrai si l'autre bout (worker ou descendant) est mort dans le délai.
fn coupe(mut s: TcpStream) -> bool {
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    match s.read(&mut [0; 8]) {
        Ok(n) => n == 0,
        Err(e) => e.kind() == ErrorKind::ConnectionReset,
    }
}

fn code(v: &Value) -> &str {
    v["code"].as_str().unwrap_or_else(|| panic!("refus attendu : {v}"))
}

#[cfg(windows)]
fn masque(v: &Value) -> u64 {
    let m = v["affinity_mask"].as_str().unwrap_or_else(|| panic!("masque attendu : {v}"));
    u64::from_str_radix(&m[2..], 16).unwrap()
}

#[test]
fn refus_explicites_avant_tout_lancement() {
    let mut a = Agent::new();
    a.texte("{");
    assert_eq!(code(&a.lire()), "E_MALFORMED");
    a.texte(&format!(r#"{{"cmd":"{}"}}"#, "x".repeat(200_000)));
    assert_eq!(code(&a.lire()), "E_LIMIT");
    let bon = start("w", "normal", None, json!({}));
    let avec = |retouche: &dyn Fn(&mut Value)| { let mut v = bon.clone(); retouche(&mut v); v };
    for (attendu, v) in [
        ("E_MALFORMED", json!([])),
        ("E_MALFORMED", json!({"cmd": "autre"})),
        ("E_MALFORMED", json!({"cmd": "stats", "id": "w", "champ": 1})),
        ("E_INVALID_STATE", json!({"cmd": "stats", "id": "w"})),
        ("E_INVALID_STATE", json!({"cmd": "stop", "id": "w"})),
        ("E_LIMIT", json!({"cmd": "stop", "id": "w", "timeout_s": 1e9})),
        ("E_MALFORMED", avec(&|v| v["id"] = "a/b".into())),
        ("E_MALFORMED", avec(&|v| v["python"] = "python".into())),
        ("E_MALFORMED", avec(&|v| v["shell"] = true.into())),
        ("E_MALFORMED", avec(&|v| v["args"] = json!(["--no-stdin"]))),
        ("E_MALFORMED", avec(&|v| v["args"] = json!(["--vram-bytes=5"]))),
        ("E_MALFORMED", avec(&|v| v["quota"] = json!({"cpu_percent": true}))),
        ("E_LIMIT", avec(&|v| v["quota"] = json!({"cpu_percent": 0}))),
        ("E_LIMIT", avec(&|v| v["quota"] = json!({"ram_bytes": 1 << 20}))),
        ("E_UNSUPPORTED", avec(&|v| v["quota"] = json!({"vram_bytes": 1u64 << 30}))),
    ] {
        let r = a.demander(v.clone());
        assert_eq!(code(&r), attendu, "{v} -> {r}");
    }
    // Une clé répétée ne doit pas effacer un plafond.
    let repete = bon.to_string().replace(r#""quota":{}"#, r#""quota":{"cpu_percent":25},"quota":{}"#);
    for ligne in [repete.as_str(), r#"{"cmd":"stats","id":"autre","id":"w"}"#] {
        a.texte(ligne);
        assert_eq!(a.lire()["message"], "clé répétée", "{ligne}");
    }
    assert_eq!(a.finir(), [json!({"event": "shutdown", "remaining": 0})]);
}

#[test]
fn deux_workers_confines_puis_arretes() {
    let mut a = Agent::new();
    let quota = json!({"cpu_percent": 25, "ram_bytes": 256 << 20});
    let un = a.start("un", "normal", None, quota.clone());
    let deux = a.start("deux", "normal", None, quota.clone());
    assert!(un["event"] == "started" && un["partition"] == json!([0, 4]) && un.get("prive").is_none(), "{un}");
    assert_eq!(code(&a.start("un", "normal", None, json!({}))), "E_INVALID_STATE");
    #[cfg(windows)]
    {
        assert_eq!(masque(&un) & masque(&deux), 0);
        assert_eq!(code(&a.start("trois", "normal", None, json!({"cpu_percent": 75}))), "E_NO_CAPACITY");
        assert_eq!(code(&a.start("trois", "normal", None, json!({}))), "E_NO_CAPACITY"); // sans plafond
    }
    assert!(deux["mechanisms"]["cpu"].is_string() && deux["mechanisms"]["ram"].is_string(), "{deux}");
    let s = a.demander(json!({"cmd": "stats", "id": "un"}));
    assert!(s["running"] == true && s["active_processes"].as_u64() >= Some(1), "{s}");

    let r = a.demander(json!({"cmd": "stop", "id": "un"}));
    assert!(r["event"] == "stopped" && r["complete"] == true && r["kv_reserved_bytes"] == 0, "{r}");
    let noms: Vec<&str> = r["steps"].as_array().unwrap().iter().map(|e| e["step"].as_str().unwrap()).collect();
    assert_eq!(noms, ["close_admissions", "cancel_compute", "release_allocations", "destroy_gpu_context"]);
    assert!(TcpStream::connect(("127.0.0.1", un["port"].as_u64().unwrap() as u16)).is_err());
    // Identifiant et processeurs réutilisables dès la réponse.
    let encore = a.start("un", "normal", None, quota);
    assert_eq!(encore["affinity_mask"], un["affinity_mask"]);

    let fin = a.demander(json!({"cmd": "shutdown"}));
    let suite = [fin, a.lire(), a.lire()];
    assert!(suite[..2].iter().all(|v| v["event"] == "stopped" && v["complete"] == true), "{suite:?}");
    assert_eq!(suite[2], json!({"event": "shutdown", "remaining": 0}));
}

#[test]
fn un_worker_fige_ne_retarde_pas_les_autres() {
    let mut a = Agent::new();
    let t = ecoute();
    assert_eq!(a.start("fige", "fige", Some(&t), json!({}))["event"], "started");
    let temoins = [t.accept().unwrap().0, t.accept().unwrap().0]; // le worker et son descendant
    assert_eq!(a.start("sain", "normal", None, json!({}))["event"], "started");
    let debut = Instant::now();
    a.texte(r#"{"cmd":"stop","id":"fige","timeout_s":60}"#);
    let s = a.demander(json!({"cmd": "stats", "id": "fige"})); // répond pendant le drainage
    assert_eq!((&s["event"], &s["active_processes"]), (&json!("stats"), &json!(2)));
    let r = a.demander(json!({"cmd": "shutdown", "timeout_s": 1}));
    assert!(r["id"] == "sain" && r["complete"] == true, "{r}"); // avant la fin du délai du worker figé
    let r = a.lire(); // l'arrêt général a raccourci les 60 s demandées
    assert!(r["id"] == "fige" && r["complete"] == false && r["released"] == true, "{r}");
    assert_eq!(r["steps"][0]["error"], "E_INTERNAL:no_drain_report");
    assert_eq!(r["steps"][3]["ok"], true);
    assert!(debut.elapsed() < Duration::from_secs(15), "{:?}", debut.elapsed());
    assert_eq!(a.lire()["remaining"], 0);
    assert!(temoins.into_iter().all(coupe));
}

#[test]
fn mort_ou_fin_d_entree_de_l_agent_sans_orphelin() {
    for tuer in [true, false] {
        let mut a = Agent::new();
        let t = ecoute();
        let pid = a.start("fige", "fige", Some(&t), json!({"cpu_percent": 50}))["pid"].as_u64().unwrap();
        let temoins = [t.accept().unwrap().0, t.accept().unwrap().0];
        if tuer {
            a.enfant.kill().unwrap();
        } else {
            let fin = a.finir(); // drainage tenté 5 s puis destruction
            assert!(fin[0]["released"] == true && fin[1]["remaining"] == 0, "{fin:?}");
        }
        assert!(temoins.into_iter().all(coupe), "orphelin, pid {pid}");
    }
}

#[test]
fn depassement_ram_contenu_dans_le_worker() {
    let mut a = Agent::new();
    let t = ecoute();
    assert_eq!(a.start("sain", "normal", None, json!({"cpu_percent": 10}))["event"], "started");
    let plafond = 128u64 << 20;
    let r = a.start("glouton", "glouton", Some(&t), json!({"cpu_percent": 10, "ram_bytes": plafond}));
    assert_eq!(r["event"], "started", "{r}");
    let mut temoin = t.accept().unwrap().0;
    temoin.set_read_timeout(Some(PATIENCE)).unwrap();
    let refuse = matches!(temoin.read(&mut [0; 1]), Ok(1)); // « R » : allocation refusée ; sinon worker tué
    let s = a.demander(json!({"cmd": "stats", "id": "glouton"}));
    let pic = s["peak_memory_bytes"].as_u64();
    if cfg!(windows) {
        assert!(refuse && s["running"] == true && pic <= Some(plafond * 105 / 100), "{s}");
    } else {
        assert!(!refuse && s["oom_kills"].as_u64() >= Some(1) && pic <= Some(plafond), "{s}");
    }
    assert_eq!(a.demander(json!({"cmd": "stats", "id": "sain"}))["running"], true);
    let r = a.demander(json!({"cmd": "stop", "id": "glouton"}));
    assert!(r["released"] == true && r["complete"] == cfg!(windows), "{r}"); // un worker tué ne draine pas
    a.finir();
}

#[test]
fn demarrages_rates_ou_interrompus() {
    let mut a = Agent::new();
    let tout = json!({"cpu_percent": 100}); // refusé tant que le précédent occupe un processeur
    assert_eq!(code(&a.start("a", "refus", None, tout.clone())), "E_LIMIT"); // code du worker relayé
    assert_eq!(code(&a.start("a", "hote_public", None, tout.clone())), "E_INTERNAL");
    let mut v = start("a", "jamais_pret", None, tout.clone());
    v["ready_timeout_s"] = json!(0.3);
    assert_eq!(code(&a.demander(v)), "E_INTERNAL");
    a.texte(&start("a", "jamais_pret", None, tout.clone()).to_string());
    thread::sleep(Duration::from_millis(100));
    let r = a.demander(json!({"cmd": "stop", "id": "a"})); // n'attend pas les 60 s du démarrage
    assert_eq!(code(&r), "E_CANCELLED");
    assert_eq!(a.lire()["released"], true);
    assert_eq!(a.start("a", "bavard", None, tout)["event"], "started");
    thread::sleep(Duration::from_millis(500));
    assert_eq!(a.demander(json!({"cmd": "stop", "id": "a"}))["released"], true);
    a.finir();
}

#[test]
fn lancement_refuse_sans_commande_muette() {
    let faux = std::env::temp_dir().join(format!("p2pinfer-invalide-{}.exe", std::process::id()));
    std::fs::write(&faux, "pas un programme").unwrap();
    let mut a = Agent::new();
    let mut lignes = json!({"cmd": "start", "id": "a", "python": faux, "args": []}).to_string();
    lignes += &"\n{\"cmd\":\"stats\",\"id\":\"a\"}".repeat(20);
    lignes += "\n{\"cmd\":\"stop\",\"id\":\"a\"}";
    a.texte(&lignes); // en une écriture : des commandes arrivent pendant le lancement
    let mut codes: Vec<String> = (0..22).map(|_| code(&a.lire()).to_string()).collect();
    codes.sort();
    assert_eq!(codes[0], "E_INTERNAL");
    assert!(codes[1..].iter().all(|c| c == "E_INVALID_STATE"), "{codes:?}");
    a.finir();
    std::fs::remove_file(&faux).unwrap();
}

/// Le worker crée des sous-cgroups ou quitte le sien : l'arrêt et le gardien l'atteignent quand même.
#[cfg(target_os = "linux")]
mod cgroup {
    use super::*;

    fn start_avec(a: &mut Agent, id: &str, mode: &str, temoin: Option<&TcpListener>, action: &str) {
        let mut v = start(id, mode, temoin, json!({}));
        v["args"].as_array_mut().unwrap().extend(["--cgroup".into(), action.into()]);
        let r = a.demander(v);
        assert_eq!(r["event"], "started", "{r}");
    }

    /// Cgroups de workers laissés par l'agent `pid`. L'agent a déplacé ce test dans le cgroup superviseur.
    fn restes(pid: u32) -> Vec<String> {
        let texte = std::fs::read_to_string("/proc/self/cgroup").unwrap();
        let courant = PathBuf::from("/sys/fs/cgroup").join(texte.trim().strip_prefix("0::/").unwrap());
        assert!(courant.ends_with("p2pinfer-supervisor"), "{courant:?}");
        let prefixe = format!("p2pinfer-worker-{pid}-");
        std::fs::read_dir(courant.parent().unwrap()).unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap()).filter(|n| n.starts_with(&prefixe)).collect()
    }

    #[test]
    fn arret_avec_des_sous_cgroups() {
        let mut a = Agent::new();
        start_avec(&mut a, "a", "normal", None, "sous");
        let r = a.demander(json!({"cmd": "stop", "id": "a"}));
        assert!(r["released"] == true && r["complete"] == true, "{r}");
        assert_eq!(restes(a.enfant.id()), [""; 0]);
        a.finir();
    }

    #[test]
    fn arret_d_un_worker_sorti_de_son_cgroup() {
        let mut a = Agent::new();
        let t = ecoute();
        start_avec(&mut a, "a", "fige_seul", Some(&t), "evade");
        let temoin = t.accept().unwrap().0;
        let r = a.demander(json!({"cmd": "stop", "id": "a", "timeout_s": 0.1}));
        assert!(r["released"] == true, "{r}");
        assert!(coupe(temoin));
        a.finir();
    }

    #[test]
    fn gardien_atteint_tous_les_workers() {
        let mut a = Agent::new();
        let t = ecoute();
        let mut temoins = Vec::new();
        for i in 0..6 {
            if i % 2 == 0 {
                start_avec(&mut a, &format!("w{i}"), "fige_seul", Some(&t), "sous");
            } else {
                assert_eq!(a.start(&format!("w{i}"), "fige_seul", Some(&t), json!({}))["event"], "started");
            }
            temoins.push(t.accept().unwrap().0);
        }
        let pid = a.enfant.id();
        assert_eq!(restes(pid).len(), 6);
        a.enfant.kill().unwrap();
        assert!(temoins.into_iter().all(coupe));
        let limite = Instant::now() + Duration::from_secs(5);
        while !restes(pid).is_empty() {
            assert!(Instant::now() < limite, "{:?}", restes(pid));
            thread::sleep(Duration::from_millis(10));
        }
    }
}

#[cfg(windows)]
#[test]
fn second_agent_refuse() {
    let a = Agent::new();
    let mut b = Agent::brut();
    assert_eq!(code(&b.lire()), "E_INVALID_STATE");
    assert_eq!(b.enfant.wait().unwrap().code(), Some(2));
    a.finir();
}

#[test]
fn mode_inconnu_refuse() {
    let s = Command::new(binaire("p2pinfer-agent")).arg("autre").output().unwrap();
    assert_eq!(s.status.code(), Some(2));
    assert_eq!(code(&serde_json::from_slice(&s.stdout).unwrap()), "E_MALFORMED");
}
