//! Mode `supervise` : commandes JSON, une par ligne, sur l'entrée standard ; réponses de même forme
//! sur la sortie standard (schéma dans `agent/README.md`).
//!
//! Chaque worker a son fil : un worker figé ne retarde ni les commandes ni l'arrêt des autres. La fin
//! de l'entrée standard arrête tout. Les lignes du client et des workers sont bornées et validées.

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::IpAddr;
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

#[cfg(target_os = "linux")]
use crate::cgroup::{Conteneur, Moteur};
#[cfg(windows)]
use crate::job::{Conteneur, Moteur};
use crate::quota::{
    refus, Erreur, Quota, Res, E_BACKPRESSURE, E_CANCELLED, E_INTERNAL, E_INVALID_STATE, E_LIMIT, E_MALFORMED,
    E_NO_CAPACITY, E_UNSUPPORTED, RAM_HOTE_M1,
};
use crate::stop::{arret_local, ms, Drainage, Rapport};

const MAX_LIGNE: usize = 64 * 1024;
const MAX_WORKERS: usize = 64;
/// Lignes d'un worker en attente de lecture ; au-delà elles sont jetées (un worker bavard ne remplit
/// pas la mémoire de l'agent).
const MAX_LIGNES_EN_ATTENTE: usize = 16;
/// Commandes lues d'avance. Au-delà, et passé `PATIENCE_CLIENT`, les suivantes sont refusées.
const MAX_COMMANDES_EN_ATTENTE: usize = 64;
const PATIENCE_CLIENT: Duration = Duration::from_secs(2);
const DELAI_PRET_S: f64 = 60.0;
const DELAI_DRAINAGE_S: f64 = 30.0;
/// Client disparu : le drainage est tenté, mais brièvement.
const DELAI_DRAINAGE_FIN_S: f64 = 5.0;
const DELAI_DESTRUCTION: Duration = Duration::from_secs(10);
const MARGE_GARDE_FOU: Duration = Duration::from_secs(5);
/// Codes qu'un worker peut rendre au démarrage : tous ceux de `p2pinfer.errors.ErrorCode`.
const CODES_WORKER: [&str; 13] = [
    E_BACKPRESSURE, E_CANCELLED, E_INTERNAL, E_INVALID_STATE, E_LIMIT, E_MALFORMED, E_NO_CAPACITY, E_UNSUPPORTED,
    "E_MANIFEST_MISMATCH", "E_NUMERIC_CLASS", "E_PEER_LOST", "E_UNTRUSTED", "E_VERSION",
];

/// Mesures d'un conteneur. `None` : non mesuré par ce mécanisme.
pub struct Mesures {
    pub cpu_s: f64,
    pub pic_memoire: Option<u64>,
    pub processus: u32,
    pub oom: Option<u64>,
    pub bridages: Option<u64>,
}

/// Ce que reçoit le fil d'un worker.
enum Msg {
    Ligne(Vec<u8>),
    Fin,
    Mesures,
    Arret(Arret),
}

#[derive(Clone, Copy)]
struct Arret {
    delai: Duration,
    /// L'agent se termine : pas de nouvelle tentative si l'étape 4 échoue.
    dernier: bool,
}

struct Agent {
    moteur: Arc<Moteur>,
    workers: Mutex<HashMap<String, Sender<Msg>>>,
    origine: Instant,
}

impl Agent {
    fn emettre(&self, mut evenement: Value, champs: Value) {
        if let (Value::Object(e), Value::Object(c)) = (&mut evenement, champs) {
            e.extend(c);
        }
        let mut sortie = io::stdout().lock();
        // Client parti : la fin de l'entrée standard arrêtera l'agent.
        let _ = writeln!(sortie, "{evenement}").and_then(|_| sortie.flush());
    }

    fn erreur(&self, id: Option<&str>, e: &Erreur) {
        self.emettre(json!({"event": "error", "id": id, "code": e.code, "message": e.message}), Value::Null);
    }

    fn envoyer(&self, id: &str, msg: Msg) -> Res<()> {
        // L'envoi se fait sous le verrou de la table : un worker absent de la table ne reçoit plus rien.
        let workers = self.workers.lock().unwrap();
        let tx = workers.get(id).ok_or_else(|| refus(E_INVALID_STATE, "worker inconnu"))?;
        tx.send(msg).map_err(|_| refus(E_INTERNAL, "fil du worker arrêté"))
    }
}

/// Commande `start` validée.
struct Demande {
    id: String,
    python: String,
    args: Vec<String>,
    pythonpath: Option<String>,
    quota: Quota,
    delai_pret: Duration,
}

fn champs<'a>(v: &'a Value, admis: &[&str]) -> Res<&'a Map<String, Value>> {
    let objet = v.as_object().ok_or_else(|| refus(E_MALFORMED, "objet JSON attendu"))?;
    match objet.keys().find(|k| !admis.contains(&k.as_str())) {
        Some(_) => Err(refus(E_MALFORMED, "champ inconnu")),
        None => Ok(objet),
    }
}

fn texte(v: &Value, nom: &str) -> Res<String> {
    match v.as_str() {
        Some(s) if !s.is_empty() && s.len() <= 4096 && !s.contains('\0') => Ok(s.to_string()),
        _ => Err(refus(E_MALFORMED, format!("{nom} : texte de 1 à 4096 octets attendu"))),
    }
}

fn identifiant(v: &Value) -> Res<String> {
    match v["id"].as_str() {
        Some(s) if (1..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)) => {
            Ok(s.to_string())
        }
        _ => Err(refus(E_MALFORMED, "id : 1 à 64 caractères parmi A-Z a-z 0-9 . _ -")),
    }
}

fn delai(v: &Value, defaut: f64, max: f64) -> Res<Duration> {
    let s = if v.is_null() { defaut } else { v.as_f64().ok_or_else(|| refus(E_MALFORMED, "délai en secondes attendu"))? };
    if !(0.0..=max).contains(&s) {
        return Err(refus(E_LIMIT, format!("délai hors de [0, {max}] s")));
    }
    Ok(Duration::from_secs_f64(s))
}

/// Vrai si argparse lirait `arg` comme `option`, abrégée ou non.
fn designe(arg: &str, option: &str) -> bool {
    let nom = arg.split('=').next().unwrap_or(arg);
    nom.len() > 2 && option.starts_with(nom)
}

impl Demande {
    fn lire(v: &Value) -> Res<Demande> {
        champs(v, &["cmd", "id", "python", "args", "pythonpath", "quota", "ready_timeout_s"])?;
        let python = texte(&v["python"], "python")?;
        let chemin = Path::new(&python);
        if !chemin.is_absolute() || !chemin.is_file() {
            return Err(refus(E_MALFORMED, "python : chemin absolu d'un interpréteur existant attendu"));
        }
        // Un .bat ou .cmd passerait par cmd.exe : jamais de shell.
        if cfg!(windows) && !chemin.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe")) {
            return Err(refus(E_MALFORMED, "python : fichier .exe attendu"));
        }
        let mut args = Vec::new();
        for a in v["args"].as_array().filter(|a| a.len() <= 64).ok_or_else(|| refus(E_MALFORMED, "args : 64 textes au plus"))? {
            let a = texte(a, "args")?;
            if designe(&a, "--no-stdin-watch") || designe(&a, "--vram-bytes") {
                return Err(refus(E_MALFORMED, "args : option réservée à l'agent"));
            }
            args.push(a);
        }
        let quota = if v["quota"].is_null() { Quota::default() } else { Quota::lire(&v["quota"])? };
        if let Some(vram) = quota.vram_bytes {
            if !args.iter().any(|a| a == "--qwen-m1" || a == "--qwen-partitions") {
                return Err(refus(E_UNSUPPORTED, "quota VRAM sans objet pour le worker CPU de développement"));
            }
            quota.verifier_ram_couvre_vram(cfg!(windows), RAM_HOTE_M1)?;
            args.extend(["--vram-bytes".into(), vram.to_string()]); // appliqué par l'arène du worker
        }
        Ok(Demande {
            id: identifiant(v)?,
            python,
            args,
            pythonpath: if v["pythonpath"].is_null() { None } else { Some(texte(&v["pythonpath"], "pythonpath")?) },
            quota,
            delai_pret: delai(&v["ready_timeout_s"], DELAI_PRET_S, 600.0)?,
        })
    }

    fn commande(&self) -> Res<Command> {
        let mut c = Command::new(&self.python);
        c.args(["-m", "p2pinfer.worker"]).args(&self.args).stdin(Stdio::piped()).stdout(Stdio::piped());
        if let Some(ajout) = &self.pythonpath {
            let herite = std::env::var_os("PYTHONPATH").unwrap_or_default();
            let chemins = std::env::split_paths(ajout).chain(std::env::split_paths(&herite).filter(|p| !p.as_os_str().is_empty()));
            c.env("PYTHONPATH", std::env::join_paths(chemins).map_err(|_| refus(E_MALFORMED, "pythonpath invalide"))?);
        }
        Ok(c)
    }
}

/// Lit une ligne bornée. `None` : fin du flux. `Some(Err(()))` : ligne trop longue, sautée en entier.
fn lire_ligne(flux: &mut impl BufRead) -> Option<Result<Vec<u8>, ()>> {
    let mut ligne = Vec::new();
    let lire = |flux: &mut dyn BufRead, tampon: &mut Vec<u8>| flux.take(MAX_LIGNE as u64).read_until(b'\n', tampon);
    if lire(flux, &mut ligne).unwrap_or(0) == 0 {
        return None;
    }
    if ligne.len() < MAX_LIGNE || ligne.ends_with(b"\n") {
        return Some(Ok(ligne));
    }
    while !ligne.ends_with(b"\n") {
        ligne.clear();
        if lire(flux, &mut ligne).unwrap_or(0) == 0 {
            break;
        }
    }
    Some(Err(()))
}

/// Ligne `ready` du worker, réduite aux champs attendus ; `Err` pour un refus ou une ligne illisible.
fn lire_pret(ligne: &[u8]) -> Res<Value> {
    let v: Value = serde_json::from_slice(ligne).map_err(|_| refus(E_INTERNAL, "ligne de démarrage illisible"))?;
    if v["event"] == "error" {
        let code = CODES_WORKER.into_iter().find(|c| v["code"] == *c).unwrap_or(E_INTERNAL);
        let message: String = v["message"].as_str().unwrap_or("").chars().filter(|c| !c.is_control()).take(200).collect();
        return Err(refus(code, format!("worker refusé : {message}")));
    }
    let hote = v["host"].as_str().and_then(|h| h.parse::<IpAddr>().ok()).filter(IpAddr::is_loopback);
    let port = v["port"].as_u64().filter(|p| (1..=65_535).contains(p));
    let (true, Some(hote), Some(port)) = (v["event"] == "ready", hote, port) else {
        return Err(refus(E_INTERNAL, "ligne de démarrage invalide"));
    };
    let bornes: Vec<u64> = v["partition"].as_array().into_iter().flatten().filter_map(Value::as_u64).take(3).collect();
    // Rapport de l'arène VRAM : nombres, booléens et mots courts seulement.
    let mut vram = v["vram"].as_object().cloned();
    if let Some(o) = &mut vram {
        o.retain(|k, x| k.len() <= 64 && !x.is_array() && !x.is_object() && x.as_str().is_none_or(|s| s.len() <= 64));
    }
    Ok(json!({"host": hote.to_string(), "port": port, "partition": if bornes.len() == 2 { Some(bornes) } else { None }, "vram": vram}))
}

struct Worker<'a> {
    agent: &'a Agent,
    id: &'a str,
    enfant: Child,
    entree: Option<ChildStdin>,
    conteneur: Conteneur,
    rx: &'a Receiver<Msg>,
    en_attente: Arc<AtomicUsize>,
    /// Le worker a annoncé `ready`.
    pret: bool,
    /// Sa sortie est fermée : il ne répondra plus.
    muet: bool,
    dernier: bool,
}

/// Ce qui interrompt une attente du fil d'un worker.
enum Evenement {
    Ligne(Vec<u8>),
    Muet,
    Arret(Arret),
    Delai,
}

impl<'a> Worker<'a> {
    fn lancer(agent: &'a Agent, d: &'a Demande, tx: Sender<Msg>, rx: &'a Receiver<Msg>) -> Res<Worker<'a>> {
        let mut commande = d.commande()?;
        let mut conteneur = agent.moteur.confiner(&d.quota)?;
        let mut enfant = match conteneur.lancer(&mut commande) {
            Ok(enfant) => enfant,
            Err(e) => {
                conteneur.liberer()?; // le processus n'existe pas ou vient d'être attendu
                return Err(e);
            }
        };
        let sortie = enfant.stdout.take().expect("sortie redirigée");
        let en_attente = Arc::new(AtomicUsize::new(0));
        let compteur = en_attente.clone();
        thread::spawn(move || {
            let mut flux = BufReader::new(sortie);
            while let Some(ligne) = lire_ligne(&mut flux) {
                if compteur.load(Ordering::Relaxed) < MAX_LIGNES_EN_ATTENTE {
                    compteur.fetch_add(1, Ordering::Relaxed);
                    let _ = tx.send(Msg::Ligne(ligne.unwrap_or_default())); // trop longue : illisible
                }
            }
            let _ = tx.send(Msg::Fin);
        });
        let entree = enfant.stdin.take();
        Ok(Worker { agent, id: &d.id, enfant, entree, conteneur, rx, en_attente, pret: false, muet: false, dernier: false })
    }

    /// Attend le prochain événement utile ; répond aux demandes de mesures au passage.
    fn attendre(&mut self, echeance: Option<Instant>) -> Evenement {
        loop {
            let reste = echeance.map_or(Duration::MAX, |e| e.saturating_duration_since(Instant::now()));
            if reste.is_zero() {
                return Evenement::Delai;
            }
            match self.rx.recv_timeout(reste) {
                Ok(Msg::Mesures) => self.mesurer(),
                Ok(Msg::Ligne(l)) => {
                    self.en_attente.fetch_sub(1, Ordering::Relaxed);
                    return Evenement::Ligne(l);
                }
                Ok(Msg::Fin) => {
                    self.muet = true;
                    return Evenement::Muet;
                }
                Ok(Msg::Arret(a)) => {
                    self.dernier |= a.dernier;
                    return Evenement::Arret(a);
                }
                Err(RecvTimeoutError::Timeout) => return Evenement::Delai,
                Err(RecvTimeoutError::Disconnected) => return Evenement::Arret(Arret { delai: Duration::ZERO, dernier: true }),
            }
        }
    }

    fn mesurer(&mut self) {
        match self.conteneur.mesures() {
            Ok(m) => self.agent.emettre(
                json!({"event": "stats", "id": self.id, "t_s": self.agent.origine.elapsed().as_secs_f64()}),
                json!({"running": matches!(self.enfant.try_wait(), Ok(None)), "cpu_time_s": m.cpu_s,
                       "peak_memory_bytes": m.pic_memoire, "active_processes": m.processus,
                       "oom_kills": m.oom, "cpu_throttled": m.bridages}),
            ),
            Err(e) => self.agent.erreur(Some(self.id), &e),
        }
    }

    /// Attend `ready`. `Err((refus, arrêt demandé))` sinon.
    fn attendre_pret(&mut self, delai: Duration) -> Result<Value, (Erreur, Option<Arret>)> {
        match self.attendre(Some(Instant::now() + delai)) {
            Evenement::Ligne(l) => {
                let pret = lire_pret(&l).map_err(|e| (e, None))?;
                self.pret = true;
                Ok(pret)
            }
            Evenement::Muet => Err((refus(E_INTERNAL, "worker terminé avant d'être prêt"), None)),
            Evenement::Delai => Err((refus(E_INTERNAL, "worker non prêt dans le délai"), None)),
            Evenement::Arret(a) => Err((refus(E_CANCELLED, "démarrage interrompu par un arrêt"), Some(a))),
        }
    }

    /// Étapes 1 à 3. Un second arrêt reçu pendant l'attente ne peut que la raccourcir.
    fn drainer(&mut self, delai: Duration) -> Option<Drainage> {
        if !self.pret || self.muet {
            return None;
        }
        let mut echeance = Instant::now() + delai;
        let entree = self.entree.as_mut()?;
        entree.write_all(b"drain\n").and_then(|_| entree.flush()).ok()?;
        loop {
            match self.attendre(Some(echeance)) {
                Evenement::Ligne(l) => {
                    if let Some(d) = Drainage::lire(&l) {
                        return Some(d);
                    }
                }
                Evenement::Arret(a) => echeance = echeance.min(Instant::now() + a.delai),
                Evenement::Muet | Evenement::Delai => return None,
            }
        }
    }

    /// Étape 4 : tout le conteneur, constaté vide, puis rendu (processeurs ou cgroup).
    fn detruire(&mut self) -> Res<()> {
        // Le worker aussi, directement : sous Linux il a pu quitter son cgroup. Le constat ci-dessous décide.
        let _ = self.conteneur.tuer();
        let _ = self.enfant.kill();
        let echeance = Instant::now() + DELAI_DESTRUCTION;
        loop {
            let termine = matches!(self.enfant.try_wait(), Ok(Some(_)));
            if termine && self.conteneur.mesures().is_ok_and(|m| m.processus == 0) {
                return self.conteneur.liberer();
            }
            if Instant::now() >= echeance {
                return Err(refus(E_INTERNAL, "processus encore actifs après la destruction"));
            }
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn arreter(&mut self, delai: Duration) -> Rapport {
        let this = std::cell::RefCell::new(self); // les deux fermetures s'exécutent l'une après l'autre
        arret_local(|| this.borrow_mut().drainer(delai), || this.borrow_mut().detruire())
    }
}

/// Fil d'un worker : sa vie, puis une réponse à chaque commande arrivée trop tard, sauf l'arrêt général.
fn suivre(agent: &Agent, d: &Demande, tx: Sender<Msg>, rx: &Receiver<Msg>) {
    vivre(agent, d, tx, rx);
    for m in rx.try_iter() {
        if matches!(m, Msg::Mesures | Msg::Arret(Arret { dernier: false, .. })) {
            agent.erreur(Some(&d.id), &refus(E_INVALID_STATE, "worker arrêté"));
        }
    }
}

/// Vie d'un worker, du lancement à la destruction de son conteneur.
fn vivre(agent: &Agent, d: &Demande, tx: Sender<Msg>, rx: &Receiver<Msg>) {
    let oublier = || { agent.workers.lock().unwrap().remove(&d.id); };
    let debut = Instant::now();
    let mut w = match Worker::lancer(agent, d, tx, rx) {
        Ok(w) => w,
        Err(e) => {
            oublier();
            return agent.erreur(Some(&d.id), &e);
        }
    };
    let mut arret = None;
    match w.attendre_pret(d.delai_pret).and_then(|p| Ok((p, w.conteneur.description().map_err(|e| (e, None))?))) {
        Ok((pret, description)) => {
            let evenement = json!({"event": "started", "id": d.id, "pid": w.enfant.id(), "ready_ms": ms(debut.elapsed())});
            let mut champs = pret;
            champs.as_object_mut().expect("objet").extend(description.as_object().expect("objet").clone());
            agent.emettre(evenement, champs);
        }
        Err((e, None)) => match w.detruire() {
            Ok(()) => {
                oublier();
                return agent.erreur(Some(&d.id), &e);
            }
            // Conteneur non vidé : le worker reste dans la table, ses processeurs restent pris, `stop` réessaie.
            Err(f) => agent.erreur(Some(&d.id), &refus(e.code, format!("{} ; {}", e.message, f.message))),
        },
        Err((e, demande)) => {
            agent.erreur(Some(&d.id), &e);
            arret = demande;
        }
    }
    loop {
        let a = match arret.take() {
            Some(a) => a,
            None => match w.attendre(None) {
                Evenement::Arret(a) => a,
                _ => continue,
            },
        };
        let rapport = w.arreter(a.delai);
        if rapport.detruit() {
            oublier(); // avant l'émission : l'identifiant est réutilisable dès que le client lit la réponse
        }
        agent.emettre(json!({"event": "stopped", "id": d.id, "released": rapport.detruit()}), rapport.json());
        if rapport.detruit() || w.dernier {
            return;
        }
    }
}

enum Suite {
    Continuer,
    Terminer(Duration),
}

fn traiter(agent: &Arc<Agent>, fils: &mut Vec<thread::JoinHandle<()>>, v: &Value) -> Res<Suite> {
    match v["cmd"].as_str() {
        Some("start") => {
            let d = Demande::lire(v)?;
            let (tx, rx) = channel();
            let mut workers = agent.workers.lock().unwrap();
            if workers.contains_key(&d.id) {
                return Err(refus(E_INVALID_STATE, "identifiant déjà utilisé"));
            }
            if workers.len() >= MAX_WORKERS {
                return Err(refus(E_NO_CAPACITY, format!("{MAX_WORKERS} workers au plus")));
            }
            workers.insert(d.id.clone(), tx.clone());
            drop(workers);
            let agent = agent.clone();
            fils.retain(|f| !f.is_finished());
            fils.push(thread::spawn(move || suivre(&agent, &d, tx, &rx)));
        }
        Some("stats") => {
            champs(v, &["cmd", "id"])?;
            agent.envoyer(&identifiant(v)?, Msg::Mesures)?;
        }
        Some("stop") => {
            champs(v, &["cmd", "id", "timeout_s"])?;
            let delai = delai(&v["timeout_s"], DELAI_DRAINAGE_S, 120.0)?;
            agent.envoyer(&identifiant(v)?, Msg::Arret(Arret { delai, dernier: false }))?;
        }
        Some("shutdown") => {
            return Ok(Suite::Terminer(delai_arret_general(v)?));
        }
        _ => return Err(refus(E_MALFORMED, "commande inconnue")),
    }
    Ok(Suite::Continuer)
}

fn delai_arret_general(v: &Value) -> Res<Duration> {
    champs(v, &["cmd", "timeout_s"])?;
    delai(&v["timeout_s"], DELAI_DRAINAGE_S, 120.0)
}

/// Vrai si un objet répète une clé : `serde_json` ne garde que la dernière, et `v` a alors moins de membres
/// que sa source n'a de « : » hors des textes.
fn cle_repetee(source: &[u8], v: &Value) -> bool {
    fn membres(v: &Value) -> usize {
        match v {
            Value::Object(o) => o.len() + o.values().map(membres).sum::<usize>(),
            Value::Array(a) => a.iter().map(membres).sum(),
            _ => 0,
        }
    }
    let (mut ecrits, mut dans_texte, mut echappe) = (0, false, false);
    for &octet in source {
        match octet {
            _ if echappe => echappe = false,
            b'\\' => echappe = true, // JSON valide : seulement dans un texte
            b'"' => dans_texte = !dans_texte,
            b':' if !dans_texte => ecrits += 1,
            _ => {}
        }
    }
    ecrits != membres(v)
}

fn decoder(ligne: Result<Vec<u8>, ()>) -> Res<Value> {
    let ligne = ligne.map_err(|()| refus(E_LIMIT, format!("ligne de plus de {MAX_LIGNE} octets")))?;
    if !ligne.ends_with(b"\n") {
        return Err(refus(E_MALFORMED, "dernière ligne incomplète"));
    }
    let v = serde_json::from_slice(&ligne).map_err(|_| refus(E_MALFORMED, "JSON invalide"))?;
    if cle_repetee(&ligne, &v) {
        return Err(refus(E_MALFORMED, "clé répétée"));
    }
    Ok(v)
}

/// Lit les commandes jusqu'à `shutdown` ou la fin de l'entrée, puis appelle `fin` avec le délai de drainage.
///
/// Ce fil n'écrit jamais sur la sortie : il voit la fin même si le client ne lit plus les réponses et que le
/// fil principal est bloqué en écriture. Les commandes sont alors jetées, et leur nombre rendu par un refus.
fn lire_commandes(mut entree: impl BufRead, tx: SyncSender<Res<Value>>, fin: impl FnOnce(Duration)) {
    let trop = |n: u64| Err(refus(E_BACKPRESSURE, format!("{n} commandes ignorées : réponses non lues")));
    let mut jetees = 0u64;
    let delai = loop {
        let Some(ligne) = lire_ligne(&mut entree) else {
            break Duration::from_secs_f64(DELAI_DRAINAGE_FIN_S);
        };
        if ligne.as_ref().is_ok_and(|l| l.trim_ascii().is_empty()) {
            continue;
        }
        let mut commande = decoder(ligne);
        if let Some(Ok(delai)) = commande.as_ref().ok().filter(|v| v["cmd"] == "shutdown").map(delai_arret_general) {
            fin(delai);
            if jetees > 0 {
                let _ = tx.send(trop(jetees));
            }
            let _ = tx.send(commande);
            return;
        }
        if jetees > 0 {
            jetees = if tx.try_send(trop(jetees)).is_ok() { 0 } else { jetees + 1 };
            if jetees > 0 {
                continue;
            }
        }
        let limite = Instant::now() + PATIENCE_CLIENT;
        while let Err(TrySendError::Full(c)) = tx.try_send(commande) {
            if Instant::now() >= limite {
                jetees = 1;
                break;
            }
            commande = c;
            thread::sleep(Duration::from_millis(5));
        }
    };
    fin(delai);
    if jetees > 0 {
        let _ = tx.send(trop(jetees));
    }
}

/// Garde-fou : quoi qu'il arrive (client qui ne lit plus, appel système bloqué), l'agent se termine, et avec
/// lui ses conteneurs (fermeture des jobs sous Windows, gardien sous Linux).
fn armer_garde_fou(delai: Duration) {
    thread::spawn(move || {
        thread::sleep(delai + DELAI_DESTRUCTION + MARGE_GARDE_FOU);
        std::process::exit(1);
    });
}

/// Boucle de commandes. Renvoie vrai si tous les conteneurs ont été détruits.
pub fn superviser() -> Res<bool> {
    let agent = Arc::new(Agent {
        moteur: Arc::new(Moteur::ouvrir()?),
        workers: Mutex::default(),
        origine: Instant::now(),
    });
    agent.emettre(json!({"event": "supervising", "schema_version": 1, "pid": std::process::id()}), Value::Null);
    let mut fils = Vec::new();
    let (tx, commandes) = sync_channel(MAX_COMMANDES_EN_ATTENTE);
    thread::spawn(move || lire_commandes(io::stdin().lock(), tx, armer_garde_fou));
    let delai = loop {
        let Ok(commande) = commandes.recv() else {
            break Duration::from_secs_f64(DELAI_DRAINAGE_FIN_S);
        };
        let id = commande.as_ref().ok().and_then(|v| identifiant(v).ok());
        match commande.and_then(|v| traiter(&agent, &mut fils, &v)) {
            Ok(Suite::Continuer) => {}
            Ok(Suite::Terminer(delai)) => break delai,
            Err(e) => agent.erreur(id.as_deref(), &e),
        }
    };
    for tx in agent.workers.lock().unwrap().values() {
        let _ = tx.send(Msg::Arret(Arret { delai, dernier: true }));
    }
    for fil in fils {
        let _ = fil.join();
    }
    let restants = agent.workers.lock().unwrap().len();
    agent.emettre(json!({"event": "shutdown", "remaining": restants}), Value::Null);
    Ok(restants == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lit `texte` comme entrée du client ; `lecteur` joue le fil principal et reçoit aussi le délai annoncé.
    fn lecture(texte: &str, lecteur: impl FnOnce(Receiver<Res<Value>>, Receiver<Duration>)) {
        let (tx, rx) = sync_channel(MAX_COMMANDES_EN_ATTENTE);
        let (tx_fin, rx_fin) = channel();
        thread::scope(|s| {
            s.spawn(move || lire_commandes(texte.as_bytes(), tx, move |d| tx_fin.send(d).unwrap()));
            lecteur(rx, rx_fin);
        });
    }

    #[test]
    fn fin_vue_meme_si_les_reponses_ne_sont_plus_lues() {
        let n = 3 * MAX_COMMANDES_EN_ATTENTE;
        for (fin, delai) in [("", 5), ("{\"cmd\":\"shutdown\",\"timeout_s\":7}\n", 7)] {
            lecture(&("{\n".repeat(n) + fin), |rx, rx_fin| {
                // Personne ne lit `rx` : la fin est annoncée quand même.
                assert_eq!(rx_fin.recv_timeout(2 * PATIENCE_CLIENT).unwrap(), Duration::from_secs(delai));
                let recues: Vec<_> = rx.iter().collect();
                assert_eq!(recues[MAX_COMMANDES_EN_ATTENTE - 1].as_ref().unwrap_err().code, E_MALFORMED);
                let bilan = recues[MAX_COMMANDES_EN_ATTENTE].as_ref().unwrap_err();
                assert!(bilan.code == E_BACKPRESSURE && bilan.message.starts_with("128 "), "{bilan:?}");
                assert_eq!(recues.len(), MAX_COMMANDES_EN_ATTENTE + 1 + usize::from(!fin.is_empty()));
            });
        }
    }

    #[test]
    fn rien_n_est_jete_si_le_client_lit() {
        lecture(&"{\n".repeat(5_000), |rx, _rx_fin| {
            assert_eq!(rx.iter().filter(|c| c.as_ref().is_err_and(|e| e.code == E_MALFORMED)).count(), 5_000);
        });
    }

    #[test]
    fn cles_repetees_refusees() {
        for bon in [r#"{"a":{"b":":\\","c":[{"b":1},{"b":"\":"}]},"d":{}}"#, "[]", r#"":""#] {
            assert!(decoder(Ok(format!("{bon}\n").into())).is_ok(), "{bon}");
        }
        for repete in [r#"{"id":1,"id":1}"#, r#"{"quota":{"a":1,"a":2}}"#, r#"{"quota":{"a":1},"quota":{}}"#, r#"{"id":1,"\u0069d":1}"#] {
            assert_eq!(decoder(Ok(format!("{repete}\n").into())).unwrap_err().message, "clé répétée", "{repete}");
        }
    }

    #[test]
    fn codes_du_worker_tous_relayes() {
        let source = include_str!("../../src/p2pinfer/errors.py");
        let enumeration = source.split("class ErrorCode").nth(1).unwrap().split("\nFATAL").next().unwrap();
        let mut python: Vec<&str> = enumeration.lines().filter_map(|l| l.trim().split_once(" = \""))
            .map(|(_, reste)| reste.split('"').next().unwrap()).collect();
        let mut rust = CODES_WORKER.to_vec();
        python.sort_unstable();
        rust.sort_unstable();
        assert_eq!(rust, python);
        for code in rust {
            let ligne = json!({"event": "error", "code": code, "message": "x"}).to_string();
            assert_eq!(lire_pret(ligne.as_bytes()).unwrap_err().code, code);
        }
        let inconnu = lire_pret(br#"{"event":"error","code":"E_AUTRE","message":"x"}"#).unwrap_err();
        assert_eq!(inconnu.code, E_INTERNAL);
    }
}
