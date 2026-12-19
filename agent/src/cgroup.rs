//! Confinement Linux par cgroup v2 délégué (portage de `_LinuxCgroup`).
//!
//! Le worker entre dans son cgroup entre `fork` et `exec`. Le noyau ne détruit pas un cgroup quand
//! l'agent meurt : un processus gardien, hors des cgroups de workers, s'en charge.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::thread::sleep;
use std::time::Duration;

use serde_json::{json, Value};

use crate::quota::{cpu_max, refus, Erreur, Quota, Res, E_INTERNAL, E_MALFORMED, E_UNSUPPORTED};
use crate::supervise::Mesures;

const SUPERVISEUR: &str = "p2pinfer-supervisor";
const PREFIXE: &str = "p2pinfer-worker-";
const AIDE: &str = "lancer l'agent sous systemd-run --user --scope -p Delegate=yes";

fn non_delegue(quoi: &str, e: &io::Error) -> Erreur {
    refus(E_UNSUPPORTED, format!("{quoi} ({:?}) : {AIDE}", e.kind()))
}

fn lire(chemin: &Path) -> io::Result<String> {
    Ok(fs::read_to_string(chemin)?.trim().to_string())
}

/// Valeur d'une ligne `clé valeur` ; `None` si le fichier ou la clé manque.
fn champ(chemin: &Path, cle: &str) -> Option<u64> {
    let texte = lire(chemin).ok()?;
    texte.lines().find_map(|l| l.strip_prefix(cle)?.strip_prefix(' ')?.trim().parse().ok())
}

/// Cgroup v2 du processus courant, d'après le texte de `/proc/self/cgroup`.
fn cgroup_courant(texte: &str, montage: &Path) -> Res<PathBuf> {
    let relatif = texte.lines().find_map(|l| l.strip_prefix("0::"))
        .ok_or_else(|| refus(E_UNSUPPORTED, "hiérarchie cgroup v2 unifiée absente"))?;
    if relatif.split('/').any(|p| p == "..") {
        return Err(refus(E_MALFORMED, "chemin de cgroup invalide"));
    }
    Ok(montage.join(relatif.trim().trim_start_matches('/')))
}

pub struct Moteur {
    racine: PathBuf,
    processeurs: u32,
    suivant: AtomicU32,
    gardien: Option<Child>,
}

impl Moteur {
    pub fn ouvrir() -> Res<Moteur> {
        let mut m = Moteur::sans_gardien()?;
        let exe = std::env::current_exe().map_err(|e| refus(E_INTERNAL, format!("exécutable introuvable ({:?})", e.kind())))?;
        let gardien = Command::new(exe).arg("garde").arg(&m.racine).arg(prefixe())
            .stdin(Stdio::piped()).stdout(Stdio::null())
            .process_group(0) // un Ctrl-C du terminal ne doit pas l'emporter avec l'agent
            .spawn().map_err(|e| refus(E_INTERNAL, format!("gardien non lancé ({:?})", e.kind())))?;
        m.gardien = Some(gardien);
        Ok(m)
    }

    fn sans_gardien() -> Res<Moteur> {
        let texte = lire(Path::new("/proc/self/cgroup")).map_err(|e| non_delegue("cgroup v2 introuvable", &e))?;
        let mut racine = cgroup_courant(&texte, Path::new("/sys/fs/cgroup"))?;
        if racine.ends_with(SUPERVISEUR) {
            racine.pop(); // déjà déplacé par un agent ou un banc précédent
        }
        preparer_racine(&racine)?;
        // Processeurs de la machine entière : `available_parallelism` dépendrait de l'affinité de l'agent.
        let stat = lire(Path::new("/proc/stat")).unwrap_or_default();
        let processeurs = stat.lines().filter_map(|l| l.strip_prefix("cpu"))
            .filter(|l| l.starts_with(|c: char| c.is_ascii_digit())).count() as u32;
        Ok(Moteur { racine, processeurs, suivant: AtomicU32::new(1), gardien: None })
    }

    pub fn confiner(self: &Arc<Self>, quota: &Quota) -> Res<Conteneur> {
        let actifs = lire(&self.racine.join("cgroup.subtree_control")).unwrap_or_default();
        for (besoin, controleur) in [(quota.cpu_percent.is_some(), "cpu"), (quota.ram_bytes.is_some(), "memory")] {
            if besoin && !actifs.split(' ').any(|c| c == controleur) {
                return Err(refus(E_UNSUPPORTED, format!("contrôleur {controleur} non délégué : {AIDE}")));
            }
        }
        let cpu = quota.cpu_percent.map(|pct| cpu_max(pct, self.processeurs)).transpose()?;
        let n = self.suivant.fetch_add(1, Ordering::Relaxed);
        let chemin = self.racine.join(format!("{}{n}", prefixe()));
        fs::create_dir(&chemin).map_err(|e| non_delegue("création du cgroup refusée", &e))?;
        let c = Conteneur { _moteur: self.clone(), chemin }; // détruit par `Drop` si un réglage échoue
        if let Some(ram) = quota.ram_bytes {
            c.ecrire("memory.max", &ram.to_string())?;
            if c.chemin.join("memory.swap.max").exists() {
                c.ecrire("memory.swap.max", "0")?;
            }
            c.ecrire("memory.oom.group", "1")?;
        }
        if let Some(valeur) = cpu {
            c.ecrire("cpu.max", &valeur)?;
        }
        Ok(c)
    }
}

impl Drop for Moteur {
    fn drop(&mut self) {
        if let Some(mut g) = self.gardien.take() {
            drop(g.stdin.take()); // fin de fichier : le gardien nettoie puis s'arrête
            let _ = g.wait();
        }
    }
}

fn prefixe() -> String {
    format!("{PREFIXE}{}-", std::process::id())
}

/// Règle « pas de processus internes » : les processus de la racine passent dans un cgroup voisin
/// avant l'activation des contrôleurs pour les enfants.
fn preparer_racine(racine: &Path) -> Res<()> {
    let illisible = |e| non_delegue("racine cgroup illisible", &e);
    let disponibles = lire(&racine.join("cgroup.controllers")).map_err(illisible)?;
    let actifs = lire(&racine.join("cgroup.subtree_control")).map_err(illisible)?;
    let absent = |liste: &str, c: &str| !liste.split(' ').any(|x| x == c);
    if absent(&disponibles, "pids") {
        return Err(refus(E_UNSUPPORTED, format!("contrôleur pids non délégué : {AIDE}")));
    }
    let a_activer: Vec<String> = ["cpu", "memory", "pids"].iter()
        .filter(|c| !absent(&disponibles, c) && absent(&actifs, c)).map(|c| format!("+{c}")).collect();
    if a_activer.is_empty() {
        return Ok(());
    }
    let deplacer = || -> io::Result<()> {
        let pids = lire(&racine.join("cgroup.procs"))?;
        if !pids.is_empty() {
            let superviseur = racine.join(SUPERVISEUR);
            fs::create_dir_all(&superviseur)?;
            for pid in pids.lines() {
                match fs::write(superviseur.join("cgroup.procs"), pid) {
                    Err(e) if e.raw_os_error() != Some(3) => return Err(e), // 3 (ESRCH) : déjà terminé
                    _ => {}
                }
            }
        }
        fs::write(racine.join("cgroup.subtree_control"), a_activer.join(" "))
    };
    deplacer().map_err(|e| non_delegue("délégation cgroup insuffisante", &e))
}

/// Corps du processus gardien : à la fin de son entrée standard (agent arrêté ou mort), détruit les
/// cgroups de workers que l'agent a laissés.
pub fn garder(racine: &Path, prefixe: &str) -> io::Result<()> {
    if !prefixe.starts_with(PREFIXE) {
        return Err(io::Error::other("préfixe de cgroup invalide"));
    }
    io::copy(&mut io::stdin(), &mut io::sink())?;
    let restes: Vec<PathBuf> = fs::read_dir(racine)?.flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with(prefixe)).map(|e| e.path()).collect();
    detruire_tous(&restes)
}

/// Tue d'abord tous les cgroups, puis les supprime : un cgroup récalcitrant ne protège pas les suivants.
/// Renvoie la dernière erreur, une fois tous les cgroups traités.
fn detruire_tous(cgroups: &[PathBuf]) -> io::Result<()> {
    for c in cgroups {
        let _ = signaler(c); // `detruire` réessaie et constate
    }
    let mut echecs: Vec<io::Error> = cgroups.iter().filter_map(|c| detruire(c).err()).collect();
    echecs.pop().map_or(Ok(()), Err)
}

/// SIGKILL à tous les processus du cgroup et de ses sous-cgroups.
fn signaler(cgroup: &Path) -> io::Result<()> {
    fs::write(cgroup.join("cgroup.kill"), "1")
}

/// `rmdir` du cgroup, après ceux des sous-cgroups que le worker a pu créer. Parcours sans récursion : la
/// profondeur dépend du worker.
fn supprimer(cgroup: &Path) -> io::Result<()> {
    let mut dossiers = vec![cgroup.to_path_buf()];
    let mut i = 0;
    while let Some(d) = dossiers.get(i) {
        let enfants: Vec<PathBuf> = fs::read_dir(d)?.flatten()
            .filter(|e| e.file_type().is_ok_and(|t| t.is_dir())).map(|e| e.path()).collect();
        dossiers.extend(enfants);
        i += 1;
    }
    dossiers.iter().rev().try_for_each(fs::remove_dir)
}

/// Tue et supprime un cgroup. `rmdir` échoue tant que le noyau n'a pas fini de retirer les processus ;
/// le signal est renvoyé à chaque essai, au cas où un processus en cours de lancement y serait entré.
fn detruire(cgroup: &Path) -> io::Result<()> {
    let mut essais = 0;
    loop {
        let _ = signaler(cgroup);
        match supprimer(cgroup) {
            Err(e) if cgroup.exists() => {
                essais += 1;
                if essais > 200 {
                    return Err(e);
                }
                sleep(Duration::from_millis(10));
            }
            _ => return Ok(()),
        }
    }
}

/// Le cgroup d'un worker et de ses descendants.
pub struct Conteneur {
    _moteur: Arc<Moteur>,
    chemin: PathBuf,
}

impl Conteneur {
    /// Écrit puis relit : une limite non appliquée est un refus.
    fn ecrire(&self, nom: &str, valeur: &str) -> Res<()> {
        let chemin = self.chemin.join(nom);
        fs::write(&chemin, valeur).map_err(|e| non_delegue(&format!("écriture de {nom} refusée"), &e))?;
        let lu = lire(&chemin).map_err(|e| non_delegue(&format!("relecture de {nom} refusée"), &e))?;
        // Le noyau arrondit les tailles mémoire à la page.
        let proche = matches!((lu.parse::<u64>(), valeur.parse::<u64>()), (Ok(a), Ok(b)) if a.abs_diff(b) <= 4096);
        if lu == valeur || (nom == "memory.max" && proche) {
            return Ok(());
        }
        Err(refus(E_UNSUPPORTED, format!("{nom} non appliqué")))
    }

    pub fn lancer(&self, commande: &mut Command) -> Res<Child> {
        let mut entree: File = OpenOptions::new().write(true).open(self.chemin.join("cgroup.procs"))
            .map_err(|e| non_delegue("cgroup.procs inaccessible", &e))?;
        // SAFETY : entre fork et exec, la fermeture ne fait qu'un write(2) sur un descripteur déjà ouvert ;
        // ni allocation ni verrou. « 0 » désigne le processus qui écrit.
        unsafe { commande.pre_exec(move || entree.write_all(b"0")) };
        commande.spawn().map_err(|e| refus(E_INTERNAL, format!("lancement refusé ({:?})", e.kind())))
    }

    pub fn description(&self) -> Res<Value> {
        let lu = |nom: &str| lire(&self.chemin.join(nom)).ok().filter(|v| !v.starts_with("max"));
        let (cpu, ram) = (lu("cpu.max"), lu("memory.max"));
        Ok(json!({"affinity_mask": null, "cpu_max": cpu, "mechanisms": {
            "cpu": cpu.as_ref().map(|_| "cgroup2_cpu.max"), "ram": ram.map(|_| "cgroup2_memory.max"),
            "stop": "cgroup.kill"}}))
    }

    pub fn mesures(&self) -> Res<Mesures> {
        let f = |nom| self.chemin.join(nom);
        let procs = lire(&f("cgroup.procs")).map_err(|e| refus(E_INTERNAL, format!("cgroup illisible ({:?})", e.kind())))?;
        // `populated` couvre aussi d'éventuels sous-cgroups créés par le worker.
        let peuple = champ(&f("cgroup.events"), "populated") != Some(0);
        Ok(Mesures {
            cpu_s: champ(&f("cpu.stat"), "usage_usec").unwrap_or(0) as f64 / 1e6,
            pic_memoire: lire(&f("memory.peak")).ok().and_then(|v| v.parse().ok()), // absent avant Linux 5.19
            processus: (procs.lines().count() as u32).max(peuple.into()),
            oom: champ(&f("memory.events"), "oom_kill"),
            bridages: champ(&f("cpu.stat"), "nr_throttled"),
        })
    }

    pub fn tuer(&self) -> Res<()> {
        signaler(&self.chemin)
            .map_err(|e| refus(E_UNSUPPORTED, format!("cgroup.kill refusé ({:?}), noyau < 5.14 ?", e.kind())))
    }

    /// Supprime le cgroup. À n'appeler que quand il ne compte plus aucun processus.
    pub fn liberer(&mut self) -> Res<()> {
        detruire(&self.chemin).map_err(|e| refus(E_INTERNAL, format!("cgroup non supprimé ({:?})", e.kind())))
    }
}

impl Drop for Conteneur {
    fn drop(&mut self) {
        if self.chemin.exists() {
            let _ = detruire(&self.chemin); // au mieux : le gardien repasse à la fin de l'agent
        }
    }
}

#[cfg(test)]
mod tests {
    //! Ces tests exigent un cgroup délégué (voir README) ; sans lui ils échouent au lieu d'être sautés.
    use super::*;
    use crate::quota::MIB;
    use std::io::{BufRead, BufReader};

    fn sh(script: &str) -> Command {
        let mut c = Command::new("/bin/sh");
        c.args(["-c", script]).stdout(Stdio::piped());
        c
    }

    fn moteur() -> Arc<Moteur> {
        Arc::new(Moteur::sans_gardien().expect(AIDE))
    }

    #[test]
    fn chemin_du_cgroup_courant() {
        let m = Path::new("/m");
        assert_eq!(cgroup_courant("1:cpu:/x\n0::/a/b\n", m).unwrap(), Path::new("/m/a/b"));
        assert_eq!(cgroup_courant("0::/a/../b", m).unwrap_err().code, E_MALFORMED);
        assert_eq!(cgroup_courant("1:cpu:/x", m).unwrap_err().code, E_UNSUPPORTED);
    }

    #[test]
    fn racine_non_deleguee_refusee() {
        let dossier = std::env::temp_dir().join(format!("p2pinfer-cgroup-test-{}", std::process::id()));
        assert_eq!(preparer_racine(&dossier).unwrap_err().code, E_UNSUPPORTED);
        fs::create_dir(&dossier).unwrap();
        fs::write(dossier.join("cgroup.controllers"), "cpu memory").unwrap();
        fs::write(dossier.join("cgroup.subtree_control"), "").unwrap();
        let e = preparer_racine(&dossier);
        fs::remove_dir_all(&dossier).unwrap();
        assert!(e.unwrap_err().message.contains("pids"));
    }

    #[test]
    fn limites_relues_et_descendants_detruits() {
        let m = moteur();
        let quota = Quota { cpu_percent: Some(25.0), ram_bytes: Some(64 * MIB), vram_bytes: None };
        let mut c = m.confiner(&quota).unwrap();
        assert_eq!(c.description().unwrap()["cpu_max"], cpu_max(25.0, m.processeurs).unwrap());
        assert_eq!(lire(&c.chemin.join("memory.max")).unwrap(), (64 * MIB).to_string());
        // Le premier code du worker voit déjà son cgroup.
        let mut e = c.lancer(&mut sh("sleep 60 & cat /proc/self/cgroup; wait")).unwrap();
        let mut ligne = String::new();
        BufReader::new(e.stdout.take().unwrap()).read_line(&mut ligne).unwrap();
        assert!(ligne.trim().ends_with(c.chemin.file_name().unwrap().to_str().unwrap()), "{ligne}");
        assert!(c.mesures().unwrap().processus >= 2);
        c.tuer().unwrap();
        e.wait().unwrap();
        c.liberer().unwrap();
        assert!(!c.chemin.exists());
    }

    #[test]
    fn sous_cgroups_supprimes() {
        let mut c = moteur().confiner(&Quota::default()).unwrap();
        fs::create_dir_all(c.chemin.join("a/b")).unwrap();
        fs::create_dir(c.chemin.join("c")).unwrap();
        c.liberer().unwrap();
        assert!(!c.chemin.exists());
    }

    /// Un dossier ordinaire, où `cgroup.kill` crée un fichier, ne peut pas être supprimé par `rmdir`.
    #[test]
    fn un_cgroup_recalcitrant_ne_protege_pas_les_suivants() {
        let m = moteur();
        let bloque = std::env::temp_dir().join(format!("p2pinfer-recalcitrant-{}", std::process::id()));
        fs::create_dir(&bloque).unwrap();
        let mut lots: Vec<_> = (0..2).map(|_| {
            let c = m.confiner(&Quota::default()).unwrap();
            let e = c.lancer(&mut sh("sleep 60")).unwrap();
            (c, e)
        }).collect();
        let chemins = [bloque.clone(), lots[0].0.chemin.clone(), lots[1].0.chemin.clone()];
        let bilan = detruire_tous(&chemins);
        fs::remove_dir_all(&bloque).unwrap();
        assert!(bilan.is_err()); // l'échec est rendu, pas tu
        for (c, e) in &mut lots {
            assert!(!c.chemin.exists());
            e.wait().unwrap();
        }
    }

    #[test]
    fn depassement_ram_tue_tout_le_cgroup() {
        let c = moteur().confiner(&Quota { ram_bytes: Some(32 * MIB), ..Default::default() }).unwrap();
        let mut e = c.lancer(&mut sh("sleep 60 & dd if=/dev/zero of=/dev/null bs=100M count=1; wait")).unwrap();
        assert!(!e.wait().unwrap().success());
        let mesures = c.mesures().unwrap();
        assert!(mesures.oom >= Some(1) && mesures.pic_memoire.is_none_or(|p| p <= 32 * MIB));
        let chemin = c.chemin.clone();
        drop(c);
        assert!(!chemin.exists());
    }
}
