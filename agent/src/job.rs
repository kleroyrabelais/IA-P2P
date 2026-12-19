//! Confinement Windows par Job Object (portage de `_WindowsJob`, ADR-0016).
//!
//! Le worker est créé suspendu, rattaché au job, puis repris : aucun de ses codes ne s'exécute hors du
//! job. `KILL_ON_JOB_CLOSE` détruit le worker et ses descendants si l'agent meurt. L'agent vit lui-même
//! dans un job de ce type, dont tout enfant hérite à la création : tué entre la création et le
//! rattachement (un antivirus peut y passer des secondes), il ne laisse pas de processus suspendu.

use std::io;
use std::mem::{size_of, zeroed};
use std::os::windows::io::{AsRawHandle, FromRawHandle, IntoRawHandle, OwnedHandle};
use std::os::windows::process::CommandExt;
use std::process::{Child, Command};
use std::ptr::null;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use windows_sys::Win32::Foundation::{ERROR_ALREADY_EXISTS, HANDLE};
use windows_sys::Win32::System::JobObjects::*;
use windows_sys::Win32::System::SystemInformation::{
    GetLogicalProcessorInformation, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
};
use windows_sys::Win32::System::Threading::{
    CreateMutexW, GetActiveProcessorCount, GetCurrentProcess, ALL_PROCESSOR_GROUPS, CREATE_SUSPENDED,
};

use crate::quota::{cpu_rate, refus, Erreur, Part, Processeurs, Quota, Res, E_INTERNAL, E_INVALID_STATE, E_UNSUPPORTED};
use crate::supervise::Mesures;

#[link(name = "ntdll", kind = "raw-dylib")]
extern "system" {
    /// Reprend tous les fils d'un processus ; `std` ne donne pas le fil principal d'un `Child`.
    fn NtResumeProcess(processus: HANDLE) -> i32;
}

fn echec(code: &'static str, appel: &str) -> Erreur {
    refus(code, format!("{appel} refusé (erreur {})", io::Error::last_os_error().raw_os_error().unwrap_or(0)))
}

/// Registre des processeurs de l'hôte. Les masques ne sont disjoints que dans un seul agent : un verrou
/// nommé refuse une seconde instance, et disparaît avec le processus.
pub struct Moteur {
    processeurs: Mutex<Processeurs>,
    _verrou: Option<OwnedHandle>,
}

impl Moteur {
    pub fn ouvrir() -> Res<Moteur> {
        let nom: Vec<u16> = "Global\\p2pinfer-agent-supervise\0".encode_utf16().collect();
        // SAFETY : `nom` est terminé par zéro et vit pendant l'appel ; attributs nuls admis.
        let h = unsafe { CreateMutexW(null(), 0, nom.as_ptr()) };
        let erreur = io::Error::last_os_error().raw_os_error();
        if h.is_null() {
            return Err(echec(E_INVALID_STATE, "verrou d'hôte de l'agent"));
        }
        // SAFETY : `h` est un handle valide qui n'appartient qu'à nous.
        let verrou = unsafe { OwnedHandle::from_raw_handle(h) };
        if erreur == Some(ERROR_ALREADY_EXISTS as i32) {
            return Err(refus(E_INVALID_STATE, "un autre agent supervise déjà cet hôte"));
        }
        let job = Job::new()?;
        job.limiter(JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default())?;
        // SAFETY : `GetCurrentProcess` rend un pseudo-handle toujours valide.
        job.rattacher(unsafe { GetCurrentProcess() })?;
        // Volontairement jamais fermé par nous, ce qui tuerait l'agent : le noyau le ferme à sa fin.
        let _ = job.0.into_raw_handle();
        Ok(Moteur { _verrou: Some(verrou), ..Moteur::sans_verrou() })
    }

    fn sans_verrou() -> Moteur {
        // SAFETY : appel sans pointeur.
        let logiques = unsafe { GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) };
        Moteur { processeurs: Mutex::new(Processeurs::new(logiques, &masques_des_coeurs())), _verrou: None }
    }

    /// Crée un job aux limites demandées, avec un masque disjoint de ceux des autres workers.
    pub fn confiner(self: &Arc<Self>, quota: &Quota) -> Res<Conteneur> {
        let part = self.processeurs.lock().unwrap().reserver(quota.cpu_percent)?;
        Conteneur::new(self.clone(), quota, part).inspect_err(|_| self.processeurs.lock().unwrap().rendre(part))
    }
}

/// Un masque par cœur physique ; vide si la requête échoue (repli : un processeur par cœur).
fn masques_des_coeurs() -> Vec<u64> {
    const TAILLE: usize = size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
    let mut octets = 0u32;
    // SAFETY : un tampon nul avec une taille nulle ne fait que demander la taille nécessaire.
    unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut octets) };
    if octets == 0 || octets > 1 << 20 {
        return Vec::new();
    }
    // SAFETY : structure C sans invariant, tous les bits à zéro sont valides.
    let mut infos = vec![unsafe { zeroed::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>() }; octets as usize / TAILLE];
    octets = (infos.len() * TAILLE) as u32;
    // SAFETY : `infos` contient `octets` octets accessibles en écriture.
    if unsafe { GetLogicalProcessorInformation(infos.as_mut_ptr(), &mut octets) } == 0 {
        return Vec::new();
    }
    infos.truncate(octets as usize / TAILLE);
    infos.iter().filter(|i| i.Relationship == RelationProcessorCore).map(|i| i.ProcessorMask as u64).collect()
}

struct Job(OwnedHandle);

impl Job {
    fn new() -> Res<Job> {
        // SAFETY : attributs et nom nuls admis.
        let h = unsafe { CreateJobObjectW(null(), null()) };
        if h.is_null() {
            return Err(echec(E_INTERNAL, "CreateJobObjectW"));
        }
        // SAFETY : `h` est un handle valide qui n'appartient qu'à nous.
        Ok(Job(unsafe { OwnedHandle::from_raw_handle(h) }))
    }

    fn limiter(&self, drapeaux: JOB_OBJECT_LIMIT, mut limites: JOBOBJECT_EXTENDED_LIMIT_INFORMATION) -> Res<()> {
        limites.BasicLimitInformation.LimitFlags = drapeaux;
        self.regler(JobObjectExtendedLimitInformation, &limites)
    }

    fn regler<T: Copy>(&self, classe: JOBOBJECTINFOCLASS, v: &T) -> Res<()> {
        let taille = size_of::<T>() as u32;
        // SAFETY : `v` est une structure C initialisée de `taille` octets ; le noyau vérifie classe et taille.
        match unsafe { SetInformationJobObject(self.0.as_raw_handle(), classe, (v as *const T).cast(), taille) } {
            0 => Err(echec(E_UNSUPPORTED, &format!("SetInformationJobObject({classe})"))),
            _ => Ok(()),
        }
    }

    fn lire<T: Copy + Default>(&self, classe: JOBOBJECTINFOCLASS) -> Res<T> {
        let mut v = T::default();
        let taille = size_of::<T>() as u32;
        // SAFETY : `v` offre `taille` octets en écriture ; toute valeur binaire est valide pour ces structures C.
        match unsafe {
            QueryInformationJobObject(self.0.as_raw_handle(), classe, (&raw mut v).cast(), taille, std::ptr::null_mut())
        } {
            0 => Err(echec(E_INTERNAL, &format!("QueryInformationJobObject({classe})"))),
            _ => Ok(v),
        }
    }

    fn rattacher(&self, processus: HANDLE) -> Res<()> {
        // SAFETY : le job est ouvert ; un handle de processus invalide donnerait une erreur, pas un accès mémoire.
        match unsafe { AssignProcessToJobObject(self.0.as_raw_handle(), processus) } {
            0 => Err(echec(E_UNSUPPORTED, "AssignProcessToJobObject")),
            _ => Ok(()),
        }
    }
}

/// Un job et les processeurs qui lui sont réservés. Le fermer tue tout ce qu'il contient.
pub struct Conteneur {
    moteur: Arc<Moteur>,
    part: Option<Part>,
    job: Job,
}

impl Conteneur {
    fn new(moteur: Arc<Moteur>, quota: &Quota, part: Part) -> Res<Conteneur> {
        let job = Job::new()?;
        let mut limites = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        let mut drapeaux = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
        if let Some(ram) = quota.ram_bytes {
            drapeaux |= JOB_OBJECT_LIMIT_JOB_MEMORY;
            limites.JobMemoryLimit = ram as usize;
        }
        if let Part::Masque(m) = part {
            drapeaux |= JOB_OBJECT_LIMIT_AFFINITY;
            limites.BasicLimitInformation.Affinity = m as usize;
        }
        job.limiter(drapeaux, limites)?;
        if let Some(pct) = quota.cpu_percent {
            job.regler(JobObjectCpuRateControlInformation, &JOBOBJECT_CPU_RATE_CONTROL_INFORMATION {
                ControlFlags: JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP,
                Anonymous: JOBOBJECT_CPU_RATE_CONTROL_INFORMATION_0 { CpuRate: cpu_rate(pct) },
            })?;
        }
        Ok(Conteneur { moteur, part: Some(part), job })
    }

    pub fn lancer(&self, commande: &mut Command) -> Res<Child> {
        let mut enfant = self.lancer_suspendu(commande)?;
        // SAFETY : le handle du processus reste ouvert tant que `enfant` vit.
        if unsafe { NtResumeProcess(enfant.as_raw_handle()) } != 0 {
            let _ = enfant.kill();
            let _ = enfant.wait();
            return Err(refus(E_INTERNAL, "NtResumeProcess a échoué"));
        }
        Ok(enfant)
    }

    /// Le processus rendu est dans le job et n'a encore rien exécuté.
    fn lancer_suspendu(&self, commande: &mut Command) -> Res<Child> {
        let mut enfant = commande.creation_flags(CREATE_SUSPENDED).spawn()
            .map_err(|e| refus(E_INTERNAL, format!("lancement refusé ({:?})", e.kind())))?;
        if let Err(e) = self.job.rattacher(enfant.as_raw_handle()) {
            let _ = enfant.kill();
            let _ = enfant.wait();
            return Err(e);
        }
        Ok(enfant)
    }

    /// Mécanismes posés et masque relu dans le job.
    pub fn description(&self) -> Res<Value> {
        let l: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = self.job.lire(JobObjectExtendedLimitInformation)?;
        let b = l.BasicLimitInformation;
        let pose = |drapeau| b.LimitFlags & drapeau != 0;
        let masque = pose(JOB_OBJECT_LIMIT_AFFINITY).then(|| format!("{:#x}", b.Affinity));
        let cpu = match (self.part, &masque) {
            (Some(Part::SansPlafond), _) => None,
            (_, None) => Some("job_object_cpu_rate_hard_cap"),
            _ => Some("job_object_cpu_rate_hard_cap+affinity"),
        };
        Ok(json!({"affinity_mask": masque, "mechanisms": {
            "cpu": cpu, "ram": pose(JOB_OBJECT_LIMIT_JOB_MEMORY).then_some("job_object_job_memory"),
            "stop": "terminate_job_object"}}))
    }

    pub fn mesures(&self) -> Res<Mesures> {
        let c: JOBOBJECT_BASIC_ACCOUNTING_INFORMATION = self.job.lire(JobObjectBasicAccountingInformation)?;
        let l: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = self.job.lire(JobObjectExtendedLimitInformation)?;
        Ok(Mesures {
            cpu_s: (c.TotalUserTime + c.TotalKernelTime) as f64 / 1e7, // unités de 100 ns
            pic_memoire: Some(l.PeakJobMemoryUsed as u64),
            processus: c.ActiveProcesses,
            oom: None,
            bridages: None,
        })
    }

    pub fn tuer(&self) -> Res<()> {
        // SAFETY : le handle du job est ouvert et possédé par `self`.
        match unsafe { TerminateJobObject(self.job.0.as_raw_handle(), 1) } {
            0 => Err(echec(E_INTERNAL, "TerminateJobObject")),
            _ => Ok(()),
        }
    }

    /// Rend les processeurs. À n'appeler que quand le job ne compte plus aucun processus.
    pub fn liberer(&mut self) -> Res<()> {
        if let Some(part) = self.part.take() {
            self.moteur.processeurs.lock().unwrap().rendre(part);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quota::MIB;
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    use std::thread::sleep;
    use std::time::Duration;
    use windows_sys::Win32::System::Threading::GetProcessAffinityMask;

    fn cmd(ligne: &str) -> Command {
        let mut c = Command::new("cmd.exe");
        c.args(["/d", "/c", ligne]).stdout(Stdio::piped());
        c
    }

    fn attendre_vide(c: &Conteneur) {
        for _ in 0..500 {
            if c.mesures().unwrap().processus == 0 {
                return;
            }
            sleep(Duration::from_millis(10));
        }
        panic!("job jamais vide");
    }

    #[test]
    fn suspendu_dans_le_job_puis_repris() {
        let moteur = Arc::new(Moteur::sans_verrou());
        let c = moteur.confiner(&Quota { cpu_percent: Some(50.0), ..Default::default() }).unwrap();
        let mut enfant = c.lancer_suspendu(&mut cmd("echo pret")).unwrap();
        sleep(Duration::from_millis(200));
        let m = c.mesures().unwrap();
        assert_eq!((m.processus, m.cpu_s), (1, 0.0)); // déjà dans le job, rien d'exécuté
        assert!(enfant.try_wait().unwrap().is_none());
        // SAFETY : handle ouvert par `enfant`.
        assert_eq!(unsafe { NtResumeProcess(enfant.as_raw_handle()) }, 0);
        let mut ligne = String::new();
        BufReader::new(enfant.stdout.take().unwrap()).read_line(&mut ligne).unwrap();
        assert_eq!(ligne.trim(), "pret");
        assert!(enfant.wait().unwrap().success());
    }

    #[test]
    fn affinites_reelles_disjointes_et_descendants_detruits() {
        let moteur = Arc::new(Moteur::sans_verrou());
        let quota = Quota { cpu_percent: Some(25.0), ram_bytes: Some(512 * MIB), vram_bytes: None };
        let mut union = 0;
        let mut lots = Vec::new();
        for _ in 0..2 {
            let c = moteur.confiner(&quota).unwrap();
            let mut e = c.lancer(&mut cmd("echo pret & ping -n 60 127.0.0.1 >nul")).unwrap();
            let mut ligne = String::new();
            BufReader::new(e.stdout.take().unwrap()).read_line(&mut ligne).unwrap();
            let (mut masque, mut systeme) = (0usize, 0usize);
            // SAFETY : handle ouvert par `e`, deux pointeurs de sortie valides.
            assert_ne!(unsafe { GetProcessAffinityMask(e.as_raw_handle(), &mut masque, &mut systeme) }, 0);
            assert_eq!(c.description().unwrap()["affinity_mask"], format!("{masque:#x}"));
            assert_eq!(union & masque, 0);
            union |= masque;
            lots.push((c, e));
        }
        for (c, mut e) in lots {
            for _ in 0..500 { // cmd puis son descendant ping
                if c.mesures().unwrap().processus >= 2 {
                    break;
                }
                sleep(Duration::from_millis(10));
            }
            assert!(c.mesures().unwrap().processus >= 2);
            c.tuer().unwrap();
            e.wait().unwrap();
            attendre_vide(&c);
        }
    }

    #[test]
    fn masque_rendu_seulement_a_la_liberation() {
        let moteur = Arc::new(Moteur::sans_verrou());
        let tout = Quota { cpu_percent: Some(100.0), ..Default::default() };
        let mut c = moteur.confiner(&tout).unwrap();
        assert!(moteur.confiner(&tout).is_err());
        c.liberer().unwrap();
        c.liberer().unwrap(); // sans effet la seconde fois
        assert!(moteur.confiner(&tout).is_ok());
    }
}
