//! Quotas d'un worker : bornes, conversions et répartition des processeurs.
//!
//! Portage de la logique pure de `p2pinfer.host_quota` (mêmes formules, mêmes codes d'erreur). Les
//! vecteurs communs `tests/data/agent_quota_vectors.json` sont relus par les tests des deux langages.

use serde_json::Value;

pub const E_INTERNAL: &str = "E_INTERNAL";
pub const E_INVALID_STATE: &str = "E_INVALID_STATE";
pub const E_LIMIT: &str = "E_LIMIT";
pub const E_MALFORMED: &str = "E_MALFORMED";
pub const E_NO_CAPACITY: &str = "E_NO_CAPACITY";
pub const E_UNSUPPORTED: &str = "E_UNSUPPORTED";
pub const E_CANCELLED: &str = "E_CANCELLED";
pub const E_BACKPRESSURE: &str = "E_BACKPRESSURE";

pub const MIB: u64 = 1 << 20;
const MAX_OCTETS: u64 = 1 << 50;
const RAM_MIN: u64 = 16 * MIB; // en dessous, un interpréteur Python ne démarre pas
const VRAM_MIN: u64 = MIB;
/// RAM hôte d'un worker CUDA M1 (`vram_arena.M1_WORKER_HOST_RAM_BYTES`).
pub const RAM_HOTE_M1: u64 = 12 << 30;
/// Contexte CUDA imputé au job sous WDDM (`host_quota.CUDA_CONTEXT_MARGIN_BYTES`).
pub const MARGE_CONTEXTE_CUDA: u64 = 1 << 30;

/// Refus explicite : un code du CDC §7.6 et un message sans contenu de session.
#[derive(Debug, Clone, PartialEq)]
pub struct Erreur {
    pub code: &'static str,
    pub message: String,
}

pub type Res<T> = Result<T, Erreur>;

pub fn refus(code: &'static str, message: impl Into<String>) -> Erreur {
    Erreur { code, message: message.into() }
}

/// Plafonds d'un worker ; `None` : pas de plafond pour cette ressource.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Quota {
    /// Part de la machine entière (tous les processeurs logiques), dans [0,01 ; 100].
    pub cpu_percent: Option<f64>,
    pub ram_bytes: Option<u64>,
    pub vram_bytes: Option<u64>,
}

impl Quota {
    pub fn lire(v: &Value) -> Res<Quota> {
        let objet = v.as_object().ok_or_else(|| refus(E_MALFORMED, "quota : objet attendu"))?;
        if objet.keys().any(|k| !["cpu_percent", "ram_bytes", "vram_bytes"].contains(&k.as_str())) {
            return Err(refus(E_MALFORMED, "quota : champ inconnu"));
        }
        Ok(Quota {
            cpu_percent: pourcentage(&v["cpu_percent"])?,
            ram_bytes: octets("ram_bytes", &v["ram_bytes"], RAM_MIN)?,
            vram_bytes: octets("vram_bytes", &v["vram_bytes"], VRAM_MIN)?,
        })
    }

    /// Sous Windows (WDDM), la VRAM est imputée 1:1 au job : un plafond RAM qui ne couvre pas
    /// RAM hôte + VRAM + contexte CUDA est refusé avant lancement. Renvoie le plancher exigé.
    pub fn verifier_ram_couvre_vram(&self, windows: bool, ram_hote: u64) -> Res<Option<u64>> {
        let (Some(ram), Some(vram), true) = (self.ram_bytes, self.vram_bytes, windows) else {
            return Ok(None);
        };
        let plancher = ram_hote + vram + MARGE_CONTEXTE_CUDA;
        if ram < plancher {
            return Err(refus(E_LIMIT, format!("ram_bytes={ram} < RAM hôte + VRAM + contexte CUDA = {plancher}")));
        }
        Ok(Some(plancher))
    }
}

fn octets(nom: &str, v: &Value, min: u64) -> Res<Option<u64>> {
    if v.is_null() {
        return Ok(None);
    }
    match v.as_u64() {
        Some(n) if (min..=MAX_OCTETS).contains(&n) => Ok(Some(n)),
        None if !v.is_i64() => Err(refus(E_MALFORMED, format!("{nom} doit être un entier d'octets"))),
        _ => Err(refus(E_LIMIT, format!("{nom} hors de [{min}, {MAX_OCTETS}]"))),
    }
}

fn pourcentage(v: &Value) -> Res<Option<f64>> {
    if v.is_null() {
        return Ok(None);
    }
    match v.as_f64() {
        Some(p) if (0.01..=100.0).contains(&p) => Ok(Some(p)),
        Some(_) => Err(refus(E_LIMIT, "cpu_percent hors de [0,01 ; 100]")),
        None => Err(refus(E_MALFORMED, "cpu_percent doit être numérique")),
    }
}

/// `CpuRate` d'un Job Object : centièmes de % de la machine, arrondi au pair comme en Python.
#[cfg(any(windows, test))]
pub fn cpu_rate(pct: f64) -> u32 {
    (pct * 100.0).round_ties_even().clamp(1.0, 10_000.0) as u32
}

/// Valeur de `cpu.max` (`quota période`). Sous le minimum du noyau, la période s'allonge pour garder
/// le ratio ; le plafond n'est jamais relevé en silence.
#[cfg(any(target_os = "linux", test))]
pub fn cpu_max(pct: f64, processeurs: u32) -> Res<String> {
    if !(1..=65_536).contains(&processeurs) {
        return Err(refus(E_LIMIT, "nombre de processeurs logiques invalide"));
    }
    for periode in [100_000u32, 1_000_000] {
        let quota = (pct / 100.0 * f64::from(processeurs) * f64::from(periode)).ceil() as u64;
        if quota >= 1_000 {
            return Ok(format!("{quota} {periode}"));
        }
    }
    Err(refus(E_LIMIT, "plafond CPU inférieur au minimum de cpu.max (1 ms par seconde)"))
}

/// Ce qu'un worker occupe dans le registre.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Part {
    /// Worker sans plafond CPU : il peut tourner sur tous les processeurs.
    SansPlafond,
    /// Plafond qui couvre tous les processeurs : aucune affinité, mais machine entière réservée.
    Machine,
    Masque(u64),
}

/// Registre des processeurs logiques d'un hôte : les masques attribués sont disjoints (ADR-0016).
#[cfg(any(windows, test))]
pub struct Processeurs {
    logiques: u32,
    /// Un masque par cœur physique, du plus haut au plus bas.
    coeurs: Vec<u64>,
    occupes: u64,
    machine: bool,
    sans_plafond: u32,
}

#[cfg(any(windows, test))]
impl Processeurs {
    /// `masques` : un masque par cœur physique. Une topologie absente ou incohérente revient à un
    /// processeur par cœur.
    pub fn new(logiques: u32, masques: &[u64]) -> Processeurs {
        let (mut union, mut disjoints) = (0u64, true);
        for m in masques {
            disjoints &= union & m == 0;
            union |= m;
        }
        let mut coeurs = masques.to_vec();
        coeurs.retain(|m| *m != 0);
        if !disjoints || !(1..=64).contains(&logiques) || union != u64::MAX >> (64 - logiques) {
            coeurs = (0..logiques.min(64)).map(|i| 1 << i).collect();
        }
        coeurs.sort_by(|a, b| b.cmp(a));
        Processeurs { logiques, coeurs, occupes: 0, machine: false, sans_plafond: 0 }
    }

    /// Réserve `k = ceil(% × processeurs / 100)` processeurs libres, ou refuse sans rien changer.
    ///
    /// Ordre de choix : un processeur par cœur physique avant les jumeaux SMT, les cœurs entièrement
    /// libres avant les cœurs déjà entamés par un autre worker, puis les cœurs les plus hauts. Sur un
    /// registre vide, le masque est celui de `windows_cpu_affinity`.
    pub fn reserver(&mut self, pct: Option<f64>) -> Res<Part> {
        let confine = self.machine || self.occupes != 0;
        let Some(pct) = pct else {
            if confine {
                return Err(refus(E_NO_CAPACITY, "un worker sans plafond CPU ne peut pas côtoyer un worker confiné"));
            }
            self.sans_plafond += 1;
            return Ok(Part::SansPlafond);
        };
        if self.logiques == 0 {
            return Err(refus(E_LIMIT, "nombre de processeurs logiques invalide"));
        }
        if self.sans_plafond > 0 {
            return Err(refus(E_NO_CAPACITY, "un worker sans plafond CPU occupe déjà l'hôte"));
        }
        // Arrondi à 9 décimales avant le plafond entier, comme le Python.
        let part = format!("{:.9}", pct * f64::from(self.logiques) / 100.0);
        let k = part.parse::<f64>().map_or(u32::MAX, |x| x.ceil().max(1.0) as u32);
        if k >= self.logiques {
            if confine {
                return Err(refus(E_NO_CAPACITY, "ce plafond demande tous les processeurs de l'hôte"));
            }
            self.machine = true;
            return Ok(Part::Machine);
        }
        if self.logiques > 64 {
            return Err(refus(E_UNSUPPORTED, "affinité de job limitée à 64 processeurs logiques"));
        }
        let libres = if self.machine { 0 } else { self.logiques - self.occupes.count_ones() };
        if libres < k {
            return Err(refus(E_NO_CAPACITY, format!("{k} processeurs demandés, {libres} libres")));
        }
        let mut coeurs = self.coeurs.clone();
        coeurs.sort_by_key(|m| m & self.occupes != 0); // tri stable : les cœurs hauts restent devant
        let mut masque = 0u64;
        while masque.count_ones() < k {
            for m in &coeurs {
                let libre = m & !self.occupes & !masque;
                if masque.count_ones() < k {
                    masque |= libre.isolate_lowest_one(); // 0 si le cœur n'a plus rien de libre
                }
            }
        }
        self.occupes |= masque;
        Ok(Part::Masque(masque))
    }

    /// À n'appeler qu'une fois le conteneur vide.
    pub fn rendre(&mut self, part: Part) {
        match part {
            Part::SansPlafond => self.sans_plafond -= 1,
            Part::Machine => self.machine = false,
            Part::Masque(m) => self.occupes &= !m,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vecteurs(famille: &str) -> Vec<Value> {
        let v: Value = serde_json::from_str(include_str!("../../tests/data/agent_quota_vectors.json")).unwrap();
        let cas = v[famille].as_array().unwrap().clone();
        assert!(!cas.is_empty(), "{famille}");
        cas
    }

    /// Compare à `attendu` : soit une valeur, soit `{"error": code}`.
    fn comparer(cas: &Value, obtenu: Res<Value>) {
        match (cas["attendu"]["error"].as_str(), obtenu) {
            (Some(code), Err(e)) => assert_eq!(e.code, code, "{cas}"),
            (None, Ok(v)) => assert_eq!(v, cas["attendu"], "{cas}"),
            (_, autre) => panic!("{cas} : {autre:?}"),
        }
    }

    #[test]
    fn parite_avec_le_python() {
        let nombre = |c: &Value, k: &str| c[k].as_u64().unwrap() as u32;
        for c in vecteurs("cpu_rate") {
            comparer(&c, Ok(cpu_rate(c["cpu_percent"].as_f64().unwrap()).into()));
        }
        for c in vecteurs("cpu_max") {
            comparer(&c, cpu_max(c["cpu_percent"].as_f64().unwrap(), nombre(&c, "logical_cores")).map(Value::from));
        }
        for c in vecteurs("affinity") {
            let masques: Vec<u64> = c["core_masks"].as_array().unwrap().iter().map(|m| m.as_u64().unwrap()).collect();
            let part = Processeurs::new(nombre(&c, "logical_cores"), &masques).reserver(c["cpu_percent"].as_f64());
            comparer(&c, part.map(|p| if let Part::Masque(m) = p { m.into() } else { Value::Null }));
        }
        for c in vecteurs("quota") {
            comparer(&c, Quota::lire(&c["quota"]).map(|q| {
                serde_json::json!({"cpu_percent": q.cpu_percent, "ram_bytes": q.ram_bytes, "vram_bytes": q.vram_bytes})
            }));
        }
        for c in vecteurs("ram_covers_vram") {
            let q = Quota::lire(&c["quota"]).unwrap();
            let plancher = q.verifier_ram_couvre_vram(c["platform"] == "windows", c["host_ram_bytes"].as_u64().unwrap());
            comparer(&c, plancher.map(Value::from));
        }
    }

    #[test]
    fn quota_refuse_un_champ_inconnu_ou_un_type_non_objet() {
        for v in [serde_json::json!({"cpu": 5}), serde_json::json!([]), Value::Null] {
            assert_eq!(Quota::lire(&v).unwrap_err().code, E_MALFORMED);
        }
    }

    /// Écart connu avec le Python, qui répond E_LIMIT : serde_json lit ces entiers comme des flottants.
    #[test]
    fn entier_hors_de_64_bits_refuse_comme_mal_forme() {
        for n in ["18446744073709551616", "-9223372036854775809", "-0"] {
            for champ in ["ram_bytes", "vram_bytes"] {
                let v: Value = serde_json::from_str(&format!(r#"{{"{champ}":{n}}}"#)).unwrap();
                assert_eq!(Quota::lire(&v).unwrap_err().code, E_MALFORMED, "{champ} {n}");
            }
        }
        assert!(serde_json::from_str::<Value>(&"9".repeat(401)).is_err()); // ligne entière refusée
    }

    fn smt(coeurs: u32) -> Processeurs {
        Processeurs::new(2 * coeurs, &(0..coeurs).map(|i| 0b11 << (2 * i)).collect::<Vec<_>>())
    }

    fn masque(p: &mut Processeurs, pct: f64) -> u64 {
        match p.reserver(Some(pct)).unwrap() {
            Part::Masque(m) => m,
            autre => panic!("{autre:?}"),
        }
    }

    #[test]
    fn masques_disjoints_puis_rendus() {
        let mut p = smt(8);
        let pris: Vec<u64> = (0..4).map(|_| masque(&mut p, 25.0)).collect();
        assert_eq!(pris[0], 0x5500); // quatre cœurs hauts, un processeur chacun
        assert_eq!(pris[1], 0x0055); // quatre autres cœurs, pas les jumeaux du premier worker
        assert_eq!(pris.iter().fold(0, |u, m| { assert_eq!(u & m, 0); u | m }), 0xffff);
        assert_eq!(p.reserver(Some(1.0)).unwrap_err().code, E_NO_CAPACITY);
        p.rendre(Part::Masque(pris[1]));
        assert_eq!(p.reserver(Some(30.0)).unwrap_err().code, E_NO_CAPACITY); // 5 demandés, 4 libres
        assert_eq!(masque(&mut p, 25.0), pris[1]);
    }

    #[test]
    fn la_somme_des_parts_ne_suffit_pas() {
        let mut p = smt(4); // 3 × 30 % = 90 %, mais 3 × 3 processeurs sur 8
        masque(&mut p, 30.0);
        masque(&mut p, 30.0);
        assert_eq!(p.reserver(Some(30.0)).unwrap_err().code, E_NO_CAPACITY);
    }

    #[test]
    fn sans_plafond_et_confine_s_excluent() {
        let mut p = smt(8);
        let a = p.reserver(None).unwrap();
        let b = p.reserver(None).unwrap(); // deux workers sans plafond : aucun masque à garantir
        assert_eq!(p.reserver(Some(25.0)).unwrap_err().code, E_NO_CAPACITY);
        p.rendre(a);
        p.rendre(b);
        for pct in [25.0, 100.0] {
            let part = p.reserver(Some(pct)).unwrap();
            assert_eq!(p.reserver(None).unwrap_err().code, E_NO_CAPACITY);
            assert_eq!(p.reserver(Some(100.0)).unwrap_err().code, E_NO_CAPACITY);
            p.rendre(part);
        }
        let tout = p.reserver(Some(99.0)).unwrap();
        assert_eq!(tout, Part::Machine);
        assert_eq!(p.reserver(Some(1.0)).unwrap_err().code, E_NO_CAPACITY);
        p.rendre(tout);
        assert_eq!(masque(&mut p, 1.0), 1 << 14);
    }
}
