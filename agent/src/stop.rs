//! Arrêt local en quatre étapes (CDC §5.3).
//!
//! Le worker exécute les étapes 1 à 3 sur la commande `drain` et répond par un rapport ; l'agent
//! exécute l'étape 4, la destruction du conteneur, **même sans réponse**. Le rapport du worker est
//! une entrée non fiable : seuls des durées, des compteurs et des codes d'erreur en sont repris.

use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::quota::Res;

pub const ETAPES: [&str; 4] = ["close_admissions", "cancel_compute", "release_allocations", "destroy_gpu_context"];

#[derive(Debug, Clone, PartialEq)]
pub struct Etape {
    nom: &'static str,
    ok: bool,
    duree_ms: f64,
    erreur: Option<String>,
}

/// Rapport validé des étapes 1 à 3.
#[derive(Debug, PartialEq)]
pub struct Drainage {
    etapes: Vec<Etape>,
    /// Le worker se déclare drainé et n'annonce plus ni session ni octet de KV. Un état KV absent ou
    /// illisible n'est pas complet.
    complet: bool,
    sessions: Option<u64>,
    kv_octets: Option<u64>,
}

impl Drainage {
    fn absent(erreur: &str) -> Drainage {
        let etape = |nom| Etape { nom, ok: false, duree_ms: 0.0, erreur: Some(erreur.into()) };
        Drainage { etapes: ETAPES[..3].iter().copied().map(etape).collect(), complet: false, sessions: None, kv_octets: None }
    }

    /// `None` si la ligne n'est pas une réponse à `drain` ; une réponse mal formée est un échec.
    pub fn lire(ligne: &[u8]) -> Option<Drainage> {
        let v: Value = serde_json::from_slice(ligne).ok()?;
        if v["event"] != "drained" {
            return None;
        }
        let recues = v["steps"].as_array().map_or(&[][..], Vec::as_slice);
        let etapes: Option<Vec<Etape>> = ETAPES[..3].iter().zip(recues).map(|(nom, e)| etape(nom, e)).collect();
        Some(match etapes {
            Some(etapes) if etapes.len() == 3 && recues.len() == 3 => Drainage {
                etapes,
                complet: v["complete"] == true && v["sessions"] == 0 && v["kv_reserved_bytes"] == 0,
                sessions: v["sessions"].as_u64(),
                kv_octets: v["kv_reserved_bytes"].as_u64(),
            },
            _ => Drainage::absent("E_MALFORMED:drain_report"),
        })
    }
}

/// `None` si l'étape est mal formée, dans le désordre, ou réussie avec une erreur.
fn etape(nom: &'static str, e: &Value) -> Option<Etape> {
    let duree_ms = e["duration_ms"].as_f64().filter(|d| *d >= 0.0)?;
    let erreur = match &e["error"] {
        Value::Null => None,
        Value::String(s) if s.len() <= 64 && s.bytes().all(|b| b.is_ascii_graphic()) => Some(s.clone()),
        _ => return None,
    };
    let ok = e["ok"].as_bool()?;
    (e["step"] == nom && !(ok && erreur.is_some())).then_some(Etape { nom, ok, duree_ms, erreur })
}

/// Rapport des quatre étapes.
#[derive(Debug)]
pub struct Rapport {
    drainage: Drainage,
    aller_retour: Duration,
    destruction: Etape,
}

impl Rapport {
    pub fn detruit(&self) -> bool {
        self.destruction.ok
    }

    pub fn json(&self) -> Value {
        let etapes: Vec<&Etape> = self.drainage.etapes.iter().chain([&self.destruction]).collect();
        json!({
            "complete": self.drainage.complet && etapes.iter().all(|e| e.ok),
            "steps": etapes.iter().map(|e| json!({"step": e.nom, "ok": e.ok, "duration_ms": e.duree_ms, "error": e.erreur}))
                .collect::<Vec<_>>(),
            "drain_roundtrip_ms": ms(self.aller_retour),
            "sessions": self.drainage.sessions, "kv_reserved_bytes": self.drainage.kv_octets,
        })
    }
}

pub fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// `drainer` couvre les étapes 1 à 3 (`None` : pas de réponse) ; `detruire` est toujours appelée.
pub fn arret_local(drainer: impl FnOnce() -> Option<Drainage>, detruire: impl FnOnce() -> Res<()>) -> Rapport {
    let debut = Instant::now();
    let drainage = drainer().unwrap_or_else(|| Drainage::absent("E_INTERNAL:no_drain_report"));
    let aller_retour = debut.elapsed();
    let debut = Instant::now();
    let erreur = detruire().err().map(|e| e.code.to_string());
    let destruction = Etape { nom: ETAPES[3], ok: erreur.is_none(), duree_ms: ms(debut.elapsed()), erreur };
    Rapport { drainage, aller_retour, destruction }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quota::{refus, E_INTERNAL};

    fn reponse(retouche: impl FnOnce(&mut Value)) -> Vec<u8> {
        let etape = |n: &str| json!({"step": n, "ok": true, "duration_ms": 1.5, "error": null});
        let mut v = json!({"event": "drained", "complete": true, "sessions": 0, "kv_reserved_bytes": 0,
                           "steps": ETAPES[..3].iter().map(|n| etape(n)).collect::<Vec<_>>()});
        retouche(&mut v);
        v.to_string().into_bytes()
    }

    #[test]
    fn quatre_etapes_dans_l_ordre() {
        let r = arret_local(|| Drainage::lire(&reponse(|_| ())), || Ok(()));
        let v = r.json();
        assert!(r.detruit() && v["complete"] == true && v["kv_reserved_bytes"] == 0);
        let noms: Vec<&str> = v["steps"].as_array().unwrap().iter().map(|e| e["step"].as_str().unwrap()).collect();
        assert_eq!(noms, ETAPES);
    }

    #[test]
    fn la_destruction_a_lieu_sans_reponse_au_drainage() {
        let mut detruit = false;
        let r = arret_local(|| None, || { detruit = true; Ok(()) });
        let v = r.json();
        assert!(detruit && r.detruit() && v["complete"] == false);
        assert_eq!(v["steps"][0]["error"], "E_INTERNAL:no_drain_report");
        assert_eq!(v["steps"][3]["ok"], true);
    }

    #[test]
    fn un_echec_est_consigne() {
        let r = arret_local(|| Drainage::lire(&reponse(|_| ())), || Err(refus(E_INTERNAL, "")));
        assert!(!r.detruit() && r.json()["complete"] == false && r.json()["steps"][3]["error"] == E_INTERNAL);
    }

    #[test]
    fn jamais_complet_avec_un_etat_kv_restant_ou_illisible() {
        let retouches: [fn(&mut Value); 5] = [
            |v| v["complete"] = false.into(),
            |v| v["kv_reserved_bytes"] = 4096.into(),
            |v| v["kv_reserved_bytes"] = Value::Null,
            |v| v["sessions"] = 1.into(),
            |v| { v.as_object_mut().unwrap().remove("sessions"); }
        ];
        for retouche in retouches {
            let r = arret_local(|| Drainage::lire(&reponse(retouche)), || Ok(()));
            assert!(r.detruit() && r.json()["complete"] == false, "{r:?}");
        }
    }

    #[test]
    fn reponse_du_worker_validee() {
        assert_eq!(Drainage::lire(b"{"), None);
        assert_eq!(Drainage::lire(br#"{"event":"status"}"#), None);
        let retouches: [fn(&mut Value); 7] = [
            |v| v["steps"] = json!([]),
            |v| v["steps"] = json!("x"),
            |v| v["steps"][0]["step"] = "autre".into(),
            |v| v["steps"][1]["duration_ms"] = json!(-1),
            |v| v["steps"][2]["error"] = "du texte libre".into(),
            |v| v["steps"][2]["error"] = "E_INTERNAL".into(), // avec « ok » vrai
            |v| { let e = v["steps"][2].clone(); v["steps"].as_array_mut().unwrap().push(e) }
        ];
        for retouche in retouches {
            assert_eq!(Drainage::lire(&reponse(retouche)), Some(Drainage::absent("E_MALFORMED:drain_report")));
        }
    }
}
