# Dossier de recette du MVP (T-063)

Fichier produit par `py -m bench.t063_mvp`. Ne pas modifier à la main. Les critères sont ceux du [§16.5](cahier-des-charges-v9.md). Une preuve obtenue sur un autre matériel que celui du profil ne compte pas. « Révision inconnue » : le rapport ne dit pas quel code il a mesuré, à rejouer avant la recette finale.

**Verdict du MVP : non évalué.** Il exige les profils M1-LAN et M2.

## profil 0 (une machine)

Verdict : non évalué, 5 critère(s) réussi(s) sur 10. Les preuves ne portent pas toutes sur le même manifeste signé et la même classe numérique, ou l'une d'elles ne le déclare pas : le profil ne peut pas réussir en l'état.

| Exigence | Verdict | Preuve retenue | Preuve refusée ou manquante |
| --- | --- | --- | --- |
| 2.partitions M1 chargé depuis des partitions signées, une révision et une classe | réussi | signed_qwen_cuda.json (révision inconnue) | — |
| 2.tokenisation Vecteurs de tokenisation du manifeste conformes | non évalué | — | t044_http_m1_rtx5090.json : le rapport ne conclut pas sur cette exigence |
| 3.e2 Sorties identiques au monolithe, Prefill et Decode | réussi | e2_worker_qwen_rtx5090.json (révision inconnue) | — |
| 4.trames Taille, forme, dtype, séquence, session et version contrôlées avant allocation | réussi | test_protocol.py test_protocol_properties.py test_worker_limits.py (111 tests réussis, 0 en échec, 0 ignorés) | — |
| 5.admission Budgets, baux et restitution après refus ou rupture | réussi | test_admission.py test_session_open.py test_contiguous_plan.py test_pipeline_local.py (143 tests réussis, 0 en échec, 0 ignorés) | — |
| 5.preparation Coordinateur arrêté pendant la préparation ; crédits vérifiés sur les liens restés ouverts | non évalué | — | aucune preuve enregistrée |
| 5.liberation Nouvelle demande servie après rupture sur M1 | réussi | t044_http_m1_rtx5090.json (révision inconnue) | — |
| 6.cpu_ram_vram Quotas CPU, RAM et VRAM vérifiés | réussi | t046_quotas_windows11_rtx5090.json (révision 4f15aefbe652) | — |
| 6.trafic_temperature Quotas réseau et température vérifiés (T-065) | non évalué | — | aucune preuve enregistrée |
| 7.latence TTFT, ITL p50/p95, débit et surcoût par saut | non évalué | — | e3_lan_cpu_windows_nodelay.json : modèle non déclaré, M1 attendu |
| 7.simulateur E3 simulé : modèle à ± 20 % sur les 16 cas | réussi | t068_e3_m1_netem.json (révision inconnue) | — |
| 7.mise_en_service T_ready, file et T_head enregistrés | non évalué | — | t048_ready_rtx5090_win11.json : le rapport ne conclut pas sur cette exigence |
| 7.volume_memoire Volume réseau et mémoire enregistrés | non évalué | — | aucune preuve enregistrée |
| 8.reprise Perte d'un pair : reprise au bon index, sans doublon | réussi | e7_signed_worker_rtx5090.json (révision inconnue) | — |
| 8.tardive Réponse tardive ou dupliquée rejetée | réussi | test_session.py test_pipeline_local.py (278 tests réussis, 0 en échec, 0 ignorés) | — |
| 9.refus Signature, empreinte ou gabarit invalide rejeté avant chargement | réussi | test_manifest.py test_qwen_signed.py test_qwen_chat.py (133 tests réussis, 0 en échec, 0 ignorés) | — |
| 10.isolation Worker sans réseau direct ni fichiers hors cache (T-064) | non évalué | — | aucune preuve enregistrée |
| 10.rpc Moteur RPC expérimental non exposé | non évalué | — | aucune preuve enregistrée |
| 10.kv KV libéré entre sessions | réussi | t044_http_m1_rtx5090.json (révision inconnue) | — |
| 11.http Deux routes authentifiées, SSE, erreurs et annulation | réussi | t044_http_m1_rtx5090.json (révision inconnue) | — |

## M1-LAN (deux machines)

Verdict : non évalué, 2 critère(s) réussi(s) sur 11.

| Exigence | Verdict | Preuve retenue | Preuve refusée ou manquante |
| --- | --- | --- | --- |
| 1.lien Deux machines authentifiées reliées directement | non évalué | — | t038_windows_lan_cpu.json : modèle dev, M1 attendu |
| 1.refus Identité refusée avant tout contenu | réussi | test_lan.py (22 tests réussis, 0 en échec, 0 ignorés) | — |
| 2.partitions M1 chargé depuis des partitions signées, une révision et une classe | non évalué | — | signed_qwen_cuda.json : réseau loopback, lan attendu |
| 2.tokenisation Vecteurs de tokenisation du manifeste conformes | non évalué | — | t044_http_m1_rtx5090.json : réseau loopback, lan attendu |
| 3.e2 Sorties identiques au monolithe, Prefill et Decode | non évalué | — | e2_worker_qwen_rtx5090.json : réseau loopback, lan attendu |
| 4.trames Taille, forme, dtype, séquence, session et version contrôlées avant allocation | réussi | test_protocol.py test_protocol_properties.py test_worker_limits.py (111 tests réussis, 0 en échec, 0 ignorés) | — |
| 5.admission Budgets, baux et restitution après refus ou rupture | réussi | test_admission.py test_session_open.py test_contiguous_plan.py test_pipeline_local.py (143 tests réussis, 0 en échec, 0 ignorés) | — |
| 5.preparation Coordinateur arrêté pendant la préparation ; crédits vérifiés sur les liens restés ouverts | non évalué | — | aucune preuve enregistrée |
| 5.liberation Nouvelle demande servie après rupture sur M1 | non évalué | — | t044_http_m1_rtx5090.json : réseau loopback, lan attendu |
| 6.cpu_ram_vram Quotas CPU, RAM et VRAM vérifiés | non évalué | — | t046_quotas_windows11_rtx5090.json : réseau loopback, lan attendu |
| 6.trafic_temperature Quotas réseau et température vérifiés (T-065) | non évalué | — | aucune preuve enregistrée |
| 7.latence TTFT, ITL p50/p95, débit et surcoût par saut | non évalué | — | e3_lan_cpu_windows_nodelay.json : modèle non déclaré, M1 attendu |
| 7.simulateur E3 simulé : modèle à ± 20 % sur les 16 cas | réussi | t068_e3_m1_netem.json (révision inconnue) | — |
| 7.mise_en_service T_ready, file et T_head enregistrés | non évalué | — | t048_ready_rtx5090_win11.json : réseau loopback, lan attendu |
| 7.volume_memoire Volume réseau et mémoire enregistrés | non évalué | — | aucune preuve enregistrée |
| 8.reprise Perte d'un pair : reprise au bon index, sans doublon | non évalué | — | e7_signed_worker_rtx5090.json : réseau loopback, lan attendu |
| 8.tardive Réponse tardive ou dupliquée rejetée | réussi | test_session.py test_pipeline_local.py (278 tests réussis, 0 en échec, 0 ignorés) | — |
| 9.refus Signature, empreinte ou gabarit invalide rejeté avant chargement | réussi | test_manifest.py test_qwen_signed.py test_qwen_chat.py (133 tests réussis, 0 en échec, 0 ignorés) | — |
| 10.isolation Worker sans réseau direct ni fichiers hors cache (T-064) | non évalué | — | aucune preuve enregistrée |
| 10.rpc Moteur RPC expérimental non exposé | non évalué | — | aucune preuve enregistrée |
| 10.kv KV libéré entre sessions | non évalué | — | t044_http_m1_rtx5090.json : réseau loopback, lan attendu |
| 11.http Deux routes authentifiées, SSE, erreurs et annulation | non évalué | — | t044_http_m1_rtx5090.json : réseau loopback, lan attendu |

## M2 (S, M ou L)

Verdict : non évalué, 0 critère(s) réussi(s) sur 1.

| Exigence | Verdict | Preuve retenue | Preuve refusée ou manquante |
| --- | --- | --- | --- |
| 12.m2 M2 exécuté à 4 096 tokens, aucun hôte seul suffisant, pics mesurés (T-040) | non évalué | — | aucune preuve enregistrée |
