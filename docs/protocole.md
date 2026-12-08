# Protocole binaire — disposition des trames

Référence : [`src/p2pinfer/protocol.py`](../src/p2pinfer/protocol.py) (source de vérité exécutable)
et les vecteurs normatifs [`conformance/frames/index.json`](../conformance/frames/index.json).
CDC §7.5, §7.6, Annexe B. Toute trame reçue est **non fiable** (§0.4) : les tailles annoncées sont
vérifiées contre `Limits` avant toute allocation ; toute valeur inconnue est rejetée par
`ProtocolError` avec un code d'erreur explicite (§7.6).

Convention d'octets : **little-endian**, sans alignement ni padding implicite. Les entiers non signés
sont bornés avant lecture (u8, u16, u32, u64) ; les champ réservé doit valoir 0, sinon la trame est
refusée (`E_MALFORMED`).

## 1. En-tête fixe — 60 octets

Structure `struct.Struct("<4sBBH16sQQQBBHQ")` :

| Décalage | Taille | Champ | Type | Notes |
| --- | --- | --- | --- | --- |
| 0 | 4 | magic | 4 octets | `"P2PF"` ; toute autre valeur → `E_MALFORMED` |
| 4 | 1 | version | u8 | actuellement `1` (`SUPPORTED_VERSIONS`) ; sinon → `E_VERSION` |
| 5 | 1 | message_type | u8 | voir §2 |
| 6 | 2 | flags | u16 | bitmask, voir §5 ; bits inconnus → `E_MALFORMED` |
| 8 | 16 | session_id | 16 octets | nul refusé pour SESSION_OPEN / SESSION_ACK |
| 24 | 8 | operation_id | u64 | idempotence (`OperationDeduper`) |
| 32 | 8 | sequence_id | u64 | |
| 40 | 8 | index | u64 | token_index ou chunk_index |
| 48 | 1 | phase | u8 | voir §3 |
| 49 | 1 | tensor_count | u8 | borné par `Limits.max_tensors` (8 par défaut) |
| 50 | 2 | reserved | u16 | doit valoir 0 |
| 52 | 8 | body_length | u64 | taille du corps ; bornée avant allocation (`max_frame_bytes`) |

Total en-tête : `HEADER_SIZE = 60`. La taille annoncée `body_length` est vérifiée contre
`Limits.max_frame_bytes` (64 Mio) et `max_control_frame_bytes` (64 Kio pour les messages de
contrôle) **avant** toute lecture du corps (`parse_header` puis `_check_frame_size`).

## 2. message_type (u8)

| Valeur | Nom | Corps attendu | Phase |
| --- | --- | --- | --- |
| 1 | ACTIVATION | tenseurs + optionnel sampling/masque | PREFILL/DECODE/SPECULATIVE |
| 2 | CANCEL | aucun tenseur, pas de phase | NONE |
| 3 | ACK | aucun tenseur, pas de phase | NONE |
| 4 | ERROR | corps de contrôle `ErrorMessage` | NONE |
| 5 | HEARTBEAT | aucun corps | NONE |
| 6 | KV_CONTROL | (réservé) | NONE |
| 7 | JOURNAL | tenseurs | PREFILL/DECODE/SPECULATIVE |
| 8 | RECEIPT | (réservé) | NONE |
| 9 | HELLO | corps de contrôle `Hello` | NONE |
| 10 | CREDIT | corps de contrôle `Credit` | NONE |
| 11 | SESSION_OPEN | corps de contrôle `SessionOpen` | NONE |
| 12 | SESSION_ACK | corps de contrôle `SessionAck` | NONE |

Règles structurelles (`_validate_structure`) : ACTIVATION et JOURNAL exigent une phase non NONE et
au moins un tenseur ; les autres types n'emportent ni tenseur ni phase ; `sampling_state` et
`token_mask` sont réservés à ACTIVATION.

## 3. phase (u8)

| Valeur | Nom | Sens |
| --- | --- | --- |
| 0 | NONE | messages hors flux d'activation |
| 1 | PREFILL | traitement du prompt |
| 2 | DECODE | génération token par token |
| 3 | SPECULATIVE | décodage spéculatif |

## 4. Corps — tenseurs (ACTIVATION, JOURNAL)

Pour chaque tenseur (`tensor_count` entrées), structure `struct.Struct("<HBBBB")` puis variables :

| Champ | Type | Notes |
| --- | --- | --- |
| name_id | u16 | identifiant de tenseur ; dupliqués refusés |
| dtype | u8 | voir §6 |
| compression | u8 | voir §7 ; doit figurer dans `allowed_compressions` négociées |
| rank | u8 | borné par `Limits.max_rank` (4) |
| reserved | u8 | doit valoir 0 |
| dims | u64 × rank | chaque dimension ≥ 1 et ≤ `max_dim` (2^20) |
| payload_length | u64 | = prod(dims) × itemsize si compression NONE ; borné par `max_tensor_bytes` (32 Mio) |
| payload | octets | little-endian ; NaN/Inf flottants refusés par motif d'exposant (§12.3) |

Sections optionnelles après les tenseurs, dans l'ordre des flags :

- **sampling_state** (flag 0x1) : `seed u64 | token_index u64 | draw_index u64` — état du générateur
  à compteur (§9.6).
- **token_mask** (flag 0x2) : `n_bits u32 | ceil(n_bits/8) octets` — bit i = octet i//8, bit (i%8)
  (LSB d'abord) ; bits de bourrage non nuls refusés.
- **contrôle** (flag 0x4) : `length u32 | corps` — voir §8.
- **checksum** (flag 0x8) : `CRC32 u32` de tous les octets précédents (diagnostic uniquement).

## 5. flags (u16)

| Bit | Valeur | Nom | Signification |
| --- | --- | --- | --- |
| 0x1 | 1 | SAMPLING | sampling_state présent (ACTIVATION seulement) |
| 0x2 | 2 | TOKEN_MASK | token_mask présent (ACTIVATION seulement) |
| 0x4 | 4 | CONTROL | corps de contrôle présent |
| 0x8 | 8 | CHECKSUM | CRC32 en fin de trame |

`_KNOWN_FLAGS = 0xF` ; tout bit hors de cette plage → `E_MALFORMED`. Le flag CONTROL doit être
cohérent avec le message_type (present ⇔ flag posé).

## 6. dtype (u8)

| Valeur | Nom | itemsize | Notes |
| --- | --- | --- | --- |
| 1 | F16 | 2 | IEEE-754 demi-précision |
| 2 | BF16 | 2 | bits réinterprétés via int16 (numpy ignore bf16) |
| 3 | F32 | 4 | |
| 4 | I32 | 4 | |
| 5 | I64 | 8 | |

Les dtypes autorisés sont négociés dans HELLO ; un dtype non négocié au décodage →
`E_NUMERIC_CLASS` (vecteur `dtype_not_negotiated`).

## 7. compression (u8)

| Valeur | Nom | Notes |
| --- | --- | --- |
| 0 | NONE | payload = prod(dims) × itemsize, vérifié |
| 1 | INT8_MIXED | payload compressé non vide ; doit être négociée |
| 2 | FP8 | (réservé, décompression non implémentée) |

Une compression absente des compressions négociées → `E_UNSUPPORTED`.

## 8. Corps de contrôle

Préfixe commun : `length u32` (taille du corps de contrôle), borné par `max_control_bytes` (16 Kio).

### HELLO (§7.6, Annexe B)

`min_version u8 | max_version u8 | n_dtypes u8 | dtypes u8* | n_compressions u8 | compressions u8* |
max_chunk_tokens u32 | boundary_dtype u8 | initial_credit u32 | manifest_sha256 32o |
numeric_class (u16 + UTF-8)`

Validation : plage de versions valide, listes non vides et sans doublon, NONE présent dans les
compressions, `boundary_dtype` ∈ dtypes annoncés, `manifest_sha256` = 64 caractères hex minuscules,
`numeric_class` ASCII imprimable non vide.

### CREDIT

`credits u32` ; crédit nul refusé (`E_MALFORMED`).

### ERROR (§7.6)

`code_id u8 | ref_operation_id u64 | message (u16 + UTF-8)`. Les identifiants de codes sont figés
(table `ERROR_CODE_IDS`, changer = changer de version de protocole) : E_VERSION=1 … E_PEER_LOST=13.

### SESSION_OPEN (§2.6, §8.8, §9.6)

`max_context u32 | output_option u8 | privacy u8 | top_k u32 | seed u64 |
temperature f64 | top_p f64 | min_p f64 | repetition_penalty f64 | presence_penalty f64 |
frequency_penalty f64 | manifest_sha256 32o | n_bias u32 | (token_id u32 | valeur f64) × n_bias |
numeric_class (u16 + UTF-8)`

`session_id` = celui de l'en-tête, non nul. Les f64 sont des bits IEEE-754 exacts et finis (NaN/Inf
refusés). `logit_bias` : ids strictement croissants, borné par `max_logit_bias` (1024).

### SESSION_ACK

`max_context u32` ; contexte nul refusé. C'est le contexte réservé sur toute la chaîne aval.

## 9. Plafonds (`Limits`, vérifiés avant allocation)

| Plafond | Défaut | Portée |
| --- | --- | --- |
| max_frame_bytes | 64 Mio | trame complète (tenseurs) |
| max_control_frame_bytes | 64 Kio | trame de contrôle |
| max_tensors | 8 | tenseurs par trame |
| max_rank | 4 | dimensions par tenseur |
| max_dim | 2^20 | chaque dimension |
| max_tensor_bytes | 32 Mio | payload d'un tenseur |
| max_mask_bits | 2^18 | masque de tokens |
| max_control_bytes | 16 Kio | corps de contrôle |
| max_string_bytes | 1024 | chaînes UTF-8 |
| max_list_items | 32 | listes HELLO |
| max_logit_bias | 1024 | entrées logit_bias |

## 10. Handshake et négociation

Deux HELLO sont confrontés par `negotiate()` : intersection des versions (bornée par
`SUPPORTED_VERSIONS`), égalité stricte de `manifest_sha256` et de `numeric_class`, intersection des
dtypes et compressions, `min(max_chunk_tokens)`, crédits croisés (`send_credit`/`recv_credit`).
Toute incompatibilité lève une `ProtocolError` avec un code explicite (§7.6) ; aucun repli silencieux.

## 11. Vecteurs de conformité

`conformance/frames/index.json` répertorie les vecteurs normatifs (valides et invalides) avec le
code d'erreur attendu. **Ne pas modifier ces vecteurs pour faire passer un test** : changer un
vecteur = changer de version de protocole (AGENTS.md §4). Générateur : `conformance/gen_frames.py`.