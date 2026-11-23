# 13 Cybersecurity (適用於製造廠之醫療器材網路安全指引; Table 3 premarket items)

## Design documentation

Assets: measurement data in transit (raw ADC over UDP), model files, calibration, audit log,
recordings. No personal identifiers are stored (SRS-SEC-004).

Interfaces and communication pathways:

| Interface | Direction | Protocol | Purpose | Protection |
|---|---|---|---|---|
| Ethernet, point to point, 192.168.33.180 -> 192.168.33.30 UDP 4098 | incoming | DCA1000 raw data | ADC samples | Source-address and format check of every datagram (SRS-SEC-001); firewall rule limited to that address |
| Ethernet UDP 4096 | both | DCA1000 control | Configure, start, stop | Sent only to the DCA1000 address; replies checked for command code and status |
| USB serial (CP2105 "Enhanced" port) | both | TI CLI, 115200 baud | Radar configuration | Physical connection; every command's "Done" reply checked |
| USB serial (CP2105 "Standard" port) | incoming | TI data port | Not used | Not opened |
| Files | local | - | Recordings, models, logs | Model digests (SRS-SEC-002); hash-chained log (SRS-SEC-003) |

No wireless interface, no internet connection, no remote access, no user accounts in the
software (access control is that of the Windows account), no cloud service. Unused network ports
shall be disabled on the PC.

## Risk management documentation

Threat model (STRIDE by interface) and assessment with the guidance's exploitability x severity
matrix:

| Threat | Vector | Exploitability | Severity of harm | Control | Residual |
|---|---|---|---|---|---|
| Spoofed or malformed raw data on UDP 4098 | adjacent host on the same segment | low (point-to-point link) | minor | SRS-SEC-001; fuzz-tested reassembly | controlled |
| Tampering with a model file | local file access | low | serious | SRS-SEC-002: modified file refused | controlled |
| Tampering with measurement records | local file access | low | minor | SRS-SEC-003: chain breaks at the altered record | controlled |
| Denial of service by flooding the data port | adjacent host | low | negligible (NO DATA shown, SRS-DAT-004) | bounded queue, watchdog | controlled |
| Code hidden in a model file (pickle) | local file access / supply chain | low | serious | Models are loaded with `weights_only=True` (tensors and plain containers only); only registered digests are trusted | controlled |
| Vulnerable third-party component | supply chain | medium | minor | SBOM (13b); update plan below | controlled with the plan |
| Disclosure of personal data | local file access | low | minor | No identifiers stored | controlled |

## Security testing documentation

| Test | Method | Record |
|---|---|---|
| Malformed input (fuzz) | 4000 random offsets and payload lengths into the frame assembler; random and foreign datagrams into the packet reader | `tests.test_safety.SecurityTest` (document 09b) |
| Integrity controls | Modified model refused; edited / removed audit record detected | same |
| Known-vulnerability scan of the SBOM components | **not yet performed** (to be run against the NVD at release) | - |
| Static analysis | Rules S01 to S09 over `src/` and `scripts/` at every dossier generation; zero open findings is a test (SRS-SEC-006). Version 0.3.3 fixed the four findings of the first run: two UDP sockets listened on every interface (now only on the radar interface), two checkpoint loads allowed arbitrary objects (now tensors and plain values only) | [13c_static_analysis.md](13c_static_analysis.md) |
| Penetration test | **not yet performed** | - |

## Traceability matrix

| Risk | Control | Test |
|---|---|---|
| Hazards H-09 (forged data) | SRS-SEC-001 | `SecurityTest.test_only_well_formed_packets_from_the_dca1000`, `test_assembler_survives_random_input` |
| H-07 (wrong model) | SRS-SEC-002 | `SecurityTest.test_model_integrity_states` |
| H-10 (records altered) | SRS-SEC-003 | `SecurityTest.test_audit_chain_detects_tampering` |
| H-11 (privacy) | SRS-SEC-004 | inspection IN-01 |
| H-16 (unverified change) | SRS-SEC-005 | `DossierTest.test_sbom_and_generated_documents` |

## Software bill of materials

[13b_sbom.md](13b_sbom.md) and `sbom.json`, generated from the installed environment.

## Labelling and documentation for the user

- Personal data: none collected; a subject code is optional (Personal Data Protection Act
  obligations for any study data remain with the operator).
- Recommended environment: dedicated point-to-point Ethernet link; Windows firewall rule allowing
  UDP 4096 / 4098 only from 192.168.33.180; anti-malware on the PC.
- Ports: UDP 4096 (control, outgoing and replies), UDP 4098 (raw data, incoming). All other ports
  unused.
- Backup and recovery: recordings, `calibration.json`, `models/` and `logs/` are plain files and
  can be copied; `radarpipe audit-verify` checks a restored log.

## Software maintenance and post-market plan (to be adopted by the manufacturer)

Monitor vulnerability advisories of the SBOM components at each release and at least quarterly;
assess with the matrix above; ship updates as a new version with regenerated dossier; notify users
within 15 days of a vulnerability with uncontrolled risk, with the interim measures, as section IX
of the guidance requires. This plan needs the manufacturer's complaint handling and CAPA
procedures (ISO 13485), which do not exist in this project.
