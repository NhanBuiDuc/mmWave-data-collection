"""Software requirements specification (SRS) as data.

Each requirement states what the software shall do, its acceptance criterion, and how it is
verified: the automated tests that prove it (`tests`, unittest ids) or, where a test bench with
the real device or a person is needed, the manual protocol (`protocol`, a section of
docs/tfda/09_verification_validation.md). `tests/test_regulatory.py` fails when a requirement
has neither, or names a test that does not exist, so the traceability matrix cannot go stale.
"""
from __future__ import annotations

from dataclasses import dataclass

T_LIVE, T_BP, T_CORE, T_SAFE = ("tests.test_live.", "tests.test_bp.", "tests.test_radarpipe.", "tests.test_safety.")


@dataclass(frozen=True)
class Requirement:
    id: str
    title: str
    text: str
    acceptance: str
    tests: tuple[str, ...] = ()
    protocol: str = ""               # manual / bench protocol id when a unit test cannot prove it


REQUIREMENTS: tuple[Requirement, ...] = (
    # ------------------------------------------------------------ data acquisition
    Requirement("SRS-DAT-001", "Radar configuration",
                "Parse a TI .cfg profile into every derived quantity (range resolution, frame rate, virtual "
                "channels) and generate the capture command sequence.",
                "Derived values match hand calculation; capture commands contain the LVDS stream setup and frame count.",
                (T_CORE + "ConfigTest.test_pointcloud_config_derived_values", T_CORE + "ConfigTest.test_capture_commands",
                 T_CORE + "RangeHelpersTest.test_range_axis_bins_and_gates")),
    Requirement("SRS-DAT-002", "Raw ADC decoding",
                "Decode the DCA1000 2-lane LVDS stream into complex samples for either I/Q order.",
                "Bit-exact round trip for both sample orders.",
                (T_CORE + "DecodeTest.test_roundtrip_both_iq_orders",)),
    Requirement("SRS-DAT-003", "Frame reassembly",
                "Rebuild frames from UDP packets that arrive reordered, duplicated or not at all; missing bytes "
                "are zero-filled and counted; bytes of one frame never appear in another.",
                "Reordered, lost, duplicated, straddling and skipped packets give the frames and counts of the reference.",
                (T_LIVE + "AssemblerTest.test_reordered_and_lost_packets",
                 T_LIVE + "AssemblerTest.test_duplicates_gaps_and_straddling_packets")),
    Requirement("SRS-DAT-004", "Loss of signal",
                "When no frame arrives for 2 s the software shows NO DATA and removes every person, vital sign "
                "and blood-pressure value from the display.",
                "Snapshot carries no_data_s, no person and presence 'empty' after the timeout.",
                (T_LIVE + "EngineTest.test_no_data_when_the_device_goes_silent",)),
    Requirement("SRS-DAT-006", "Incomplete radar data",
                "Measure the share of the radar's bytes that did not arrive (zero-filled parts of frames and "
                "skipped frames) over the last 3 s; above 2 % show the share, remove breathing rate, heart rate "
                "and blood pressure from the display and record the event; resume when the loss ends.",
                "With every second frame missing the snapshot reports about 50 % loss and carries no rate and no "
                "BP value; with complete data the loss is 0 and the values are shown.",
                (T_SAFE + "LiveSafetyTest.test_values_are_withheld_when_radar_data_is_lost",)),
    Requirement("SRS-DAT-005", "Device check before a live session",
                "A live session starts only if the USB links, the radar CLI, the Ethernet link and the DCA1000 "
                "answer; otherwise the cause is reported and nothing is started.",
                "With the device unplugged every item fails and the command exits without opening a window.",
                protocol="BT-01"),
    # ------------------------------------------------------------ detection
    Requirement("SRS-DET-001", "Presence",
                "Report a person who enters the monitored range within 0.6 s (after the 1 s scene learning) and "
                "report an empty room as empty.",
                "Entering person found < 0.6 s; no person in a static scene.",
                (T_LIVE + "TrackingTest.test_person_who_enters_is_found_quickly",
                 T_LIVE + "TrackingTest.test_empty_room_stays_empty"), protocol="BT-02"),
    Requirement("SRS-DET-002", "Absence",
                "Remove a person who left within 1.5 s; do not leave a ghost at the place they stood.",
                "Track gone < 1.5 s after the target disappears.",
                (T_LIVE + "TrackingTest.test_person_who_leaves_disappears_quickly",)),
    Requirement("SRS-DET-003", "Still person",
                "Keep a person who stops moving as long as breathing is detected at their position.",
                "A breathing target without other motion is present for the whole test.",
                (T_LIVE + "TrackingTest.test_still_breathing_person_is_kept",)),
    Requirement("SRS-DET-004", "Distance",
                "Report the distance to the nearest surface of the person and to the body centre; resolve a "
                "hand in front of the chest.",
                "Error <= 0.02 m at 0.10, 0.15 and 0.20 m; nearest surface of hand + chest = the hand (+-0.03 m).",
                (T_LIVE + "TrackingTest.test_very_close_person_reads_the_right_distance",
                 T_CORE + "RangeHelpersTest.test_cfar_1d_and_peak_interpolation",
                 T_CORE + "SpectralTest.test_range_and_velocity_bins"), protocol="BT-03"),
    Requirement("SRS-DET-005", "Tracking",
                "Follow a walking person without lag and keep one identity for one person.",
                "Range error < 0.25 m while walking at 0.4 m/s; exactly one person reported.",
                (T_LIVE + "TrackingTest.test_follows_a_walking_person_without_lag",)),
    Requirement("SRS-DET-006", "Direction",
                "Estimate azimuth and elevation of the person from the 12-element virtual array.",
                "RMS error <= 1.5 deg at 15 dB SNR on the array model; inverse mapping exact.",
                (T_CORE + "AngleTest.test_full_array_direction_beats_the_pairs", T_CORE + "AngleTest.test_aop_direction",
                 T_CORE + "AngleTest.test_xyz_roundtrip_and_side", T_BP + "SignalTest.test_periodicity_and_pair_direction"),
                protocol="BT-04"),
    Requirement("SRS-DET-007", "Movement level",
                "Report how much the person moves as body-surface speed (mm/s) and as a level: still < 6, "
                "slight < 20, moderate < 80, strong >= 80 mm/s; a walking body is strong.",
                "Levels and values of the reference motions; the same motion reads the same at 0.6 m and 1.5 m.",
                (T_LIVE + "TrackingTest.test_movement_level_follows_how_much_the_body_moves",), protocol="BT-05"),
    Requirement("SRS-DET-008", "Disturbed sensor",
                "Flag an object touching or covering the radar; when the radar itself is moved, re-learn the "
                "scene instead of reporting people everywhere.",
                "Near-radar flag raised; scene reset within 0.3 s of the shift and no person afterwards.",
                (T_LIVE + "TrackingTest.test_hand_on_the_radar_is_flagged",
                 T_LIVE + "TrackingTest.test_bumped_radar_resets_instead_of_ghosts")),
    Requirement("SRS-DET-009", "Board calibration",
                "Correct the per-antenna phase errors and the range bias of the board from one target on boresight.",
                "A board with +-40 deg element errors reads (0, 0) and (25, -10) deg within 1.5 deg after calibration.",
                (T_CORE + "AngleTest.test_calibration_removes_antenna_phase_errors_and_range_bias",)),
    # ------------------------------------------------------------ vital signs
    Requirement("SRS-VIT-001", "Breathing and heart rate",
                "Estimate breathing rate and heart rate of a still person from the chest displacement.",
                "Breathing within 2 /min and heart rate within 3 /min of the simulated values.",
                (T_LIVE + "EngineTest.test_person_box_and_heart_rate_from_replay", T_CORE + "VitalsTest.test_rates_from_displacement",
                 T_CORE + "VitalsTest.test_impulse_removal", T_CORE + "PipelineTest.test_vitals_pipeline",
                 T_BP + "SignalTest.test_circle_fit_recovers_dc_offset", T_BP + "SignalTest.test_vmd_separates_breathing_and_heart"),
                protocol="BT-06"),
    Requirement("SRS-VIT-002", "Body site",
                "Decide whether the radar looks at a chest or a wrist and explain the decision.",
                "Chest and wrist reference signals are classified with >= 90 % confidence.",
                (T_BP + "SiteTypeTest.test_chest_and_wrist", T_BP + "SiteTypeTest.test_signal_evidence_outweighs_range")),
    # ------------------------------------------------------------ blood pressure
    Requirement("SRS-BP-001", "Blood-pressure estimation",
                "Estimate SBP and DBP with the algorithm registered for the body site from a model file.",
                "Pipelines run end to end on reference signals; networks train and predict the expected shapes.",
                (T_BP + "PipelineTest.test_ptt_pipeline_recovers_transit_time", T_BP + "TransitTrackingTest.test_ptt_changes_are_tracked",
                 T_BP + "NetsTest.test_networks_train_and_predict_shapes", T_BP + "WaveBPTest.test_mmformer_shapes_training_and_beats",
                 T_BP + "BeatsFeaturesTest.test_ampd_and_tangent_feet", T_BP + "BeatsFeaturesTest.test_pulse_wave_features_follow_the_shape",
                 T_BP + "BeatsFeaturesTest.test_inflection_finds_an_upstroke_shoulder")),
    Requirement("SRS-BP-002", "Calibration to the person",
                "Accept one cuff reading (SBP/DBP) and offset the estimates to it; reject implausible readings.",
                "First estimate equals the cuff reading; '80/120', '300/100' and 'abc' are refused.",
                (T_SAFE + "LiveSafetyTest.test_cuff_calibration_and_input_validation",
                 T_BP + "ModelTest.test_calibrated_log_ptt_model_recovers_bp", T_BP + "ModelTest.test_poon_zhang_identity_at_calibration")),
    Requirement("SRS-BP-003", "Wrong body site",
                "Withhold the blood-pressure value when the algorithm is not meant for the body site in view.",
                "Chest model + wrist signal: no value, the reason is shown.",
                (T_BP + "SiteTypeTest.test_registry_sites_and_mismatch", T_SAFE + "LiveSafetyTest.test_bp_is_withheld_when_conditions_fail")),
    Requirement("SRS-BP-004", "Movement",
                "Withhold the blood-pressure value while the movement level is moderate or strong.",
                "No value and the reason 'body is moving' during motion; values return when still.",
                (T_SAFE + "LiveSafetyTest.test_bp_is_withheld_when_conditions_fail",)),
    Requirement("SRS-BP-005", "Honest output",
                "Every blood-pressure value carries how it was obtained (population model, calibration, prior) "
                "and its measured error on unseen people; a population level is never presented as personal.",
                "Labels of the three level sources name their source and typical error.",
                (T_BP + "PriorTest.test_level_prior_beats_the_mean_and_reports_its_error",
                 T_SAFE + "LabelingTest.test_notice_identification_and_status")),
    Requirement("SRS-BP-006", "Accuracy evaluation",
                "Compute ISO 81060-2 criteria 1 and 2, BHS and IEEE 1708 grades, the probability of tolerable "
                "error, BP-change metrics and the skill against baselines with subjects kept apart.",
                "Criterion-2 limit 6.95 at 0 and 4.81 at 5 mmHg; calibrated model beats carry-forward on reference data.",
                (T_BP + "EvaluateTest.test_iso_limits_and_grades", T_BP + "WorkflowTest.test_leave_one_subject_out_beats_carry_forward")),
    Requirement("SRS-BP-007", "Clinical-investigation data check",
                "Check a clinical data set against the ISO 81060-2 protocol (>= 85 subjects, >= 255 pairs, "
                ">= 30 % of each sex, the required BP distribution) before any accuracy claim is computed.",
                "A compliant set passes; sets that miss a requirement name it.",
                (T_SAFE + "ClinicalProtocolTest.test_iso_81060_2_population_requirements",)),
    Requirement("SRS-BP-009", "Paired reference data collection",
                "Collect one radar recording bracketed by two timed reference readings. At rest take their "
                "mean as the reference and reject the pair when the readings differ by more than 12 / 8 mmHg. "
                "In a state in which blood pressure is meant to change (recovery) take the value interpolated in "
                "time at the middle of the recording and store the difference of the readings as the uncertainty "
                "of the label. In every state reject the pair when the person moved, was absent or was not alone, "
                "or when the recording is incomplete; keep rejected pairs in the session sheet with the reason; "
                "accept subject codes only.",
                "Each rejection rule and the subject-code rule have a test; rejected rows stay in the sheet.",
                (T_SAFE + "SessionTest.test_stable_pair_is_accepted_with_mean_reference",
                 T_SAFE + "SessionTest.test_unstable_reference_is_rejected",
                 T_SAFE + "SessionTest.test_recovery_reference_is_interpolated_in_time_and_not_refused",
                 T_SAFE + "SessionTest.test_sheet_of_another_version_is_not_extended",
                 T_SAFE + "SessionTest.test_movement_absence_and_second_person_are_rejected",
                 T_SAFE + "SessionTest.test_sheet_keeps_rejected_rows_and_refuses_names")),
    Requirement("SRS-BP-008", "Model training reproducibility",
                "Training resumes from a checkpoint after an interruption and refuses a checkpoint made with "
                "different data or settings.",
                "Resumed run equals the uninterrupted one; mismatched checkpoint is refused.",
                (T_BP + "WaveBPTest.test_checkpoint_resume_and_signature_guard",)),
    # ------------------------------------------------------------ security
    Requirement("SRS-SEC-001", "Network input validation",
                "Accept raw-data datagrams only from the DCA1000's address and only when well formed; ignore "
                "everything else without affecting the measurement.",
                "Foreign-source, truncated, oversized and odd-length datagrams are rejected; random input never raises.",
                (T_SAFE + "SecurityTest.test_only_well_formed_packets_from_the_dca1000",
                 T_SAFE + "SecurityTest.test_assembler_survives_random_input")),
    Requirement("SRS-SEC-002", "Model integrity",
                "Hash every model file at start; refuse a file that differs from its registered digest and mark "
                "an unregistered one as unverified.",
                "verified / unlisted / modified are told apart; a modified file is not usable.",
                (T_SAFE + "SecurityTest.test_model_integrity_states",)),
    Requirement("SRS-SEC-003", "Audit trail",
                "Write session start / end, software and model identity, every blood-pressure value and every "
                "withheld measurement to an append-only log whose records are chained by SHA-256.",
                "An edited, removed or inserted record is detected at its line.",
                (T_SAFE + "SecurityTest.test_audit_chain_detects_tampering", T_SAFE + "LiveSafetyTest.test_bp_is_withheld_when_conditions_fail")),
    Requirement("SRS-SEC-004", "Personal data",
                "Store no name or identifier of a person; a session is labelled by an operator-supplied code.",
                "Inspection of the record formats (recording meta, audit log, session CSV).", protocol="IN-01"),
    Requirement("SRS-SEC-006", "Static security analysis",
                "Check every source file for code-injection, unsafe-deserialisation, shell, open-socket, "
                "bare-except, credential and plain-http constructs; the release has no open finding.",
                "The checker detects each construct in a test; the source tree has zero open findings.",
                (T_SAFE + "StaticAnalysisTest.test_rules_detect_their_constructs",
                 T_SAFE + "StaticAnalysisTest.test_source_tree_has_no_open_finding")),
    Requirement("SRS-SEC-005", "Software bill of materials",
                "List every third-party component with name, version and licence.",
                "The SBOM contains the runtime dependencies with their installed versions.",
                (T_SAFE + "DossierTest.test_sbom_and_generated_documents",)),
    # ------------------------------------------------------------ labelling
    Requirement("SRS-LBL-001", "Identification and notice",
                "Show the software version, the regulatory status and the limits of the output on the live "
                "screen, the console and in every audit record of a session.",
                "The notice names the investigational status and the need to confirm with a cuff device.",
                (T_SAFE + "LabelingTest.test_notice_identification_and_status",)),
)

BY_ID = {r.id: r for r in REQUIREMENTS}
