"""Arms of the study (protocol of 2026-11-02, sections 5-9, 11-13), all on the same windows, representation and
model (bpstudy.model), only the use of the labels changes:

    A        L_anchor                                        measured readings only (the mandatory baseline)
    A_aug    L_anchor, STRONG augmentation                   control: augmentation without a teacher
    A_delta  L_anchor + DELTA * L_delta                      ablation: change between the two ends of an interval
    B        L_anchor + BETA * L_weak                        + linearly interpolated labels (an assumption)
    C        L_anchor + lambda(e) L_con, STRONG augmentation radar-only mean teacher on the interior windows
    D        L_anchor + BETA * L_weak + lambda(e) L_con      only after A, B, C

l(y_hat, y) = 1/2 sum_d |y_hat_d - y_d| (mmHg). Every loss is averaged within a session, then over the sessions of
a subject, then over subjects. L_con = 1/2 sum_d ((y_student - y_teacher) / sigma_d)^2, sigma_d = subject-balanced
SD of the measured training labels (floor 1 mmHg). Teacher: a copy of the student after WARMUP steps of the
supervised loss (A: L_anchor; D: L_anchor + BETA L_weak), eval mode, no gradient, EMA of the parameters and the
BatchNorm buffers after every optimizer step; its input is the WEAK augmentation, the student's the STRONG one.
lambda(e) = LAMBDA_MAX clip((e - WARMUP) / RAMP, 0, 1).

LOCKED before any run (there is no validation subject with two training subjects or fewer, so nothing is tuned and
the checkpoint is the last step): AdamW lr 1e-3, weight decay 1e-2, no scheduler, STEPS optimizer steps, every step
all anchor windows of the training sessions + up to INTERIOR interior windows per session; BETA = 1, LAMBDA_MAX = 1,
GAMMA = 0.99, WARMUP = RAMP = 200 steps, DELTA = 1. Seeds 0, 1, 2. No evaluation on the test partition before the
last step.

Metrics only on measured labels of the test partition: per subject the mean over sessions of the mean over its
anchors; start and end apart; the error of the change between the first and the last anchor of a session; the
constant baselines (subject-balanced mean / median of the measured training labels). Never against weak labels.
"""
from __future__ import annotations

import torch  # first: on this PC torch fails to load (WinError 1114) once numpy / pandas are loaded
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from radarpipe.bpstudy.model import STRONG, WEAK, MapNet, augment, ema_update, standardise

LR, WD, STEPS, INTERIOR = 1e-3, 1e-2, 600, 32
BETA, LAMBDA_MAX, GAMMA, WARMUP, RAMP, DELTA = 1.0, 1.0, 0.99, 200, 200, 1.0
SIGMA_FLOOR = 1.0
ARMS = {"A": {}, "A_aug": {"aug": STRONG}, "A_delta": {"delta": DELTA}, "B": {"beta": BETA},
        "C": {"aug": STRONG, "teacher": True}, "D": {"beta": BETA, "aug": STRONG, "teacher": True},
        # representation (PLAN.md; Parralejo REPORT 2-3): which map, which cells, how it is standardised
        "A_low": {"cells": "low"}, "A_snorm": {"snorm": True}, "A_logf": {"maps": "logf"}, "A_hrn": {"maps": "hrn"},
        "A_beam": {"maps": "beam"}, "A_relmod": {"maps": "relmod"}, "A_align": {"maps": "align"},
        # training recipe of the best40 CNN-SBP and the ones that hurt at 10 Hz
        "A_sbp": {"w": (1.0, 0.0)}, "A_sbp_logf": {"w": (1.0, 0.0), "maps": "logf"},
        "A_sbp_hrn": {"w": (1.0, 0.0), "maps": "hrn"},
        "A_swa": {"swa": 200}, "A_pre": {"pretrain": 300}, "A_pre_swa": {"pretrain": 300, "swa": 200},
        "A_cls": {"cls": True}, "A_avg": {"avg_target": True}, "A_cmix": {"cmix": True},
        "A_wide": {"width": 2}, "A_drop5": {"drop": 0.5}, "A_long": {"steps": 1600},
        # unsupervised adaptation to the test subject's RADAR (never its labels); transductive, reported as such
        "C_uda": {"aug": STRONG, "teacher": True, "uda": True}, "A_dann": {"dann": 0.1},
        "A_dann_snorm": {"dann": 0.1, "snorm": True},
        # self-supervised pre-training on unlabeled radar (6 more people, bpstudy.unlabeled), then the A recipe
        "S_pre": {"ssl": "people", "pretrain": 600}, "S_pre_tta": {"ssl": "people", "pretrain": 600, "tta": True},
        "S_recon": {"ssl": "recon", "pretrain": 600}, "S_pre_aug": {"ssl": "people", "pretrain": 600, "aug": STRONG},
        # pseudo-labels: a teacher run of arm A labels unlabeled windows (label_type teacher_pseudo, weight PL_WEIGHT)
        "S_pl": {"pl": "own"}, "S_pl_all": {"pl": "all"}, "S_pre_pl": {"ssl": "people", "pretrain": 600, "pl": "own"},
        # physiological pre-training: the encoder first learns the Polar H10 heart rate of the unlabeled Data Recorder
        # windows (6 people, never the test subject's belt), then the A recipe on the measured BP anchors
        "S_h10": {"ssl": "h10", "pretrain": 600}, "S_h10_aug": {"ssl": "h10", "pretrain": 600, "aug": STRONG}}
PL_WEIGHT = 0.5
DANN_EXTRA = 16                                                            # windows per domain per step (A_dann)
CENTERS = np.arange(80.0, 195.0, 5.0)                                     # SBP bins of the distributional head (A_cls)
TARGETS = ("sbp", "dbp")


def code_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:12]


def balanced_stats(A: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Mean and SD of the measured labels with every subject (and every session in it) weighted alike."""
    per_session = A.groupby(["subject_id", "session_id"])[list(TARGETS)]
    mean = per_session.mean().groupby(level=0).mean().mean().to_numpy()
    sq = A.assign(**{t: (A[t] - mean[k]) ** 2 for k, t in enumerate(TARGETS)})
    var = sq.groupby(["subject_id", "session_id"])[list(TARGETS)].mean().groupby(level=0).mean().mean().to_numpy()
    return mean, np.maximum(np.sqrt(var), SIGMA_FLOOR)


def _balanced(values: torch.Tensor, sessions: np.ndarray, subjects: np.ndarray) -> torch.Tensor:
    """Mean within each session, then over the sessions of a subject, then over subjects."""
    per_subject = []
    for subj in np.unique(subjects):
        ses = [values[torch.tensor(np.flatnonzero((subjects == subj) & (sessions == s)))].mean()
               for s in np.unique(sessions[subjects == subj])]
        per_subject.append(torch.stack(ses).mean())
    return torch.stack(per_subject).mean()


def train_one(study: Path, arm: str, seed: int, out_root: Path) -> Path:
    cfg = ARMS[arm]
    M = pd.read_csv(study / "manifest.csv")
    kind = cfg.get("maps", "abs")
    X = np.load(study / "windows.npz")["maps"] if kind == "abs" else np.load(study / "variants.npz")[kind]
    n_study = len(M)
    if cfg.get("ssl") or cfg.get("pl") == "all":                          # + the unlabeled recordings, never scored
        U = np.load(study / "unlabeled.npz")
        h10 = np.r_[np.full(n_study, np.nan), U["h10_hr"] if "h10_hr" in U.files else np.full(len(U["maps"]), np.nan)]
        X = np.concatenate([X, U["maps"]])
        M = pd.concat([M, pd.DataFrame({"row": np.arange(n_study, n_study + len(U["maps"])), "split": "unlabeled",
                                        "subject_id": U["person"], "session_id": U["recording"], "label_type": "none",
                                        "radar_center": U["centre_s"], "quality_flags": np.nan})], ignore_index=True)
    if cfg.get("cells") == "low":                                         # best40's 0-5 Hz cells only
        X = X[..., :30]
    protocol = json.loads((study / "protocol.json").read_text(encoding="utf-8"))
    train = (M.split == "train").to_numpy()
    Xz, mu, sd = standardise(X, train)
    if cfg.get("snorm"):                                                   # every session by its own radar, no labels
        for ses in M.session_id.unique():
            m = (M.session_id == ses).to_numpy()
            Xz[m], _, _ = standardise(X[m], np.ones(m.sum(), bool))
    A = M[train & M.label_type.str.startswith("measured")]
    I = M[train & (M.label_type == "interpolated_weak")]
    if cfg.get("pl"):                                                      # teacher_pseudo labels from a run of arm A
        teacher_run = train_one(study, "A", seed, out_root / "_teachers")
        T = pd.read_csv(teacher_run / "predictions.csv")
        pool = M[(M.split == "train") & ~M.label_type.str.startswith("measured") & M.quality_flags.isna()]
        if cfg["pl"] == "all":
            pool = pd.concat([pool, M[M.split == "unlabeled"]])
            T = pd.concat([T, _predict_rows(teacher_run, X[M.split.to_numpy() == "unlabeled"],
                                            M[M.split == "unlabeled"].row.to_numpy())])
        P_ = T.set_index("row")
        I = pool.assign(sbp=P_.loc[pool.row, "p_sbp"].to_numpy(), dbp=P_.loc[pool.row, "p_dbp"].to_numpy(),
                        label_type="teacher_pseudo")
        cfg = dict(cfg, beta=PL_WEIGHT, teacher_run=teacher_run.name)
    if cfg.get("uda"):                                                     # + the test subject's clean windows, unlabeled
        U = M[~train & M.quality_flags.isna()].assign(**{t: np.nan for t in TARGETS})
        I = pd.concat([I, U], ignore_index=True)
    ym, ys = balanced_stats(A)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    dev = "cpu"
    Xt = torch.tensor(Xz, device=dev)
    sd_t = torch.tensor(sd.astype(np.float32), device=dev)
    ym_t, ys_t = torch.tensor(ym, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)
    steps = int(cfg.get("steps", STEPS))
    w_t = torch.tensor(cfg.get("w", (1.0, 1.0)), dtype=torch.float32)
    n_out = len(CENTERS) + 1 if cfg.get("cls") else 2
    student = MapNet(X.shape[1], drop=cfg.get("drop", 0.3), width=cfg.get("width", 1), outputs=n_out).to(dev)
    cz = torch.tensor((CENTERS - ym[0]) / ys[0], dtype=torch.float32)
    domain_head = None
    if cfg.get("dann"):
        domain_head = torch.nn.Sequential(torch.nn.Linear(student.head[1].in_features, 32), torch.nn.GELU(), torch.nn.Linear(32, 1))

    def to_mmhg(out: torch.Tensor) -> torch.Tensor:
        """Network output -> (SBP, DBP) mmHg for every arm's head."""
        if cfg.get("cls"):                                               # expected SBP of the bin distribution
            z = torch.stack([(torch.softmax(out[:, :-1], -1) * cz).sum(-1), out[:, -1]], 1)
        elif cfg.get("avg_target"):                                      # one common BP factor for both
            z = out[:, :1].repeat(1, 2)
        else:
            z = out
        return z * ys_t + ym_t
    teacher = None
    opt = torch.optim.AdamW(list(student.parameters()) + ([] if domain_head is None else list(domain_head.parameters())),
                            lr=LR, weight_decay=WD)
    ya = torch.tensor(A[list(TARGETS)].to_numpy(np.float32))
    a_rows, a_ses, a_sub = A.row.to_numpy(), A.session_id.to_numpy(), A.subject_id.to_numpy()
    # intervals for L_delta: consecutive anchors of a session that bound interior windows
    pairs = []
    for (ses, b0, b1), _ in I.groupby(["session_id", "bp_start", "bp_end"]):
        i0 = np.flatnonzero((a_ses == ses) & (A.reading_id.to_numpy() == b0))
        i1 = np.flatnonzero((a_ses == ses) & (A.reading_id.to_numpy() == b1))
        if len(i0) and len(i1):
            pairs.append((int(i0[0]), int(i1[0])))
    log = []
    t0 = time.time()
    if cfg.get("ssl") == "people":                                         # InfoNCE, positives = the same person
        pool = (M.split.isin(["train", "unlabeled"] + (["test"] if cfg.get("tta") else []))).to_numpy()
        _pretrain_people(student, Xt, M.subject_id.astype(str).str.lower().to_numpy(), pool, int(cfg["pretrain"]), rng, gen)
    elif cfg.get("ssl") == "h10":                                          # regress the belt's heart rate first
        _pretrain_h10(student, Xt, h10, int(cfg["pretrain"]), rng, gen)
    elif cfg.get("ssl") == "recon":                                        # masked-map reconstruction
        _pretrain_recon(student, Xt, (M.split.isin(["train", "unlabeled"])).to_numpy(), int(cfg["pretrain"]), rng)
    elif cfg.get("pretrain"):                                              # contrastive pre-training (InfoNCE)
        _pretrain(student, Xt, M, train, int(cfg["pretrain"]), rng, gen)
    swa, n_swa = None, 0
    for step in range(steps):
        student.train()
        rows = list(a_rows)
        use_interior = (cfg.get("beta") or cfg.get("teacher")) and len(I)
        if use_interior:
            pick = np.concatenate([rng.choice(g.row.to_numpy(), min(INTERIOR, len(g)), replace=False)
                                   for _, g in I.groupby("session_id")])
            rows += list(pick)
        xb = Xt[torch.tensor(rows)]
        xin = augment(xb, cfg.get("aug", {}), sd_t, gen)
        ya_b = ya
        if cfg.get("cmix") and rng.random() < 0.5:                         # C-Mixup of anchors with a similar SBP
            ys_np = ya.numpy()[:, 0]
            Pm = np.exp(-((ys_np[:, None] - ys_np[None]) ** 2) / (2 * 8.0 ** 2))
            np.fill_diagonal(Pm, 0)
            Pm /= Pm.sum(1, keepdims=True)
            part = np.array([rng.choice(len(ys_np), p=Pm[i]) for i in range(len(ys_np))])
            lam_m = torch.tensor(rng.beta(2, 2, len(part)), dtype=torch.float32)
            xin = xin.clone()
            xin[:len(a_rows)] = lam_m.view(-1, 1, 1, 1) * xin[:len(a_rows)] + (1 - lam_m.view(-1, 1, 1, 1)) * xin[part]
            ya_b = lam_m[:, None] * ya + (1 - lam_m[:, None]) * ya[part]
        out_raw = student(xin)
        pred = to_mmhg(out_raw)                                             # mmHg
        pa = pred[:len(a_rows)]
        if cfg.get("cls"):                                                  # soft bins for SBP, L1 for DBP
            tgt = torch.softmax(-((((ya_b[:, :1] - ym_t[0]) / ys_t[0]) - cz[None]) ** 2) / (2 * (8.0 / ys[0]) ** 2), -1)
            l_cls = -(tgt * torch.log_softmax(out_raw[:len(a_rows), :-1], -1)).sum(-1)
            l_anchor = _balanced(0.5 * l_cls * float(ys[0]) + 0.5 * (pa[:, 1] - ya_b[:, 1]).abs(), a_ses, a_sub)
        else:
            l_anchor = _balanced(0.5 * ((pa - ya_b).abs() * w_t).sum(1), a_ses, a_sub)
        loss, parts = l_anchor, {"anchor": l_anchor.item()}
        if use_interior:
            Ib = I.set_index("row").loc[pick]
            pi = pred[len(a_rows):]
            i_ses, i_sub = Ib.session_id.to_numpy(), Ib.subject_id.to_numpy()
            if cfg.get("beta"):
                yw = torch.tensor(Ib[list(TARGETS)].to_numpy(np.float32))
                lab = ~torch.isnan(yw[:, 0])
                l_weak = _balanced(0.5 * (pi[lab] - yw[lab]).abs().sum(1), i_ses[lab.numpy()], i_sub[lab.numpy()])
                loss = loss + cfg["beta"] * l_weak
                parts["weak"] = l_weak.item()
            if cfg.get("teacher") and step >= WARMUP:
                lam = LAMBDA_MAX * float(np.clip((step - WARMUP) / RAMP, 0, 1))
                with torch.no_grad():
                    teacher.eval()
                    pt = teacher(augment(xb[len(a_rows):], WEAK, sd_t, gen)) * ys_t + ym_t
                l_con = _balanced(0.5 * (((pi - pt) / ys_t) ** 2).sum(1), i_ses, i_sub)
                loss = loss + lam * l_con
                parts["con"], parts["lambda"] = l_con.item(), lam
        if cfg.get("dann"):                                                # gradient reversal on the embedding
            src = M[train & M.quality_flags.isna()].row.to_numpy()
            tgt = M[~train & M.quality_flags.isna()].row.to_numpy()
            dr = np.r_[rng.choice(src, DANN_EXTRA), rng.choice(tgt, DANN_EXTRA)]
            xd = augment(Xt[torch.tensor(dr)], cfg.get("aug", {}), sd_t, gen)
            h = _Reverse.apply(student.embed(xd), float(cfg["dann"]) * float(np.clip(step / RAMP, 0, 1)))
            dom = torch.tensor([0.0] * DANN_EXTRA + [1.0] * DANN_EXTRA)
            l_dom = torch.nn.functional.binary_cross_entropy_with_logits(domain_head(h)[:, 0], dom)
            loss = loss + l_dom
            parts["domain"] = l_dom.item()
        if cfg.get("delta") and pairs:
            i0, i1 = map(list, zip(*pairs))
            dpred, dtrue = pa[i1] - pa[i0], ya[i1] - ya[i0]
            l_delta = (0.5 * (dpred - dtrue).abs().sum(1)).mean()
            loss = loss + cfg["delta"] * l_delta
            parts["delta"] = l_delta.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if cfg.get("swa") and step >= steps - cfg["swa"] and step % 10 == 0:   # weight averaging (best40 round 92)
            now = {k: v.detach().clone().float() for k, v in student.state_dict().items()}
            if swa is None:
                swa = now
            else:
                for k in swa:
                    if swa[k].dtype.is_floating_point:
                        swa[k] += (now[k] - swa[k]) / (n_swa + 1)
            n_swa += 1
        if cfg.get("teacher"):
            if step + 1 == WARMUP:                                         # warm-up done: the teacher starts as a copy
                teacher = copy.deepcopy(student)
                for p in teacher.parameters():
                    p.requires_grad_(False)
            elif teacher is not None:
                ema_update(teacher, student, GAMMA)
        if step % 10 == 0 or step == steps - 1:
            log.append({"step": step, "total": loss.item(), **parts})
    if swa is not None:                                                    # averaged weights, BatchNorm refreshed
        student.load_state_dict({k: v.to(student.state_dict()[k].dtype) for k, v in swa.items()})
        student.train()
        with torch.no_grad():
            for _ in range(20):
                student(Xt[torch.tensor(a_rows)])
    # ---------------------------------------------------------------- predictions (last step = the checkpoint)
    student.eval()
    with torch.no_grad():
        P = np.concatenate([to_mmhg(student(Xt[i:i + 256])).numpy() for i in range(0, len(Xt), 256)])
        PT = None if teacher is None else np.concatenate([to_mmhg(teacher(Xt[i:i + 256])).numpy()
                                                          for i in range(0, len(Xt), 256)])
    if float(w_t[1]) == 0:                                                 # SBP-only loss: no DBP is claimed
        P[:, 1] = ym[1]
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{arm}_seed{seed}"
    out = out_root / run_id
    out.mkdir(parents=True)
    keep = (M.split != "unlabeled").to_numpy()                             # unlabeled recordings are never scored
    M, P = M[keep].reset_index(drop=True), P[keep]
    PT = None if PT is None else PT[keep]
    if cfg.get("pl"):                                                      # the pseudo labels, apart from every true one
        I[["row", "subject_id", "session_id", "radar_center", "sbp", "dbp", "label_type"]].to_csv(out / "pseudo_labels.csv", index=False)
    pred = M.copy()
    measured = pred.label_type.str.startswith("measured")
    weak = pred.label_type == "interpolated_weak"
    for t in TARGETS:                                                      # measured and weak labels kept apart
        pred[f"y_{t}"] = pred[t].where(measured)
        pred[f"weak_{t}"] = pred[t].where(weak)
    pred = pred.drop(columns=list(TARGETS))
    pred["p_sbp"], pred["p_dbp"] = P[:, 0], P[:, 1]
    if PT is not None:
        pred["teacher_sbp"], pred["teacher_dbp"] = PT[:, 0], PT[:, 1]
    pred.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(log).to_csv(out / "losses.csv", index=False)
    metrics = evaluate(pred, ym, A)
    config = {"run_id": run_id, "arm": arm, "seed": seed, "code_hash": code_hash(), "split_hash": protocol["split_hash"],
              "split": protocol["split"], "study": str(study), "arm_config": {k: v for k, v in cfg.items()},
              "locked": {"lr": LR, "weight_decay": WD, "optimizer": "AdamW", "scheduler": None, "steps": steps,
                         "interior_per_session": INTERIOR, "beta": BETA, "lambda_max": LAMBDA_MAX, "gamma": GAMMA,
                         "warmup": WARMUP, "ramp": RAMP, "delta": DELTA, "checkpoint": "last step (no validation subject)"},
              "label_mean": ym.tolist(), "label_sd": ys.tolist(), "seconds": round(time.time() - t0, 1),
              "status": "complete"}
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save({"state": student.state_dict(), "mu": mu, "sd": sd, "ym": ym, "ys": ys}, out / "student.pt")
    if teacher is not None:
        torch.save({"state": teacher.state_dict(), "mu": mu, "sd": sd, "ym": ym, "ys": ys}, out / "teacher.pt")
    plot_sessions(pred, study, out)
    return out


class _Reverse(torch.autograd.Function):
    """Identity forward, gradient x (-weight) backward (Ganin & Lempitsky 2015)."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.weight * grad, None


def _predict_rows(run: Path, X: np.ndarray, rows: np.ndarray) -> pd.DataFrame:
    """Predictions of a saved student on maps that were not in its study table (the unlabeled recordings)."""
    ck = torch.load(run / "student.pt", weights_only=False)  # static-ok: written by this module (numpy arrays in it)
    net = MapNet(X.shape[1])
    net.load_state_dict(ck["state"])
    net.eval()
    Xz = np.clip((X - ck["mu"]) / ck["sd"], -6, 6).astype(np.float32)
    with torch.no_grad():
        P = net(torch.tensor(Xz)).numpy() * ck["ys"] + ck["ym"]
    return pd.DataFrame({"row": rows, "p_sbp": P[:, 0], "p_dbp": P[:, 1]})


def _pretrain_people(net, Xt, person: np.ndarray, pool: np.ndarray, steps: int, rng, gen) -> None:
    """best40 InfoNCE: a positive pair = two windows of the same person, the other people of the batch the
    negatives; noise N(0, 0.1^2); radar only."""
    proj = torch.nn.Sequential(torch.nn.Linear(net.head[1].in_features, 64), torch.nn.GELU(), torch.nn.Linear(64, 32))
    opt = torch.optim.AdamW(list(net.encoder.parameters()) + list(proj.parameters()), lr=1e-3, weight_decay=1e-2)
    idx = np.flatnonzero(pool)
    by_p = {p: idx[person[idx] == p] for p in np.unique(person[idx])}
    people = list(by_p)
    net.train()
    for _ in range(steps):
        ps = rng.choice(people, min(len(people), 8), replace=False)
        a_ = np.array([rng.choice(by_p[p]) for p in ps for _k in range(4)])
        b_ = np.array([rng.choice(by_p[p]) for p in ps for _k in range(4)])
        lab = np.repeat(np.arange(len(ps)), 4)
        xa = Xt[torch.tensor(a_)]
        xb = Xt[torch.tensor(b_)]
        za = torch.nn.functional.normalize(proj(net.embed(xa + 0.1 * torch.randn(xa.shape, generator=gen))), dim=1)
        zb = torch.nn.functional.normalize(proj(net.embed(xb + 0.1 * torch.randn(xb.shape, generator=gen))), dim=1)
        same = torch.tensor(lab[:, None] == lab[None], dtype=torch.float32)
        logits = za @ zb.T / 0.2                                          # several positives per row (same person)
        loss = -(torch.log_softmax(logits, 1) * same / same.sum(1, keepdim=True)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def _pretrain_h10(net, Xt, hr: np.ndarray, steps: int, rng, gen) -> None:
    """Supervised physiological pre-training: windows with a Polar H10 heart rate (radar_t of the beats, report delay
    taken off, bpstudy.quality); a separate head regresses the standardised rate (Huber); the head is dropped and
    the encoder kept for the BP fine-tuning. Noise N(0, 0.05^2) on the maps."""
    idx = np.flatnonzero(np.isfinite(hr))
    y = torch.tensor(((hr[idx] - hr[idx].mean()) / (hr[idx].std() + 1e-9)).astype(np.float32))
    head = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(net.head[1].in_features, 32), torch.nn.GELU(), torch.nn.Linear(32, 1))
    opt = torch.optim.AdamW(list(net.encoder.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-2)
    net.train()
    for _ in range(steps):
        pick = rng.choice(len(idx), min(64, len(idx)), replace=False)
        x = Xt[torch.tensor(idx[pick])]
        x = x + 0.05 * torch.randn(x.shape, generator=gen)
        loss = torch.nn.functional.huber_loss(head(net.embed(x))[:, 0], y[torch.tensor(pick)])
        opt.zero_grad()
        loss.backward()
        opt.step()


def _pretrain_recon(net, Xt, pool: np.ndarray, steps: int, rng) -> None:
    """best40 round 153: masked-map reconstruction (30 % of the bin x cell positions hidden), decoder discarded."""
    C = Xt.shape[1]
    w = net.head[1].in_features
    dec = torch.nn.Sequential(torch.nn.ConvTranspose2d(w, 32, 2, stride=2), torch.nn.GELU(), torch.nn.ConvTranspose2d(32, C, 2, stride=2))
    opt = torch.optim.AdamW(list(net.encoder.parameters()) + list(dec.parameters()), lr=1e-3, weight_decay=1e-2)
    idx = np.flatnonzero(pool)
    net.train()
    for _ in range(steps):
        x = Xt[torch.tensor(rng.choice(idx, 64))]
        keep = (torch.rand(x.shape[0], 1, x.shape[2], x.shape[3]) > 0.3).float()
        rec = dec(net.encoder(x * keep))
        rec = torch.nn.functional.interpolate(rec, size=x.shape[2:], mode="nearest")
        m = (1 - keep).expand_as(x)
        loss = (((rec - x) ** 2) * m).sum() / (m.sum() + 1e-6)
        opt.zero_grad()
        loss.backward()
        opt.step()


def _pretrain(net, Xt, M, train, steps: int, rng, gen) -> None:
    """InfoNCE (best40 5.1a), adapted: with one training subject the 'same person' positive pair of best40 says
    nothing, so a positive pair is two windows of the same training session 10-20 s apart; the other pairs of the
    batch are the negatives. Noise N(0, 0.1^2) on both views. Training windows only (no labels used)."""
    proj = torch.nn.Sequential(torch.nn.Linear(net.head[1].in_features, 64), torch.nn.GELU(), torch.nn.Linear(64, 32))
    opt = torch.optim.AdamW(list(net.encoder.parameters()) + list(proj.parameters()), lr=1e-3, weight_decay=1e-2)
    T = M[train]
    by_ses = {s: g.sort_values("radar_center") for s, g in T.groupby("session_id")}
    net.train()
    for _ in range(steps):
        a_, b_ = [], []
        for _k in range(32):
            g = by_ses[rng.choice(list(by_ses))]
            i = int(rng.integers(0, len(g) - 2))
            a_.append(int(g.row.iloc[i]))
            b_.append(int(g.row.iloc[i + int(rng.integers(1, 3))]))
        xa = Xt[torch.tensor(a_)]
        xb = Xt[torch.tensor(b_)]
        xa = xa + 0.1 * torch.randn(xa.shape, generator=gen)
        xb = xb + 0.1 * torch.randn(xb.shape, generator=gen)
        za = torch.nn.functional.normalize(proj(net.embed(xa)), dim=1)
        zb = torch.nn.functional.normalize(proj(net.embed(xb)), dim=1)
        lbl = torch.arange(len(a_))
        loss = 0.5 * (torch.nn.functional.cross_entropy(za @ zb.T / 0.2, lbl) +
                      torch.nn.functional.cross_entropy(zb @ za.T / 0.2, lbl))
        opt.zero_grad()
        loss.backward()
        opt.step()


def evaluate(pred: pd.DataFrame, ym: np.ndarray, A_train: pd.DataFrame) -> dict:
    """Metrics on the measured labels (section 11), per partition, with the constant baselines."""
    med = A_train.groupby(["subject_id", "session_id"])[list(TARGETS)].median().groupby(level=0).median().median().to_numpy()
    out = {}
    for split in ("train", "test"):
        P = pred[(pred.split == split) & pred.label_type.str.startswith("measured")]
        if P.empty:
            continue
        res = {}
        for name, guess in (("model", None), ("baseline_mean", ym), ("baseline_median", med)):
            per_subject, ends, deltas = {}, {"start": [], "end": []}, []
            for (subj, ses), g in P.groupby(["subject_id", "session_id"]):
                g = g.sort_values("radar_center")
                p = g[["p_sbp", "p_dbp"]].to_numpy() if guess is None else np.tile(guess, (len(g), 1))
                y = g[["y_sbp", "y_dbp"]].to_numpy()
                err = np.abs(p - y)
                per_subject.setdefault(subj, []).append(err.mean(0))
                ends["start"].append(err[0])
                ends["end"].append(err[-1])
                if len(g) >= 2:
                    deltas.append(np.abs((p[-1] - p[0]) - (y[-1] - y[0])))
            subj_mae = {s: np.mean(v, 0) for s, v in per_subject.items()}
            mae = np.mean(list(subj_mae.values()), 0)
            res[name] = {"mae_sbp": float(mae[0]), "mae_dbp": float(mae[1]),
                         "start_mae": np.mean(ends["start"], 0).round(3).tolist(), "end_mae": np.mean(ends["end"], 0).round(3).tolist(),
                         "change_error": np.mean(deltas, 0).round(3).tolist() if deltas else None,
                         "per_subject": {s: v.round(3).tolist() for s, v in subj_mae.items()}}
        res["n_subjects"] = int(P.subject_id.nunique())
        res["n_anchors"] = int(len(P))
        res["note"] = ("in-sample: the training anchors, a fit diagnostic, not generalisation" if split == "train" else
                       "held-out subject(s); with one test subject no bootstrap CI over subjects can be computed")
        out[split] = res
    return out


def plot_sessions(pred: pd.DataFrame, study: Path, out: Path) -> None:
    """One picture per session: window predictions, the Omron readings (cuff interval as a bar, representative
    time as a marker), their linear interpolation labelled as an assumption, flagged windows shaded."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = pd.read_csv(study / "readings.csv")
    for ses, g in pred.groupby("session_id"):
        r = R[R.session_id == ses].sort_values("t_rep")
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        for ax, t, colour in zip(axes, TARGETS, ("#c0392b", "#2a78d6")):
            for _, w in g[g.quality_flags.fillna("").str.contains("cuff|exercise")].iterrows():
                ax.axvspan(w.radar_start, w.radar_end, color="#eeeeee", lw=0, zorder=0)
            ax.plot(g.radar_center, g[f"p_{t}"], "-o", ms=3, color=colour, label="radar prediction (per 30-s window)")
            if f"teacher_{t}" in g:
                ax.plot(g.radar_center, g[f"teacher_{t}"], ":", color=colour, alpha=0.6, label="teacher")
            ax.plot(r.t_rep, r[t], "--", color="#898781", label="linear interpolation (ASSUMPTION, not measured)")
            for _, x in r.iterrows():
                hi = x.cuff_end_time if pd.notna(x.cuff_end_time) else x.cuff_start_time + 40
                ax.plot([x.cuff_start_time, hi], [x[t], x[t]], color="#eb6834", lw=3)
            ax.plot(r.t_rep, r[t], "s", color="#eb6834", ms=9, label="Omron (measured)")
            anchors = g[g.label_type.str.startswith("measured")]
            ax.plot(anchors.radar_center, anchors[f"p_{t}"], "D", mfc="none", mec="k", ms=10, label="anchor window")
            ax.set_ylabel(f"{t.upper()} (mmHg)")
            ax.grid(alpha=0.3)
        axes[0].set_title(f"{ses} ({g.split.iloc[0]}) - grey: windows with cuff / exercise")
        axes[0].legend(fontsize=8, loc="best")
        axes[1].set_xlabel("time from radar frame 0 (s)")
        fig.tight_layout()
        fig.savefig(out / f"session_{ses}.png", dpi=110)
        plt.close(fig)


def augmentation_figure(study: Path, out: Path, seed: int = 0) -> Path:
    """The check of section 10: one training map as it is, with the WEAK and with the STRONG augmentation (three
    draws), antenna 0 and the antenna mean, in the standardised units the model sees."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M = pd.read_csv(study / "manifest.csv")
    X = np.load(study / "windows.npz")["maps"]
    train = (M.split == "train").to_numpy()
    Xz, _, sd = standardise(X, train)
    row = int(M[train & M.label_type.str.startswith("measured")].row.iloc[0])
    x = torch.tensor(Xz[row:row + 1])
    sd_t = torch.tensor(sd.astype(np.float32))
    gen = torch.Generator().manual_seed(seed)
    shown = [("as is", x)] + [("weak", augment(x, WEAK, sd_t, gen))] +             [(f"strong #{k + 1}", augment(x, STRONG, sd_t, gen)) for k in range(3)]
    fig, axes = plt.subplots(2, len(shown), figsize=(3.2 * len(shown), 6), sharey=True)
    for c, (name, v) in enumerate(shown):
        v = v[0].numpy()
        for r, (img, what) in enumerate(((v[0], "antenna 0"), (v.mean(0), "antenna mean"))):
            axes[r, c].imshow(img, aspect="auto", origin="lower", vmin=-3, vmax=3, cmap="RdBu_r")
            axes[r, c].set_title(f"{name} - {what}", fontsize=9)
            axes[r, c].axvline(29.5, color="k", lw=0.8)                       # 5 Hz: best40 cells | log cells
    for ax in axes[-1]:
        ax.set_xlabel("cell (0-29: 0-5 Hz; 30-47: 5-100 Hz log)")
    for ax in axes[:, 0]:
        ax.set_ylabel("range bin")
    fig.suptitle(f"augmentations on window {row} (z units; WEAK {WEAK}; STRONG {STRONG})", fontsize=10)
    fig.tight_layout()
    path = out / "augmentation_check.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def summary(runs: list[Path], out: Path) -> pd.DataFrame:
    """Mean / SD over seeds per arm of the test metrics, all runs listed (no best seed picked)."""
    rows = []
    for r in runs:
        cfg = json.loads((r / "config.json").read_text(encoding="utf-8"))
        met = json.loads((r / "metrics.json").read_text(encoding="utf-8"))
        for part in ("test", "train"):
            if part in met:
                for name in ("model", "baseline_mean", "baseline_median"):
                    m = met[part][name]
                    rows.append({"run_id": cfg["run_id"], "arm": cfg["arm"], "seed": cfg["seed"], "partition": part,
                                 "predictor": name, "mae_sbp": m["mae_sbp"], "mae_dbp": m["mae_dbp"],
                                 "start_sbp": m["start_mae"][0], "start_dbp": m["start_mae"][1],
                                 "end_sbp": m["end_mae"][0], "end_dbp": m["end_mae"][1],
                                 "change_sbp": (m["change_error"] or [None, None])[0],
                                 "change_dbp": (m["change_error"] or [None, None])[1]})
    S = pd.DataFrame(rows)
    S.to_csv(out / "all_runs.csv", index=False)
    agg = S.groupby(["partition", "predictor", "arm"])[["mae_sbp", "mae_dbp", "start_sbp", "start_dbp", "end_sbp",
                                                         "end_dbp", "change_sbp", "change_dbp"]].agg(["mean", "std"])
    agg.to_csv(out / "summary.csv")
    return agg
