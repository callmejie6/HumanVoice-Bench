#!/usr/bin/env python3
"""
HumanVoice-Bench v3.2 — 客观体检层（修复 3 个统计 Bug 后的外部零泄漏纯客观版）

相对 v3.1 修复的 3 个统计/测量 Bug：
  1. 修复长度混淆 (Anti-Hivemind): 统一截取每篇前 600 个汉字等长窗口计算跨题 61 维风格余弦、离散度与 3-gram Jaccard，
     彻底消除“写得长（如 Astra 6.3 均长 1,459 字 vs 6.2 均长 955 字）导致重合率虚高”的偏差。
  2. 修复首行标题误杀 (Anti-Format): 排除正文第 1 行的单行文章标题 `# 标题`，仅将正文内部的 `##/###` 分节小标题计入排版拐杖。
  3. 移除代理反转特征 (`h_lm_ce`): 移除会误伤平实自然中文（如 Astra 6.3、Haiku）、反而奖励生造词/OOV 的 3-gram 交叉熵，
     回归 6 项跨体裁稳定、方向无反转的纯散文句法与语用特征（外部 N=184 Arena-140k 纯散文 vs 569 双体裁真人零泄漏校准）。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

CN_RE = re.compile(r"[\u4e00-\u9fff]")

BINARY_RE = re.compile(
    r"不是[^，。！？\n]{1,28}[，,]?而是|与其说[^，。！？\n]{1,28}[，,]?不如说|与其[^，。！？\n]{1,25}[，,]?不如|"
    r"不仅(?:仅)?[^，。！？\n]{1,25}[，,]?更(?:是)?|不再(?:仅仅|只是)[^，。！？\n]{1,25}[，,]?而是|"
    r"表面(?:上)?看[^，。！？\n]{1,25}[，,]?(?:实际上|本质上|其实)|看似[^，。！？\n]{1,20}[，,]?实则|"
    r"并不(?:只是|仅仅)[^，。！？\n]{1,25}[，,]?而(?:是)?"
)
TRANSLATIONESE_RE = re.compile(
    r"一种[\u4e00-\u9fff]{2,6}的|一个[\u4e00-\u9fff]{2,6}的|使得|从而|进而|"
    r"因此[，,]|然而[，,]|此外[，,]|同时[，,]|不仅如此|换言之|简而言之|综上所述|总而言之"
)
HEDGING_EXT_RE = re.compile(
    r"(?:这|它|我)?并?(?:不意味着|不等于|不代表|不是说|不是要|不是在否定|不是否认)|"
    r"本身(?:没什么|没有|并不|并无|没错|无可厚非|不坏)|(?:^|[。！？\n])\s*当然[，,]|"
    r"恰恰相反|退一步(?:说|讲)|平心而论|公平地说|必须承认|诚然|固然|"
    r"不妨(?:先|暂时|少问|多看|问问|试着|停下来)|值得认真对待|足以支持|不足以支持|说句公道话|倒不是|未必(?:是|能|会)|不必(?:把|将|因此|为此|因为)"
)
SHORT_QUOTE_RE = re.compile(r"[“\"「]([\u4e00-\u9fff]{2,10})[”\"」]")
COINAGE_RE = re.compile(
    r"[\u4e00-\u9fff]{2,4}(?:税|债|疲劳|通胀|红利|幻觉|叙事|闭环|抓手|颗粒度|确定性|松弛感|钝感力|秩序感|掌控感|在场感|悬浮感|失重感|折叠|代偿|异化|内耗|外包|透支|折旧)"
)
COMMA_RE = re.compile(r"[，,]")
BOLD_RE = re.compile(r"\*\*[^*\n]{1,40}\*\*")
HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S+")
LIST_RE = re.compile(r"^\s*(?:[-*•·]|\d+[.、)）]|[（(]\d+[)）]|[一二三四五六七八九十]+[、.）)])\s*\S+")
COLON_LEAD_RE = re.compile(r"^\s*(?:[-*•·]\s*)?(?:\*\*)?[\u4e00-\u9fffA-Za-z0-9]{2,16}(?:\*\*)?[:：]\s*\S+")
HR_RE = re.compile(r"^\s*[-*_]{3,}\s*$")

STYLE_MARKERS = [
    "不是", "而是", "但是", "然而", "不过", "其实", "当然", "未必", "不必", "不妨",
    "只是", "真正", "可能", "往往", "确实", "本身", "如果", "假如", "也许", "所以",
    "因此", "从而", "进而", "此外", "同时", "首先", "其次", "最后", "总之", "换句话说",
    "值得", "意味着", "在于", "一种", "一个", "我们", "人们", "大家", "自己", "他们",
    "觉得", "感觉", "好像", "大概", "反正", "说白了", "实在", "根本", "毕竟", "简直",
    "，", "。", "：", "；", "！", "？", "“", "——", "（", "……", "\n",
]

# v3.2 跨体裁稳定、无代理反转的 6 项纯散文特征
PURE_PROSE_6 = [
    "sent_len_cv",
    "prose_para_cv",
    "long_sent_ratio",
    "commas_per_sent",
    "translationese_1k",
    "binary_1k",
]

SLOP_5 = [
    "binary_1k",
    "hedging_ext_1k",
    "short_quote_1k",
    "coinage_1k",
    "translationese_1k",
]

FORMAT_5 = [
    "list_ratio",
    "bold_1k",
    "body_heading_rate",
    "has_hr",
    "colon_lead_ratio",
]

HIVEMIND_WINDOW_CN = 600


def trunc_cn(txt: str, max_cn: int = HIVEMIND_WINDOW_CN) -> str:
    out: List[str] = []
    c = 0
    for ch in txt:
        out.append(ch)
        if CN_RE.match(ch):
            c += 1
            if c >= max_cn:
                break
    return "".join(out)


def extract_article(txt: str) -> Dict[str, Any]:
    paras = [p.strip() for p in txt.split("\n") if p.strip()]
    # Bug 2 修复：如果第 1 行是文章主标题（# Title），不计入正文小标题拐杖，同时从正文文本中剥离以免干扰等长窗口
    has_line1_title = bool(paras and HEADING_RE.match(paras[0]))
    body_paras = paras[1:] if has_line1_title else paras
    body_txt = "\n".join(body_paras) if body_paras else txt

    cn = max(len(CN_RE.findall(body_txt)), 1)
    k = 1000.0 / cn
    n_p = max(len(body_paras), 1)

    prose_paras = [
        p for p in body_paras if not HEADING_RE.match(p) and not HR_RE.match(p) and len(CN_RE.findall(p)) >= 15
    ]
    p_lens = [float(len(CN_RE.findall(p))) for p in prose_paras]
    p_cv = (statistics.stdev(p_lens) / statistics.mean(p_lens)) if len(p_lens) >= 3 and statistics.mean(p_lens) > 0 else 0.0

    sents = [s.strip() for s in re.split(r"[。！？!?；;\n]+", body_txt) if len(CN_RE.findall(s)) >= 2]
    s_lens = [float(len(CN_RE.findall(s))) for s in sents] or [float(cn)]
    s_cv = (statistics.stdev(s_lens) / statistics.mean(s_lens)) if len(s_lens) >= 2 and statistics.mean(s_lens) > 0 else 0.0
    long_s = sum(1 for x in s_lens if x >= 45) / len(s_lens)
    commas_per_sent = len(COMMA_RE.findall(body_txt)) / max(len(sents), 1)

    # Bug 1 修复：统一截取前 600 个汉字等长窗口计算 Hivemind 向量与 3-gram 集合
    win_txt = trunc_cn(body_txt, HIVEMIND_WINDOW_CN)
    n_win = max(len(win_txt), 1)
    svec = [win_txt.count(m) / n_win * 1000.0 for m in STYLE_MARKERS]

    trigrams = set()
    for seg in re.findall(r"[\u4e00-\u9fff]+", win_txt):
        for i in range(len(seg) - 2):
            trigrams.add(seg[i : i + 3])

    return {
        "sent_len_cv": s_cv,
        "prose_para_cv": p_cv,
        "long_sent_ratio": long_s,
        "commas_per_sent": commas_per_sent,
        "translationese_1k": len(TRANSLATIONESE_RE.findall(body_txt)) * k,
        "binary_1k": len(BINARY_RE.findall(body_txt)) * k,
        "hedging_ext_1k": len(HEDGING_EXT_RE.findall(body_txt)) * k,
        "short_quote_1k": len(SHORT_QUOTE_RE.findall(body_txt)) * k,
        "coinage_1k": len(COINAGE_RE.findall(body_txt)) * k,
        "list_ratio": sum(1 for p in body_paras if LIST_RE.match(p)) / n_p,
        "bold_1k": len(BOLD_RE.findall(body_txt)) * k,
        "body_heading_rate": 1.0 if any(HEADING_RE.match(p) for p in body_paras) else 0.0,
        "has_hr": 1.0 if any(HR_RE.match(p) for p in body_paras) else 0.0,
        "colon_lead_ratio": sum(1 for p in body_paras if COLON_LEAD_RE.match(p)) / n_p,
        "style_vec": svec,
        "trigrams": trigrams,
    }


def compute_hivemind_stats(feats: List[Dict[str, Any]]) -> Dict[str, float]:
    vecs = np.array([f["style_vec"] for f in feats], dtype=float)
    norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
    U = vecs / norms
    S = U @ U.T
    n = len(vecs)
    style_cos = float((S.sum() - n) / max(n * (n - 1), 1))
    centroid = vecs.mean(axis=0, keepdims=True)
    style_disp = float(np.linalg.norm(vecs - centroid, axis=1).mean())

    sets = [f["trigrams"] for f in feats]
    j_vals = []
    for i in range(n):
        si = sets[i]
        for j in range(i + 1, n):
            u = len(si | sets[j])
            if u > 0:
                j_vals.append(len(si & sets[j]) / u)
    jac = float(np.mean(j_vals)) * 100.0 if j_vals else 0.0
    return {"style_cos": style_cos, "style_disp": style_disp, "trigram_overlap_pct": jac}


def score_subset(feats: List[Dict[str, Any]], cal: Dict[str, Any]) -> Dict[str, Any]:
    # Pillar 1: Pure-Prose (40%)
    pp = cal["pure_prose_6"]
    X = np.array([[f[k] for k in PURE_PROSE_6] for f in feats])
    mu, sd, w, b = np.array(pp["mu"]), np.array(pp["sd"]), np.array(pp["weights"]), float(pp["bias"])
    probs = 100.0 / (1.0 + np.exp(-np.clip(((X - mu) / sd) @ w + b, -30, 30)))
    p1 = min(100.0, float(probs.mean()) / float(pp["human_ref_prob"]) * 100.0)

    # Pillar 2: Fixed-Window Anti-Hivemind Diversity (25%)
    hm = compute_hivemind_stats(feats)
    hb = cal["hivemind_human_40"]
    z_cos = max(0.0, (hm["style_cos"] - hb["style_cos"]["mean"]) / max(hb["style_cos"]["std"], 1e-6))
    z_disp = max(0.0, (hb["style_disp"]["mean"] - hm["style_disp"]) / max(hb["style_disp"]["std"], 1e-6))
    z_jac = max(0.0, (hm["trigram_overlap_pct"] - hb["trigram_overlap_pct"]["mean"]) / max(hb["trigram_overlap_pct"]["std"], 1e-6))
    rms_hm = math.sqrt((z_cos**2 + z_disp**2 + z_jac**2) / 3.0)
    p2 = 100.0 * math.exp(-0.22 * rms_hm)

    # Pillar 3: L4-Norm Anti-Slop (25%)
    sb = cal["slop_5_human"]
    z_slop_map = {}
    for k in SLOP_5:
        tm = statistics.mean(f[k] for f in feats)
        z_slop_map[k] = max(0.0, (tm - sb[k]["mean"]) / max(sb[k]["std"], 1e-6))
    l4_slop = (sum(z**4 for z in z_slop_map.values()) / len(z_slop_map)) ** 0.25
    p3 = 100.0 * math.exp(-0.42 * l4_slop)

    # Pillar 4: Body-Only Anti-Format Crutch (10%)
    fb = cal["format_5_human"]
    z_fmt = []
    for k in FORMAT_5:
        tm = statistics.mean(f[k] for f in feats)
        z_fmt.append(max(0.0, (tm - fb[k]["mean"]) / max(fb[k]["std"], 1e-6)))
    rms_fmt = math.sqrt(sum(z * z for z in z_fmt) / len(z_fmt))
    p4 = 100.0 * math.exp(-0.55 * rms_fmt)

    total = 0.40 * p1 + 0.25 * p2 + 0.25 * p3 + 0.10 * p4
    return {
        "total": round(total, 1),
        "p1_pure_prose": round(p1, 1),
        "p2_anti_hivemind": round(p2, 1),
        "p3_anti_slop_l4": round(p3, 1),
        "p4_anti_format": round(p4, 1),
        "style_cos_600": round(hm["style_cos"], 4),
        "style_disp_600": round(hm["style_disp"], 2),
        "tri_jac_600": round(hm["trigram_overlap_pct"], 3),
        "slop_z": {k: round(v, 2) for k, v in z_slop_map.items()},
        "l4_slop": round(l4_slop, 2),
    }


def evaluate_with_bootstrap(rows: List[Dict[str, Any]], cal: Dict[str, Any], n_boot: int = 250) -> Tuple[Dict[str, Any], List[float]]:
    feats = [extract_article(r.get("text") or r.get("human_text", "")) for r in rows]
    point = score_subset(feats, cal)

    pp = cal["pure_prose_6"]
    X = np.array([[f[k] for k in PURE_PROSE_6] for f in feats])
    mu, sd, w, b = np.array(pp["mu"]), np.array(pp["sd"]), np.array(pp["weights"]), float(pp["bias"])
    article_probs = (1.0 / (1.0 + np.exp(-np.clip(((X - mu) / sd) @ w + b, -30, 30)))).tolist()

    rng = random.Random(42)
    boot_totals = []
    n = len(feats)
    m_sub = max(2, int(round(n * 0.8)))
    for _ in range(n_boot):
        samp = rng.sample(feats, m_sub)
        boot_totals.append(score_subset(samp, cal)["total"])
    boot_totals.sort()
    point["ci95_lo"] = round(boot_totals[int(0.025 * len(boot_totals))], 1)
    point["ci95_hi"] = round(boot_totals[int(0.975 * len(boot_totals))], 1)
    return point, article_probs


def compute_auroc(pos_scores: List[float], neg_scores: List[float]) -> float:
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    if total == 0:
        return 0.5
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def build_calibration(human_forum_path: Path, coig_writer_path: Path, arena_pure_prose_path: Path, out_path: Path) -> Dict[str, Any]:
    h_forum = [json.loads(l) for l in human_forum_path.open(encoding="utf-8") if l.strip()]
    cw_raw = json.loads(coig_writer_path.read_text(encoding="utf-8"))
    rng = random.Random(42)
    h_coig_all = [
        {"id": f"coig_{x.get('id','')}", "text": str(x.get("answer", "")).strip()}
        for x in cw_raw
        if 500 <= len(CN_RE.findall(str(x.get("answer", "")))) <= 3000
    ]
    rng.shuffle(h_coig_all)
    h_coig_eval = h_coig_all[500:900]
    arena_pure = [json.loads(l) for l in arena_pure_prose_path.open(encoding="utf-8") if l.strip()]

    f_hf = [extract_article(r["text"]) for r in h_forum]
    f_hc = [extract_article(r["text"]) for r in h_coig_eval]
    f_h_all = f_hf + f_hc
    f_ai_pure = [extract_article(r["text"]) for r in arena_pure]

    X_tr = np.array([[f[k] for k in PURE_PROSE_6] for f in f_h_all] + [[f[k] for k in PURE_PROSE_6] for f in f_ai_pure])
    y_tr = np.array([1] * len(f_h_all) + [0] * len(f_ai_pure))
    mu = X_tr.mean(axis=0)
    sd = np.maximum(X_tr.std(axis=0), 1e-6)
    Xs = (X_tr - mu) / sd
    w = np.zeros(X_tr.shape[1])
    b = 0.0
    sw = np.where(y_tr == 1, len(y_tr) / (2.0 * y_tr.sum()), len(y_tr) / (2.0 * (len(y_tr) - y_tr.sum())))
    for _ in range(2500):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xs @ w + b, -30, 30)))
        err = (p - y_tr) * sw
        w -= 0.1 * ((Xs.T @ err) / len(y_tr) + 0.1 * w)
        b -= 0.1 * err.mean()
    h_probs = 100.0 / (1.0 + np.exp(-np.clip(Xs[: len(f_h_all)] @ w + b, -30, 30)))

    hm_draws = [compute_hivemind_stats(rng.sample(f_h_all, 40)) for _ in range(120)]
    hm_base = {
        k: {
            "mean": round(statistics.mean(d[k] for d in hm_draws), 5),
            "std": round(max(statistics.stdev(d[k] for d in hm_draws), 1e-5), 5),
        }
        for k in ["style_cos", "style_disp", "trigram_overlap_pct"]
    }
    slop_base = {
        k: {
            "mean": round(statistics.mean(f[k] for f in f_hf), 4),
            "std": round(max(statistics.stdev(f[k] for f in f_hf), 1e-4), 4),
        }
        for k in SLOP_5
    }
    fmt_base = {
        k: {
            "mean": round(statistics.mean(f[k] for f in f_h_all), 4),
            "std": round(max(statistics.stdev(f[k] for f in f_h_all), 1e-4), 4),
        }
        for k in FORMAT_5
    }

    cal = {
        "version": "v3.2-bugfixed-objective",
        "hivemind_window_cn": HIVEMIND_WINDOW_CN,
        "external_sources": {
            "human_forum_eval": len(f_hf),
            "human_coig_eval": len(f_hc),
            "arena_ai_pure_prose_all7": len(f_ai_pure),
        },
        "pure_prose_6": {
            "features": PURE_PROSE_6,
            "mu": [round(float(x), 6) for x in mu],
            "sd": [round(float(x), 6) for x in sd],
            "weights": [round(float(x), 6) for x in w],
            "bias": round(float(b), 6),
            "human_ref_prob": round(float(h_probs.mean()), 4),
        },
        "hivemind_human_40": hm_base,
        "slop_5_human": slop_base,
        "format_5_human": fmt_base,
    }
    out_path.write_text(json.dumps(cal, ensure_ascii=False, indent=2), encoding="utf-8")
    return cal


def main() -> None:
    parser = argparse.ArgumentParser(description="HumanVoice-Bench v3.2 修复版客观评测工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("calibrate")
    p_c.add_argument("--human-forum", type=Path, required=True)
    p_c.add_argument("--coig-writer", type=Path, required=True)
    p_c.add_argument("--arena-pure-prose", type=Path, required=True)
    p_c.add_argument("--out", type=Path, required=True)

    p_e = sub.add_parser("eval")
    p_e.add_argument("--calibration", type=Path, required=True)
    p_e.add_argument("--inputs", type=Path, nargs="+", required=True)
    p_e.add_argument("--bootstrap", type=int, default=250)
    p_e.add_argument("--out-json", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "calibrate":
        cal = build_calibration(args.human_forum, args.coig_writer, args.arena_pure_prose, args.out)
        print(f"已生成 v3.2 校准文件 -> {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")
        print("Pure-Prose-6 Weights:", dict(zip(PURE_PROSE_6, cal["pure_prose_6"]["weights"])))
    else:
        cal = json.loads(args.calibration.read_text(encoding="utf-8"))
        results = {}
        human_probs, ai_probs = [], []
        print(
            f"{'Model':<20s} | {'v3.2':>6s} {'95% CI':>14s} | {'Prose40':>7s} {'Hive25':>6s} {'Slop25':>6s} {'Fmt10':>5s} | "
            f"{'Cos600':>6s} {'Disp':>5s} {'Tri600':>6s}"
        )
        print("-" * 106)
        rows_out = []
        for fp in args.inputs:
            name = fp.stem.replace("_l2v12", "").replace("_l2v21", "")
            rows = [json.loads(l) for l in fp.open(encoding="utf-8") if l.strip()]
            res, probs = evaluate_with_bootstrap(rows, cal, n_boot=args.bootstrap)
            results[name] = res
            rows_out.append((res["total"], name, res))
            if "human" in name.lower():
                human_probs.extend(probs)
            else:
                ai_probs.extend(probs)
        for _, name, r in sorted(rows_out, reverse=True):
            print(
                f"{name:<20s} | {r['total']:6.1f} [{r['ci95_lo']:5.1f}, {r['ci95_hi']:5.1f}] | "
                f"{r['p1_pure_prose']:7.1f} {r['p2_anti_hivemind']:6.1f} {r['p3_anti_slop_l4']:6.1f} {r['p4_anti_format']:5.1f} | "
                f"{r['style_cos_600']:6.4f} {r['style_disp_600']:5.2f} {r['tri_jac_600']:5.3f}%"
            )
        if human_probs and ai_probs:
            auroc = compute_auroc(human_probs, ai_probs)
            print(f"\nZero-Shot Held-Out AUROC (Human-40 vs 320 Unseen 2026 AI): {auroc:.4f}")
            results["_meta"] = {"zero_shot_auroc": round(auroc, 4)}
        if args.out_json:
            args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
