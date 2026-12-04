from __future__ import annotations

from collections import Counter
import math
import re
import warnings
from typing import Callable, Optional

PROMPT_TEMPLATE_VERSION = "2026-06-29-medical-vlm-eval-v1"
ANSWER_PARSER_VERSION = "2026-06-29-choice-head-strict-v1"

try:
    import nltk
    from nltk.translate.bleu_score import SmoothingFunction as NltkSmoothingFunction
    from nltk.translate.bleu_score import sentence_bleu as nltk_sentence_bleu
    from nltk.translate.meteor_score import single_meteor_score as nltk_single_meteor_score
except Exception:
    nltk = None
    NltkSmoothingFunction = None
    nltk_sentence_bleu = None
    nltk_single_meteor_score = None

try:
    from rouge import Rouge as RougeScorer
except Exception:
    RougeScorer = None

NLTK_WORDNET_AVAILABLE = False
if nltk is not None:
    try:
        nltk.data.find("corpora/wordnet")
        NLTK_WORDNET_AVAILABLE = True
    except LookupError:
        NLTK_WORDNET_AVAILABLE = False


TOKEN_RE = re.compile(r"[a-z0-9]+")
WHITESPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[^a-z0-9\s]")
REPORT_LABEL_RE = re.compile(r"\b(?:findings|impression)\s*:\s*", flags=re.IGNORECASE)
FINAL_TEXT_PATTERNS = [
    re.compile(r"final answer\s*[:\-]\s*(.+)", flags=re.IGNORECASE),
    re.compile(r"answer\s*[:\-]\s*(.+)", flags=re.IGNORECASE),
]
THINK_SPLIT_RE = re.compile(r"\s*<think>\s*", flags=re.IGNORECASE)
REPORT_METRIC_MODE_CHOICES = ("unified", "medpruner_official")
ROUGE_SCORER = RougeScorer() if RougeScorer is not None else None


def normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = PUNCT_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def _metric_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize_text(text))


def _ngram_counts(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    if n <= 0 or len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _brevity_penalty(pred_len: int, ref_len: int) -> float:
    if pred_len <= 0:
        return 0.0
    if pred_len > ref_len:
        return 1.0
    return float(math.exp(1.0 - (float(ref_len) / float(pred_len))))


def _is_report_sample(sample) -> bool:
    report_target = str(getattr(sample, "metadata", {}).get("report_target", "") or "").strip().lower()
    dataset = str(getattr(sample, "dataset", "") or "").strip().lower()
    return bool(report_target) or dataset.startswith("amos-mm-report") or dataset.startswith("m3dcap")


def _report_target(sample) -> str:
    return str(getattr(sample, "metadata", {}).get("report_target", "") or "").strip().lower()


def _strip_think_text(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""
    raw = THINK_SPLIT_RE.split(raw, maxsplit=1)[0].strip()
    return raw


def _normalize_report_metric_mode(report_metric_mode: str) -> str:
    mode = str(report_metric_mode or "").strip().lower()
    return "medpruner_official" if mode == "medpruner_official" else "unified"


def _clean_metric_text(
    text: str,
    *,
    report_mode: bool,
    report_metric_mode: str,
    is_prediction: bool,
) -> str:
    cleaned = (text or "").strip()
    if not report_mode:
        return cleaned
    mode = _normalize_report_metric_mode(report_metric_mode)
    if mode == "medpruner_official":
        if is_prediction:
            cleaned = cleaned.replace("Findings:", "").replace("Impression:", "")
        return cleaned.strip()
    cleaned = REPORT_LABEL_RE.sub("", cleaned)
    return cleaned.strip()


def _prep_reports(
    text: str,
    *,
    report_mode: bool,
    report_metric_mode: str,
    is_prediction: bool,
) -> list[str]:
    cleaned = _clean_metric_text(
        text,
        report_mode=report_mode,
        report_metric_mode=report_metric_mode,
        is_prediction=is_prediction,
    ).lower()
    return [token for token in cleaned.replace(".", " .").split(" ") if token != ""]


def _bleu_weights(max_order: int) -> tuple[float, float, float, float]:
    mapping = {
        1: (1.0, 0.0, 0.0, 0.0),
        2: (0.5, 0.5, 0.0, 0.0),
        3: (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0),
        4: (0.25, 0.25, 0.25, 0.25),
    }
    return mapping[max_order]


def _fallback_sentence_bleu(pred_tokens: list[str], gold_tokens: list[str], max_order: int, *, smooth: bool) -> float:
    if not pred_tokens or not gold_tokens:
        return 0.0
    precisions: list[float] = []
    for n in range(1, max_order + 1):
        pred_ngrams = _ngram_counts(pred_tokens, n)
        gold_ngrams = _ngram_counts(gold_tokens, n)
        total = sum(pred_ngrams.values())
        if total == 0:
            return 0.0
        overlap = sum(min(count, gold_ngrams[gram]) for gram, count in pred_ngrams.items())
        if smooth:
            # Add-1 smoothing is the closest local fallback to NLTK method1.
            precisions.append(float((overlap + 1.0) / (total + 1.0)))
        else:
            if overlap <= 0:
                return 0.0
            precisions.append(float(overlap / total))
    log_precision = sum(math.log(p) for p in precisions) / max_order
    return float(_brevity_penalty(len(pred_tokens), len(gold_tokens)) * math.exp(log_precision))


def sentence_bleu(
    pred: str,
    gold: str,
    max_order: int,
    *,
    report_mode: bool,
    smooth: bool,
    report_metric_mode: str = "unified",
) -> float:
    pred_tokens = _prep_reports(
        pred,
        report_mode=report_mode,
        report_metric_mode=report_metric_mode,
        is_prediction=True,
    )
    gold_tokens = _prep_reports(
        gold,
        report_mode=report_mode,
        report_metric_mode=report_metric_mode,
        is_prediction=False,
    )
    if not pred_tokens or not gold_tokens:
        return 0.0
    if nltk_sentence_bleu is not None:
        kwargs = {}
        if smooth and NltkSmoothingFunction is not None:
            kwargs["smoothing_function"] = NltkSmoothingFunction().method1
        try:
            with warnings.catch_warnings():
                # NLTK emits a very noisy warning when higher-order n-gram overlap is zero.
                # That situation is expected for report generation and is already reflected
                # in the returned BLEU score, so suppress the warning spam here.
                warnings.filterwarnings(
                    "ignore",
                    message="The hypothesis contains 0 counts of 4-gram overlaps.*",
                    category=UserWarning,
                )
                return float(
                    nltk_sentence_bleu(
                        [gold_tokens],
                        pred_tokens,
                        weights=_bleu_weights(max_order),
                        **kwargs,
                    )
                )
        except Exception:
            pass
    return _fallback_sentence_bleu(pred_tokens, gold_tokens, max_order=max_order, smooth=smooth)


def rouge_l_f1(pred: str, gold: str) -> float:
    pred_tokens = _metric_tokens(pred)
    gold_tokens = _metric_tokens(gold)
    if not pred_tokens or not gold_tokens:
        return 0.0

    rows = len(pred_tokens) + 1
    cols = len(gold_tokens) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(1, rows):
        for j in range(1, cols):
            if pred_tokens[i - 1] == gold_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs = dp[-1][-1]
    precision = lcs / max(len(pred_tokens), 1)
    recall = lcs / max(len(gold_tokens), 1)
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def rouge_n_f1(pred: str, gold: str, n: int) -> float:
    pred_tokens = _metric_tokens(pred)
    gold_tokens = _metric_tokens(gold)
    if len(pred_tokens) < n or len(gold_tokens) < n:
        return 0.0
    pred_ngrams = _ngram_counts(pred_tokens, n)
    gold_ngrams = _ngram_counts(gold_tokens, n)
    overlap = sum(min(count, gold_ngrams.get(gram, 0)) for gram, count in pred_ngrams.items())
    pred_total = sum(pred_ngrams.values())
    gold_total = sum(gold_ngrams.values())
    if pred_total <= 0 or gold_total <= 0:
        return 0.0
    precision = overlap / pred_total
    recall = overlap / gold_total
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def rouge_scores(
    pred: str,
    gold: str,
    *,
    report_mode: bool,
    report_metric_mode: str = "unified",
) -> tuple[float, float, float]:
    pred_text = _clean_metric_text(
        pred,
        report_mode=report_mode,
        report_metric_mode=report_metric_mode,
        is_prediction=True,
    ).lower()
    gold_text = _clean_metric_text(
        gold,
        report_mode=report_mode,
        report_metric_mode=report_metric_mode,
        is_prediction=False,
    ).lower()
    if not pred_text or not gold_text:
        return 0.0, 0.0, 0.0
    if ROUGE_SCORER is not None:
        try:
            scores = ROUGE_SCORER.get_scores(pred_text[:2048] if report_mode else pred_text, gold_text)[0]
            return (
                float(scores["rouge-1"]["f"]),
                float(scores["rouge-2"]["f"]),
                float(scores["rouge-l"]["f"]),
            )
        except Exception:
            pass
    return (
        float(rouge_n_f1(pred_text, gold_text, n=1)),
        float(rouge_n_f1(pred_text, gold_text, n=2)),
        float(rouge_l_f1(pred_text, gold_text)),
    )


def meteor_score(
    pred: str,
    gold: str,
    *,
    report_mode: bool,
    report_metric_mode: str = "unified",
) -> float:
    pred_tokens = _prep_reports(
        pred,
        report_mode=report_mode,
        report_metric_mode=report_metric_mode,
        is_prediction=True,
    )
    gold_tokens = _prep_reports(
        gold,
        report_mode=report_mode,
        report_metric_mode=report_metric_mode,
        is_prediction=False,
    )
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    if nltk_single_meteor_score is not None and NLTK_WORDNET_AVAILABLE:
        try:
            return float(nltk_single_meteor_score(reference=gold_tokens, hypothesis=pred_tokens))
        except Exception:
            pass

    matched_pred = [False] * len(pred_tokens)
    matched_gold = [False] * len(gold_tokens)
    matches: list[tuple[int, int]] = []

    for i, pred_tok in enumerate(pred_tokens):
        for j, gold_tok in enumerate(gold_tokens):
            if matched_gold[j]:
                continue
            if pred_tok == gold_tok:
                matched_pred[i] = True
                matched_gold[j] = True
                matches.append((i, j))
                break

    m = len(matches)
    if m == 0:
        return 0.0

    precision = m / len(pred_tokens)
    recall = m / len(gold_tokens)
    fmean = (10.0 * precision * recall) / max(recall + 9.0 * precision, 1e-12)

    chunks = 1
    for idx in range(1, len(matches)):
        prev_i, prev_j = matches[idx - 1]
        cur_i, cur_j = matches[idx]
        if not (cur_i == prev_i + 1 and cur_j == prev_j + 1):
            chunks += 1
    penalty = 0.5 * ((chunks / m) ** 3)
    return float((1.0 - penalty) * fmean)


def build_prompt(sample) -> str:
    question = sample.question.strip()
    if sample.question_type.startswith("close"):
        options = []
        for idx, choice in enumerate(sample.choices[:4]):
            if choice and choice != "-":
                options.append(f"{'ABCD'[idx]}. {choice}")
        return (
            f"{question}\n\n"
            f"Options:\n" + "\n".join(options) + "\n\n"
            "Answer with the option's letter from the given choices directly."
        )
    report_target = str(getattr(sample, "metadata", {}).get("report_target", "") or "").strip().lower()
    if str(getattr(sample, "dataset", "")).startswith("amos-mm-report") or report_target:
        if report_target == "impression":
            return (
                f"{question}\n\n"
                "Use the CT evidence only. Write the impression section only. "
                "Do not add findings, explanations, or extra headings. "
                "End with one line in the format: Final answer: <impression text>."
            )
        if report_target == "findings":
            return (
                f"{question}\n\n"
                "Use the CT evidence only. Write the findings section only. "
                "Do not add impression, explanations, or extra headings. "
                "End with one line in the format: Final answer: <findings text>."
            )
        if report_target == "full":
            return (
                "You are a helpful assistant. Please generate a report for the given images, "
                "including both findings and impressions. Return the report in the following "
                "format: Findings: {} Impression: {}."
            )
    return (
        f"{question}\n"
        "Please answer the question concisely."
    )


def extract_final_answer_text(text: str) -> str:
    raw = _strip_think_text(text)
    if not raw:
        return ""
    for pattern in FINAL_TEXT_PATTERNS:
        matches = [match.group(1).strip() for match in pattern.finditer(raw)]
        if matches:
            return matches[-1]
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    return lines[-1] if lines else raw


def _select_open_prediction_text(sample, raw_text: str, pred_text: str) -> str:
    raw_clean = _strip_think_text(raw_text)
    report_target = _report_target(sample)
    if report_target in {"impression", "findings"}:
        return pred_text or raw_clean
    if _is_report_sample(sample):
        return raw_clean or pred_text
    return pred_text or raw_clean


def parse_choice_letter(text: str) -> str:
    text = str(text or "").strip().upper()
    match = re.match(r"^([ABCD])(?:[.\):]\s*|\s*$)", text)
    if match:
        return match.group(1)
    if text in {"A", "B", "C", "D"}:
        return text
    return "-"
def choice_text_from_letter(letter: str, choices: list[str]) -> str:
    letter = (letter or "").strip().upper()
    if letter not in {"A", "B", "C", "D"}:
        return ""
    idx = "ABCD".index(letter)
    if idx >= len(choices):
        return ""
    choice = (choices[idx] or "").strip()
    if not choice or choice == "-":
        return ""
    return choice


def evaluate_prediction(
    sample,
    raw_text: str,
    bertscore_fn: Optional[Callable[[str, str], float]] = None,
    *,
    report_metric_mode: str = "unified",
) -> dict:
    raw_text = (raw_text or "").strip()
    pred_text = extract_final_answer_text(raw_text)
    if sample.question_type.startswith("close"):
        pred_choice = parse_choice_letter(pred_text or raw_text)
        acc_close = 1.0 if pred_choice == sample.answer_choice.strip().upper() else 0.0
        pred_choice_text = choice_text_from_letter(pred_choice, sample.choices)
        pred_close_text = pred_choice_text or pred_text or raw_text
        gold_close_text = choice_text_from_letter(sample.answer_choice.strip().upper(), sample.choices) or sample.answer
        rouge_1_close, _, rouge_l_close = rouge_scores(
            pred_close_text,
            gold_close_text,
            report_mode=False,
            report_metric_mode=report_metric_mode,
        )
        bertscore_close = 0.0
        if bertscore_fn is not None:
            bertscore_close = float(bertscore_fn(pred_close_text, gold_close_text))
        return {
            "pred_text": pred_close_text,
            "pred_choice": pred_choice,
            "pred_choice_text": pred_choice_text,
            "gold_choice_text": gold_close_text,
            "accuracy": float(acc_close),
            "acc_close": float(acc_close),
            "bleu_1_close": float(sentence_bleu(pred_close_text, gold_close_text, max_order=1, report_mode=False, smooth=True, report_metric_mode=report_metric_mode)),
            "bleu_4_close": float(sentence_bleu(pred_close_text, gold_close_text, max_order=4, report_mode=False, smooth=True, report_metric_mode=report_metric_mode)),
            "rouge_1_close": rouge_1_close,
            "rouge_l_close": rouge_l_close,
            "meteor_close": float(meteor_score(pred_close_text, gold_close_text, report_mode=False, report_metric_mode=report_metric_mode)),
            "bertscore_f1_close": bertscore_close,
            "bleu_1_open": 0.0,
            "bleu_2_open": 0.0,
            "bleu_3_open": 0.0,
            "bleu_4_open": 0.0,
            "rouge_1_open": 0.0,
            "rouge_2_open": 0.0,
            "rouge_l_open": 0.0,
            "meteor_open": 0.0,
            "bertscore_f1_open": 0.0,
        }
    report_mode = _is_report_sample(sample)
    metric_mode = _normalize_report_metric_mode(report_metric_mode)
    if report_mode and metric_mode == "medpruner_official":
        open_pred = raw_text
    else:
        open_pred = _select_open_prediction_text(sample, raw_text, pred_text)
    smooth_bleu = not report_mode
    rouge_1_open, rouge_2_open, rouge_l_open = rouge_scores(
        open_pred,
        sample.answer,
        report_mode=report_mode,
        report_metric_mode=report_metric_mode,
    )
    bertscore_f1 = 0.0
    if bertscore_fn is not None:
        bertscore_f1 = float(bertscore_fn(open_pred, sample.answer))
    return {
        "pred_text": open_pred,
        "pred_choice": "-",
        "pred_choice_text": "",
        "gold_choice_text": "",
        "accuracy": 0.0,
        "acc_close": 0.0,
        "bleu_1_close": 0.0,
        "bleu_4_close": 0.0,
        "rouge_1_close": 0.0,
        "rouge_l_close": 0.0,
        "meteor_close": 0.0,
        "bertscore_f1_close": 0.0,
        "bleu_1_open": float(sentence_bleu(open_pred, sample.answer, max_order=1, report_mode=report_mode, smooth=smooth_bleu, report_metric_mode=report_metric_mode)),
        "bleu_2_open": float(sentence_bleu(open_pred, sample.answer, max_order=2, report_mode=report_mode, smooth=smooth_bleu, report_metric_mode=report_metric_mode)),
        "bleu_3_open": float(sentence_bleu(open_pred, sample.answer, max_order=3, report_mode=report_mode, smooth=smooth_bleu, report_metric_mode=report_metric_mode)),
        "bleu_4_open": float(sentence_bleu(open_pred, sample.answer, max_order=4, report_mode=report_mode, smooth=smooth_bleu, report_metric_mode=report_metric_mode)),
        "rouge_1_open": rouge_1_open,
        "rouge_2_open": rouge_2_open,
        "rouge_l_open": rouge_l_open,
        "meteor_open": float(meteor_score(open_pred, sample.answer, report_mode=report_mode, report_metric_mode=report_metric_mode)),
        "bertscore_f1_open": bertscore_f1,
    }
