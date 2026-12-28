from fractions import Fraction
import math
import re
from typing import Optional

def gsm_data_process(dataset):
    list_data_dict = []
    for data in dataset:
        task = data.get("question") or data.get("task") or data.get("problem") or ""
        raw_answer = str(data.get("answer") if data.get("answer") is not None else data.get("final_answer", ""))
        item = {"task": task}
        if "\n####" in raw_answer:
            parts = raw_answer.split("\n####")
            item["step"] = parts[0].strip()
            item["answer"] = parts[-1].replace(",", "").strip()
        elif "####" in raw_answer:
            parts = raw_answer.split("####")
            item["step"] = parts[0].strip()
            item["answer"] = parts[-1].replace(",", "").strip()
        else:
            item["step"] = str(data.get("step", "")).strip()
            item["answer"] = raw_answer.replace(",", "").strip()
        list_data_dict.append(item)
    return list_data_dict

def _extract_last_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed")
    if idx == -1:
        idx = text.rfind("boxed")
        if idx == -1:
            return None
        rest = text[idx + len("boxed") :].lstrip()
    else:
        rest = text[idx + len("\\boxed") :].lstrip()

    if not rest:
        return None
    if rest[0] == "{":
        depth = 0
        buf = []
        for ch in rest[1:]:
            if ch == "{":
                depth += 1
                buf.append(ch)
            elif ch == "}":
                if depth == 0:
                    return "".join(buf).strip()
                depth -= 1
                buf.append(ch)
            else:
                buf.append(ch)
        return "".join(buf).strip()
    return rest.split("$")[0].split("\n")[0].strip()

def _clean_latex_expr(expr: str) -> str:
    s = expr.strip()
    s = s.replace("\n", " ")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\ ", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"\\mathrm\{[^}]*\}", "", s)
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    s = s.strip()
    s = re.sub(r"\\frac\s*\{\s*([+-]?\d+(?:\.\d+)?)\s*\}\s*\{\s*([+-]?\d+(?:\.\d+)?)\s*\}", r"\1/\2", s)
    s = re.sub(r"\\frac\s*([0-9])\s*([0-9])", r"\1/\2", s)
    s = s.strip(" \t\r\n.,;:")
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    return s

_NUM_OR_FRAC_RE = re.compile(
    r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*/\s*[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)?|[+-]?\.\d+"
)

def parse_math_number(val: str) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return None if (math.isnan(val) or math.isinf(val)) else float(val)
    s = _clean_latex_expr(str(val))
    if not s:
        return None
    if "=" in s:
        s = s.split("=")[-1].strip()
    s_nocomma = re.sub(r"(?<=\d),(?=\d)", "", s)
    if re.fullmatch(r"[+-]?\d+\s*/\s*[+-]?\d+", s_nocomma):
        num_s, den_s = [p.strip() for p in s_nocomma.split("/", 1)]
        den = int(den_s)
        if den == 0:
            return None
        return float(Fraction(int(num_s), den))
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", s_nocomma):
        try:
            return float(s_nocomma)
        except ValueError:
            return None
    if "/" in s_nocomma and len(s_nocomma.split("/")) == 2:
        a_s, b_s = [p.strip() for p in s_nocomma.split("/", 1)]
        try:
            a, b = float(a_s), float(b_s)
            if b != 0:
                return a / b
        except ValueError:
            pass
    return None

def _format_canonical_number(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    s = f"{val:.10f}".rstrip("0").rstrip(".")
    return "0" if s in {"-0", ""} else s

def gsm_get_predict(pred_str: str) -> str:
    if not isinstance(pred_str, str) or not pred_str.strip():
        return ""

    candidate: Optional[str] = None
    boxed = _extract_last_boxed(pred_str)
    if boxed is not None:
        candidate = boxed

    if candidate is None and "####" in pred_str:
        candidate = pred_str.split("####")[-1].strip().splitlines()[0].strip()

    if candidate is None:
        matches = list(re.finditer(r"(?:final\s+)?answer\s*(?:is|:)\s*", pred_str, re.I))
        if matches:
            tail = pred_str[matches[-1].end() :].strip()
            first_line = tail.splitlines()[0].strip() if tail else ""
            sub_boxed = _extract_last_boxed(first_line)
            candidate = sub_boxed if sub_boxed is not None else first_line

    if candidate is not None:
        cleaned = _clean_latex_expr(candidate)
        val = parse_math_number(cleaned)
        if val is not None:
            return _format_canonical_number(val)
        toks = _NUM_OR_FRAC_RE.findall(cleaned)
        for tok in reversed(toks):
            val = parse_math_number(tok)
            if val is not None:
                return _format_canonical_number(val)

    cleaned_all = _clean_latex_expr(pred_str)
    toks = _NUM_OR_FRAC_RE.findall(cleaned_all)
    for tok in reversed(toks):
        val = parse_math_number(tok)
        if val is not None:
            return _format_canonical_number(val)

    return ""

def math_answers_equal(pred: str, gold: str, tol: float = 1e-4) -> bool:
    p_val = parse_math_number(pred)
    g_val = parse_math_number(gold)
    if p_val is None or g_val is None:
        return bool(pred and gold and pred.strip() == gold.strip())
    return math.isclose(p_val, g_val, rel_tol=tol, abs_tol=tol)

def delete_extra_zero(n):
    val = parse_math_number(str(n))
    if val is None:
        return str(n)
    return _format_canonical_number(val)
