"""LaTeX tables with the numbers of the study (booktabs style)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R, T = ROOT / "results", ROOT / "tables"
T.mkdir(exist_ok=True)
A = json.loads((R / "analysis.json").read_text(encoding="utf8"))
NAMES = {"ACC_PL": "Accuracy, Polish holdout", "ACC_KG": "Accuracy, KSE labels", "UNIT": "Unit tests",
         "GEN_KG": "Generic MRs", "DOM_KG": "Domain MRs", "REG": "Golden regression",
         "UNIT+ACC_PL+ACC_KG": "Unit + accuracy", "UNIT+GEN_KG+DOM_KG": "Unit + all MRs", "DOM_PL": "Domain MRs on Polish-derived inputs", "GEN_PL": "Generic MRs on Polish-derived inputs"}


DEC = "."


def pct(x):
    return f"{max(0.0, 100 * x):.1f}".replace(".", DEC)


def scores():
    rows = []
    for k in ["ACC_PL", "ACC_KG", "GEN_KG", "UNIT", "DOM_KG", "UNIT+ACC_PL+ACC_KG", "UNIT+GEN_KG+DOM_KG", "REG"]:
        cells = [NAMES[k]]
        for g in ["non-crashing", "seeded", "all"]:
            s = A["scores"][g][k]
            cells.append(f'{s["killed"]}/{s["n"]}')
            sep = "; " if DEC == "," else ", "
            cells.append(f'{pct(s["score"])} [{pct(s["ci"][0])}{sep}{pct(s["ci"][1])}]')
        rows.append(" & ".join(cells) + r" \\")
    (T / "tab_scores.tex").write_text("\n".join(rows) + "\n", encoding="utf8")


def tests():
    lab = {**NAMES}
    rows = []
    for t in A["tests"]:
        p = t["p_holm"]
        ps = ("$<$0.001" if p < 0.001 else f"{p:.3f}").replace(".", DEC)
        rows.append(f'{lab[t["a"]]} & {lab[t["b"]]} & '
                    f'{t["only_a"]} & {t["only_b"]} & {ps} \\\\')
    (T / "tab_tests.tex").write_text("\n".join(rows) + "\n", encoding="utf8")


def operators():
    order = ["AOR", "ROR", "LCR", "UOI", "CRP", "SDL", "FRS", "parsing", "ratios", "units", "batch",
             "constraints", "integration"]
    label = {"parsing": "S: parsing", "ratios": "S: ratios", "units": "S: units", "batch": "S: batch",
             "constraints": "S: constraints", "integration": "S: integration"}
    rows = []
    for op in order:
        r = A["by_operator"][op]
        rows.append(f'{label.get(op, op)} & {r["n"]} & {r["ACC_PL"]} & {r["ACC_KG"]} & {r["UNIT"]} & '
                    f'{r["GEN_KG"]} & {r["DOM_KG"]} & {r["UNIT+GEN_KG+DOM_KG"]} & {r["REG"]} \\\\')
    (T / "tab_operators.tex").write_text("\n".join(rows) + "\n", encoding="utf8")


def seeded():
    cols = ["ACC_PL", "ACC_KG", "UNIT", "GEN_KG", "DOM_KG", "REG"]
    rows = []
    for s in A["seeded"]:
        marks = " & ".join(r"\checkmark" if c in s["killed"] else "--" for c in cols)
        rows.append(f'{s["id"]} & {s["desc"]} & {marks} \\\\')
    (T / "tab_seeded.tex").write_text("\n".join(rows) + "\n", encoding="utf8")


RU_NAMES = {"ACC_PL": "Точность, польская выборка", "ACC_KG": "Точность, метки КФБ", "UNIT": "Модульные тесты",
            "GEN_KG": "Общие МО-отношения", "DOM_KG": "Предметные МО-отношения", "REG": "Эталонная регрессия",
            "UNIT+ACC_PL+ACC_KG": "Модульные + точность", "UNIT+GEN_KG+DOM_KG": "Модульные + все отношения",
            "DOM_PL": "Предметные отношения на польских входах", "GEN_PL": "Общие отношения на польских входах"}
RU_FAULTS = {
    "decimal comma read as thousands separator": "десятичная запятая принята за разделитель разрядов",
    "minus sign ignored": "знак минус игнорируется",
    "start-of-period column used": "взят столбец на начало периода",
    "non-breaking space not removed": "неразрывный пробел не удаляется",
    "current ratio inverted": "коэффициент текущей ликвидности перевёрнут",
    "working capital uses total liabilities": "оборотный капитал считается через все обязательства",
    "net profit replaced by profit before tax": "чистая прибыль заменена прибылью до налогов",
    "total liabilities fallback ignores long-term debt": "запасной расчёт обязательств без долгосрочных",
    "gross profit taken in thousands": "валовая прибыль берётся в тысячах",
    "ratios scaled by a fixed currency rate": "коэффициент пересчитан по фиксированному курсу",
    "winsorisation limits refitted on each batch": "границы винзоризации пересчитываются по пакету",
    "missing values imputed with batch medians": "пропуски заполняются медианами пакета",
    "monotone constraint of leverage flipped": "знак ограничения для долговой нагрузки перевёрнут",
    "monotone constraints not passed to the learner": "ограничения монотонности не переданы модели",
    "sign constraints dropped in the econometric component": "ограничения знаков сняты в эконометрическом компоненте",
    "econometric component fed unstandardised ratios": "эконометрический компонент получает нестандартизованные коэффициенты",
    "integration uses econometric probability twice": "интеграция дважды берёт эконометрическую вероятность",
    "rank computed in descending order of risk": "ранг считается по убыванию риска",
    "rating thresholds applied to econometric probability": "пороги рейтинга применяются к эконометрической вероятности",
    "ratio order differs between training and assessment": "порядок коэффициентов при обучении и оценке различается",
}


def ru():
    global NAMES, DEC
    saved = NAMES
    NAMES, DEC = RU_NAMES, ","
    import shutil
    scores(); tests(); operators()
    for f in ["tab_scores", "tab_tests", "tab_operators"]:
        shutil.move(T / f"{f}.tex", T / f"{f}_ru.tex")
    cols = ["ACC_PL", "ACC_KG", "UNIT", "GEN_KG", "DOM_KG", "REG"]
    rows = []
    for s in A["seeded"]:
        marks = " & ".join(r"\checkmark" if c in s["killed"] else "--" for c in cols)
        rows.append(f'{s["id"]} & {RU_FAULTS[s["desc"]]} & {marks} \\\\')
    (T / "tab_seeded_ru.tex").write_text("\n".join(rows) + "\n", encoding="utf8")
    txt = (T / "tab_operators_ru.tex").read_text(encoding="utf8").replace("S: parsing", "В: парсинг").replace(
        "S: ratios", "В: коэффициенты").replace("S: units", "В: единицы").replace("S: batch", "В: пакет").replace(
        "S: constraints", "В: ограничения").replace("S: integration", "В: интеграция")
    (T / "tab_operators_ru.tex").write_text(txt, encoding="utf8")
    NAMES, DEC = saved, "."


if __name__ == "__main__":
    scores(); tests(); operators(); seeded()
    ru()
    scores(); tests(); operators()
    print("tables written to", T)
