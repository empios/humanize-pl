from __future__ import annotations

from io import BytesIO
import re

import pytest
from docx import Document

from humanize_pl import layout_ir
from humanize_pl.blueprint import TEMPLATE_DIR, blueprints, templates


def docx(*paragraphs: str) -> bytes:
    doc = Document()
    for text in paragraphs:
        doc.add_paragraph(text)
    out = BytesIO()
    doc.save(out)
    return out.getvalue()


def extracted(*paragraphs: str) -> dict:
    """A DOCX holding these paragraphs, read the way `extract` reads a template."""
    return layout_ir.extract(docx(*paragraphs))


def slot_types(ir: dict) -> list[list[str]]:
    return [[s["type"] for s in b["slots"]] for b in ir["blocks"] if b["slots"]]


def written(block: dict) -> str:
    """The block as a filled document writes it: a marker in each blank, and no
    caption that names one, nor the spaces before it."""
    text = block["text"]
    cuts = [(s["start"], s["end"], "{{" + s["id"] + "}}") for s in block["slots"]]
    for caption in block["inline_hints"]:
        for s in block["slots"]:
            if layout_ir.caption_follows(caption, (s["start"], s["end"]), text):
                start = caption["start"]
                while start > s["end"] and text[start - 1] in " \t\xa0":
                    start -= 1
                cuts.append((start, caption["end"], ""))
                break
    for start, end, value in sorted(cuts, reverse=True):
        text = text[:start] + value + text[end:]
    return text


def test_a_bare_paragraph_marker_is_a_clause_heading() -> None:
    """ "§ 3" alone in its paragraph heads a clause; read as prose it was not one."""
    ir = layout_ir.from_text("§ 3\nCzynsz\n1. Najemca płaci czynsz z góry.")
    first = ir["blocks"][0]
    assert first["role"] == "clause_heading"
    assert first["label"] == "§ 3"
    assert ir["blocks"][2]["role"] == "item"


def test_a_marker_on_its_own_line_heads_a_clause_whatever_its_title_length() -> None:
    text = "§ 3\nSposób wykonania umowy w zakresie przetwarzania danych osobowych"
    block = layout_ir.Block(
        p=0, role="body", text=text, label="§ 3", label_src="manual",
        label_fmt="paragraph", level=0, body_start=4,
    )
    layout_ir.classify([block])
    assert block.role == "clause_heading"


def test_shipped_templates_are_written_as_the_reader_reads_them() -> None:
    """A file `to_yaml` would write differently was edited by hand into a shape
    `fill` and `evaluate` may misread."""
    for path in sorted(TEMPLATE_DIR.glob("*/*.yaml")):
        text = path.read_text(encoding="utf-8")
        ir = layout_ir.from_yaml(text)
        again = layout_ir.to_yaml(
            ir, template=ir["template"], category=ir["category"], label_pl=ir["label_pl"]
        )
        assert again == text, path.name


def test_square_brackets_caption_a_blank_but_a_request_to_fill_is_the_blank() -> None:
    """Some templates write captions as "[miejscowość]"; "[wpisz …]" is still a blank."""
    blocks = layout_ir.from_text(
        "W dniu ……………… [dzień/miesiąc/rok] w ……………… [miejscowość]\n"
        "[imię i nazwisko; adres]\n"
        "Kwota: [do uzupełnienia: kwota]"
    )["blocks"]
    assert [h["text"] for h in blocks[0]["inline_hints"]] == ["dzień/miesiąc/rok", "miejscowość"]
    assert blocks[1]["role"] == "hint"
    # A square-bracket caption may also stand before its blank.
    leading = layout_ir.from_text("położonego w [miejscowość] ………. przy ul. ………………")["blocks"][0]
    assert [h["text"] for h in leading["inline_hints"]] == ["miejscowość"]
    assert blocks[2]["role"] == "field"
    assert [s["kind"] for s in blocks[2]["slots"]] == ["placeholder"]


def test_a_caption_names_a_signature_however_long_or_far_along_the_line() -> None:
    ir = extracted(
        "Strony zawarły umowę w dniu ………… (data podpisania umowy).",
        "………………………",
        "(własnoręczny podpis osoby udzielającej pełnomocnictwa)",
        "………………………\t\t\t\t\t\t (miejsce na własnoręczny podpis)",
    )
    # "podpisania" dates the contract; only the noun marks a signature
    assert slot_types(ir) == [["date"], ["signature"], ["signature"]]
    assert ir["blocks"][-1]["slots"][0]["hint"] == "miejsce na własnoręczny podpis"


def test_dots_by_the_names_of_the_parties_are_where_they_sign() -> None:
    ir = extracted(
        "zawarta w dniu ………… pomiędzy:",
        "……………………………………",
        "zwanym w dalszej części umowy „Zleceniodawcą”,",
        "§ 1",
        "Zleceniodawca zleca, a Zleceniobiorca przyjmuje zlecenie.",
        "……………………\t\t\t\t……………………",
        "Zleceniodawca\t\t\t\tZleceniobiorca",
    )
    alias = next(b for b in ir["blocks"] if b["role"] == "party_alias")
    assert alias["alias"] == "Zleceniodawcą"
    # before § 1 dots by a party take its details; after the clauses, its signature
    assert slot_types(ir) == [["date"], ["text"], ["signature", "signature"]]
    # one name under the dots: a party the document speaks of, not any heading
    ir = extracted("§ 1", "Wykonawca wykona dzieło dla Zamawiającego.", "………………………", "Zamawiający")
    assert slot_types(ir) == [["signature"]]


def test_dots_under_a_heading_are_data_not_a_signature() -> None:
    ir = extracted("§ 1", "Zamawiający zleca dzieło.", "Uzasadnienie", "………………………")
    assert slot_types(ir) == [["text"]]


def test_a_signature_left_to_sign_is_no_unfilled_field() -> None:
    template = extracted("Wzywam do zapłaty kwoty ………… zł.", "Z poważaniem ……………… (podpis Wierzyciela)")
    candidate = layout_ir.from_text(
        "Wzywam do zapłaty kwoty 100 zł.\nZ poważaniem ……………… (podpis Wierzyciela)"
    )
    result = layout_ir.evaluate(template, candidate, layout=False)
    assert [(s["type"], s["status"]) for s in result["slots"]] == [
        ("amount", "filled"),
        ("signature", "to_sign"),
    ]


def test_brackets_with_their_own_dots_hold_a_field_unless_they_give_an_example() -> None:
    nested, example = layout_ir.from_text(
        "Czynsz wynosi ………. (słownie: ……………) złotych.\n"
        "Dane przetwarzane są w celu …………… (np. realizacji umowy z dnia …………)."
    )["blocks"]
    assert len(nested["slots"]) == 2 and nested["inline_hints"] == []
    assert [h["text"][:3] for h in example["inline_hints"]] == ["np."]


def test_short_dots_a_postal_code_and_a_spaced_account_number_are_blanks() -> None:
    def blanks(text: str) -> list[str]:
        return [text[a:z] for a, z, _kind in layout_ir._find_blanks(text)]

    assert blanks("w terminie …. dni, zgodnie z k.p.") == ["…."]
    assert blanks("w ..-… ……………… (miejscowość)") == ["..-… ………………"]
    assert blanks("nr: .. .... .... .... [numer rachunku]") == [".. .... .... ...."]
    assert blanks("wynosi … m2, z karą ___% w ciągu ... dni") == ["…", "___", "..."]
    assert blanks("na rachunek bankowy …/gotówką ……") == ["…", "……"]
    # one "…" is a blank only on its own: these trail off or mark words left out
    assert blanks("wspieranie…): i tak dalej… (…) /…/ [ … ] a potem …") == []


def test_a_caption_names_its_blank_across_the_unit_or_year_written_after_it() -> None:
    """A caption after "złotych brutto" or "2026 r." still names the blank before
    them, so it leaves the filled text with the blank. Brackets holding a field
    of their own, or following words of the sentence, stay the document's, and
    a square one before a blank names that blank."""
    ir = extracted(
        "Zapłaci wynagrodzenie w kwocie ……………... złotych brutto (wysokość wynagrodzenia) "
        "(słownie: ……………… złotych) za godzinę.",
        "Toruń, dnia ……………… 2026 r. (data)",
        "Wynagrodzenie w wysokości odpowiadającej……….. godzinom świadczenia usług "
        "(według wynagrodzenia z § 6 ust. 1 umowy).",
        "Płatne na rachunek ……………… lub do rąk Sprzedawcy (pośrednika).",
        "Zawarta w dniu ……………… r. w [miejscowość] ………………",
    )
    wage, dated, hours, cash, place = [b for b in ir["blocks"] if b["slots"]]
    assert [s["hint"] for s in place["slots"]] == [None, "miejscowość"]
    assert [h["text"] for h in wage["inline_hints"]] == ["wysokość wynagrodzenia"]
    assert [(s["id"], s["type"], s["hint"]) for s in wage["slots"]] == [
        ("wysokosc_wynagrodzenia", "amount", "wysokość wynagrodzenia"),
        ("p0_2", "amount", None),
    ]
    assert [(s["id"], s["type"], s["hint"]) for s in dated["slots"]] == [("data", "date", "data")]
    for block in (hours, cash):
        assert block["inline_hints"] == [], block["text"]
        assert block["slots"][0]["hint"] is None, block["text"]
    assert written(wage) == (
        "Zapłaci wynagrodzenie w kwocie {{wysokosc_wynagrodzenia}} złotych brutto "
        "(słownie: {{p0_2}} złotych) za godzinę."
    )
    assert written(dated) == "Toruń, dnia {{data}} 2026 r."


def test_dots_left_after_a_blank_are_its_own_and_the_sentence_keeps_one_period() -> None:
    """ "do ………… . (data/daty)." was filled "do 31 lipca 2027 r. ..": the dot after
    the blank is the blank's, the period after the caption the sentence's. A dot
    that ends the sentence, captions aside, is its period: the space before it
    goes with the blank, so the value meets the period."""

    def blanks(text: str) -> list[str]:
        return [text[a:z] for a, z, _kind in layout_ir._find_blanks(text)]

    assert blanks("od ……… do ………… . (data/daty).") == ["………", "………… ."]
    assert blanks("płatny do dnia ………… . na rachunek ……………") == ["………… .", "……………"]
    assert blanks("obowiązuje do dnia ……… . Strony ustalają, że") == ["……… "]
    assert blanks("w okresie do ……… . (należy wskazać terminy) ") == ["……… "]
    assert blanks("zawarta do dnia ……… .") == ["……… "]
    # spaced columns of dots are two blanks, not one with leftovers
    assert blanks("……………………          ..") == ["……………………"]
    term = layout_ir.from_text("Umowa zawarta na czas od ……… do ………… . (data/daty).")["blocks"][0]
    for k, slot in enumerate(term["slots"]):
        slot["id"] = f"data_{k + 1}"
    assert written(term) == "Umowa zawarta na czas od {{data_1}} do {{data_2}}."
    end = layout_ir.from_text("Obowiązuje do dnia ……… .")["blocks"][0]
    end["slots"][0]["id"] = "data"
    assert written(end) == "Obowiązuje do dnia {{data}}."


def test_check_reads_a_blank_with_the_text_after_it() -> None:
    """ "……… ." gives the blank the space before the period; read alone, without
    the period, the blank looked cut short of its dots."""
    source = docx("Umowa obowiązuje do dnia ……… .", "Płatne do dnia ………… . na rachunek ……………")
    assert layout_ir.check(source, layout_ir.extract(source)) == []


def test_a_term_defined_in_brackets_is_the_documents_own_text() -> None:
    """A filled document drops captions: a bracket defining a term the contract
    goes on to use ("(zwanego dalej „Przedmiot najmu”)") is no caption and no
    hint, and its blank is named as if the bracket were not there."""
    forms = [
        "zwany dalej Najemcą", "zwana dalej „Umową”", "zwane dalej Lokalem",
        "zwanego dalej „Przedmiot najmu”", "zwanej dalej Nieruchomością",
        "zwanym dalej Wynajmującym", "zwanymi dalej Stronami", "zwanych dalej łącznie Stronami",
        "zwanym w dalszej części umowy Zleceniodawcą", "dalej jako Przedsiębiorstwo",
        "dalej jako k.p.", "dalej: „Umowa”", "dalej „Umowa”", "określany dalej jako Wykonawca",
    ]
    lines = layout_ir.from_text("\n".join(f"Strona ……………… ({form})." for form in forms))["blocks"]
    assert [b["inline_hints"] for b in lines] == [[]] * len(forms)
    ir = extracted(
        "Lokal położony przy ul. ……………… (zwanego dalej „Przedmiot najmu”).",
        "Sprzedaż przedsiębiorstwa o nazwie ……………… (dalej jako Przedsiębiorstwo).",
        "………………………………",
        "(zwanym dalej „Wynajmującym”)",
        "………………………………",
        "(zwanych dalej łącznie Stronami)",
        "Powyższy wniosek motywuję tym, że ………………",
        "(dalej należy szczegółowo opisać powód.",
    )
    blocks = ir["blocks"]
    assert [(s["id"], s["hint"]) for b in blocks[:2] for s in b["slots"]] == [
        ("p0_1", None),
        ("p1_1", None),
    ]
    assert written(blocks[0]) == "Lokal położony przy ul. {{p0_1}} (zwanego dalej „Przedmiot najmu”)."
    assert [b["role"] for b in blocks[2:]] == [
        "blank_line", "party_alias", "blank_line", "party_alias", "body", "hint",
    ]
    assert [s["hint"] for b in blocks[2:] for s in b["slots"]] == [
        None, None, "dalej należy szczegółowo opisać powód.",
    ]


def test_no_template_drops_a_term_it_defines() -> None:
    """No shipped template keeps a term definition as a caption or a hint, nor
    names a blank after one."""
    for row in templates():
        for b in row.document["blocks"]:
            where = f"{row.id} p{b['p']}"
            notes = [h["text"] for h in b["inline_hints"]]
            if b["role"] == "hint":
                notes.append(b["text"])
            notes += [s["hint"] for s in b["slots"] if s["hint"]]
            assert not any(layout_ir._TERM_DEFINITION.search(note) for note in notes), where
            defined = {
                layout_ir.slug(m.group(1) or m.group(2))
                for m in layout_ir._PAREN_GROUPS.finditer(b["text"])
                if layout_ir._TERM_DEFINITION.search(m.group(0))
            }
            assert not {re.sub(r"_\d+$", "", s["id"]) for s in b["slots"]} & defined, where


def test_shipped_templates_mark_the_blanks_and_captions_the_rules_find() -> None:
    """The YAML of a template is what extraction would write: a rule that
    changes the blanks or captions it finds changes every template it touches."""
    for row in templates():
        for b in row.document["blocks"]:
            if b["role"] in ("hint", "spacer", "pagebreak"):
                continue
            where = f"{row.id} p{b['p']}"
            found = layout_ir._find_blanks(b["text"])
            assert [(s["start"], s["end"]) for s in b["slots"]] == [(a, z) for a, z, _k in found], where
            fresh = layout_ir.Block(p=b["p"], role="body", text=b["text"])
            layout_ir.classify([fresh])
            if fresh.role != "hint":
                assert b["inline_hints"] == fresh.inline_hints, where


def test_no_template_leaves_dots_outside_a_blank() -> None:
    """A "…" or "___" without a slot was printed as it stood in the finished
    contract, and nobody was asked for the value. Two paragraphs keep dots that
    are no blank: a caption under one ("od……… do………") and a list trailing off."""
    bare = {
        (row.id, b["p"])
        for row in templates()
        for b in row.document["blocks"]
        for run in re.finditer(r"…|\.{2,}|_{2,}", b["text"])
        if not any(s["start"] <= run.start() and run.end() <= s["end"] for s in b["slots"])
    }
    assert bare == {("umowa_o_prace", 24), ("statut/statut_stowarzyszenia", 33)}


def test_every_blank_is_spaced_as_its_value_reads() -> None:
    """ "na rachunek bankowy…" was filled "na rachunek bankowy12 1020 …", "……zł"
    was filled "100zł" and "…… (nazwa banku)nr:" lost the space with its caption;
    "w …… (miejscowość) , pomiędzy" was filled "w Krakowie , pomiędzy"."""
    before = re.compile(r"(?:[^\W_]|[,:]|[,:;][ \xa0]{2,}|[ \xa0][,:;][ \xa0]*)\Z")
    # "……   ……" are two columns, "…… / ……" two variants
    after = re.compile(r"[^\W_]|[ \xa0]+(?:[,.;:)](?![.…])|/\w)")
    wrong = [
        f"{row.id} p{b['p']}: {b['text'][max(edge - 12, 0) : edge + 12]!r}"
        for row in templates()
        for b in row.document["blocks"]
        for edge, found in [
            *((s["start"], before.search(b["text"][: s["start"]])) for s in b["slots"]),
            *((m["end"], after.match(b["text"][m["end"] :])) for m in b["slots"] + b["inline_hints"]),
        ]
        if found
    ]
    assert wrong == []


def test_a_blank_before_the_notice_period_is_named_after_it() -> None:
    """ "z zachowaniem ………… okresu wypowiedzenia" has no caption to name the blank."""
    for row in templates():
        for b in row.document["blocks"]:
            for s in b["slots"]:
                if re.match(r"\s+okresu wypowiedzenia", b["text"][s["end"] :]):
                    assert s["hint"] == "okres wypowiedzenia", f"{row.id} p{b['p']}"


def test_a_note_on_what_to_write_may_lead_its_blank_or_hold_brackets() -> None:
    leading, legal, words = layout_ir.from_text(
        "Dowód (należy wypisać wszystkie dowody) ………;\n"
        "Zgodnie z ustawą (art. 5 Kodeksu cywilnego) ……… zobowiązuje się do zapłaty.\n"
        "Kara w wysokości ……… zł (słownie: ……… złotych) (wskazać kwotę) za naruszenie."
    )["blocks"]
    assert [h["text"] for h in leading["inline_hints"]] == ["należy wypisać wszystkie dowody"]
    assert legal["inline_hints"] == []  # a legal basis is the sentence's own
    assert [h["text"] for h in words["inline_hints"]] == ["wskazać kwotę"]
    # a part of the details is optional, not the field
    author, note = layout_ir.from_text(
        "………………………\n(miejsce na dane autora, (opcjonalnie) wskazanie osoby reprezentującej)"
    )["blocks"]
    assert (note["role"], note["hint_for"], author["optional"]) == ("hint", author["p"], False)
    assert author["slots"][0]["hint"].endswith("(opcjonalnie) wskazanie osoby reprezentującej")


def test_a_note_to_the_drafter_names_the_blank_beside_it() -> None:
    """ "(należy szczegółowo opisać całe zdarzenie)" stood in the finished crime
    report: a note no blank has for its caption is printed as text. A choice to
    make ("należy wybrać") names no blank."""
    note = re.compile(r"należy (?!wybrać)|\b(?:wpisać|wskazać|podać|opisać|miejsce na)\b|\bnp\.")
    printed = []
    for row in templates():
        by_p = {b["p"]: b for b in row.document["blocks"]}
        above = None
        for b in row.document["blocks"]:
            text, where = b["text"], f"{row.id} p{b['p']}"
            if b["role"] == "hint":
                target = by_p.get(b["hint_for"])
                if note.search(text) and target and not target["slots"]:
                    printed.append(where)
                continue
            if above and above["slots"] and re.fullmatch(r"\([^)]*|\(.*\(.*\).*\)", text.strip()):
                printed.append(where)
            captions = [h["start"] for h in b["inline_hints"]]
            for m in re.finditer(r"\([^()]+\)", text):
                beside = any(
                    re.fullmatch(r"\W*(?:\w+\W+){0,2}", text[s["end"] : m.start()])
                    if s["end"] <= m.start()
                    else not text[m.end() : s["start"]].strip()
                    for s in b["slots"]
                )
                if beside and note.search(m.group()) and m.start() not in captions:
                    printed.append(where)
            if b["role"] not in ("spacer", "pagebreak"):
                above = b
    assert printed == []


def test_no_template_leaves_two_spaces_beside_a_blank_or_a_caption() -> None:
    """ "(data)  w" was filled "1 lutego 2027 r.  w Toruniu": the caption goes with
    the spaces before it, the second space stayed. Prose keeps one space by a
    blank or a caption; a line laid out with spaces (signatures, columns) keeps
    its own."""
    for row in templates():
        for b in row.document["blocks"]:
            if b["role"] in ("hint", "spacer", "pagebreak", "blank_line", "signature_line"):
                continue
            ends = {s["end"] for s in b["slots"]} | {h["end"] for h in b["inline_hints"]}
            starts = {s["start"] for s in b["slots"]} | {h["start"] for h in b["inline_hints"]}
            for run in re.finditer(r"(?<=\S)[ \xa0]{2,3}(?=\S)", b["text"]):
                assert run.start() not in ends and run.end() not in starts, (
                    f"{row.id} p{b['p']}: {b['text'][max(0, run.start() - 20) : run.end() + 20]!r}"
                )


def test_no_template_names_a_day_it_leaves_no_blank_for() -> None:
    """The agreement ended the employment "z dniem (data upływu okresu wypowiedzenia)": the
    day the parties had agreed on had nowhere to go."""
    for row in templates():
        for b in row.document["blocks"]:
            for m in re.finditer(r"\((?:data|dzień|termin)\b", b["text"]):
                ends = [s["end"] for s in b["slots"] if s["end"] <= m.start()]
                between = b["text"][max(ends, default=0) : m.start()].replace(" r. ", "")
                assert ends and not re.search(r"\w", between), (
                    f"{row.id} p{b['p']}: {b['text'][m.start() :][:60]!r}"
                )


def test_no_template_prints_a_year_beside_a_blank_for_the_day() -> None:
    """A day written into "…… 2025 r." read "5 stycznia 2027 r. 2025 r."."""
    for row in templates():
        for b in row.document["blocks"]:
            for s in b["slots"]:
                after = b["text"][s["end"] : s["end"] + 12]
                assert not re.match(r"\s*(?:19|20)\d\d", after), f"{row.id} p{b['p']}: {after!r}"


@pytest.mark.parametrize(
    "template_id, stated, asked",
    [
        (
            "pozew/pozew_o_ochrone_dobr_osobistych",
            "podjął próbę mediacji",
            "czy strony podjęły próbę mediacji lub innego pozasądowego rozwiązania sporu,"
            " a jeżeli nie, z jakiej przyczyny",
        ),
        (
            "wniosek_pracowniczy/wniosek_o_udzielenie_dni_wolnych_na_opieke_nad_dzieckiem",
            "nie będzie korzystał",
            "czy drugi rodzic korzystał lub będzie korzystał ze zwolnienia",
        ),
    ],
)
def test_a_template_states_no_fact_nobody_gave(template_id: str, stated: str, asked: str) -> None:
    """The claim said the defendant had tried mediation, the leave request that the other
    parent took no days: whether they did is a blank."""
    [document] = [row.document for row in templates() if row.id == template_id]
    assert not any(stated in b["text"] for b in document["blocks"])
    assert asked in [s["label"] or s["hint"] for b in document["blocks"] for s in b["slots"]]


@pytest.mark.parametrize(
    "template_id, asked",
    [
        (
            "umowa_najmu/umowa_najmu_okazjonalnego_lokalu_oswiadczenie_o_poddaniu_sie_egzekucji",
            ["Wynajmujący: imię i nazwisko lub firma, miejsce zamieszkania lub siedziba i adres"],
        ),
        (
            "wniosek_pracowniczy/wniosek_o_udzielenie_urlopu_opiekunczego",
            ["data początku urlopu opiekuńczego", "data końca urlopu opiekuńczego"],
        ),
        (
            "wniosek_pracowniczy/wniosek_o_udzielenie_urlopu_wychowawczego_lub_jego_czesci",
            [
                "imię i nazwisko dziecka",
                "data urodzenia dziecka",
                "wymiar urlopu wychowawczego",
                "data początku urlopu wychowawczego",
                "data końca urlopu wychowawczego",
            ],
        ),
    ],
)
def test_a_blank_says_whose_or_which_it_is(template_id: str, asked: list[str]) -> None:
    """The tenant stood as the landlord too, and a leave ran "do dnia od 11 stycznia …"."""
    [document] = [row.document for row in templates() if row.id == template_id]
    labels = [s["label"] or s["hint"] for b in document["blocks"] for s in b["slots"]]
    assert [label for label in labels if label in asked] == asked


def test_a_caption_broken_over_paragraphs_names_the_dots_above_it() -> None:
    blocks = layout_ir.from_text(
        "………………\n"
        "(dane Pracodawcy, imię i nazwisko, adres lub\n"
        "określenie firmy, adresu siedziby, NIP-u)\n"
        "(Dane pracownika)"
    )["blocks"]
    assert [b["role"] for b in blocks] == ["blank_line", "hint", "hint", "hint"]
    assert blocks[0]["slots"][0]["hint"] == (
        "dane Pracodawcy, imię i nazwisko, adres lub określenie firmy, adresu siedziby, NIP-u"
    )
    # a caption after one already bound belongs to what follows, not to the same dots
    assert blocks[3]["hint_for"] is None


def test_an_editors_note_left_unclosed_is_still_a_note() -> None:
    """A filled document must not carry "(dalej należy opisać …" as its own text."""
    blocks = layout_ir.from_text(
        "Powyższy wniosek motywuję tym, że ………………\n"
        "(dalej należy szczegółowo opisać powód.\n"
        "UZASADNIENIE\n"
        "………………………………\n"
        "(w tym miejscu należy uzasadnić reklamację, np.:\n"
        "- nie ma właściwości, które rzecz powinna mieć;\n"
        "- została wydana w stanie niezupełnym.\n"
        "\n"
        "- paragon"
    )["blocks"]
    roles = [b["role"] for b in blocks]
    assert roles == ["body", "hint", "body", "blank_line", "hint", "hint", "hint", "spacer", "item"]
    assert [b["hint_for"] for b in blocks if b["role"] == "hint"] == [0, 3, 3, 3]
    assert {b["hint_kind"] for b in blocks if b["role"] == "hint"} == {"instruction"}
    assert blocks[0]["slots"][0]["hint"] == "dalej należy szczegółowo opisać powód."


def test_a_slash_inside_a_caption_is_not_a_choice() -> None:
    date_line = "W dniu ……………… (dzień/miesiąc/rok) w ……………… (miejscowość)"
    choice = "na okres próbny od ……………… / na czas określony do ……………… / na czas nieokreślony"
    blocks = layout_ir.from_text(f"{date_line}\n{choice}")["blocks"]
    assert blocks[0]["alternatives"] == 0
    assert blocks[1]["alternatives"] == 3


def _block(template_id: str, p: int) -> dict:
    row = next(row for row in templates() if row.id == template_id)
    return next(block for block in row.document["blocks"] if block["p"] == p)


def _variants(block: dict) -> list[str]:
    return [block["text"][a:z] for a, z in block["choices"]]


def _variant_of(block: dict) -> list[int | None]:
    """The variant each blank sits in, None for a blank outside the choice."""
    return [
        next(
            (k for k, (a, z) in enumerate(block["choices"]) if a <= s["start"] and s["end"] <= z),
            None,
        )
        for s in block["slots"]
    ]


def _labels(row) -> dict[str, str]:
    """The label of every blank that has one and no name in a caption."""
    return {s["id"]: s["label"] for b in row.document["blocks"] for s in b["slots"] if s["label"]}


def test_every_blank_in_a_sentence_has_a_name() -> None:
    """Cut from its sentence, a label said "Umowy zawartej na czas określony od" for the day a
    lease starts. A sum in words is named by the sum before it."""
    bare = re.compile(r"data|miejscowość|dzień/miesiąc/rok|miejscowość, data .*", re.I)
    for row in templates():
        for block in row.document["blocks"]:
            for slot in block["slots"]:
                where = f"{row.id} {slot['id']}"
                name = slot["hint"] or slot["label"]
                context = slot["context"] or ""
                example = any(
                    note["start"] < slot["start"] < note["end"] for note in block["inline_hints"]
                )
                if re.search(r"[^\W\d_]", context) and "słownie" not in context and not example:
                    assert name, where
                assert not name or not bare.fullmatch(name), where
                assert not re.search(r"[…▢\n]", slot["label"] or ""), where


def test_the_day_a_contract_is_made_has_one_name_wherever_it_is_asked() -> None:
    """§ 9 of the lease asks it again, § 4 of the preliminary contract the day of the promised
    one: another name is another day."""
    rows = {row.id: row for row in templates()}

    def dates(template_id: str) -> list[str]:
        slots = [s for b in rows[template_id].document["blocks"] for s in b["slots"]]
        return [s["hint"] for s in slots if s["type"] == "date" and s["hint"]]

    lease = dates("umowa_najmu/umowa_najmu_okazjonalnego_lokalu")
    assert lease.count("data zawarcia umowy") == 2
    assert dates("umowa_przedwstepna").count("data zawarcia umowy przyrzeczonej") == 3


def test_a_contract_term_is_a_choice_between_two_dated_variants() -> None:
    """ "na czas nieoznaczony od dnia …/oznaczony od … do …" has two parts, too few
    for `_alternatives`: the template marks each variant and names each date by
    the variant it belongs to."""
    for template_id, p, variants in (
        ("umowa_zlecenia", 27, ["nieoznaczony od dnia ……..…..", "oznaczony od …….… do ………… ."]),
        (
            "umowa_uslug/umowa_o_swiadczenie_uslug_sprzatania",
            43,
            ["nieoznaczony od dnia ………………", "oznaczony od dnia …… do dnia ……… "],
        ),
    ):
        block = _block(template_id, p)
        assert _variants(block) == variants, template_id
        assert block["alternatives"] == 2, template_id
        assert _variant_of(block) == [0, 1, 1], template_id
        assert [(slot["id"], slot["type"], slot["hint"]) for slot in block["slots"]] == [
            ("data_poczatku_umowy_na_czas_nieoznaczony", "date",
             "data początku umowy na czas nieoznaczony"),
            ("data_poczatku_umowy_na_czas_oznaczony", "date", "data początku umowy na czas oznaczony"),
            ("data_konca_umowy_na_czas_oznaczony", "date", "data końca umowy na czas oznaczony"),
        ], template_id


def test_a_term_written_in_one_variant_leaves_no_date_of_the_other_unfilled() -> None:
    row = next(row for row in templates() if row.id == "umowa_zlecenia")
    candidate = layout_ir.from_text(
        "Umowa zostaje zawarta na czas nieoznaczony od dnia 1 lutego 2027 r."
    )
    result = layout_ir.evaluate(layout_ir.text_lines(row.document), candidate, layout=False)
    assert {s["id"]: s["status"] for s in result["slots"] if s["p"] == 27} == {
        "data_poczatku_umowy_na_czas_nieoznaczony": "choice",
        "data_poczatku_umowy_na_czas_oznaczony": "choice",
        "data_konca_umowy_na_czas_oznaczony": "choice",
    }


def test_umowa_zlecenia_pays_by_the_hour_unless_the_month_is_chosen() -> None:
    block = _block("umowa_zlecenia", 33)
    assert _variants(block) == ["za każdą przepracowaną godzinę przez Zleceniobiorcę", "miesięcznie"]
    assert block["text"].endswith("Zleceniobiorcę/miesięcznie.")
    # the amount and its words, typed as every other template types them, lie outside the choice
    assert [(slot["id"], slot["type"]) for slot in block["slots"]] == [
        ("wysokosc_wynagrodzenia", "amount"),
        ("p33_2", "amount"),
    ]
    assert _variant_of(block) == [None, None]


def test_a_blank_outside_the_choice_is_read_like_any_other() -> None:
    """Only the blanks of the variants are left to the choice: the wage beside
    "miesięcznie" is filled or not, whichever unit the document took."""
    row = next(row for row in templates() if row.id == "umowa_zlecenia")
    block = _block("umowa_zlecenia", 33)
    (a, _), (b, z) = block["choices"]
    first, second = block["slots"]
    text = block["text"]

    def written(amount: str, variant: tuple[int, int]) -> str:
        return (
            text[: first["start"]] + amount + text[first["end"] : second["start"]]
            + "trzy tysiące" + text[second["end"] : a] + text[variant[0] : variant[1]] + text[z:]
        )

    bp = layout_ir.text_lines(row.document)
    for amount, variant, status in (
        ("3000", (b, z), "filled"),
        ("3000", (a, block["choices"][0][1]), "filled"),
        ("……………", (b, z), "unfilled"),
    ):
        result = layout_ir.evaluate(bp, layout_ir.from_text(written(amount, variant)), layout=False)
        assert {s["id"]: s["status"] for s in result["slots"] if s["p"] == 33} == {
            "wysokosc_wynagrodzenia": status,
            "p33_2": "filled",
        }, (amount, variant)


CHOICE = """\
category: umowa_uslug
default_size: 11
page: {size: [11906, 16838], margins: {}}
blocks:
- p: 0
  role: body
  layout: {}
  text: Płatne ……… zł za godzinę / ……… zł miesięcznie.
  slots:
  - {id: stawka, span: [7, 10], type: amount, hint: stawka godzinowa}
  - {id: pensja, span: [27, 30], type: amount, hint: pensja}
  choices: [[7, 24], [27, 45]]
"""


def test_choices_are_read_checked_and_written_back() -> None:
    ir = layout_ir.from_yaml(CHOICE)
    block = ir["blocks"][0]
    assert _variants(block) == ["……… zł za godzinę", "……… zł miesięcznie"]
    assert block["alternatives"] == 2
    again = layout_ir.to_yaml(ir, template=None, category="umowa_uslug")
    assert "  choices: [[7, 24], [27, 45]]\n" in again
    assert "alternatives" not in again
    assert layout_ir.from_yaml(again) == ir


def test_a_choice_must_mark_two_ordered_variants_without_cutting_a_blank() -> None:
    for spans in (
        "[[7, 24]]",  # one variant is no choice
        "[[7, 24], [27, 47]]",  # past the end of the text
        "[[27, 45], [7, 24]]",  # out of order
        "[[7, 28], [27, 45]]",  # overlapping
        "[[8, 24], [27, 45]]",  # cuts the first blank
        "[[7, 24], [24, 24]]",  # an empty variant
    ):
        with pytest.raises(ValueError, match="choices"):
            layout_ir.from_yaml(CHOICE.replace("[[7, 24], [27, 45]]", spans))


def test_a_choice_stays_with_the_line_it_sits_on() -> None:
    ir = layout_ir.from_yaml(
        CHOICE.replace("text: Płatne", "text: \"Wynagrodzenie\\nPłatne")
        .replace("miesięcznie.", "miesięcznie.\"")
        .replace("[7, 10]", "[21, 24]")
        .replace("[27, 30]", "[41, 44]")
        .replace("[[7, 24], [27, 45]]", "[[21, 38], [41, 59]]")
    )
    head, line = layout_ir.text_lines(ir)["blocks"]
    assert head["choices"] == [] and head["alternatives"] == 0
    assert _variants(line) == ["……… zł za godzinę", "……… zł miesięcznie"]
    assert line["alternatives"] == 2


def test_umowa_zlecenia_fills_without_the_artefacts_of_its_manual_test() -> None:
    """A caption across "złotych brutto", dots left before the period and two
    spaces after a caption each left a mark in the filled umowa zlecenia."""
    dated, term, wage = (_block("umowa_zlecenia", p) for p in (3, 27, 33))
    assert written(dated) == "Zawarta w dniu {{data}} w {{miejscowosc}}, "
    assert written(term).endswith(" do {{data_konca_umowy_na_czas_oznaczony}}.")
    assert (
        "w kwocie {{wysokosc_wynagrodzenia}} złotych brutto (słownie: {{p33_2}} złotych) za"
        in written(wage)
    )


def test_umowa_zlecenia_names_each_task_line() -> None:
    slots = [_block("umowa_zlecenia", p)["slots"][0] for p in (21, 22, 23)]
    assert [(slot["id"], slot["type"], slot["hint"]) for slot in slots] == [
        ("czynnosc_1", "content", "czynność 1"),
        ("czynnosc_2", "content", "czynność 2"),
        ("czynnosci_do_ktorych_wykonania_bedzie_zobowiazan", "content",
         "czynności, do których wykonania będzie zobowiązany Zleceniobiorca"),
    ]


def test_the_parking_lease_takes_any_landlord() -> None:
    """The template took the landlord for a housing community: a private person was
    written in as the community's representative. The landlord is asked for as the
    tenant is, and who represents one is a part of the same blank, so a person
    leaves no "reprezentowaną przez" with a gap behind."""
    row = next(r for r in templates() if r.id == "umowa_najmu/umowa_najmu_miejsca_parkingowego")
    blocks = [b for b in row.document["blocks"] if b["role"] != "spacer"]
    assert not [b["text"] for b in blocks if re.search("wspólnot|reprezentowan", b["text"], re.I)]
    parties = blocks[2 : [b["role"] for b in blocks].index("clause_heading")]
    landlord, tenant = (b for b in parties if b["role"] == "hint")
    details = (
        "imię i nazwisko/firma; miejsce zamieszkania/siedziba i adres; "
        "nr i seria dokumentu tożsamości; PESEL, NIP"
    )
    assert landlord["text"] == (
        f"[oznaczenie Wynajmującego - {details}; (opcjonalnie) osoba reprezentująca]"
    )
    assert tenant["text"] == f"[oznaczenie Najemcy - {details}]"
    assert [b["text"].strip() for b in parties if not b["slots"] and b["role"] != "hint"] == [
        "pomiędzy:",
        "zwanym w treści umowy Wynajmującym,",
        "a",
        "zwanym w treści umowy Najemcą,",
        "zwanymi dalej łącznie Stronami.",
    ]
    plot, court = (_block(row.id, p) for p in (29, 65))
    assert plot["text"].endswith("nieruchomości położonej w [miejscowość] ………. przy ul. ……………… .")
    assert "miejsce zamieszkania/siedzibę Wynajmującego." in court["text"]


def test_the_office_lease_asks_for_its_premises_once() -> None:
    """§ 1 and § 2 each asked for the town and the street of the same premises: a
    request gives them once, so one of the two stayed a gap. A blank with no caption
    has a label of its own, not the words it was cut from ("Położonym w przy ul. …")."""
    row = next(r for r in templates() if r.id == "umowa_najmu/umowa_najmu_powierzchni_biurowej")
    premises, leased = (_block(row.id, p) for p in (19, 22))
    assert "położonym w {{p19_1}} przy ul. {{p19_2}} (zwanego" in written(premises)
    assert leased["slots"] == []
    assert leased["text"].endswith("powierzchnię w pomieszczeniu lokalu, o którym mowa w § 1.")
    slots = [s for b in row.document["blocks"] for s in b["slots"] if s["type"] != "signature"]
    assert {s["id"]: s["label"] for s in slots if s["label"]} == {
        "p19_1": "położenie lokalu (miejscowość)",
        "p19_2": "ulica i numer lokalu",
        "p25_2": "powierzchnia w metrach kwadratowych",
        "p25_1": "powierzchnia słownie",
        "p31_1": "stawka czynszu za metr kwadratowy",
        "p31_2": "stawka czynszu za metr kwadratowy słownie",
        "p31_3": "czynsz miesięczny",
        "p31_4": "czynsz miesięczny słownie",
        "nalezy_wpisac_stawke": "czynsz miesięczny",
        "p33_2": "czynsz miesięczny słownie",
        "p42_1": "data początku najmu na czas określony",
        "p42_2": "data końca najmu na czas określony",
        "p42_3": "data początku najmu na czas nieokreślony",
        "p46_1": "data udostępnienia powierzchni",
    }
    assert [s["id"] for s in slots if not (s["label"] or s["hint"])] == []
    # the printed caption says "stawkę", which § 5 ust. 1 uses for the rent of one metre
    rent = _block(row.id, 33)
    assert [h["text"] for h in rent["inline_hints"]] == ["należy wpisać stawkę"]
    assert rent["slots"][0]["hint"] == "należy wpisać czynsz miesięczny, nie stawkę za metr kwadratowy"


@pytest.mark.parametrize(
    ("template_id", "p", "variants", "labels"),
    [
        (
            "umowa_najmu_miejsca_parkingowego",
            36,
            ["na czas nieokreślony od dnia {}", "na czas określony od dnia {} do dnia {}"],
            ["data początku najmu na czas nieokreślony", "data początku najmu na czas określony",
             "data końca najmu na czas określony"],
        ),
        (
            "umowa_najmu_powierzchni_biurowej",
            42,
            ["czas określony od {} do {}", "czas nieokreślony, począwszy od dnia {}"],
            ["data początku najmu na czas określony", "data końca najmu na czas określony",
             "data początku najmu na czas nieokreślony"],
        ),
        (
            "umowa_najmu_rzeczy_ruchomej",
            58,
            ["na czas oznaczony od dnia {} do dnia {}, z zastrzeżeniem ust. 2 niniejszego paragrafu",
             "na czas nieoznaczony"],
            ["data początku najmu na czas oznaczony", "data końca najmu na czas oznaczony"],
        ),
        (
            "umowa_najmu_powierzchni_reklamowej",
            50,
            ["czas oznaczony od dnia {} do dnia {}", "czas nieoznaczony"],
            ["data początku najmu na czas oznaczony", "data końca najmu na czas oznaczony"],
        ),
        (
            "umowa_najmu_nieruchomosci_nielokalowej",
            43,
            ["oznaczony, od dnia {} do dnia {} (data początku i zakończenia obowiązywania umowy)",
             "nieoznaczony począwszy od dnia {} (data początku obowiązywania umowy)"],
            ["data początku najmu na czas oznaczony", "data końca najmu na czas oznaczony",
             "data początku najmu na czas nieoznaczony"],
        ),
        (
            "umowa_najmu_pokoju",
            32,
            ["na czas określony od {} do {}", "na czas nieokreślony"],
            ["data początku najmu na czas określony", "data końca najmu na czas określony"],
        ),
        (
            "umowa_dzierzawy_nieruchomosci_rolnej",
            17,
            ["na czas nieokreślony", "na okres {} (słownie: {})"],
            ["okres dzierżawy", "okres dzierżawy słownie"],
        ),
    ],
)
def test_a_lease_for_a_term_or_without_one_is_a_choice(
    template_id: str, p: int, variants: list[str], labels: list[str]
) -> None:
    """Unmarked, both terms stayed in the finished contract."""
    block = _block(f"umowa_najmu/{template_id}", p)
    cut = iter(block["slots"])
    expected = [
        re.sub(r"\{\}", lambda _: block["text"][(s := next(cut))["start"] : s["end"]].strip(), v)
        for v in variants
    ]
    assert [v.strip() for v in _variants(block)] == expected
    assert _variant_of(block) == [k for k, v in enumerate(variants) for _ in range(v.count("{}"))]
    assert [s["label"] or s["hint"] for s in block["slots"]] == labels


@pytest.mark.parametrize("kind", ["fizjoterapeutycznego", "stomatologicznego"])
def test_a_surgery_is_let_for_a_term_or_without_one(kind: str) -> None:
    block = _block(f"umowa_najmu/umowa_najmu_gabinetu_{kind}", 42)
    open_ended, fixed = _variants(block)
    assert open_ended == "nieokreślony"
    assert fixed.startswith("określony, czyli od dnia ")
    assert _variant_of(block) == [1, 1]
    assert [s["label"] for s in block["slots"]] == [
        "data początku najmu na czas określony", "data końca najmu na czas określony"
    ]
    assert written(block) == (
        "Umowa zostaje zawarta na czas nieokreślony/określony, czyli od dnia {{p42_1}} do dnia "
        "{{jezeli_umowa_bedzie_zawarta_na_czas_okreslony_na}}. "
    )


def test_the_word_for_a_lease_without_a_term_stands_only_in_its_variant() -> None:
    """A variant without a blank is chosen by a word of the request that nothing else in the
    template has. A note on the notice clause ("postanowienie przy umowie zawartej na czas
    nieoznaczony") had it too, and was printed in the contract."""
    chosen = 0
    for row in templates():
        if not row.id.startswith("umowa_najmu/"):
            continue
        for block in row.document["blocks"]:
            if re.search(r"nie(?:oznaczon|określon)", block["text"]):
                assert len(block["choices"]) == 2, f"{row.id} p{block['p']}"
                chosen += 1
    assert chosen == 9


def _settled(block: dict) -> list[str]:
    """The block as a document reads with each variant chosen."""
    first, last = block["choices"][0][0], block["choices"][-1][1]

    def part(a: int, z: int) -> str:
        kept = {
            key: [
                {**row, "start": row["start"] - a, "end": row["end"] - a}
                for row in block[key]
                if a <= row["start"] and row["end"] <= z
            ]
            for key in ("slots", "inline_hints")
        }
        return written({"text": block["text"][a:z], **kept})

    ends = part(0, first), part(last, len(block["text"]))
    return [part(a, z).join(ends) for a, z in block["choices"]]


@pytest.mark.parametrize(
    ("template_id", "p", "settled"),
    [
        (
            "umowa_pozyczki",
            21,
            [
                "Kwota pożyczki zostanie przekazana przez Pożyczkodawcę przelewem na rachunek "
                "bankowy Pożyczkobiorcy  prowadzony w banku {{nazwa_banku}} o numerze "
                "{{numer_rachunku}} po zawarciu niniejszej umowy, nie później niż w terminie "
                "{{ilosc}} dni od dnia jej zawarcia.",
                "Kwota pożyczki zostanie przekazana przez Pożyczkodawcę do rąk własnych "
                "Pożyczkobiorcy po zawarciu niniejszej umowy, nie później niż w terminie "
                "{{ilosc}} dni od dnia jej zawarcia.",
            ],
        ),
        (
            "umowa_pozyczki",
            25,
            [
                "Pożyczkobiorca zobowiązuje się do spłaty pożyczki do dnia {{data}} r. na rachunek "
                "bankowy Pożyczkodawcy prowadzony w banku {{nazwa_banku_2}} o numerze "
                "{{numer_rachunku_2}}.",
                "Pożyczkobiorca zobowiązuje się do spłaty pożyczki do dnia {{data}} r. do rąk "
                "własnych Pożyczkodawcy.",
            ],
        ),
        (
            "umowa_pozyczki",
            28,
            [
                "(opcjonalnie) Raty pożyczki będą płatne do dnia {{dzien}} każdego miesiąca, na "
                "rachunek bankowy Pożyczkodawcy, o którym mowa w § 2 ust. 1.",
                "(opcjonalnie) Raty pożyczki będą płatne do dnia {{dzien}} każdego miesiąca, do "
                "rąk własnych Pożyczkodawcy.",
            ],
        ),
        (
            "umowa_pozyczki",
            29,
            [
                "Za dotrzymanie terminu spłaty, o którym mowa w § 2 ust. 1, uważa się "
                "zaksięgowanie wpłaconej kwoty na rachunku bankowym Pożyczkodawcy, o którym mowa "
                "w § 2 ust. 1, w tym dniu lub wcześniej.",
                "Za dotrzymanie terminu spłaty, o którym mowa w § 2 ust. 1, uważa się zapłatę do "
                "rąk własnych Pożyczkodawcy w tym dniu lub wcześniej.",
            ],
        ),
        (
            "umowa_najmu/umowa_najmu_instytucjonalnego",
            67,
            [
                "Kaucja zostanie przelana na rachunek bankowy Wynajmującego określony w § 4 "
                "ust. 3,\nw terminie {{p67_1}} dni od podpisania niniejszej umowy.",
                "Kaucja zostanie przelana na rachunek bankowy Wynajmującego określony w § 4 "
                "ust. 3,\nz chwilą podpisania przez Strony protokołu zdawczo-odbiorczego.",
            ],
        ),
        (
            "umowa_najmu/umowa_najmu_okazjonalnego_lokalu",
            58,
            [
                "Kaucja zostanie przelana na rachunek bankowy Wynajmującego określony w § 4 "
                "ust. 3,\nw terminie {{p58_1}} dni od podpisania niniejszej umowy.",
                "Kaucja zostanie przelana na rachunek bankowy Wynajmującego określony w § 4 "
                "ust. 3,\nz chwilą podpisania przez Strony protokołu zdawczo-odbiorczego.",
            ],
        ),
        (
            "umowa_uslug/umowa_o_swiadczenie_uslug_sprzatania",
            38,
            [
                "Za wykonanie przedmiotu umowy Zleceniodawca zapłaci Zleceniobiorcy "
                "wynagrodzenie w\xa0kwocie {{p38_1}} złotych brutto miesięcznie.",
                "Zleceniodawca zobowiązuje się za wykonanie/wykonywanie czynności wskazanych w "
                "§ 2, zapłacić Zleceniobiorcy wynagrodzenie w kwocie {{p38_2}} (słownie: "
                "{{p38_3}}) złotych brutto za każdą przepracowaną godzinę przez Zleceniobiorcę.",
            ],
        ),
    ],
)
def test_either_way_of_two_reads_as_a_sentence_of_its_own(
    template_id: str, p: int, settled: list[str]
) -> None:
    """ "przelewem … / (opcjonalnie) do rąk własnych …": unmarked, both stayed in the contract."""
    assert _settled(_block(template_id, p)) == settled


def test_a_way_out_marked_optional_after_a_slash_is_always_a_choice() -> None:
    marked = 0
    for row in templates():
        for block in row.document["blocks"]:
            for note in re.finditer(r"/\s*[\[(]opcjonalnie[\])]", block["text"]):
                (_, end), (start, _) = block["choices"]
                assert end <= note.start() and note.end() <= start, f"{row.id} p{block['p']}"
                marked += 1
    assert marked == 7


def test_the_blanks_of_either_way_say_what_they_are_for() -> None:
    rows = {row.id: row for row in templates()}
    loan = [s for p in (21, 25) for s in _block("umowa_pozyczki", p)["slots"]]
    assert {s["id"]: s["hint"] for s in loan if "bank" in s["hint"]} == {
        "nazwa_banku": "nazwa banku Pożyczkobiorcy",
        "numer_rachunku": "numer rachunku bankowego Pożyczkobiorcy",
        "nazwa_banku_2": "nazwa banku Pożyczkodawcy",
        "numer_rachunku_2": "numer rachunku bankowego Pożyczkodawcy",
    }
    deposit = "liczba dni na wpłatę kaucji od podpisania umowy"
    assert _labels(rows["umowa_najmu/umowa_najmu_instytucjonalnego"])["p67_1"] == deposit
    assert _labels(rows["umowa_najmu/umowa_najmu_okazjonalnego_lokalu"])["p58_1"] == deposit
    cleaning = _labels(rows["umowa_uslug/umowa_o_swiadczenie_uslug_sprzatania"])
    assert {k: v for k, v in cleaning.items() if k.startswith("p38")} == {
        "p38_1": "wynagrodzenie miesięczne",
        "p38_2": "wynagrodzenie za godzinę",
        "p38_3": "wynagrodzenie za godzinę słownie",
    }


def test_the_loan_names_its_dates_counts_and_interest() -> None:
    """ "Data" was the day the loan is paid back, "Ilość" the days to pay it out."""
    row = next(r for r in templates() if r.id == "umowa_pozyczki")
    named = {s["id"]: s["hint"] or s["label"] for b in row.document["blocks"] for s in b["slots"]}
    wanted = {
        "p2_1": "data zawarcia",
        "ilosc": "liczba dni na przekazanie pożyczki",
        "data": "data spłaty pożyczki",
        "dzien": "dzień miesiąca, do którego rata jest płatna",
        "p34_1": "oprocentowanie roczne w procentach",
    }
    assert {name: named[name] for name in wanted} == wanted


def test_a_sentence_ends_in_one_full_stop_once_its_captions_leave() -> None:
    """ "od …… r. (miesiąc i rok początku spłaty)." read "od marca 2027 r..": the caption
    stands by its blank, before "r.", so a printed form is still read as one left blank."""
    doubled = [
        f"{row.id} p{block['p']}: {text[-40:]}"
        for row in templates()
        for block in row.document["blocks"]
        if re.search(r"(?<![.…])\.\s*\.(?![.…])|,\s*,|,\s*\.(?!\.)", text := written(block))
    ]
    assert doubled == []
    for template_id, p in (("umowa_pozyczki", 27), ("umowa_o_dzielo", 23)):
        row = next(r for r in templates() if r.id == template_id)
        block = _block(template_id, p)
        dots = block["text"][block["slots"][0]["start"] : block["slots"][0]["end"]]
        lead = block["text"].split(dots)[0]
        caption = f"({block['inline_hints'][0]['text']})"
        for line, status in (
            (f"{lead}{dots} r. {caption}.", "unfilled"),
            (f"{lead}marca 2027 r.", "filled"),
        ):
            result = layout_ir.evaluate(
                layout_ir.text_lines(row.document), layout_ir.from_text(line), layout=False
            )
            assert [s["status"] for s in result["slots"] if s["p"] == p] == [status], line


@pytest.mark.parametrize(
    ("template_id", "open_ended", "fixed"),
    [
        ("umowa_najmu_rzeczy_ruchomej", 72, 73),
        ("umowa_najmu_powierzchni_reklamowej", 77, 78),
        ("umowa_najmu_nieruchomosci_nielokalowej", 44, 45),
    ],
)
def test_the_notice_clause_says_which_lease_it_is_for(
    template_id: str, open_ended: int, fixed: int
) -> None:
    for p, start in (
        (open_ended, "Jeżeli umowa nie została zawarta na czas oznaczony, każda ze Stron może "),
        (fixed, "Jeżeli umowa została zawarta na czas oznaczony, każda ze Stron może "),
    ):
        block = _block(f"umowa_najmu/{template_id}", p)
        assert block["text"].startswith(start + "wypowiedzieć umowę z zachowaniem ")
        assert block["spans"] == []


@pytest.mark.parametrize(
    ("p", "settled", "emphasis"),
    [
        (
            41,
            [
                "Licencja jest niewyłączna i uprawnia do korzystania z Utworu przez "
                "Licencjobiorcę bez ograniczeń terytorialnych. ",
                "Licencja jest wyłączna i uprawnia do korzystania z Utworu przez "
                "Licencjobiorcę bez ograniczeń terytorialnych. ",
            ],
            ["niewyłączna/wyłączna"],
        ),
        (
            42,
            [
                "Licencja na korzystanie z Utworu zostaje udzielona na czas oznaczony od dnia "
                "{{data_poczatku_licencji_na_czas_oznaczony}} do dnia "
                "{{data_konca_licencji_na_czas_oznaczony}}.",
                "Licencja na korzystanie z Utworu zostaje udzielona na czas nieoznaczony.",
            ],
            ["oznaczony", "nieoznaczony"],
        ),
        (
            47,
            [
                "Licencjobiorca jest uprawniony do udzielania dalszej licencji osobom trzecim. ",
                "Licencjobiorca nie jest uprawniony do udzielania dalszej licencji osobom "
                "trzecim. ",
            ],
            ["jest", "nie jest"],
        ),
        (
            51,
            [
                "Korzystanie z Utworu zgodnie z postanowieniami niniejszej umowy będzie odbywać "
                "się odpłatnie.",
                "Korzystanie z Utworu zgodnie z postanowieniami niniejszej umowy będzie odbywać "
                "się nieodpłatnie.",
            ],
            ["odpłatnie/ nieodpłatnie"],
        ),
    ],
)
def test_a_licence_keeps_one_side_of_each_slash(
    p: int, settled: list[str], emphasis: list[str]
) -> None:
    """ "niewyłączny/wyłączny", "jest/nie jest": unmarked, both stayed in the contract. A
    licence for a term has its dates, one without a term has none."""
    block = _block("umowa_o_dzielo/umowa_licencji", p)
    assert _settled(block) == settled
    assert [block["text"][s["start"] : s["end"]] for s in block["spans"]] == emphasis


def test_the_word_for_each_side_of_a_licence_stands_only_in_its_variant() -> None:
    """ "wyłączny" told nothing of the licence, as its § 2 has a "wyłącznym właścicielem": a
    request with both words in it got the "niewyłączny" one. No other clause says "wyłączna"."""
    row = next(r for r in templates() if r.id == "umowa_o_dzielo/umowa_licencji")
    assert "jest wyłącznym właścicielem praw" in _block(row.id, 31)["text"]
    for word, p in (("wyłączna", 41), ("oznaczony", 42), ("odpłatnie", 51)):
        for side in (word, f"nie{word}"):
            said = [b["p"] for b in row.document["blocks"] if re.search(rf"\b{side}\b", b["text"])]
            assert said == [p], side


def test_the_fee_of_a_licence_is_paid_only_when_there_is_one() -> None:
    """ "[opcjonalnie w przypadku wersji odpłatnej]" stands by the fee alone; how it is paid
    was agreed for a free licence too."""
    fee, payment = (_block("umowa_o_dzielo/umowa_licencji", p) for p in (52, 53))
    assert fee["text"].startswith("[opcjonalnie w przypadku wersji odpłatnej] Tytułem wynagrodzenia")
    assert written(payment) == (
        "Jeżeli za korzystanie z Utworu przysługuje wynagrodzenie, zostanie ono przekazane "
        "Licencjodawcy przelewem bankowym  w terminie {{p53_1}} dni  od podpisania niniejszej "
        "umowy, na rachunek bankowy Licencjodawcy o numerze: {{p53_2}}."
    )


def test_the_licence_names_its_blanks() -> None:
    """Cut from its sentence, a label said "Autorskim i prawach pokrewnych, który stanowi …"."""
    row = next(r for r in templates() if r.id == "umowa_o_dzielo/umowa_licencji")
    assert _labels(row) == {
        "w_tym_miejscu_nalezy_wskazac_co_jest_przedmiotem": "utwór będący przedmiotem licencji",
        "p37_1": "pole eksploatacji",
        "p38_1": "pole eksploatacji",
        "w_tym_postanowieniu_nalezy_okreslic_pola_eksploa": "pole eksploatacji",
        "data_poczatku_licencji_na_czas_oznaczony": "data początku licencji na czas oznaczony",
        "data_konca_licencji_na_czas_oznaczony": "data końca licencji na czas oznaczony",
        "p52_1": "wynagrodzenie za korzystanie z Utworu",
        "p52_2": "wynagrodzenie za korzystanie z Utworu słownie",
        "p53_1": "liczba dni na zapłatę wynagrodzenia od podpisania umowy",
        "p53_2": "numer rachunku bankowego Licencjodawcy",
        "zalacznik_moze_stanowic_przykladowo_opis_utworu": "załącznik do umowy",
    }


def test_the_parking_lease_names_its_blanks() -> None:
    """Cut from its sentence, a label said "Góry w terminie do … dnia każdego"."""
    row = next(r for r in templates() if r.id == "umowa_najmu/umowa_najmu_miejsca_parkingowego")
    assert _labels(row) == {
        "numer_miejsca_parkingowego": "numer miejsca parkingowego",
        "p29_2": "ulica i numer nieruchomości",
        "p30_1": "powierzchnia miejsca parkingowego w m2",
        "p30_2": "numer księgi wieczystej",
        "p36_1": "data początku najmu na czas nieokreślony",
        "p36_2": "data początku najmu na czas określony",
        "p36_3": "data końca najmu na czas określony",
        "p41_1": "czynsz miesięczny",
        "p41_2": "czynsz miesięczny słownie",
        "p41_3": "dzień miesiąca, do którego czynsz jest płatny",
        "p41_4": "numer rachunku bankowego Wynajmującego",
        "p41_5": "nazwa banku",
        "p46_1": "rodzaje drobnych nakładów",
        "p49_1": "data, do której kaucja ma być wpłacona",
        "p49_5": "numer rachunku bankowego (do wpłaty kaucji)",
        "p49_2": "sposób wpłaty gotówką",
        "p49_3": "kwota kaucji",
        "p49_4": "kwota kaucji słownie",
        "p49_6": "liczba dni na zwrot kaucji po zakończeniu najmu",
        "p59_1": "liczba dni na zwrot miejsca parkingowego",
    }
    # a bare "miejscowość" is where the contract is made, so the other town says whose it is
    towns = [s for b in row.document["blocks"] for s in b["slots"] if s["type"] == "place"]
    assert {s["id"]: s["hint"] for s in towns} == {
        "miejscowosc": "miejscowość zawarcia umowy",
        "miejscowosc_2": "miejscowość położenia nieruchomości",
    }


def test_the_parking_lease_asks_which_space_it_lets() -> None:
    """ "miejsce parkingowe nr 12" of a request had no blank to go to."""
    plot = _block("umowa_najmu/umowa_najmu_miejsca_parkingowego", 29)
    assert written(plot) == (
        "Wynajmujący oświadcza, że jest właścicielem miejsca parkingowego nr "
        "{{numer_miejsca_parkingowego}} znajdującego się na terenie nieruchomości położonej w "
        "[miejscowość] {{miejscowosc_2}} przy ul. {{p29_2}}."
    )


def test_the_lease_of_a_movable_names_its_blanks() -> None:
    row = next(r for r in templates() if r.id == "umowa_najmu/umowa_najmu_rzeczy_ruchomej")
    assert _labels(row) == {
        "nalezy_wskazac_rzecz_bedaca_przedmiotem_umowy": "przedmiot najmu (rzecz ruchoma)",
        "p24_1": "liczba dni na wydanie przedmiotu umowy",
        "p25_1": "liczba dni na zwrot przedmiotu umowy",
        "wskazac_nr_telefonu": "numer telefonu Wynajmującego",
        "wskazac_adres_mailowy": "adres e-mail Wynajmującego",
        "p49_1": "kara umowna za używanie niezgodne z przeznaczeniem",
        "p49_2": "kara umowna za używanie niezgodne z przeznaczeniem słownie",
        "p50_1": "kara umowna za oddanie rzeczy osobie trzeciej",
        "p50_2": "kara umowna za oddanie rzeczy osobie trzeciej słownie",
        "p51_1": "kara umowna za nieokazanie rzeczy na wezwanie",
        "p51_2": "kara umowna za nieokazanie rzeczy na wezwanie słownie",
        "p52_1": "kara umowna za każdy dzień opóźnienia w zwrocie",
        "p52_2": "kara umowna za każdy dzień opóźnienia w zwrocie słownie",
        "p58_2": "data początku najmu na czas oznaczony",
        "p58_3": "data końca najmu na czas oznaczony",
        "p64_1": "czynsz miesięczny",
        "p64_2": "czynsz miesięczny słownie",
        "p64_3": "dzień miesiąca, do którego czynsz jest płatny",
        "p74_1": "ważna przyczyna wypowiedzenia",
        "p75_1": "ważna przyczyna wypowiedzenia",
        "p76_1": "ważna przyczyna wypowiedzenia",
        "p79_1": "okres niepłacenia czynszu uprawniający do rozwiązania umowy",
    }


def test_the_lease_of_a_movable_names_it_as_it_is_typed() -> None:
    """ "czynsz przyczepa zwany dalej przedmiotem umowy": neither the case nor the gender."""
    block = _block("umowa_najmu/umowa_najmu_rzeczy_ruchomej", 17)
    assert written(block) == (
        "Przedmiotem umowy jest oddanie przez Wynajmującego Najemcy do używania w zamian za "
        "umówiony czynsz następującej rzeczy: {{nalezy_wskazac_rzecz_bedaca_przedmiotem_umowy}} "
        "(dalej: „przedmiot umowy”)."
    )
    assert [block["text"][s["start"] : s["end"]] for s in block["spans"] if s.get("bold")] == [
        "Wynajmującego", "Najemcy", "przedmiot umowy"
    ]


def test_a_soft_line_break_splits_a_block_for_plain_text_comparison() -> None:
    first, blank = "reprezentowanym przez: ………………", "………………"
    ir = layout_ir.from_text(first)
    block = ir["blocks"][0]
    block["text"] = f"{first}\n{blank}"
    start = len(first) + 1
    block["slots"].append({**block["slots"][0], "start": start, "end": start + len(blank)})
    lines = layout_ir.text_lines(ir)["blocks"]
    assert [line["text"] for line in lines] == [first, blank]
    assert [(slot["start"], slot["end"]) for slot in lines[1]["slots"]] == [(0, len(blank))]


def test_plain_text_is_compared_without_inventing_layout_differences() -> None:
    template = next(row for row in templates() if row.id == "umowa_najmu")
    text = "\n".join(b["text"] for b in template.document["blocks"])
    result = layout_ir.evaluate(template.document, layout_ir.from_text(text), layout=False)
    assert result["layout"] == []
    assert result["missing"] == []


def test_an_optional_continuation_makes_its_whole_field_optional() -> None:
    ir = layout_ir.from_text(
        "Wnoszę o udzielenie urlopu.\n"
        "UZASADNIENIE\n"
        "Niniejszy wniosek motywuję tym, że ……………………………\n"
        "……………………………………………………………\n"
        "(opcjonalnie należy sporządzić uzasadnienie wniosku)\n"
        "…………………\n"
        "(podpis pracownika)"
    )
    optional = {b["text"][:12]: b["optional"] for b in ir["blocks"] if b["role"] != "hint"}
    assert optional == {
        "Wnoszę o udz": False,
        "UZASADNIENIE": True,
        "Niniejszy wn": True,
        "………………………………": True,
        "…………………": False,
    }


def test_the_request_for_another_day_of_a_hearing_suits_the_police_too() -> None:
    """The witness was written down as the plaintiff and the police as "Sąd Komenda Miejska"."""
    name = "wniosek_procesowy/wniosek_o_zmiane_terminu_przesluchania"
    assert written(_block(name, 5)) == "{{p5_1}}"
    assert written(_block(name, 6)) == "{{adres_sadu_lub_organu}}"
    assert written(_block(name, 7)) == "{{p7_1}}"
    assert (_block(name, 9)["text"], _block(name, 15)["text"]) == (
        "Świadek:", "Strony postępowania:"
    )
    assert "osobistego stawiennictwa w dniu {{p28_1}} r., celem" in written(_block(name, 28))
    # an operation is no place to be in: "będę przebywać mam operację"
    assert written(_block(name, 30)).strip().endswith(
        "we wskazanym dniu nie mogę się stawić z następującego powodu: {{p30_1}}."
    )
    row = next(row for row in templates() if row.id == name)
    labels = {s["id"]: s["label"] or s["hint"] for b in row.document["blocks"] for s in b["slots"]}
    assert labels["p5_1"] == "sąd lub organ prowadzący przesłuchanie"
    assert labels["imie_nazwisko"] == "Świadek"
    assert not any("Powód" in label or "Pozwany" in label for label in labels.values())


def test_the_contract_for_a_likeness_is_not_only_for_a_school() -> None:
    name = "zgoda_rodo/umowa_na_rozpowszechnianie_wizerunku"
    assert written(_block(name, 3)) == "zawarta w dniu {{data_zawarcia_umowy}} r. pomiędzy:"
    clause = written(_block(name, 21))
    assert clause.endswith("w następującym celu: {{cel_wykorzystania_zdjec}}.")
    assert "szkoły" not in clause


def test_the_day_the_price_is_paid_has_a_blank() -> None:
    for name, number in (("serwisu_internetowego", 53), ("przedsiebiorstwa_praktyki_lekarskiej", 43)):
        block = _block(f"umowa_sprzedazy/umowa_sprzedazy_{name}", number)
        assert written(block).startswith(
            "Zapłata ceny nastąpi w następującym terminie: {{termin_zaplaty_ceny}}, na rachunek"
        )


def test_a_fee_may_be_paid_by_the_month() -> None:
    """ "2 000 zł miesięcznie zł"."""
    block = _block("umowa_uslug/umowa_o_swiadczenie_uslug_prawnych", 31)
    assert "określa się w kwocie {{p31_1}}, płatnego" in written(block)


def test_a_website_is_bought_by_one_buyer() -> None:
    """The template asked for two, so a sale to one always kept a blank before "oraz"."""
    name = "umowa_sprzedazy/umowa_sprzedazy_serwisu_internetowego"
    blocks = next(row for row in templates() if row.id == name).document["blocks"]
    parties = [b for b in blocks if 6 <= b["p"] <= 23]
    assert [b["text"] for b in parties if b["role"] == "party_connector"] == ["pomiędzy:", "a"]
    assert _block(name, 23)["text"] == "zwanym w treści umowy Kupującym,"
    assert _block(name, 25)["text"].strip() == "zwanymi łącznie w treści umowy Stronami,"


def _misnumbered(blocks: list[dict]) -> list[tuple[int, str]]:
    """Items that do not count on: a list opens at 1 or a, and what "…:" announces is a list
    of its own, not the next clause."""
    found, open_lists, before = [], [], None
    for block in (b for b in blocks if b["text"].strip() or b["slots"]):
        label = (block["label"] or "").strip()
        parts = re.fullmatch(r"(\d+|[a-z])([.)]+)", label)
        if parts is None:
            if label.startswith("§"):
                open_lists = []
            before = block
            continue
        number = int(parts[1]) if parts[1].isdigit() else ord(parts[1]) - ord("a") + 1
        style = (parts[1].isdigit(), parts[2])
        at = next((i for i, (kind, _) in enumerate(open_lists) if kind == style), None)
        following = open_lists[at][1] + 1 if at is not None else 1
        announced = before is not None and before["text"].rstrip().endswith(":")
        plain = before is None or not before["label"] or before["label"].startswith("§")
        if number != (1 if announced else following) and not (plain and number == 1):
            found.append((block["p"], label))
        open_lists = [*open_lists[:at], (style, number)]
        before = block
    return found


def test_every_list_of_the_shipped_documents_counts_from_its_beginning() -> None:
    documents = {row.id: row.document for row in templates()}
    documents |= {key: row.document for key, row in blueprints().items() if row.document}
    wrong = {key: found for key, row in documents.items() if (found := _misnumbered(row["blocks"]))}
    assert wrong == {}
