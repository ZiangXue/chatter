"""Build the final presentation as one self-contained HTML file per language, and print it to PDF with Chrome.

English (submitted): docs/slides/final-presentation.html and .pdf. Chinese reading copy: drafts-zh/ (not in git).
Text lives in slides_content.py; figures come from docs/figures/ and are embedded.
In the browser: arrow keys or space to move, N shows the speaker notes, F full screen.

usage: python docs/slides/build_slides.py      (from anywhere)
"""
import base64, html, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import slides_content as C  # noqa: E402

FIG = ROOT / "docs/figures"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
E = html.escape


def img(name):
    return "data:image/png;base64," + base64.b64encode((FIG / name).read_bytes()).decode()


def img_file(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def ul(items, cls=""):
    return f'<ul class="{cls}">' + "".join(f"<li>{E(i)}</li>" for i in items) + "</ul>"


def card(head, body, tone="lav"):
    inner = ul(body) if isinstance(body, list) else f"<p>{E(body)}</p>"
    return f'<div class="card {tone}"><h3>{E(head)}</h3>{inner}</div>'


def stat(big, small, tone=""):
    return f'<div class="stat {tone}"><div class="big">{E(big)}</div><div class="small">{E(small)}</div></div>'


def table(rows):
    h = "".join(f"<th>{E(c)}</th>" for c in rows[0])
    b = "".join("<tr>" + "".join(f"<td>{E(c)}</td>" for c in r) + "</tr>" for r in rows[1:])
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def scene():
    """Two conversations in a room, the speaker of each lit."""
    pts = {"A": (90, 100), "B": (200, 80), "C": (140, 200), "D": (360, 260), "E": (440, 340), "F": (330, 360)}
    lines = []
    for grp, col in (("ABC", "#3B2A6B"), ("DEF", "#2A6FB0")):
        for i in range(3):
            for j in range(i + 1, 3):
                (x1, y1), (x2, y2) = pts[grp[i]], pts[grp[j]]
                lines.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="5"/>')
    dots = []
    for k, (x, y) in pts.items():
        lit = k in "BE"
        if lit: dots.append(f'<circle cx="{x}" cy="{y}" r="38" fill="#D9822B" opacity="0.35"/>')
        col = "#D9822B" if lit else ("#3B2A6B" if k in "ABC" else "#2A6FB0")
        dots.append(f'<circle cx="{x}" cy="{y}" r="24" fill="{col}" stroke="white" stroke-width="4"/>')
    return f'<svg viewBox="0 0 530 440" class="scene"><rect width="530" height="440" rx="24" fill="#EEEAF7"/>{"".join(lines)}{"".join(dots)}</svg>'


def bars(cats, vals, hi, bad):
    m = max(vals) * 1.15
    rows = []
    for i, (c, v) in enumerate(zip(cats, vals)):
        cls = "hi" if i in hi else ("bad" if i in bad else "")
        rows.append(f'<div class="brow"><div class="blab">{E(c)}</div><div class="btrack"><div class="bar {cls}" style="width:{100 * v / m:.1f}%"></div>'
                    f'<span class="bval">{v} cm</span></div></div>')
    return '<div class="bars">' + "".join(rows) + "</div>"


def joseph():
    """Joseph's five slides as (title, body)."""
    J = C.JOSEPH
    jimg = lambda n: img_file(HERE / "joseph" / n)
    lines = lambda L: '<div class="jlines">' + "".join(f"<p><b>{E(a)}</b> {E(b)}</p>" for a, b in L) + "</div>"
    lab = lambda t: f'<div class="jlab">{E(t)}</div>'
    box = lambda h, b, cls="": f'<div class="jbox {cls}"><h3>{E(h)}</h3>' + (ul(b) if isinstance(b, list) else f"<p>{E(b)}</p>") + "</div>"
    out = []
    a = J["s1"]
    flow = '<div class="jarrow">→</div>'.join(box(h, b, "hi" if i == len(a["flow"]) - 1 else "") for i, (h, b) in enumerate(a["flow"]))
    out.append((a["title"], f'{lab(a["label1"])}<div class="jflow">{flow}</div>{lab(a["label2"])}'
                f'<div class="jrow3">{table(a["rows"])}{"".join(box(h, b) for h, b in a["cards"])}</div>{lines(a["lines"])}'))
    a = J["s2"]
    out.append((a["title"], f'<div class="jtwo"><div class="jfig"><img src="{jimg("quiz.png")}"><p class="cap">{E(a["cap"])}</p></div>'
                f'<div class="stack">{"".join(box(h, b) for h, b in a["cards"])}<div class="jbox hi">{lab(a["hi_label"])}<div class="jbig">{E(a["hi_big"])}</div>'
                f'<p>{E(a["hi_sub"])}</p><p class="sm">{E(a["hi_text"])}</p></div></div></div>{lines(a["lines"])}'))
    a = J["s3"]
    out.append((a["title"], f'<div class="jcharts"><div class="jfig"><img src="{jimg("chart-labels.png")}"></div>'
                f'<div class="jfig"><img src="{jimg("chart-session.png")}"></div></div>{lines(a["lines"])}'))
    a = J["s4"]
    out.append((a["title"], f'<div class="jthree"><div class="jfig"><img src="{jimg("chart-auc.png")}"><p><b>{E(a["g1"][0])}</b> {E(a["g1"][1])}</p><p>{E(a["g2"])}</p></div>'
                f'<div class="jbox"><h3>{E(a["id_h"])}</h3><div class="jbig">{E(a["id1"][0])}</div><p>{E(a["id1"][1])}</p>'
                f'<div class="jbig or">{E(a["id2"][0])}</div><p>{E(a["id2"][1])}</p><p><b>{E(a["id_note"])}</b></p></div>'
                f'<div class="jbox hi">{lab(a["neg_label"])}<div class="jbig">{E(a["neg_big"])}</div><p>{E(a["neg_sub"])}</p><p class="sm">{E(a["neg_text"])}</p></div></div>'
                f'{lines(a["lines"])}'))
    a = J["s5"]
    nxt = "".join(f"<li>{E(x)}</li>" for x in a["next"])
    out.append((a["title"], f'<div class="jbox hi top">{lab(a["top_label"])}<p>{E(a["top"])}</p></div>'
                f'<div class="three">{"".join(box(h, b) for h, b in a["cards"])}</div>{lab(a["next_label"])}<ol class="jnext">{nxt}</ol>'
                f'<div class="jlines"><p><b>{E(a["open"][0])}</b> {E(a["open"][1])}</p></div>'))
    return out


def build(T, lang):
    S = []

    def slide(body, title=None, dark=False, notes="", cls=""):
        t = f"<h1>{E(title)}</h1>" if title else ""
        S.append(f'<section class="slide {"dark" if dark else ""} {cls}">{t}{body}<aside class="notes">{E(notes)}</aside></section>')

    def divider(n, title, sub, notes):
        slide(f'<div class="divider"><div class="badge">{n}</div><div><h2>{E(title)}</h2><p>{E(sub)}</p></div></div>', dark=True, notes=notes)

    slide(f'<div class="cover"><h2>{E(T["title"])}</h2><p class="sub">{E(T["subtitle"])}</p>'
          f'<p class="who">Project P08 · ECE M202A / CS M213A · Fall 2026, UCLA<br>Joseph Seok · Ziang Xue · {E(T["date"])}</p></div>', dark=True, notes=T["n_title"])
    if T.get("simple"):
        import part1_simple as P
        (P.add_mid(slide, divider, T) if T.get("mid") else P.add(slide, divider, T, None))
    else:
        slide(f'<div class="two"><div>{ul(T["problem"], "big")}</div><div>{scene()}<p class="cap">{E(T["scene_caption"])}</p></div></div>', T["t_problem"], notes=T["n_problem"])
        slide(f'<div class="quote">{E(T["question"])}</div><div class="two even {"" if T.get("q_change") else "grow"}">{card(T["def_s_h"], T["def_s"])}{card(T["def_g_h"], T["def_g"], "orange")}</div>'
              + (f'<div class="takeaway small"><b>How the question changed:</b> {E(T["q_change"])}</div>' if T.get("q_change") else ""),
              T["t_question"], notes=T["n_question"])
        slide(f'<div class="two even">{card(T["related_h"], T["related"], "grey")}{card(T["ours_h"], T["ours"])}</div>', T["t_related"], notes=T["n_related"])

        divider("1", T["p1_title"], T["p1_sub"], T["n_p1"])
        slide(f'<div class="two wide-left"><div>{bars(T["single_cats"], [98, 183, 62, 60, 80, 49], (3, 5), (1,))}</div>'
              f'<div><h3 class="accent">{E(T["single_setup_h"])}</h3>{ul(T["single_setup"])}</div></div>', T["t_single"], notes=T["n_single"])
        slide(f'<div class="stats3">{stat("78 → 49 cm", T["hall_s1"])}{stat(T["chance"], T["hall_s2"], "orange")}{stat("85-87%", T["hall_s3"])}</div>'
              f'<div class="takeaway">{E(T["hall_take"])}</div>', T["t_hall"], notes=T["n_hall"])

        # Joseph's five slides on the hallway session: his text, figures and layout in this deck's theme (originals in docs/slides/joseph/)
        for k, (title, body) in enumerate(joseph()):
            slide(body, title, notes=T["n_joseph"][k], cls="j")

        if not T.get("no_part2"):
            divider("2", T["p2_title"], T["p2_sub"], T["n_p2"])
        slide(f'<div class="three grow">{"".join(card(h, b, tone) for h, b, tone in T["src"])}</div><div class="takeaway orange small">{E(T["src_note"])}</div>',
              T["t_defs"], notes=T["n_defs"])
        steps = "".join(f'<div class="mstep"><div class="num">{i + 1}</div><h3>{E(h)}</h3><p>{E(b)}</p></div>' for i, (h, b) in enumerate(T["mini_steps"]))
        if T.get("synth_merged"):
            slide(f'<p class="smdata">{E(T["sm_data"])}</p>{table(T["sm_rows"])}<p class="cap">{E(T["sm_note"])}</p>'
                  f'<div class="takeaway orange small">{E(T["sm_take"])}</div>', T["t_sm"], notes=T["n_sm"], cls="sm")
        else:
            slide(f'<div class="stats4">{"".join(stat(b, s) for b, s in T["data_stats"])}</div>{ul(T["data"], "big")}', T["t_data"], notes=T["n_data"])
            slide(f'{table(T["synth_rows"])}<p class="cap">{E(T["synth_note"])}</p>', T["t_synth"], notes=T["n_synth"])
            steps = "".join(f'<div class="mstep"><div class="num">{i + 1}</div><h3>{E(h)}</h3><p>{E(b)}</p></div>' for i, (h, b) in enumerate(T["mini_steps"]))
            slide(f'<div class="steps">{steps}</div><p class="cap">{E(T.get("mini_metrics", ""))}</p><div class="takeaway orange">{E(T["mini_device"])}</div>', T["t_mini"], notes=T["n_mini"])

    divider("2" if T.get("no_part2") else "3", T["p3_title"], T["p3_sub"], T["n_p3"])
    asteps = "".join(f'<div class="mstep"><div class="num">{i + 1}</div><h3>{E(h)}</h3><p>{E(b)}</p></div>' for i, (h, b) in enumerate(T["arch_steps"]))
    slide(f'<img class="fig" src="{img("architecture.png")}"><div class="jlab">{E(T["arch_steps_h"])}</div><div class="steps">{asteps}</div><p class="cap">{E(T["arch_note"])}</p>', T["t_arch"], notes=T["n_arch"], cls="arch")
    tones = {"5F6B76": "grey", "D9822B": "orange", "3B2A6B": "lav"}
    slide(f'<div class="three">{"".join(card(h, b, tones[c]) for h, b, c in T["built"])}</div><h3 class="accent">{E(T["status_h"])}</h3>{ul(T["status"])}',
          T["t_built"], notes=T["n_built"])
    slide(f'<div class="stats4">{"".join(stat(b, s) for b, s in T["field_stats"])}</div>'
          f'<div class="two even">{card(T["hard_h"], T["hard"], "orange")}{card(T["wrong_h"], T["wrong"], "grey")}</div>', T["t_field"], notes=T["n_field"])
    slide(f'<div class="two wide-left"><div class="demo">{E(T["demo_box"])}</div><div><h3 class="accent">{E(T["demo_watch_h"])}</h3>{ul(T["demo_watch"])}</div></div>',
          T["t_demo"], notes=T["n_demo"])
    slide(f'<div class="stats3">{stat("1-4", T["ids_s1"])}{stat("~2 / 110", T["ids_s2"])}{stat("8 / 9 / 4", T["ids_s3"], "orange")}</div>'
          f'<div class="two even">{ul(T["ids"])}{ul(T["s_text"])}</div>', T["t_ids"], notes=T["n_ids"])
    slide(f'<div class="two wide-left"><img class="fig" src="{img("g_distance.png")}">{ul(T["dist"], "big")}</div>', T["t_dist"], notes=T["n_dist"])
    half = (len(T["conf"]) + 1) // 2
    slide(f'<img class="fig conf" src="{img("g_confusion.png")}"><div class="two even">{ul(T["conf"][:half])}{ul(T["conf"][half:])}</div><p class="cap">{E(T["conf_how"])}</p>',
          T["t_conf"], notes=T["n_conf"])
    slide(f'<img class="fig" src="{img("latency.png")}">{ul(T["lat"])}', T["t_lat"], notes=T["n_lat"], cls="lat")
    slide(f'<div class="two wide-left"><img class="fig" src="{img("power_thermal.png")}">{ul(T["energy"])}</div>', T["t_energy"], notes=T["n_energy"])
    slide(f'<div class="three">{card(T["worked_h"], T["worked"])}{card(T["notwork_h"], T["notwork"], "orange")}{card(T["evidence_h"], T["evidence"], "grey")}</div>',
          T["t_lessons"], notes=T["n_lessons"])
    slide(f'<div class="final"><div class="label">{E(T["take_h"])}</div><p class="take">{E(T["take"])}</p>'
          f'<div class="two even"><div><div class="label">{E(T["next_h"])}</div>{ul(T["next"])}</div>'
          f'<div><div class="label">{E(T["open_h"])}</div><p class="open">{E(T["open"])}</p></div></div></div>', dark=True, notes=T["n_take"])
    groups = "".join(f'<div class="cgroup"><h4>{E(h)}</h4>{ul(items)}</div>' for h, items in T["contrib_z"])
    slide(f'<div class="contrib"><div class="card"><h3>Ziang Xue</h3><div class="cgrid">{groups}</div></div>{card("Joseph Seok", T["contrib_j"], "grey")}</div>',
          T["t_contrib"], notes=T["n_contrib"])
    slide(f'<div class="two even"><div><h3 class="accent">{E(T["links_h"])}</h3>{ul(T["links"])}<h3 class="accent">{E(T["disc_h"])}</h3><p>{E(T["disc"])}</p></div>'
          f'<div><h3 class="accent">{E(T["refs_h"])}</h3><ol class="refs">{"".join(f"<li>{E(r)}</li>" for r in T["refs"])}</ol></div></div>', T["t_end"], notes=T["n_end"])
    slide(f'<div class="two wide-left">{table(T["parity_rows"])}{card(T["decisions_h"], T["decisions"], "grey")}</div>', T["t_backup"], notes=T["n_backup"], cls="backup")
    if T.get("simple"):
        jb = joseph()
        P.backup(slide, [jb[0], jb[2], jb[3]])
        slide(f'{table(T["synth_rows"])}<p class="cap">{E(T["synth_note"])}</p>', "Backup: " + T["t_synth"], notes=T["n_synth"])
    if T.get("synth_merged"):
        slide(f'<div class="steps">{steps}</div><p class="cap">{E(T.get("mini_metrics", ""))}</p><div class="takeaway orange">{E(T["mini_device"])}</div>', "Backup: " + T["t_mini"], notes=T["n_mini"])

    n = len(S)
    S = [s.replace("</section>", f'<div class="pn">{i + 1}</div></section>', 1) if i else s for i, s in enumerate(S)]
    font = '"PingFang SC", -apple-system, "Helvetica Neue", Arial, sans-serif' if lang == "zh" else '-apple-system, "Helvetica Neue", Arial, "PingFang SC", sans-serif'
    return PAGE.replace("{FONT}", font).replace("{LANG}", "zh-CN" if lang == "zh" else "en").replace("{TITLE}", E(T["title"])).replace("{SIMPLECSS}", __import__("part1_simple").CSS).replace("{SLIDES}", "\n".join(S)), n


PAGE = """<!DOCTYPE html>
<html lang="{LANG}"><head><meta charset="utf-8"><title>{TITLE}</title>
<style>
@page { size: 1280px 720px; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; background: #1b1530; font-family: {FONT}; color: #222831; }
.slide { width: 1280px; height: 720px; padding: 44px 60px 40px; position: relative; overflow: hidden; background: #fff;
  display: flex; flex-direction: column; gap: 22px; }
.slide.dark { background: #271B4A; color: #fff; }
h1 { margin: 0; font-size: 40px; color: #3B2A6B; letter-spacing: -0.3px; }
h3 { margin: 0 0 12px; font-size: 25px; color: #3B2A6B; }
h3.accent { margin-top: 4px; }
p { margin: 0; font-size: 23px; line-height: 1.45; }
ul { margin: 0; padding-left: 26px; font-size: 23px; line-height: 1.4; }
ul li { margin-bottom: 12px; }
ul.big { font-size: 25px; }
ul.big li { margin-bottom: 14px; }
li::marker { color: #D9822B; }
.cap { font-size: 17px; color: #5F6B76; }
.pn { position: absolute; right: 30px; bottom: 18px; font-size: 13px; color: #9aa3ad; }
.dark .pn { color: #8f86b3; }
.two { display: grid; grid-template-columns: 1.05fr 1fr; gap: 36px; flex: 1; min-height: 0; align-items: start; }
.two.even { grid-template-columns: 1fr 1fr; }
.two.wide-left { grid-template-columns: 1.55fr 1fr; }
.three { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 24px; }
.stack { display: flex; flex-direction: column; gap: 20px; }
.card { border-radius: 16px; padding: 20px 24px; background: #EEEAF7; height: 100%; }
.card.grey { background: #F2F3F5; } .card.grey h3 { color: #222831; }
.card.orange { background: #FBF0E4; } .card.orange h3 { color: #B9661A; }
.card ul { font-size: 21px; } .card p { font-size: 22px; }
.stats3, .stats4 { display: grid; gap: 28px; }
.stats3 { grid-template-columns: repeat(3, 1fr); } .stats4 { grid-template-columns: repeat(4, 1fr); }
.stat .big { font-size: 52px; font-weight: 700; color: #3B2A6B; line-height: 1.1; }
.stat.orange .big { color: #D9822B; }
.stat .small { font-size: 19px; color: #5F6B76; margin-top: 6px; line-height: 1.35; }
.takeaway { background: #EEEAF7; border-radius: 16px; padding: 24px 30px; font-size: 25px; line-height: 1.45; }
.takeaway.orange { background: #FBF0E4; }
.quote { background: #EEEAF7; border-radius: 16px; padding: 24px 30px; font-size: 26px; line-height: 1.45; }
.timeline { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin-top: 18px; position: relative; }
.timeline::before { content: ""; position: absolute; left: 12%; right: 12%; top: 13px; height: 3px; background: #D9D1EE; }
.step { text-align: center; position: relative; }
.step .dot { width: 28px; height: 28px; border-radius: 50%; margin: 0 auto 12px; }
.step .when { font-weight: 700; font-size: 23px; margin-bottom: 6px; }
.step p { font-size: 21px; }
.scene { width: 100%; max-height: 430px; }
.bars { display: flex; flex-direction: column; gap: 16px; margin-top: 10px; }
.brow { display: grid; grid-template-columns: 260px 1fr; align-items: center; gap: 14px; }
.blab { font-size: 20px; text-align: right; color: #222831; }
.btrack { display: flex; align-items: center; gap: 10px; }
.bar { height: 46px; border-radius: 8px; background: #D9D1EE; }
.bar.hi { background: #3B2A6B; } .bar.bad { background: #D9822B; }
.bval { font-size: 20px; color: #222831; white-space: nowrap; }
table { border-collapse: collapse; width: 100%; font-size: 22px; }
th { background: #3B2A6B; color: #fff; text-align: left; padding: 14px 16px; }
td { padding: 14px 16px; border-bottom: 1px solid #E6E3F0; }
tbody tr:nth-child(even) td { background: #F7F5FC; }
.steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; }
.mstep { background: #EEEAF7; border-radius: 16px; padding: 20px 22px; }
.mstep .num { width: 36px; height: 36px; border-radius: 50%; background: #3B2A6B; color: #fff; font-weight: 700; display: flex; align-items: center; justify-content: center; margin-bottom: 10px; }
.mstep p { font-size: 20px; }
.fig { width: 100%; max-height: 500px; object-fit: contain; object-position: left top; }
.demo { background: #271B4A; color: #fff; border-radius: 16px; height: 520px; display: flex; align-items: center; justify-content: center; padding: 40px; font-size: 24px; text-align: center; font-weight: 600; }
.cover { margin: auto 0; padding-left: 30px; }
.cover h2 { font-size: 56px; margin: 0 0 18px; line-height: 1.15; }
.cover .sub { font-size: 26px; color: #D9D1EE; }
.cover .who { margin-top: 70px; font-size: 19px; color: #D9D1EE; line-height: 1.6; }
.divider { margin: auto 0; display: flex; align-items: center; gap: 40px; padding-left: 40px; }
.badge { width: 120px; height: 120px; border-radius: 50%; background: #D9822B; font-size: 56px; font-weight: 700; display: flex; align-items: center; justify-content: center; flex: none; }
.divider h2 { font-size: 44px; margin: 0 0 12px; } .divider p { font-size: 22px; color: #D9D1EE; }
.final { display: flex; flex-direction: column; gap: 16px; margin-top: 10px; }
.final .label { color: #F0A65A; font-weight: 700; font-size: 20px; margin-bottom: 8px; }
.final .take { font-size: 36px; font-weight: 700; line-height: 1.35; margin-bottom: 24px; }
.final ul { font-size: 21px; } .final .open { font-size: 23px; color: #D9D1EE; }
.refs { margin: 0; padding-left: 22px; font-size: 15px; color: #5F6B76; line-height: 1.4; }
.refs li { margin-bottom: 5px; }
.backup .card ul { font-size: 19px; } .backup table { font-size: 19px; } .backup td, .backup th { padding: 11px 14px; }
.fig.conf { max-height: 290px; object-position: center top; }
.stats4 .big { font-size: 44px; white-space: nowrap; } .stats4 { grid-template-columns: 1.35fr 0.85fr 1fr 1.25fr; gap: 40px; }
.slide:has(.fig.conf) { gap: 16px; } .slide:has(.fig.conf) ul li { margin-bottom: 6px; } .two:has(> ul) { flex: none; }
.contrib { display: grid; grid-template-columns: 2.3fr 1fr; gap: 24px; flex: 1; min-height: 0; }
.contrib > .card.grey ul { font-size: 17px; line-height: 1.35; } .contrib > .card.grey ul li { margin-bottom: 9px; }
.cgrid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px 22px; }
.cgroup h4 { margin: 0 0 6px; font-size: 18px; color: #D9822B; }
.cgroup ul { font-size: 15.5px; padding-left: 18px; line-height: 1.32; } .cgroup ul li { margin-bottom: 5px; }
.slide.full { padding: 0; } .slide.full img { width: 100%; height: 100%; object-fit: cover; display: block; }
.slide.full .pn { color: #cfe3f5; }
.grow { flex: 1; min-height: 0; } .two.grow { align-items: stretch; } .two.grow .card ul { font-size: 26px; } .two.grow .card h3 { font-size: 29px; }
.slide.lat { gap: 14px; } .slide.lat .fig { max-height: 370px; } .slide.lat ul { font-size: 20px; } .slide.lat ul li { margin-bottom: 6px; }
.three.grow .card ul { font-size: 21px; } .takeaway.small { font-size: 21px; padding: 18px 26px; }
.slide.j { gap: 14px; }
.jlab { font-size: 15px; font-weight: 700; color: #B9661A; text-transform: uppercase; letter-spacing: .3px; }
.jbox { background: #EEEAF7; border-radius: 14px; padding: 14px 18px; } .jbox h3 { font-size: 21px; margin: 0 0 6px; }
.jbox p, .jbox ul { font-size: 18px; line-height: 1.35; margin: 0; } .jbox ul { padding-left: 20px; } .jbox ul li { margin-bottom: 5px; }
.jbox.hi { background: #FBF0E4; } .jbox.hi h3 { color: #B9661A; } .jbox p.sm { font-size: 16px; margin-top: 6px; color: #444; }
.jbox.top p { font-size: 23px; font-weight: 700; line-height: 1.35; margin-top: 6px; color: #222831; }
.jflow { display: flex; align-items: stretch; gap: 8px; } .jflow .jbox { flex: 1; } .jarrow { align-self: center; color: #3B2A6B; font-size: 26px; font-weight: 700; }
.jrow3 { display: grid; grid-template-columns: 2.2fr 1fr 1fr; gap: 16px; align-items: stretch; } .j table { font-size: 17px; } .j th, .j td { padding: 9px 12px; }
.jlines p { font-size: 17px; line-height: 1.4; margin: 0 0 3px; } .jlines b { color: #B9661A; }
.jtwo { display: grid; grid-template-columns: 1.55fr 1fr; gap: 20px; align-items: start; }
.jfig { border: 1.5px solid #E6E3F0; border-radius: 14px; padding: 12px 16px; background: #fff; } .jfig img { width: 100%; display: block; }
.jfig p { font-size: 18px; line-height: 1.35; margin: 6px 0 0; } .jfig p.cap { font-size: 16px; }
.jbig { font-size: 40px; font-weight: 700; color: #3B2A6B; line-height: 1.15; margin: 2px 0; } .jbig.or { color: #D9822B; margin-top: 10px; }
.jcharts { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; } .jcharts img { max-height: 390px; object-fit: contain; }
.jthree { display: grid; grid-template-columns: 1.7fr 1fr 1fr; gap: 18px; align-items: stretch; } .jthree .jfig img { max-height: 265px; object-fit: contain; }
.j .three .jbox { height: 100%; } .jnext { margin: 0; padding-left: 24px; font-size: 19px; line-height: 1.4; } .jnext li::marker { color: #D9822B; font-weight: 700; }
.j .stack { gap: 12px; }
.slide.arch { gap: 12px; padding-top: 36px; } .slide.arch .fig { max-height: 385px; object-position: center top; }
.slide.arch .steps { gap: 14px; } .slide.arch .mstep { padding: 12px 16px; display: grid; grid-template-columns: 34px 1fr; column-gap: 10px; align-items: center; align-content: start; }
.slide.arch .mstep .num { width: 30px; height: 30px; margin: 0; font-size: 16px; } .slide.arch .mstep h3 { font-size: 20px; margin: 0; }
.slide.arch .mstep p { grid-column: 1 / -1; font-size: 16.5px; line-height: 1.32; margin-top: 6px; } .slide.arch .cap { font-size: 16px; }
.slide.sm { gap: 14px; } .sm table { font-size: 19px; } .sm td, .sm th { padding: 8px 14px; } .smdata { font-size: 18px; color: #3B2A6B; }
{SIMPLECSS}
aside.notes { display: none; }
@media screen {
  body { height: 100vh; overflow: hidden; display: flex; align-items: center; justify-content: center; }
  .slide { display: none; position: absolute; top: 50%; left: 50%; transform-origin: center; }
  .slide.active { display: flex; }
  body.shownotes aside.notes { display: block; position: fixed; left: 0; right: 0; bottom: 0; background: rgba(0,0,0,.85);
    color: #fff; font-size: 18px; padding: 14px 24px; transform: none; }
}
@media print {
  html, body { background: #fff; }
  .slide { page-break-after: always; break-after: page; transform: none !important; position: relative !important; display: flex !important; }
}
</style></head><body>
{SLIDES}
<script>
const slides = [...document.querySelectorAll('.slide')]; let i = Math.max(0, (parseInt(location.hash.slice(1)) || 1) - 1);
function fit() { const s = Math.min(innerWidth / 1280, innerHeight / 720);
  slides.forEach(el => el.style.transform = `translate(-50%, -50%) scale(${s})`); }
function show(k) { i = Math.max(0, Math.min(slides.length - 1, k)); slides.forEach((el, j) => el.classList.toggle('active', j === i));
  history.replaceState(null, '', '#' + (i + 1)); }
addEventListener('keydown', e => {
  if (['ArrowRight', 'ArrowDown', ' ', 'PageDown'].includes(e.key)) show(i + 1);
  if (['ArrowLeft', 'ArrowUp', 'PageUp'].includes(e.key)) show(i - 1);
  if (e.key === 'n' || e.key === 'N') document.body.classList.toggle('shownotes');
  if (e.key === 'f' || e.key === 'F') document.documentElement.requestFullscreen();
});
addEventListener('click', e => show(e.clientX > innerWidth / 3 ? i + 1 : i - 1));
addEventListener('resize', fit); fit(); show(i);
</script></body></html>
"""


def to_pdf(src, dst):
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=4000",
                    f"--print-to-pdf={dst}", src.as_uri()], check=True, capture_output=True)


if __name__ == "__main__":
    for lang, T, out in (("en", C.EN, HERE / "final-presentation.html"), ("zh", C.ZH, ROOT / "drafts-zh/final-presentation-zh.html")):
        page, n = build(T, lang)
        out.parent.mkdir(exist_ok=True); out.write_text(page, encoding="utf-8")
        to_pdf(out, out.with_suffix(".pdf"))
        print(f"{out.name}: {n} slides, pdf written")
