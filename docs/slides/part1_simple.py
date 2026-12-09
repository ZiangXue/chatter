"""Joseph's part (slides 2 to the end of Part 1) in plain words: one message per slide, a picture, and the big numbers.
Used by build_slides.py when T["simple"] is set. Details that were cut are in the speaker notes and the backup slides."""
import base64, html
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = html.escape
PURPLE, ORANGE, BLUE, LAV, GREY = "#3B2A6B", "#D9822B", "#2A6FB0", "#EEEAF7", "#5F6B76"


def _img(path, mime="image/png"):
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def _dots(groups, lit, w=530, h=420):
    """groups: list of point lists; lit: set of (g, i) that are speaking."""
    cols = [PURPLE, BLUE, "#5B8C5A", ORANGE]
    out = [f'<svg viewBox="0 0 {w} {h}" class="pic"><rect width="{w}" height="{h}" rx="24" fill="{LAV}"/>']
    for g, pts in enumerate(groups):
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                (x1, y1), (x2, y2) = pts[i], pts[j]
                out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{cols[g]}" stroke-width="5"/>')
    for g, pts in enumerate(groups):
        for i, (x, y) in enumerate(pts):
            if (g, i) in lit:
                out.append(f'<circle cx="{x}" cy="{y}" r="34" fill="{ORANGE}" opacity="0.3"/>')
            out.append(f'<circle cx="{x}" cy="{y}" r="22" fill="{ORANGE if (g, i) in lit else cols[g]}" stroke="white" stroke-width="4"/>')
    return "".join(out) + "</svg>"


def _mini_s():
    return ('<svg viewBox="0 0 300 150" class="mini"><circle cx="70" cy="75" r="22" fill="#9C8FC4"/>'
            '<circle cx="150" cy="75" r="40" fill="#D9822B" opacity="0.3"/><circle cx="150" cy="75" r="24" fill="#D9822B" stroke="white" stroke-width="4"/>'
            '<circle cx="230" cy="75" r="22" fill="#9C8FC4"/></svg>')


def _mini_g():
    return ('<svg viewBox="0 0 300 150" class="mini"><line x1="60" y1="50" x2="140" y2="105" stroke="#3B2A6B" stroke-width="6"/>'
            '<circle cx="60" cy="50" r="22" fill="#3B2A6B" stroke="white" stroke-width="4"/><circle cx="140" cy="105" r="22" fill="#3B2A6B" stroke="white" stroke-width="4"/>'
            '<circle cx="245" cy="70" r="22" fill="#2A6FB0" stroke="white" stroke-width="4"/></svg>')


def _hbars(rows, unit="", maxv=None):
    """rows: (label, value, text, tone) with tone in '', 'hi', 'bad'."""
    m = maxv or max(v for _, v, _, _ in rows) * 1.12
    out = []
    for lab, v, txt, tone in rows:
        out.append(f'<div class="hb"><div class="hbl">{E(lab)}</div><div class="hbt"><div class="hbb {tone}" style="width:{100 * v / m:.1f}%"></div>'
                   f'<span>{E(txt)}</span></div></div>')
    return '<div class="hbars">' + "".join(out) + "</div>"


def _flow(steps, last_hi=True):
    boxes = []
    for i, (h, b) in enumerate(steps):
        cls = "fbox hi" if last_hi and i == len(steps) - 1 else "fbox"
        boxes.append(f'<div class="{cls}"><div class="fnum">{i + 1}</div><h3>{E(h)}</h3><p>{E(b)}</p></div>')
    return '<div class="flow">' + '<div class="farrow">→</div>'.join(boxes) + "</div>"


def _big(n, txt, tone=""):
    return f'<div class="bigstat {tone}"><div class="n">{E(n)}</div><div class="t">{E(txt)}</div></div>'


def _setup_svg():
    return f'''<svg viewBox="0 0 1160 300" class="setup">
<rect x="0" y="20" width="380" height="250" rx="22" fill="#FBF0E4"/>
<text x="30" y="75" font-size="30" font-weight="700" fill="#B9661A">iPhone: sees</text>
<text x="30" y="125" font-size="24" fill="#222831">Camera + depth sensor</text>
<text x="30" y="165" font-size="24" fill="#222831">→ where each person is</text>
<text x="30" y="205" font-size="24" fill="#222831">→ one fixed ID each (P1-P4)</text>
<text x="437" y="130" font-size="19" fill="{GREY}" text-anchor="middle">positions</text>
<line x1="392" y1="150" x2="462" y2="150" stroke="{PURPLE}" stroke-width="5"/><polygon points="462,138 482,150 462,162" fill="{PURPLE}"/>
<text x="437" y="185" font-size="19" fill="{GREY}" text-anchor="middle">5× / s</text>
<rect x="492" y="20" width="360" height="250" rx="22" fill="{LAV}"/>
<text x="522" y="75" font-size="30" font-weight="700" fill="{PURPLE}">iPad: listens</text>
<text x="522" y="125" font-size="24" fill="#222831">One microphone</text>
<text x="522" y="165" font-size="24" fill="#222831">→ who is talking</text>
<text x="522" y="205" font-size="24" fill="#222831">→ who talks with whom</text>
<line x1="862" y1="150" x2="912" y2="150" stroke="{PURPLE}" stroke-width="5"/><polygon points="912,138 932,150 912,162" fill="{PURPLE}"/>
<rect x="940" y="20" width="220" height="250" rx="22" fill="#F2F3F5"/>
<text x="970" y="75" font-size="30" font-weight="700" fill="#222831">Live map</text>
<line x1="995" y1="150" x2="1070" y2="200" stroke="{PURPLE}" stroke-width="5"/>
<circle cx="995" cy="150" r="20" fill="{ORANGE}" stroke="white" stroke-width="4"/><circle cx="1070" cy="200" r="20" fill="{PURPLE}" stroke="white" stroke-width="4"/>
<circle cx="1115" cy="130" r="20" fill="{BLUE}" stroke="white" stroke-width="4"/>
</svg>'''



def _hall_svg():
    """Hallway seen from above: 4 devices in the corners, two people talking."""
    dev = "".join(f'<rect x="{x - 14}" y="{y - 14}" width="28" height="28" rx="5" fill="#C0392B"/>' for x, y in ((40, 40), (480, 40), (40, 380), (480, 380)))
    return (f'<svg viewBox="0 0 520 450" class="pic hall"><rect x="10" y="10" width="500" height="400" rx="20" fill="{LAV}"/>{dev}'
            '<text x="260" y="442" font-size="20" fill="#5F6B76" text-anchor="middle">hallway seen from above · red = phones / laptop</text>'
            f'<line x1="210" y1="200" x2="320" y2="230" stroke="{PURPLE}" stroke-width="5"/>'
            f'<circle cx="210" cy="200" r="26" fill="{PURPLE}" stroke="white" stroke-width="4"/><circle cx="320" cy="230" r="26" fill="{PURPLE}" stroke="white" stroke-width="4"/>'
            '<text x="210" y="208" font-size="22" font-weight="700" fill="white" text-anchor="middle">?</text>'
            '<text x="320" y="238" font-size="22" font-weight="700" fill="white" text-anchor="middle">?</text>'
            f'<circle cx="265" cy="215" r="95" fill="none" stroke="{ORANGE}" stroke-width="4" stroke-dasharray="10 8"/>'
            f'<text x="265" y="100" font-size="22" fill="#B9661A" text-anchor="middle">found: about here</text></svg>')


def _check(ok, big, small):
    mark = '<span class="ok">✓</span>' if ok else '<span class="no">✗</span>'
    return f'<div class="chk">{mark}<div><div class="cb">{E(big)}</div><div class="cs">{E(small)}</div></div></div>'


def _timeline_svg():
    """Truth by ear vs what the software marked: A (quiet) partly missed, overlap mostly missed."""
    A, B, BOTH = ORANGE, PURPLE, "#8E5BB5"
    truth = [(0, 180, B), (180, 260, A), (260, 330, BOTH), (330, 520, B), (520, 600, A), (600, 660, BOTH), (660, 860, B)]
    soft = [(0, 180, B), (180, 220, A), (220, 260, B), (260, 330, B), (330, 520, B), (520, 600, A), (600, 660, B), (660, 860, B)]
    def row(y, segs):
        return "".join(f'<rect x="{150 + x0}" y="{y}" width="{x1 - x0}" height="54" fill="{c}"/>' for x0, x1, c in segs)
    miss = "".join(f'<rect x="{150 + x0}" y="154" width="{x1 - x0}" height="54" fill="none" stroke="#D93025" stroke-width="4" stroke-dasharray="7 5"/>'
                   for x0, x1 in ((220, 330), (600, 660)))
    leg = (f'<rect x="150" y="240" width="26" height="26" fill="{B}"/><text x="186" y="261" font-size="22" fill="#222831">B (main)</text>'
           f'<rect x="320" y="240" width="26" height="26" fill="{A}"/><text x="356" y="261" font-size="22" fill="#222831">A (quiet, me)</text>'
           f'<rect x="530" y="240" width="26" height="26" fill="{BOTH}"/><text x="566" y="261" font-size="22" fill="#222831">both at once</text>'
           '<rect x="740" y="240" width="26" height="26" fill="none" stroke="#D93025" stroke-width="3" stroke-dasharray="6 4"/><text x="776" y="261" font-size="22" fill="#222831">missed</text>')
    return (f'<svg viewBox="0 0 1020 280" class="tl"><text x="0" y="104" font-size="24" font-weight="700" fill="#222831">By ear</text>'
            f'<text x="0" y="190" font-size="24" font-weight="700" fill="#222831">Software</text>{row(70, truth)}{row(154, soft)}{miss}{leg}'
            '<text x="150" y="40" font-size="20" fill="#5F6B76">time →  (illustration)</text></svg>')


def _people(found, total=7):
    out = []
    for i in range(total):
        col = PURPLE if i < found else "#D0CCDD"
        x = 30 + i * 70
        out.append(f'<circle cx="{x}" cy="30" r="18" fill="{col}"/><rect x="{x - 22}" y="52" width="44" height="40" rx="18" fill="{col}"/>')
    return f'<svg viewBox="0 0 {total * 70} 100" class="ppl">{"".join(out)}</svg>'


def add(slide, divider, T, joseph_backup):
    S = T["minimal"]
    big = lambda t: f'<p class="one">{E(t)}</p>'
    room = _dots([[(90, 100), (200, 80), (140, 200)], [(360, 260), (440, 340), (330, 360)]], {(0, 1), (1, 1)})
    slide(f'<div class="center">{room}</div><p class="one" style="text-align:center">{E(S["problem"])}</p>', S["t_problem"], notes=S["n_problem"], cls="mn")
    slide(f'<div class="two even"><div class="qcard">{_mini_s()}<h3>{E(S["q_s"])}</h3></div>'
          f'<div class="qcard orange">{_mini_g()}<h3>{E(S["q_g"])}</h3></div></div>{big(S["q_input"])}', S["t_q"], notes=S["n_q"], cls="mn")
    slide(f'<div class="two even fit"><div class="card grey"><h3>{E(S["rel_h"][0])}</h3>{"".join(f"<p class=item>{E(x)}</p>" for x in S["rel"])}</div>'
          f'<div class="card"><h3>{E(S["rel_h"][1])}</h3>{"".join(f"<p class=item>{E(x)}</p>" for x in S["ours"])}</div></div>', S["t_rel"], notes=S["n_rel"], cls="mn")

    divider("1", S["p1_title"], S["p1_sub"], S["n_p1"])
    slide(f'<div class="two even"><img class="photo" src="{_img(HERE / "joseph/grid.jpg", "image/jpeg")}"><div>{_hbars(S["one_bars"])}</div></div>'
          f'{big(S["one_line"])}', S["t_one"], notes=S["n_one"], cls="mn")
    slide(f'<div class="two even">{_hall_svg()}<div class="stack">{"".join(_check(ok, b, t) for ok, b, t in S["two_checks"])}</div></div>'
          f'<p class="one">{E(S["two_line"])}</p>', S["t_two"], notes=S["n_two"], cls="mn")
    slide(f'<div class="two wide-left"><img class="photo" src="{_img(HERE / "joseph/quiz.png")}"><div class="steps1">'
          f'{"".join(f"<div class=st><span>{i + 1}</span>{E(x)}</div>" for i, x in enumerate(S["j_steps"]))}</div></div>{big(S["j_line"])}',
          S["t_j1"], notes=S["n_j1"], cls="mn")
    slide(f'{_timeline_svg()}{_hbars(S["res_bars"], maxv=100)}', S["t_j2"], notes=S["n_j2"], cls="mn")
    slide(f'{_setup_svg()}', S["t_setup"], notes=S["n_setup"], cls="mn")
    syn = _dots([[(70, 90), (160, 70), (110, 170)], [(330, 80), (420, 130)], [(250, 300), (350, 330), (300, 240)]], {(0, 0), (1, 1), (2, 2)}, 480, 380)
    slide(f'<div class="two syn"><div>{syn}<p class="cap">{E(S["bench_one"])}</p></div><div class="stack">'
          f'<div><p class="sh">{E(S["syn_a"])}</p>{_people(3)}<p class="sv">{E(S["syn_a_v"])}</p></div>'
          f'<div><p class="sh">{E(S["syn_b"])}</p>{_hbars(S["syn_b_bars"], maxv=100)}</div></div></div>', S["t_syn"], notes=S["n_syn"], cls="mn")
    slide(f'{_hbars(S["auto_bars"], maxv=1.0)}{big(S["auto_line"])}', S["t_auto"], notes=S["n_auto"], cls="mn")



def add_mid(slide, divider, T):
    S = T["minimal"]; M = T["mid"]
    big = lambda t: f'<p class="one">{E(t)}</p>'
    how = lambda t: f'<p class="how">{E(t)}</p>'
    items = lambda L: "".join(f"<p class=item>{E(x)}</p>" for x in L)
    room = _dots([[(90, 100), (200, 80), (140, 200)], [(360, 260), (440, 340), (330, 360)]], {(0, 1), (1, 1)})
    slide(f'<div class="two"><div>{items(M["problem"])}</div><div>{room}<p class="cap">{E(M["problem_cap"])}</p></div></div>', S["t_problem"], notes=S["n_problem"], cls="mn")
    slide(f'<div class="two even"><div class="qcard">{_mini_s()}<h3>{E(S["q_s"])}</h3><p>{E(M["q_s"])}</p></div>'
          f'<div class="qcard orange">{_mini_g()}<h3>{E(S["q_g"])}</h3><p>{E(M["q_g"])}</p></div></div>{big(S["q_input"])}', S["t_q"], notes=S["n_q"], cls="mn")
    slide(f'<div class="two even fit"><div class="card grey"><h3>{E(S["rel_h"][0])}</h3>{items(M["rel"])}</div>'
          f'<div class="card"><h3>{E(S["rel_h"][1])}</h3>{items(M["ours"])}</div></div>', S["t_rel"], notes=S["n_rel"], cls="mn")
    divider("1", S["p1_title"], S["p1_sub"], S["n_p1"])
    slide(f'{how(M["one_how"])}<div class="two even"><img class="photo" src="{_img(HERE / "joseph/grid.jpg", "image/jpeg")}">'
          f'<div><p class="sub">{E(M["one_bars_h"])}</p>{_hbars(S["one_bars"])}</div></div>{big(M["one_line"])}', S["t_one"], notes=S["n_one"], cls="mn")
    slide(f'{how(M["two_how"])}<div class="two even">{_hall_svg()}<div class="stack">{"".join(_check(ok, b, t) for ok, b, t in S["two_checks"])}</div></div>'
          f'{big(M["two_line"])}', S["t_two"], notes=S["n_two"], cls="mn")
    slide(f'<div class="two even"><div><img class="photo" src="{_img(HERE / "joseph/quiz.png")}"><p class="cap">{E(M["quiz_cap"])}</p></div><div class="steps1">'
          f'{"".join(f"<div class=st><span>{i + 1}</span><div><b>{E(h)}</b><br><small>{E(d)}</small></div></div>" for i, (h, d) in enumerate(M["j_steps"]))}</div></div>'
          f'{big(S["j_line"])}', S["t_j1"], notes=S["n_j1"], cls="mn")
    slide(f'{_timeline_svg()}<div class="two even mid9">{_hbars(S["res_bars"], maxv=100)}<div class="takeaway small">{E(M["res_take"])}</div></div>',
          S["t_j2"], notes=S["n_j2"], cls="mn")
    slide(f'{_setup_svg()}{big(M["setup_line"])}', S["t_setup"], notes=S["n_setup"], cls="mn")
    syn = _dots([[(70, 90), (160, 70), (110, 170)], [(330, 80), (420, 130)], [(250, 300), (350, 330), (300, 240)]], {(0, 0), (1, 1), (2, 2)}, 480, 380)
    slide(f'<div class="two syn"><div>{syn}<p class="cap">{E(M["bench"])}</p></div><div class="stack">'
          f'<div><p class="sh">{E(S["syn_a"])}</p>{_people(3)}<p class="sv">{E(S["syn_a_v"])}</p></div>'
          f'<div><p class="sh">{E(S["syn_b"])}</p>{_hbars(S["syn_b_bars"], maxv=100)}<p class="sv">{E(M["syn_b_v"])}</p></div></div></div>'
          f'<p class="cap">{E(M["syn_note"])}</p>', S["t_syn"], notes=S["n_syn"], cls="mn")
    slide(f'{how(M["auto_how"])}{_hbars(S["auto_bars"], maxv=1.0)}<p class="cap">{E(M["auto_cap"])}</p>{big(S["auto_line"])}', S["t_auto"], notes=S["n_auto"], cls="mn")


def backup(slide, joseph_backup):
    """Joseph's detailed hallway slides, kept for questions."""
    for title, body in joseph_backup:
        slide(body, "Backup: " + title, cls="j")


CSS = """
.lead { font-size: 27px; line-height: 1.4; margin-bottom: 22px; }
.item { font-size: 26px; line-height: 1.35; margin: 0 0 18px; padding-left: 22px; position: relative; }
.item::before { content: ""; position: absolute; left: 0; top: 13px; width: 9px; height: 9px; border-radius: 50%; background: #D9822B; }
.pic { width: 100%; max-height: 430px; }
.photo { width: 100%; border-radius: 14px; display: block; } .photo.tall { max-height: 430px; object-fit: contain; object-position: left top; }
.two.wide-right { grid-template-columns: 1fr 1.1fr; }
.qcard { background: #EEEAF7; border-radius: 16px; padding: 22px 28px; } .qcard.orange { background: #FBF0E4; } .qcard.orange h3 { color: #B9661A; }
.qcard h3 { font-size: 32px; } .qcard p { font-size: 25px; } .mini { width: 230px; display: block; margin-bottom: 6px; }
.sub { font-size: 22px; color: #5F6B76; margin-bottom: 14px; }
.hbars { display: flex; flex-direction: column; gap: 18px; margin: 6px 0 14px; }
.hb { display: grid; grid-template-columns: 210px 1fr; gap: 14px; align-items: center; }
.hbl { font-size: 21px; text-align: right; line-height: 1.25; }
.hbt { display: flex; align-items: center; gap: 12px; } .hbt span { font-size: 22px; font-weight: 700; white-space: nowrap; }
.hbb { height: 44px; border-radius: 8px; background: #D9D1EE; } .hbb.hi { background: #3B2A6B; } .hbb.bad { background: #D9822B; }
.flow { display: flex; align-items: stretch; gap: 10px; }
.fbox { flex: 1; background: #EEEAF7; border-radius: 16px; padding: 20px 22px; } .fbox.hi { background: #FBF0E4; } .fbox.hi h3 { color: #B9661A; }
.fbox h3 { font-size: 26px; margin: 8px 0 8px; } .fbox p { font-size: 21px; line-height: 1.35; }
.fnum { width: 34px; height: 34px; border-radius: 50%; background: #3B2A6B; color: #fff; font-weight: 700; display: flex; align-items: center; justify-content: center; }
.farrow { align-self: center; color: #3B2A6B; font-size: 30px; font-weight: 700; }
.bigstat .n { font-size: 58px; font-weight: 700; color: #3B2A6B; line-height: 1.05; } .bigstat.orange .n { color: #D9822B; }
.bigstat .t { font-size: 22px; color: #222831; margin-top: 6px; line-height: 1.35; }
.stack { display: flex; flex-direction: column; gap: 30px; }
.card p.item { font-size: 27px; } .qcard p { font-size: 26px; line-height: 1.4; }
.bigstat .n { font-size: 66px; } .bigstat .t { font-size: 24px; }
.slide.dark h1 { color: #F0A65A; }
.slide.mn { gap: 34px; } .slide.mn > h1 + * { margin-top: auto; } .slide.mn > :nth-last-child(3) { margin-bottom: auto; }
.slide.mn .two { flex: none; align-items: center; } .slide.mn .one { font-size: 32px; line-height: 1.4; color: #222831; }
.slide.mn .bigstat .n { font-size: 92px; } .slide.mn .bigstat .t { font-size: 28px; } .slide.mn .stats3 .bigstat .n { font-size: 84px; }
.slide.mn .benchrow { grid-template-columns: 300px 1fr; }
.center { display: flex; justify-content: center; } .center .pic { width: 560px; max-height: 420px; }
.mn .qcard { padding: 30px 34px; } .mn .qcard h3 { font-size: 38px; margin: 10px 0 0; } .mn .mini { width: 300px; }
.mn .hbl { font-size: 25px; } .mn .hbt span { font-size: 26px; } .mn .hb { grid-template-columns: 240px 1fr; } .mn .hbb { height: 54px; }
.mn .bigstat .n { font-size: 76px; } .mn .bigstat .t { font-size: 27px; }
.mn .photo.tall { max-height: 470px; }
.chk { display: flex; gap: 22px; align-items: center; } .chk .ok, .chk .no { font-size: 70px; font-weight: 700; width: 70px; text-align: center; }
.chk .ok { color: #2E8B57; } .chk .no { color: #D93025; } .chk .cb { font-size: 34px; font-weight: 700; } .chk .cs { font-size: 26px; color: #5F6B76; }
.tl { width: 100%; } .ppl { width: 420px; display: block; margin: 8px 0; }
.two.syn { grid-template-columns: 0.8fr 1.2fr; } .sh { font-size: 28px; font-weight: 700; } .sv { font-size: 24px; color: #5F6B76; }
.slide.mn .syn .hb { grid-template-columns: 200px 1fr; }
.how { font-size: 25px; color: #5F6B76; line-height: 1.35; }
.st small { font-size: 21px; color: #5F6B76; } .slide.mn .qcard p { font-size: 25px; margin-top: 10px; }
.mid9 { align-items: center; } .pic.hall { max-height: 340px; } .st b { font-size: 27px; } .st small { font-size: 22px; }
.steps1 { display: flex; flex-direction: column; gap: 22px; }
.st { font-size: 28px; line-height: 1.3; display: flex; gap: 16px; align-items: center; }
.st span { flex: none; width: 46px; height: 46px; border-radius: 50%; background: #3B2A6B; color: #fff; font-weight: 700; display: flex; align-items: center; justify-content: center; }
.photo.chart { max-height: 270px; object-fit: contain; object-position: left top; border: 1.5px solid #E6E3F0; }
.resrow { align-items: end; } .benchrow { display: grid; grid-template-columns: 260px 1fr; gap: 30px; align-items: center; } .benchpic svg { width: 100%; display: block; } .two.fit { flex: none; } .fit .card { height: auto; padding: 26px 30px; } .stats3 .bigstat .n { font-size: 58px; white-space: nowrap; }
.setup { width: 100%; }
"""
