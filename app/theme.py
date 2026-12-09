"""Thème « nuit étoilée » de l'app Streamlit : CSS, décor animé (étoiles, lune, étoiles filantes) et blocs HTML.

Tout est en CSS, sans JavaScript. Le HTML renvoyé ici tient sur une ligne : st.markdown le lit comme du Markdown,
où une ligne vide ou une indentation casserait le bloc HTML.

Les sélecteurs `.st-key-<clé>` visent les conteneurs créés avec `key=` (stables). Ceux en `data-testid` /
`data-baseweb` visent l'intérieur de Streamlit : ils peuvent demander une retouche après une mise à jour.
"""
import random
from html import escape
from math import cos, sin, tau

GOLD, ACCENT = "#F7D774", "#8FB8FF"
FIREWORK_COLORS = [GOLD, ACCENT, "#FF9EC7", "#B8FFE0", "#FFFFFF"]
CONFIDENT = 0.6     # le 1er tag dépasse ce seuil : feux d'artifice

CSS = """
<style>
:root { --ink:#E8ECF8; --muted:#9AA6C8; --gold:#F7D774; --accent:#8FB8FF;
        --glass:rgba(255,255,255,.06); --glass-border:rgba(255,255,255,.14); }

/* ---------------------------------------------------------------- fond et structure */
.stApp { background: radial-gradient(ellipse at 70% 0%, #1E2D55 0%, #0E1530 45%, #070B1C 100%) fixed; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { position: relative; z-index: 1; padding-top: 4rem; }
section[data-testid="stSidebar"] { background: rgba(8,12,30,.55); backdrop-filter: blur(14px);
                                   border-right: 1px solid var(--glass-border); }

/* ---------------------------------------------------------------- décor : hors du flux, derrière le contenu */
.st-key-decor { position: fixed; inset: 0; z-index: -1; pointer-events: none; }
.night { position: fixed; inset: 0; pointer-events: none; }
.stars { position: absolute; top: 0; left: 0; width: 1px; height: 1px; border-radius: 50%; }
.s1 { animation: twinkle 4s ease-in-out infinite; }
.s2 { width: 2px; height: 2px; animation: twinkle 6s ease-in-out infinite 1s; }
.s3 { width: 3px; height: 3px; animation: twinkle 9s ease-in-out infinite 2s; }
@keyframes twinkle { 0%,100% { opacity: 1; } 50% { opacity: .35; } }
.moon { position: fixed; top: 8vh; right: 10vw; width: 110px; height: 110px; border-radius: 50%;
        background: radial-gradient(circle at 35% 35%, #FFFBE8, #F2E6B8 60%, #D9C98F);
        box-shadow: 0 0 30px 8px rgba(255,245,210,.55), 0 0 90px 30px rgba(255,240,190,.32),
                    0 0 220px 90px rgba(255,235,180,.14); }

/* étoile filante : tête lumineuse + traînée effilée. On tourne de --a puis on avance le long de l'axe :
   la traînée reste alignée sur la trajectoire. */
.shooting { position: fixed; top: var(--y0); left: var(--x0); width: 0; height: 0; opacity: 0; z-index: 2;
            pointer-events: none; }
.shooting::before { content: ""; position: absolute; right: 0; top: -1px; width: 130px; height: 2px;
                    background: linear-gradient(90deg, rgba(190,215,255,0), rgba(220,235,255,.9));
                    clip-path: polygon(0 50%, 100% 0, 100% 100%); transform-origin: right center; }
.shooting::after { content: ""; position: absolute; right: -2px; top: -2px; width: 4px; height: 4px;
                   border-radius: 50%; background: #fff;
                   box-shadow: 0 0 6px 2px rgba(255,255,255,.9), 0 0 16px 4px rgba(170,200,255,.5); }
.shooting.periodic { animation: shoot 11s cubic-bezier(.4,0,.6,1) infinite var(--d); }
.shooting.periodic::before { animation: tail 11s cubic-bezier(.4,0,.6,1) infinite var(--d); }
.shooting.burst { animation: shoot-burst 1.2s cubic-bezier(.3,0,.5,1) forwards; }
.shooting.burst::before { animation: tail-burst 1.2s cubic-bezier(.3,0,.5,1) forwards; }
@keyframes shoot { 0% { transform: rotate(var(--a)) translateX(0); opacity: 0; } 1% { opacity: 1; }
                   8%, 100% { transform: rotate(var(--a)) translateX(420px); opacity: 0; } }
@keyframes tail { 0% { transform: scaleX(0); } 4% { transform: scaleX(1); } 8%, 100% { transform: scaleX(.2); } }
@keyframes shoot-burst { 0% { transform: rotate(var(--a)) translateX(0); opacity: 0; } 10% { opacity: 1; }
                         100% { transform: rotate(var(--a)) translateX(520px); opacity: 0; } }
@keyframes tail-burst { 0% { transform: scaleX(0); } 45% { transform: scaleX(1); } 100% { transform: scaleX(.3); } }

/* feux d'artifice : une fusée monte, puis un point dont les box-shadow (les étincelles) s'écartent */
.rocket { position: fixed; width: 3px; height: 14px; border-radius: 3px; z-index: 3; pointer-events: none;
          background: linear-gradient(rgba(255,240,200,1), rgba(255,240,200,0));
          animation: launch .55s ease-out var(--t) both; }
@keyframes launch { from { transform: translateY(var(--h)); opacity: .2; } 99% { opacity: 1; }
                    to { transform: none; opacity: 0; } }
.firework { position: fixed; width: 4px; height: 4px; border-radius: 50%; z-index: 3; pointer-events: none;
            animation: boom 1.6s cubic-bezier(.15,.7,.3,1) calc(var(--t) + .55s) both; }
@keyframes boom { 0% { transform: scale(.05); opacity: 1; } 60% { opacity: 1; }
                  100% { transform: scale(1) translateY(18px); opacity: 0; } }

/* ---------------------------------------------------------------- en-tête */
.hero { text-align: center; margin-bottom: 1.5rem; }
.hero .glyph { font-size: 34px; color: var(--gold); filter: drop-shadow(0 0 10px rgba(247,215,116,.6)); }
.hero h1 { margin: 4px 0 8px; padding: 0; font-size: 44px; font-weight: 700; letter-spacing: -.02em;
           background: linear-gradient(90deg, #FFFFFF, #BFD4FF 50%, var(--gold));
           -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero p { margin: 0; color: var(--muted); font-size: 17px; }

/* ---------------------------------------------------------------- onglets en sélecteur arrondi */
[data-testid="stTabs"] [role="tablist"] { gap: 4px; width: max-content; margin: 0 auto 1.2rem; padding: 4px;
    border: 1px solid var(--glass-border); border-radius: 999px; background: var(--glass); box-shadow: none; }
[data-testid="stTab"] { padding: 8px 18px; border-radius: 999px; color: var(--muted); transition: background .2s, color .2s; }
[data-testid="stTab"] p { font-size: 14px; }
[data-testid="stTab"]:hover { color: var(--ink); }
[data-testid="stTab"][aria-selected="true"] { color: #0B1026; background: linear-gradient(90deg, #BFD4FF, #E9F0FF);
    box-shadow: 0 0 18px rgba(143,184,255,.45); }
[data-testid="stTabs"] .react-aria-SelectionIndicator { display: none; }

/* ---------------------------------------------------------------- barre de recherche */
.st-key-search { padding: 6px; border-radius: 999px; background: rgba(255,255,255,.08);
                 border: 1px solid var(--glass-border); backdrop-filter: blur(10px); transition: box-shadow .25s, border-color .25s; }
.st-key-search:focus-within { border-color: rgba(143,184,255,.6);
                              box-shadow: 0 0 0 4px rgba(143,184,255,.12), 0 0 30px rgba(143,184,255,.2); }
.st-key-search [data-testid="stForm"] { border: 0; padding: 0; }
.st-key-search [data-testid="stTextInputRootElement"] { background: transparent; border: 0; box-shadow: none; }
.st-key-search input { font-size: 16px; padding-left: 14px; }
.st-key-search button, .st-key-batch_go button { border: 0; border-radius: 999px; font-weight: 600; color: #0B1026;
    background: linear-gradient(90deg, var(--gold), #FFE9A8); transition: transform .12s, box-shadow .2s; }
.st-key-search button:hover, .st-key-batch_go button:hover { color: #0B1026; box-shadow: 0 0 22px rgba(247,215,116,.55); }
.st-key-search button:active, .st-key-batch_go button:active { transform: scale(.97); }

/* ---------------------------------------------------------------- pastilles d'exemples */
.st-key-chips { justify-content: center; margin: .4rem 0 1.2rem; }
.st-key-chips button { min-height: 0; padding: 5px 14px; border-radius: 999px; color: var(--muted);
    background: var(--glass); border: 1px solid var(--glass-border); transition: color .2s, border-color .2s, transform .2s; }
.st-key-chips button p { font-size: 13px; }
.st-key-chips button:hover { color: var(--ink); border-color: rgba(143,184,255,.5); transform: translateY(-2px); }

/* ---------------------------------------------------------------- cartes de résultat */
.card { border-radius: 18px; padding: 20px 22px; background: var(--glass); border: 1px solid var(--glass-border);
        backdrop-filter: blur(12px); opacity: 0; animation: rise .6s cubic-bezier(.2,.8,.2,1) var(--delay, 0s) forwards;
        transition: border-color .25s, box-shadow .25s; }
.card:hover { border-color: rgba(143,184,255,.45); box-shadow: 0 0 30px rgba(143,184,255,.15); }
.card.first { padding: 28px; border-color: rgba(247,215,116,.45);
              box-shadow: 0 0 40px rgba(247,215,116,.15), inset 0 0 30px rgba(247,215,116,.05); }
.card.first:hover { box-shadow: 0 0 50px rgba(247,215,116,.28); }
@keyframes rise { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: none; } }
.cards .row { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px; }
.card .top { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
.rank { font-size: 12px; color: var(--muted); letter-spacing: .1em; text-transform: uppercase; margin-bottom: 4px; }
.tag { display: inline-block; padding: 4px 12px; border-radius: 8px; font-family: ui-monospace, "Cascadia Code", monospace;
       font-size: 15px; color: #DCE7FF; background: rgba(143,184,255,.16); border: 1px solid rgba(143,184,255,.3); }
.first .tag { font-size: 20px; color: #FFF3CC; background: rgba(247,215,116,.14); border-color: rgba(247,215,116,.45); }
.pct { font-size: 26px; font-weight: 700; }
.first .pct { font-size: 40px; color: var(--gold); text-shadow: 0 0 20px rgba(247,215,116,.45); }
.bar { height: 4px; margin-top: 14px; border-radius: 4px; background: rgba(255,255,255,.08); overflow: hidden; }
.bar i { display: block; height: 100%; width: var(--w); border-radius: 4px;
         background: linear-gradient(90deg, var(--accent), #E9F0FF); box-shadow: 0 0 10px var(--accent);
         animation: fill .9s cubic-bezier(.2,.8,.2,1) calc(var(--delay, 0s) + .25s) both; }
.first .bar i { background: linear-gradient(90deg, #E0B84A, var(--gold)); box-shadow: 0 0 12px var(--gold); }
@keyframes fill { from { width: 0; } }

/* ---------------------------------------------------------------- plusieurs titres */
.hint { color: var(--muted); font-size: 14px; text-align: center; }
[data-testid="stFileUploaderDropzone"] { border: 1.5px dashed rgba(143,184,255,.35); border-radius: 16px;
                                          background: rgba(143,184,255,.04); }
.st-key-batch_go { align-items: center; }
.table-wrap { max-height: 480px; overflow: auto; border-radius: 16px; background: var(--glass);
              border: 1px solid var(--glass-border); backdrop-filter: blur(12px); opacity: 0;
              animation: rise .6s cubic-bezier(.2,.8,.2,1) forwards; }
.table-wrap table { width: 100%; border-collapse: collapse; font-size: 14px; margin: 0; }
.table-wrap th { position: sticky; top: 0; text-align: left; padding: 12px 14px; font-weight: 500; color: var(--muted);
                 background: #121A38; border: 0; border-bottom: 1px solid var(--glass-border); }
.table-wrap td { padding: 10px 14px; border: 0; border-bottom: 1px solid rgba(255,255,255,.05); }
.table-wrap td .tag { font-size: 12px; padding: 2px 8px; }
.table-wrap td small { color: var(--muted); margin-left: 4px; }

/* ---------------------------------------------------------------- barre latérale */
.note { margin: 4px 0 8px; padding: 10px 12px; border-radius: 10px; font-size: 12.5px; line-height: 1.45;
        color: var(--muted); background: rgba(255,255,255,.04); border-left: 2px solid rgba(143,184,255,.5); }
.tiles { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 4px 0 8px; }
.tile { padding: 12px 6px; text-align: center; border-radius: 12px; background: var(--glass); border: 1px solid var(--glass-border); }
.tile b { display: block; font-size: 20px; font-weight: 650; color: var(--ink); }
.tile span { font-size: 11px; color: var(--muted); }
.api { display: block; margin: 4px 0 8px; padding: 10px 14px; border-radius: 12px; font-size: 13px;
       color: var(--accent) !important; text-decoration: none !important; background: rgba(143,184,255,.08);
       border: 1px solid rgba(143,184,255,.25); transition: background .2s; }
.api:hover { background: rgba(143,184,255,.16); }
[data-testid="stExpander"] details { border-radius: 12px; background: var(--glass); border-color: var(--glass-border); }
</style>
"""

# étoiles filantes du ciel : position de départ, angle, décalage dans le cycle de 11 s
SHOOTING_STARS = [("30vw", "6vh", 28, 2), ("62vw", "3vh", 152, 7.5), ("45vw", "18vh", 35, 4),
                  ("85vw", "12vh", 160, 9.5), ("25vw", "30vh", 20, 5.8)]


def _star_field(rng: random.Random, n: int) -> str:
    """Les étoiles d'une couche, en box-shadow. En vw/vh : le ciel s'adapte à la fenêtre."""
    return ",".join(f"{rng.uniform(0, 100):.1f}vw {rng.uniform(0, 100):.1f}vh 0 0 "
                    f"rgba(255,255,255,{rng.uniform(.5, 1):.2f})" for _ in range(n))


def _night_sky() -> str:
    rng = random.Random(42)      # graine fixe : le même ciel à chaque rerun, donc pas de clignotement
    layers = "".join(f'<div class="stars {cls}" style="box-shadow:{_star_field(rng, n)}"></div>'
                     for cls, n in (("s1", 220), ("s2", 70), ("s3", 18)))
    shooting = "".join(f'<div class="shooting periodic" style="--x0:{x};--y0:{y};--a:{a}deg;--d:{d}s"></div>'
                       for x, y, a, d in SHOOTING_STARS)
    return f'<div class="night">{layers}<div class="moon"></div>{shooting}</div>'


NIGHT_SKY = _night_sky()


def header_html() -> str:
    return ('<div class="hero"><div class="glyph">✦</div><h1>Prédiction de tag</h1>'
            "<p>Écris le titre d'une question Stack Overflow, on lit les étoiles pour toi.</p></div>")


def _shooting_burst() -> str:
    """Une étoile filante qui part du milieu de la page vers le haut. Tirée au hasard : le HTML change à chaque
    prédiction, donc Streamlit recrée l'élément et l'animation rejoue."""
    x, y, a = random.uniform(48, 62), random.uniform(38, 48), random.uniform(-38, -26)
    return f'<div class="shooting burst" style="--x0:{x:.1f}vw;--y0:{y:.1f}vh;--a:{a:.1f}deg"></div>'


def _fireworks(n: int = 3) -> str:
    html = []
    for k in range(n):
        x, y = random.uniform(40, 85), random.uniform(12, 37)
        c1, c2 = random.sample(FIREWORK_COLORS, 2)
        sparks = []
        for i in range(46):
            angle = random.uniform(0, 0.12) + i / 46 * tau
            dist = random.uniform(70, 130)
            sparks.append(f"{cos(angle) * dist:.0f}px {sin(angle) * dist:.0f}px 0 {random.choice((0, 1))}px "
                          f"{c2 if i % 3 == 0 else c1}")
        t = f"{k * 0.38:.2f}s"
        html.append(f'<div class="rocket" style="left:{x:.1f}vw;top:{y:.1f}vh;--h:{100 - y:.1f}vh;--t:{t}"></div>'
                    f'<div class="firework" style="left:{x:.1f}vw;top:{y:.1f}vh;--t:{t};background:{c1};'
                    f'box-shadow:{",".join(sparks)}"></div>')
    return "".join(html)


def _card(rank: int, tag: str, proba: float, delay: float) -> str:
    label = "1er choix" if rank == 1 else f"{rank}e"
    cls = "card first" if rank == 1 else "card"
    return (f'<div class="{cls}" style="--delay:{delay}s"><div class="top"><div><div class="rank">{label}</div>'
            f'<span class="tag">{escape(tag)}</span></div><div class="pct">{proba:.0%}</div></div>'
            f'<div class="bar"><i style="--w:{proba * 100:.1f}%"></i></div></div>')


def cards_html(tags: list[tuple[str, float]]) -> str:
    """Les 3 tags : le 1er en grande carte, les suivants côte à côte. Étoile filante à chaque fois,
    feux d'artifice si le modèle est sûr de lui."""
    first, *others = tags
    row = "".join(_card(rank, tag, p, 0.15 + 0.13 * (rank - 2)) for rank, (tag, p) in enumerate(others, start=2))
    celebrate = _fireworks() if first[1] >= CONFIDENT else ""
    return (f'<div class="cards">{_card(1, *first, 0)}<div class="row">{row}</div></div>'
            f"{_shooting_burst()}{celebrate}")


def table_html(titles: list[str], results: list[list[tuple[str, float]]]) -> str:
    """Le tableau du mode « plusieurs titres », tags en badges."""
    head = "".join(f"<th>tag {i}</th>" for i in range(1, len(results[0]) + 1))
    rows = "".join(
        f"<tr><td>{escape(title)}</td>"
        + "".join(f'<td><span class="tag">{escape(tag)}</span><small>{p:.0%}</small></td>' for tag, p in tags)
        + "</tr>"
        for title, tags in zip(titles, results))
    return (f'<div class="table-wrap"><table><thead><tr><th>titre</th>{head}</tr></thead><tbody>{rows}</tbody>'
            f"</table></div>{_shooting_burst()}")


def tiles_html(metrics: dict) -> str:
    tiles = [(f"{metrics['f1_macro']:.3f}", "F1 macro"), (f"{metrics['accuracy']:.0%}", "Accuracy"),
             (f"{metrics['top3_accuracy']:.0%}", "Top-3")]
    return '<div class="tiles">' + "".join(f'<div class="tile"><b>{v}</b><span>{k}</span></div>'
                                           for v, k in tiles) + "</div>"


def note_html(text: str) -> str:
    return f'<div class="note">{escape(text)}</div>'


def api_link_html(url: str) -> str:
    return f'<a class="api" href="{escape(url)}/docs" target="_blank">⚡ Prédictions faites par l\'API · /docs ↗</a>'
