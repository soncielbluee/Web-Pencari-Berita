"""ui.py - Tema "koran pagi" (terang), animasi CSS/SVG, dan komponen HTML.

Semua teks yang berasal dari dataset atau pengguna di-escape sebelum masuk HTML.
"""
import html
import re
from urllib.parse import quote, urlparse

import streamlit as st

INK, PAPER, CARD, RED, TEAL, MUSTARD = "#1F2A37", "#F8EFDC", "#FFFCF4", "#D9482B", "#00918C", "#F2B134"
METHOD_COLORS = {"TF-IDF": "#00918C", "BM25": "#D9482B", "Semantic": "#3563C9", "Hybrid": "#B57A00"}
# Palet kategori untuk latar terang (dibantu bentuk penanda pada peta).
CATEGORY_COLORS = ["#00918C", "#D9482B", "#3563C9", "#B57A00",
                   "#8A4FA8", "#4E8A2F", "#C23B72", "#96580F"]


def esc(x):
    return html.escape(str(x), quote=True)


def safe_url(url):
    url = str(url).strip()
    if urlparse(url).scheme not in ("http", "https"):
        return ""
    return esc(quote(url, safe=":/?#[]@!$&'()*+,;=%-._~"))


CSS = """
<style>
.stApp{background-color:#F8EFDC;
  background-image:radial-gradient(rgba(31,42,55,.09) 1px,transparent 1px);background-size:22px 22px;color:#1F2A37}
[data-testid="stHeader"]{background:#FFFCF4;border-bottom:2px solid #1F2A37}
[data-testid="stTopNavLink"]{border-radius:6px;font-weight:600}
[data-testid="stTopNavLink"]:hover{background:#FCE3A6}
[data-testid="stTopNavLink"][aria-current="page"]{background:#1F2A37}
[data-testid="stTopNavLink"][aria-current="page"] *{color:#FFFCF4!important}
h1,h2,h3,h4{font-family:Georgia,"Times New Roman",serif}

.stButton button,.stDownloadButton button,.stFormSubmitButton button{border-radius:6px;
  border:2px solid #1F2A37;background:#FFFCF4;color:#1F2A37;box-shadow:3px 3px 0 #1F2A37;
  transition:transform .12s,box-shadow .12s,background .12s}
.stButton button:hover,.stDownloadButton button:hover,.stFormSubmitButton button:hover{
  background:#FCE3A6;color:#1F2A37;border-color:#1F2A37;transform:translate(1px,1px);box-shadow:2px 2px 0 #1F2A37}
[data-testid="stBaseButton-primaryFormSubmit"]{background:#D9482B!important;color:#fff!important}
[data-testid="stTextInputRootElement"],[data-baseweb="select"]>div{border-radius:6px!important;
  background:#fff!important;border:2px solid #1F2A37!important}
[data-testid="stTextInputRootElement"]:focus-within{box-shadow:3px 3px 0 #D9482B}
[data-testid="stTextInputRootElement"] input{background:transparent!important;color:#1F2A37!important}
[data-testid="stForm"],[data-testid="stExpander"] details,[data-testid="stPlotlyChart"],
[data-testid="stDataFrame"],[data-testid="stFileUploaderDropzone"]{
  background:#FFFCF4;border:2px solid #1F2A37;border-radius:8px}
[data-testid="stForm"]{padding:1.1rem;box-shadow:5px 5px 0 rgba(31,42,55,.9)}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{overflow:hidden}
button[role="tab"][aria-selected="true"]{color:#D9482B!important;font-weight:700}

.title{font-size:clamp(2rem,5vw,3.5rem);font-weight:700;line-height:1.1;margin:0 0 .7rem;color:#1F2A37;
  animation:enter .6s ease both}
.title em{font-style:normal;background:linear-gradient(transparent 62%,#F2B134 62%)}
.page-title{font-size:clamp(1.6rem,3.5vw,2.3rem);border-bottom:4px double #1F2A37;padding-bottom:.4rem}
.lead{font-size:1.05rem;max-width:56ch;margin:0 0 .5rem}
.hero{display:flex;gap:2rem;align-items:center;justify-content:space-between;flex-wrap:wrap}
.hero>div:first-child{flex:1 1 320px}
.hero .scene{flex:1 1 320px;aspect-ratio:460/320;max-width:500px;margin:auto;pointer-events:none}

.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.9rem;margin:.4rem 0 .8rem}
.box{background:#FFFCF4;border:2px solid #1F2A37;border-radius:8px;padding:1rem 1.1rem;
  transition:transform .18s,box-shadow .18s}
.box:hover{transform:translate(-2px,-2px);box-shadow:5px 5px 0 #1F2A37}
.stat b{display:block;font:700 2rem/1.2 Georgia,serif;color:#D9482B}
.stat span{font-size:.85rem}

.card{margin:0 0 1rem;animation:enter .5s ease both}
.card-head{display:flex;gap:.8rem;align-items:center;flex-wrap:wrap}
.rank{flex:none;width:2.2rem;height:2.2rem;border-radius:6px;display:grid;place-items:center;
  font:700 1.1rem Georgia,serif;color:#fff;background:#1F2A37}
.card h4{flex:1 1 180px;margin:0;padding:0;font-size:1.2rem;color:#1F2A37}
.meta{font-size:.82rem;opacity:.78}
.bar{height:9px;background:#EFE3C8;margin:.65rem 0;overflow:hidden}
.bar i{display:block;height:100%;background:#D9482B;animation:fill 1s ease both}
.snippet{font-size:.93rem;line-height:1.65;margin:.3rem 0 .55rem;overflow-wrap:anywhere}
mark{background:#FCE08A;color:#1F2A37;padding:0 .12em}
.card a{color:#2150B5!important;font-size:.88rem}
.mini{padding:.6rem .75rem;margin-bottom:.6rem;overflow-wrap:anywhere;animation:enter .45s ease both}
.mini b{font-size:.92rem}
.hit2{background:#CDEBE7}
.hit3{background:#FCE08A}
.hit4{background:#F8C3B5}
.chip{display:inline-block;border:1.5px solid #1F2A37;border-radius:4px;background:#FFFCF4;
  padding:.1rem .6rem;margin:.15rem .25rem .15rem 0;font-size:.85rem;overflow-wrap:anywhere}
.chip.hit2{background:#CDEBE7}.chip.hit3{background:#FCE08A}.chip.hit4{background:#F8C3B5}
.step{margin-bottom:.6rem}
.step h5{margin:0 0 .35rem;padding:0;color:#D9482B;font-size:.95rem}
.scroll{max-height:150px;overflow:auto;overflow-wrap:anywhere}

.orbit{display:flex;gap:.9rem;align-items:center;padding:.8rem}
.orbit .spinner{width:34px;height:34px;flex:none;border-radius:50%;border:4px solid #EFE3C8;
  border-top-color:#D9482B;border-right-color:#00918C;animation:spin .9s linear infinite}

@keyframes enter{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes fill{from{width:0}}
@keyframes spin{to{transform:rotate(360deg)}}

@media (max-width:640px){
  [data-testid="stMainBlockContainer"]{padding-left:1rem;padding-right:1rem}
  .grid{grid-template-columns:repeat(2,1fr)}
  .stat b{font-size:1.5rem}
}
@media (prefers-reduced-motion:reduce){
  *,*::before,*::after{animation:none!important;transition:none!important}
}
</style>
"""


def inject_theme():
    st.html(CSS)


def title(text, sub=""):
    st.html(f'<h1 class="title page-title">{esc(text)}</h1>'
            + (f'<p class="lead">{esc(sub)}</p>' if sub else ""))


# Ilustrasi asli: seseorang menelusuri koran dengan kaca pembesar.
SCENE = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 320" width="460" height="320">
  <style>
    .search{animation:search 6s ease-in-out infinite;transform-origin:128px 184px}
    .fly{animation:fly 5s ease-in-out infinite}
    .late{animation-delay:-2.5s}
    .head{animation:nod 6s ease-in-out infinite;transform-origin:110px 150px}
    .eye{animation:eye 4s infinite;transform-box:fill-box;transform-origin:center}
    @keyframes search{0%,100%{transform:rotate(-8deg)}25%{transform:rotate(6deg)}
      50%{transform:rotate(26deg)}75%{transform:rotate(14deg)}}
    @keyframes fly{50%{transform:translateY(-12px)}}
    @keyframes nod{25%,75%{transform:rotate(5deg)}50%{transform:rotate(-3deg)}}
    @keyframes eye{0%,92%,100%{transform:scaleY(1)}95%{transform:scaleY(.1)}}
    @media (prefers-reduced-motion:reduce){*{animation:none!important}}
  </style>
  <ellipse cx="230" cy="298" rx="205" ry="12" fill="#1F2A37" opacity=".12"/>

  <g stroke="#1F2A37" stroke-width="3">
    <rect x="196" y="56" width="228" height="212" rx="4" fill="#FFFFFF" transform="rotate(3 310 162)"/>
    <rect x="188" y="50" width="228" height="212" rx="4" fill="#FFFCF4"/>
  </g>
  <rect x="204" y="66" width="196" height="24" fill="#1F2A37"/>
  <text x="302" y="84" text-anchor="middle" font-family="Georgia,serif" font-size="17" font-weight="bold" fill="#FFFCF4">BERITA TEKNOLOGI</text>
  <rect x="204" y="102" width="88" height="58" fill="#CDEBE7" stroke="#1F2A37" stroke-width="2"/>
  <path d="M208 156 L232 126 L250 146 L262 134 L288 156 Z" fill="#00918C"/>
  <circle cx="272" cy="117" r="7" fill="#F2B134"/>
  <g stroke="#1F2A37" stroke-width="5" opacity=".75">
    <path d="M304 106h96M304 120h80"/>
  </g>
  <g stroke="#9A9486" stroke-width="4">
    <path d="M304 136h96M304 148h90M304 160h96"/>
    <path d="M204 178h92M204 190h86M204 202h92M204 214h70M204 226h92M204 238h80"/>
    <path d="M308 196h92M308 208h84M308 220h92M308 232h66M308 244h88"/>
  </g>
  <path d="M308 180h70" stroke="#D9482B" stroke-width="7"/>

  <g stroke="#1F2A37" stroke-width="3">
    <path d="M88 232 L80 292 H102 L112 240 L122 292 H144 L134 232 Z" fill="#3563C9"/>
    <rect x="70" y="288" width="34" height="12" rx="6" fill="#1F2A37"/>
    <rect x="120" y="288" width="34" height="12" rx="6" fill="#1F2A37"/>
    <path d="M76 238 Q74 160 110 156 Q148 160 146 238 Z" fill="#D9482B"/>
    <path d="M84 176 Q52 204 68 232" fill="none" stroke="#B93A20" stroke-width="15" stroke-linecap="round"/>
    <circle cx="69" cy="234" r="8" fill="#F1BE93"/>
    <g class="head">
      <circle cx="111" cy="120" r="34" fill="#F1BE93"/>
      <path d="M76 120 Q70 76 112 80 Q152 78 146 112 Q128 112 116 98 Q104 112 84 108 L84 134 Z" fill="#3A2A22"/>
      <circle class="eye" cx="116" cy="122" r="4" fill="#1F2A37" stroke="none"/>
      <circle class="eye" cx="136" cy="122" r="4" fill="#1F2A37" stroke="none"/>
      <path d="M118 139 Q128 146 136 138" fill="none" stroke-linecap="round"/>
    </g>
  </g>

  <g class="search">
    <path d="M128 184 Q170 214 206 168" fill="none" stroke="#B93A20" stroke-width="15" stroke-linecap="round"/>
    <circle cx="207" cy="166" r="9" fill="#F1BE93" stroke="#1F2A37" stroke-width="3"/>
    <path d="M211 160 L227 142" stroke="#1F2A37" stroke-width="11" stroke-linecap="round"/>
    <circle cx="248" cy="121" r="31" fill="#BFE3F5" fill-opacity=".45" stroke="#1F2A37" stroke-width="7"/>
    <path d="M230 113 Q236 101 250 100" fill="none" stroke="#FFFFFF" stroke-width="5" stroke-linecap="round"/>
  </g>

  <g class="fly" stroke="#1F2A37" stroke-width="2.5">
    <rect x="30" y="40" width="54" height="40" rx="3" fill="#FCE08A" transform="rotate(-10 57 60)"/>
    <path d="M40 54l34-6M42 63l34-6M45 72l22-4"/>
  </g>
  <g class="fly late" stroke="#1F2A37" stroke-width="2.5">
    <rect x="392" y="10" width="52" height="34" rx="3" fill="#F8C3B5" transform="rotate(9 418 27)"/>
    <path d="M402 21l32 5M401 30l24 4"/>
  </g>
</svg>
"""


def hero():
    # SVG dipasang sebagai latar CSS karena st.html membuang tag <svg>.
    # Animasi CSS di dalam SVG tetap berjalan.
    st.html("<style>.scene{background:url('data:image/svg+xml," + quote(SCENE.strip(), safe="")
            + "') center/contain no-repeat}</style>")
    st.html('<div class="hero"><div><h1 class="title">Cari <em>kabar teknologi</em>, temukan maknanya</h1>'
            '<p class="lead">Telusuri artikel teknologi Wikipedia Bahasa Indonesia dengan empat cara: '
            'TF-IDF dan BM25 yang mencocokkan kata, Semantic yang memahami makna, serta Hybrid yang '
            'menggabungkan keduanya.</p></div>'
            '<div class="scene" role="img" aria-label="Seseorang menelusuri koran dengan kaca pembesar"></div></div>')

def stats(items):
    st.html('<div class="grid">' + "".join(
        f'<div class="box stat"><b>{esc(v)}</b><span>{esc(k)}</span></div>'
        for k, v in items) + "</div>")


def orbit(text):
    return (f'<div class="orbit" role="status"><div class="spinner"></div>'
            f'<span>{esc(text)}</span></div>')


def highlight(text, stems, pre):
    """Escape teks, lalu sorot kata yang kata dasarnya ada pada query."""
    out = []
    for i, part in enumerate(re.split(r"(\w+)", text)):
        if i % 2 and part.lower() not in pre.stopwords and pre.stem_word(part) in stems:
            out.append(f"<mark>{esc(part)}</mark>")
        else:
            out.append(esc(part))
    return "".join(out)


def result_card(rank, doc_id, title_text, score, width, url, snippet_html, delay):
    link = safe_url(url)
    link_html = (f'<a href="{link}" target="_blank" rel="noopener noreferrer">Buka sumber ↗</a>'
                 if link else '<span class="meta">Tautan tidak tersedia</span>')
    return (f'<article class="box card" style="animation-delay:{delay:.2f}s">'
            f'<div class="card-head"><span class="rank">{rank}</span><h4>{esc(title_text)}</h4>'
            f'<span class="meta">{esc(doc_id)} · skor <b>{score:.4f}</b></span></div>'
            f'<div class="bar" title="Panjang bar relatif terhadap peringkat 1">'
            f'<i style="width:{width:.1f}%;animation-delay:{delay:.2f}s"></i></div>'
            f'<p class="snippet">{snippet_html} …</p>{link_html}</article>')


def score_note():
    st.caption("Skor antarmetode tidak bisa dibandingkan langsung karena skalanya berbeda "
               "(TF-IDF dan Semantic: cosine; BM25: bobot kumulatif; Hybrid: skor RRF). "
               "Panjang bar relatif terhadap peringkat 1 pada metode yang sama.")


def style_fig(fig, height=380):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK), title_font_color=INK, margin=dict(l=16, r=24, t=44, b=16),
        legend=dict(orientation="h", y=-0.18, title_text=""),
        hoverlabel=dict(bgcolor=CARD, font_color=INK, bordercolor=INK))
    fig.update_xaxes(automargin=True, gridcolor="rgba(31,42,55,.12)", zerolinecolor="rgba(31,42,55,.35)")
    fig.update_yaxes(automargin=True, gridcolor="rgba(31,42,55,.12)", zerolinecolor="rgba(31,42,55,.35)")
    return fig


def chart(fig, height=380):
    st.plotly_chart(style_fig(fig, height), width="stretch", theme=None,
                    config={"displayModeBar": False})
