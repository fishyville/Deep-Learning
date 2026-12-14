"""Music genre classifier: Streamlit web app.

  streamlit run app.py

Upload a song (or pick a well-known song, a test-set sample, or record one), and our own CNN (an ensemble of five copies,
one per cross-validation fold) predicts which of the 10 GTZAN genres it is, shows how sure it is, how the
answer changes along the song, and what each of the five models said. The other two tabs explain the pipeline and show the experiment results.
"""
from __future__ import annotations

import hashlib
import html
import io
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from genre import AudioError, GenrePredictor
from genre.audio import MIN_SECONDS, strip_id3v2

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "samples"
REPORT = json.loads((ROOT / "models" / "report.json").read_text())
INFO = json.loads((ROOT / "models" / "model_info.json").read_text())
GENRES = INFO["genres"]
_CM = np.array(REPORT["final_test_confusion"])
N_TEST, N_WRONG = int(_CM.sum()), int(_CM.sum() - np.trace(_CM))
NAME = {"blues": "Blues", "classical": "Classical", "country": "Country", "disco": "Disco", "hiphop": "Hip-hop",
        "jazz": "Jazz", "metal": "Metal", "pop": "Pop", "reggae": "Reggae", "rock": "Rock"}

INK, INK2, INK3, RULE, PAPER, ACCENT, ACCENT_DEEP = ("#1E2230", "#5A6072", "#8A90A0", "#DDE0E7", "#F4F5F7",
                                                     "#2D3FE0", "#141B66")
FONT = "Archivo"
alt.data_transformers.disable_max_rows()

st.set_page_config(page_title="Music genre classifier", page_icon=":material/graphic_eq:", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,100..900&display=swap');
:root {
  --ink: #1E2230; --ink-2: #5A6072; --ink-3: #8A90A0; --rule: #DDE0E7; --paper: #F4F5F7; --panel: #FFFFFF;
  --accent: #2D3FE0; --accent-soft: #E7E9FC; --meter-off: #BCC2CE; --track: #ECEEF2;
}
.block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 4rem; }
.gc, .gc * { font-family: 'Archivo', sans-serif; box-sizing: border-box; }
.gc { color: var(--ink); }

/* masthead */
.gc-mast { display: flex; justify-content: space-between; align-items: flex-end; gap: 24px; flex-wrap: wrap;
  padding-bottom: 18px; border-bottom: 2px solid var(--ink); margin-bottom: 6px; }
.gc-mast h1 { margin: 0; padding: 0; font-size: 34px; line-height: 1; font-weight: 800;
  font-variation-settings: 'wdth' 112; letter-spacing: -0.01em; }
.gc-mast p { margin: 8px 0 0; color: var(--ink-2); font-size: 16px; max-width: 62ch; line-height: 1.45; }
.gc-badge { font-size: 13px; color: var(--ink-2); text-align: right; line-height: 1.5; }
.gc-badge b { color: var(--ink); font-weight: 650; }

/* verdict + channel meters */
.gc-result { display: grid; grid-template-columns: minmax(260px, 1fr) minmax(320px, 1.35fr); gap: 40px;
  align-items: end; background: var(--panel); border: 1px solid var(--rule); border-radius: 14px;
  padding: 32px 36px 28px; margin-top: 8px; }
.gc-lead { margin: 0 0 6px; font-size: 18px; color: var(--ink-2); }
.gc-genre { margin: 0; font-size: clamp(56px, 8.4vw, 116px); line-height: .88; font-weight: 850;
  font-variation-settings: 'wdth' 125; letter-spacing: -0.02em; color: var(--ink); overflow-wrap: anywhere; }
.gc-conf { margin: 20px 0 0; font-size: 17px; line-height: 1.5; color: var(--ink); }
.gc-conf b { font-weight: 750; font-variant-numeric: tabular-nums; }
.gc-note { margin: 14px 0 0; padding: 10px 14px; border-left: 3px solid var(--accent); background: var(--accent-soft);
  font-size: 14.5px; line-height: 1.5; color: var(--ink); border-radius: 0 8px 8px 0; max-width: 46ch; }
.gc-meta { margin: 14px 0 0; font-size: 13.5px; color: var(--ink-2); font-variant-numeric: tabular-nums; }

.gc-meters { display: grid; grid-template-columns: repeat(10, 1fr); gap: 10px; height: 250px; }
.gc-strip { display: flex; flex-direction: column; align-items: stretch; min-width: 0; }
.gc-val { font-size: 13px; text-align: center; color: var(--ink-2); font-variant-numeric: tabular-nums;
  height: 20px; }
.gc-track { position: relative; flex: 1; border-radius: 6px; overflow: hidden; background-color: var(--track);
  background-image: repeating-linear-gradient(to top, transparent 0, transparent calc(10% - 1px),
    rgba(30,34,48,.09) calc(10% - 1px), rgba(30,34,48,.09) 10%); }
@media (min-width: 561px) { .gc-fill { width: auto !important; } }   /* vertical meters: inline height */
.gc-fill { position: absolute; left: 0; right: 0; bottom: 0; min-height: 3px; border-radius: 6px;
  background: var(--meter-off); transform-origin: bottom;
  animation: gc-rise 700ms cubic-bezier(.2,.8,.2,1) both; }
.gc-strip:nth-child(2) .gc-fill { animation-delay: 45ms; }  .gc-strip:nth-child(3) .gc-fill { animation-delay: 90ms; }
.gc-strip:nth-child(4) .gc-fill { animation-delay: 135ms; } .gc-strip:nth-child(5) .gc-fill { animation-delay: 180ms; }
.gc-strip:nth-child(6) .gc-fill { animation-delay: 225ms; } .gc-strip:nth-child(7) .gc-fill { animation-delay: 270ms; }
.gc-strip:nth-child(8) .gc-fill { animation-delay: 315ms; } .gc-strip:nth-child(9) .gc-fill { animation-delay: 360ms; }
.gc-strip:nth-child(10) .gc-fill { animation-delay: 405ms; }
.gc-name { margin-top: 8px; font-size: 13px; text-align: center; color: var(--ink-2);
  font-variation-settings: 'wdth' 70; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.gc-strip.win .gc-fill { background: var(--accent); }
.gc-strip.win .gc-val, .gc-strip.win .gc-name { color: var(--ink); font-weight: 750; }
@keyframes gc-rise { from { transform: scaleY(0); } to { transform: scaleY(1); } }
@media (prefers-reduced-motion: reduce) { .gc-fill { animation: none; } }

/* section headings */
.gc-h { margin: 40px 0 4px; font-size: 22px; font-weight: 750; font-variation-settings: 'wdth' 106; }
.gc-sub { margin: 0 0 12px; color: var(--ink-2); font-size: 15px; line-height: 1.5; max-width: 74ch; }

/* five models */
.gc-models { border-top: 1px solid var(--rule); }
.gc-mrow { display: grid; grid-template-columns: 150px 1fr 190px; gap: 18px; align-items: center;
  padding: 11px 0; border-bottom: 1px solid var(--rule); font-size: 15px; }
.gc-mname { font-weight: 650; }
.gc-mname span { display: block; font-weight: 400; color: var(--ink-3); font-size: 12.5px; margin-top: 2px; }
.gc-bar { height: 10px; border-radius: 5px; background: var(--track); overflow: hidden; }
.gc-bar i { display: block; height: 100%; border-radius: 5px; background: var(--accent); }
.gc-mval { font-variant-numeric: tabular-nums; color: var(--ink); }
.gc-mval em { font-style: normal; color: var(--ink-2); display: block; font-size: 12.5px; }

/* how it works */
.gc-steps { counter-reset: step; display: grid; grid-template-columns: repeat(3, 1fr); gap: 0;
  border-top: 2px solid var(--ink); }
.gc-step { padding: 18px 22px 22px 0; border-bottom: 1px solid var(--rule); }
.gc-step h4 { margin: 0 0 6px; font-size: 17px; font-weight: 750; display: flex; gap: 10px; align-items: baseline; }
.gc-step h4::before { counter-increment: step; content: counter(step); font-size: 15px; color: var(--accent);
  font-weight: 800; font-variant-numeric: tabular-nums; }
.gc-step p { margin: 0; color: var(--ink-2); font-size: 14.5px; line-height: 1.55; }
.gc-prose { max-width: 72ch; font-size: 15.5px; line-height: 1.6; color: var(--ink); }
.gc-prose p { margin: 0 0 12px; }
.gc-prose ul { margin: 0 0 12px; padding-left: 20px; }
.gc-prose li { margin-bottom: 6px; }

/* architecture table */
.gc-arch { border-top: 2px solid var(--ink); font-size: 14.5px; }
.gc-arow { display: grid; grid-template-columns: 100px 1fr 130px; gap: 18px; padding: 10px 0;
  border-bottom: 1px solid var(--rule); align-items: baseline; }
.gc-arow span:first-child { font-weight: 700; }
.gc-arow span:nth-child(2) { color: var(--ink-2); line-height: 1.5; }
.gc-arow span:last-child { font-variant-numeric: tabular-nums; text-align: right; }
.gc-ahead span { font-weight: 600 !important; color: var(--ink-3) !important; font-size: 12.5px;
  text-transform: uppercase; letter-spacing: .05em; }

/* results figures */
.gc-figs { display: grid; grid-template-columns: repeat(4, 1fr); border-top: 2px solid var(--ink); }
.gc-fig { padding: 16px 20px 18px 0; border-bottom: 1px solid var(--rule); }
.gc-fig b { display: block; font-size: 34px; font-weight: 800; font-variation-settings: 'wdth' 112;
  font-variant-numeric: tabular-nums; line-height: 1.1; }
.gc-fig span { color: var(--ink-2); font-size: 14px; line-height: 1.45; display: block; margin-top: 4px; }
.gc-legend { display: flex; gap: 22px; flex-wrap: wrap; font-size: 14px; color: var(--ink-2); margin: 4px 0 8px; }
.gc-legend i { display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 7px;
  vertical-align: -1px; }
.gc-foot { margin-top: 56px; padding-top: 14px; border-top: 1px solid var(--rule); color: var(--ink-3);
  font-size: 13px; }

@media (max-width: 860px) {
  .gc-result { grid-template-columns: 1fr; padding: 24px 20px; gap: 28px; }
  .gc-meters { height: 200px; gap: 6px; }
  .gc-name { font-size: 11px; }
  .gc-val { font-size: 11px; }
  .gc-mrow { grid-template-columns: 96px 1fr 120px; gap: 12px; }
  .gc-arow { grid-template-columns: 70px 1fr 92px; gap: 10px; }
  .gc-steps, .gc-figs { grid-template-columns: 1fr; }
  .gc-badge { text-align: left; }
}
@media (max-width: 560px) {          /* phones: the ten meters become horizontal bars with full names */
  .gc-meters { grid-template-columns: 1fr; height: auto; gap: 7px; }
  .gc-strip { display: grid; grid-template-columns: 74px 1fr 40px; align-items: center; gap: 10px; }
  .gc-name { order: 1; margin: 0; text-align: left; font-size: 13px; font-variation-settings: 'wdth' 100; }
  .gc-track { order: 2; height: 14px; flex: none;
    background-image: repeating-linear-gradient(to right, transparent 0, transparent calc(10% - 1px),
      rgba(30,34,48,.09) calc(10% - 1px), rgba(30,34,48,.09) 10%); }
  .gc-val { order: 3; height: auto; text-align: right; font-size: 13px; }
  .gc-fill { top: 0; right: auto; height: auto !important; min-height: 0; min-width: 3px; transform-origin: left;
    animation-name: gc-grow; }
}
@keyframes gc-grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
</style>
"""
st.html(CSS)


# ---------------------------------------------------------------------------------------------- helpers
def esc(s) -> str:
    return html.escape(str(s))


def clock(sec: float) -> str:
    sec = max(0, int(round(sec)))
    return f"{sec // 60}:{sec % 60:02d}"


@st.cache_resource(show_spinner="Loading the five CNN models. This happens once.")
def get_predictor() -> GenrePredictor:
    return GenrePredictor()


def audio_duration(data: bytes) -> float:
    try:
        i = sf.info(io.BytesIO(strip_id3v2(data)))
        return i.frames / i.samplerate
    except Exception as e:  # noqa: BLE001
        raise AudioError("Could not read this file as audio. Supported formats: WAV, MP3, FLAC, OGG.") from e


def run_prediction(p: GenrePredictor, data: bytes, start: float, length: float | None):
    key = (hashlib.sha1(data).hexdigest(), round(start, 1), None if length is None else round(length, 1))
    cache = st.session_state.setdefault("results", {})
    if key in cache:
        return cache[key]
    bar = st.progress(0.0, text="Listening")

    def progress(done, total):
        bar.progress(done / total, text=f"Listening: {done} of {total} window passes (5 models)")

    try:
        r = p.predict(data, max_seconds=length, offset=start, progress=progress)
    finally:
        bar.empty()
    if len(cache) > 12:
        cache.pop(next(iter(cache)))
    cache[key] = r
    return r


# ---------------------------------------------------------------------------------------------- result views
def verdict_html(r, p: GenrePredictor) -> str:
    order = np.argsort([-r.probs[g] for g in GENRES])
    best, second = GENRES[order[0]], GENRES[order[1]]
    agree = int(sum(GENRES[int(m.argmax())] == best for m in r.member_probs))
    n = len(r.member_probs)
    agree_txt = f"All {n} models agree." if agree == n else f"{agree} of {n} models agree."
    note = ""
    runs = []                                         # [genre, n] runs of consecutive confident windows
    for wp in r.window_probs:
        g = GENRES[int(wp.argmax())] if wp.max() >= 0.5 else None
        if runs and runs[-1][0] == g:
            runs[-1][1] += 1
        else:
            runs.append([g, 1])
    sections = []                                     # a style must hold for >= 4 windows (about 10 s) to count
    for g, k in runs:
        if g is not None and k >= 4 and (not sections or sections[-1] != g):
            sections.append(g)
    if len(set(sections)) > 1:
        note = ('<p class="gc-note">The style changes along the song: '
                + ", then ".join(NAME[g] for g in sections) + ". The timeline below shows where.</p>")
    elif r.confidence < 0.5 or agree < n - 1:
        note = (f'<p class="gc-note">Not a clear call. The runner-up is {NAME[second]} '
                f'({r.probs[second]:.0%}). The song may mix styles, or belong to a genre outside these ten.</p>')
    strips = []
    for g in GENRES:
        v = r.probs[g]
        strips.append(f'<div class="gc-strip{" win" if g == best else ""}">'
                      f'<span class="gc-val">{v:.0%}</span>'
                      f'<div class="gc-track"><div class="gc-fill" style="height:{v * 100:.1f}%;'
                      f'width:{v * 100:.1f}%"></div></div>'
                      f'<span class="gc-name" title="{NAME[g]}">{NAME[g]}</span></div>')
    label = ", ".join(f"{NAME[g]} {r.probs[g]:.0%}" for g in GENRES)
    start = r.window_times[0][0]
    end = start + r.analysed_seconds
    span = (f"the whole song ({clock(r.duration)})" if start < 0.5 and end >= r.duration - 0.5
            else f"{clock(start)} to {clock(end)} of {clock(r.duration)}")
    meta = (f"Analysed {span} in {len(r.window_times)} five-second windows, "
            f"{r.compute_seconds:.1f} s on {'GPU' if p.device == 'cuda' else 'CPU'}.")
    return (f'<section class="gc gc-result"><div>'
            f'<p class="gc-lead">It sounds like</p><h2 class="gc-genre">{NAME[best]}</h2>'
            f'<p class="gc-conf"><b>{r.confidence:.0%}</b> confidence. {agree_txt}</p>{note}'
            f'<p class="gc-meta">{esc(meta)}</p></div>'
            f'<div class="gc-meters" role="img" aria-label="Genre probabilities: {esc(label)}">'
            f'{"".join(strips)}</div></section>')


TIME_LABEL = "floor(datum.value / 60) + ':' + (datum.value % 60 < 10 ? '0' : '') + floor(datum.value % 60)"


Y_AXIS_WIDTH = 92          # both lane charts reserve the same left margin, so their time axes line up


def _style(chart):
    return (chart.configure(font=FONT).configure_view(stroke=None)
            .configure_axis(labelFont=FONT, titleFont=FONT).configure_legend(labelFont=FONT, titleFont=FONT))


def spectrogram_chart(r) -> alt.Chart:
    """What the models hear: the log-mel spectrogram of the analysed part, shown as 64 bands x <= 320 columns."""
    t0, end = r.window_times[0][0], r.window_times[-1][1]
    n_fr = min(r.mel.shape[0], max(1, int(round((end - t0) * r.frame_rate))))
    fb = r.mel[:n_fr]
    nt = min(320, n_fr)
    edges = np.linspace(0, n_fr, nt + 1).astype(int)
    spec = np.stack([fb[a:b].mean(0) for a, b in zip(edges[:-1], edges[1:])]).reshape(nt, 64, 2).mean(2)
    lo, hi = np.percentile(spec, [20, 99.7])                 # quietest fifth fades into the background
    tt = t0 + edges / r.frame_rate
    pad = (tt[1] - tt[0]) * 0.5                              # overlap neighbours slightly: no hairline seams
    sdf = pd.DataFrame({"t0": np.repeat(tt[:-1], 64), "t1": np.repeat(tt[1:], 64) + pad,
                        "b0": np.tile(np.arange(64), nt), "b1": np.tile(np.arange(64) + 1.5, nt),
                        "v": np.clip(spec.ravel(), lo, hi)})
    return _style(alt.Chart(sdf).mark_rect(strokeWidth=0).encode(
        x=alt.X("t0:Q", scale=alt.Scale(domain=[t0, end], nice=False, zero=False), title=None,
                axis=alt.Axis(labels=False, ticks=False, grid=False, domain=False)),
        x2="t1:Q",
        y=alt.Y("b0:Q", scale=alt.Scale(domain=[0, 64], nice=False), title=["Low to", "high pitch"],
                axis=alt.Axis(labels=False, ticks=False, grid=False, domain=False, titleColor=INK2,
                              titleFontWeight=400, titleFontSize=12, titleAngle=0, titleAlign="right",
                              titleBaseline="middle", titleX=-10, titleY=60, minExtent=Y_AXIS_WIDTH,
                              maxExtent=Y_AXIS_WIDTH)),
        y2="b1:Q",
        color=alt.Color("v:Q", scale=alt.Scale(domain=[lo, hi], range=["#FFFFFF", "#C3CAF6", ACCENT, ACCENT_DEEP]),
                        legend=None),
        tooltip=alt.value(None),
    ).properties(height=130, width="container"))


def roll_chart(r) -> alt.Chart:
    """What the models think: ensemble probability of every genre in every window ('piano roll')."""
    t0, end = r.window_times[0][0], r.window_times[-1][1]
    mids = [(a + b) / 2 for a, b in r.window_times]
    edges = [t0] + [(m0 + m1) / 2 for m0, m1 in zip(mids[:-1], mids[1:])] + [end]   # overlapping windows: each
    rows = []                                                                      # cell is centred on its window
    for (a, b), s0, s1, probs in zip(r.window_times, edges[:-1], edges[1:], r.window_probs):
        top = int(probs.argmax())
        for gi, g in enumerate(GENRES):
            rows.append({"s0": s0, "s1": s1, "genre": NAME[g], "p": float(probs[gi]),
                         "window": f"{a:.1f} to {b:.1f} s", "label": gi == top and probs[gi] >= 0.45})
    rdf = pd.DataFrame(rows)
    names = [NAME[g] for g in GENRES]
    xs = alt.Scale(domain=[t0, end], nice=False, zero=False)
    y = alt.Y("genre:N", sort=names, title=None,
              axis=alt.Axis(labelColor=INK, labelFontSize=13, ticks=False, domain=False, labelPadding=10,
                            labelOverlap=False, minExtent=Y_AXIS_WIDTH, maxExtent=Y_AXIS_WIDTH))
    cells = alt.Chart(rdf).mark_rect(stroke="#FFFFFF", strokeWidth=2, cornerRadius=3).encode(
        x=alt.X("s0:Q", scale=xs, title=None,
                axis=alt.Axis(labelExpr=TIME_LABEL, tickCount=8, grid=False, labelColor=INK2, domainColor=RULE,
                              tickColor=RULE, labelFontSize=12)),
        x2="s1:Q", y=y,
        color=alt.Color("p:Q", scale=alt.Scale(domain=[0, 1], range=["#F1F2F6", "#AEB6F3", ACCENT, ACCENT_DEEP]),
                        legend=alt.Legend(title="Probability", format=".0%", orient="bottom", direction="horizontal",
                                          gradientLength=130, titleColor=INK2, titleFontWeight=400,
                                          labelColor=INK2, titleOrient="left", offset=14)),
        tooltip=[alt.Tooltip("window:N", title="Window"), alt.Tooltip("genre:N", title="Genre"),
                 alt.Tooltip("p:Q", title="Probability", format=".1%")])
    labels = alt.Chart(rdf[rdf.label]).mark_text(color="#FFFFFF", fontSize=12, fontWeight=600).encode(
        x=alt.X("mid:Q", scale=xs), y=y,
        text=alt.Text("p:Q", format=".0%"),
        opacity=alt.condition("scale('x', datum.s1) - scale('x', datum.s0) > 38",   # only where it fits
                              alt.value(1), alt.value(0)),
    ).transform_calculate(mid="(datum.s0 + datum.s1) / 2")
    return _style(alt.layer(cells, labels).properties(height=300, width="container"))


def models_html(r) -> str:
    best = r.genre
    bi = GENRES.index(best)
    rows = []
    for k, (m, info) in enumerate(zip(r.member_probs, INFO["members"])):
        own = GENRES[int(m.argmax())]
        other = "" if own == best else f"<em>its top pick: {NAME[own]} {m.max():.0%}</em>"
        rows.append(f'<div class="gc-mrow"><div class="gc-mname">Model {k + 1}'
                    f'<span>{info["train_clips"]} training songs</span></div>'
                    f'<div class="gc-bar" role="img" aria-label="{m[bi]:.0%} {NAME[best]}">'
                    f'<i style="width:{m[bi] * 100:.1f}%"></i></div>'
                    f'<div class="gc-mval">{m[bi]:.0%} {NAME[best]}{other}</div></div>')
    return f'<div class="gc gc-models">{"".join(rows)}</div>'


def result_json(r, source_name: str) -> str:
    return json.dumps({"file": source_name, "genre": r.genre, "confidence": round(r.confidence, 4),
                       "probabilities": {g: round(v, 4) for g, v in r.probs.items()},
                       "windows": [{"start_s": round(a, 2), "end_s": round(b, 2),
                                    "genre": GENRES[int(p.argmax())], "confidence": round(float(p.max()), 4)}
                                   for (a, b), p in zip(r.window_times, r.window_probs)],
                       "models": [{"model": k + 1, "genre": GENRES[int(m.argmax())],
                                   "probabilities": {g: round(float(v), 4) for g, v in zip(GENRES, m)}}
                                  for k, m in enumerate(r.member_probs)]}, indent=2)


# ---------------------------------------------------------------------------------------------- page
res = INFO["results"]
st.html(f"""<header class="gc gc-mast"><div><h1>Music genre classifier</h1>
<p>Give it a song and our own convolutional neural network, trained from scratch five times, listens to it
five seconds at a time and votes on which of ten genres it belongs to.</p></div>
<div class="gc-badge"><b>{res['test_accuracy_ensemble']:.1%}</b> accuracy on 138 unseen test songs<br>
<b>{res['cv_val_macro_f1_mean']:.3f}</b> macro-F1 in 5-fold cross-validation</div></header>""")

tab_classify, tab_how, tab_results = st.tabs([":material/graphic_eq: Classify a song",
                                              ":material/account_tree: How it works",
                                              ":material/leaderboard: Results"])

with tab_classify:
    try:
        predictor = get_predictor()
    except FileNotFoundError as e:
        st.error(f"{e}", icon=":material/error:")
        st.stop()
    except (RuntimeError, MemoryError) as e:                       # incl. torch.OutOfMemoryError
        st.error("The models could not be loaded: not enough free memory. Close other programs, "
                 "then reload this page.\n\nDetails: " + str(e)[:300],
                 icon=":material/memory:")
        st.stop()

    source = st.segmented_control(
        "Choose a song", [":material/upload_file: Upload a file", ":material/library_music: Use a sample",
                          ":material/mic: Record"],
        default=":material/upload_file: Upload a file", label_visibility="collapsed", key="source")
    data, name = None, None
    needs_click = False                         # samples wait for the Predict button
    if source and "Upload" in source:
        up = st.file_uploader("Upload a song: WAV, MP3, FLAC or OGG, up to 100 MB",
                              type=["wav", "mp3", "flac", "ogg"])
        if up is not None:
            data, name = up.getvalue(), up.name
    elif source and "sample" in source:
        popular_list = SAMPLES / "popular.json"
        popular = {}
        if popular_list.exists():
            for s in json.loads(popular_list.read_text(encoding="utf-8")):
                f = SAMPLES / "popular" / s["file"]
                if f.exists():
                    popular[f"pop:{s['file']}"] = (f, f"{s['title']} \u2013 {s['artist']}")
        typical = {f.stem.split(".")[0]: f for f in sorted(SAMPLES.glob("*.wav"))}
        other = {f"hard:{f.name}": f for f in sorted((SAMPLES / "hard").glob("*.wav"))}
        if (SAMPLES / "medley.mp3").exists():
            other = {"medley": SAMPLES / "medley.mp3", **other}

        def other_label(k):
            return "Medley of four genres, 2 min" if k == "medley" else f"{NAME[k[5:].split('.')[0]]} song"

        def clear(*keys):
            for key in keys:
                st.session_state[key] = None

        if popular:
            pick0 = st.pills("Songs you probably know", list(popular), format_func=lambda k: popular[k][1],
                             key="sample_popular", on_change=clear,
                             args=("sample_typical", "sample_other", "predicted_song"),
                             help="Official 30-second previews (from Deezer). These songs are not in GTZAN, "
                                  "so the model has never heard them.")
        else:
            pick0 = None
            st.caption("The well-known songs are not downloaded yet: run `python tools/fetch_popular.py` once.")
        st.caption("The samples below come from the locked test set: none of the models heard them during training.")
        pick = st.pills("Typical songs, one per genre", [g for g in GENRES if g in typical],
                        format_func=lambda g: NAME[g], key="sample_typical",
                        on_change=clear, args=("sample_other", "sample_popular", "predicted_song"))
        pick2 = st.pills("Harder cases", list(other), format_func=other_label, key="sample_other",
                         on_change=clear, args=("sample_typical", "sample_popular", "predicted_song"),
                         help=f"The three single songs are among the {N_WRONG} of {N_TEST} test songs the model gets wrong.")
        f = (popular[pick0][0] if pick0 else typical[pick] if pick else other.get(pick2) if pick2 else None)
        if f is not None:
            data, name = f.read_bytes(), f.name
            needs_click = True
    elif source:
        rec = st.audio_input("Play music near the microphone and record at least 10 seconds. "
                             "Room noise lowers accuracy.")
        if rec is not None:
            data, name = rec.getvalue(), "recording.wav"

    if data is None:
        st.caption("No song yet. Upload one, pick a sample, or record a few seconds. "
                   "The genres it knows: " + ", ".join(NAME[g] for g in GENRES) + ".")
    else:
        try:
            duration = audio_duration(data)
        except AudioError as e:
            st.error(str(e), icon=":material/error:")
            st.stop()
        if source and "Record" not in source:
            st.audio(data)
        start, length = 0.0, None
        if duration > 40:
            secs = st.slider("Part of the song to analyse (seconds)", 0, int(np.ceil(duration)),
                             (0, int(np.ceil(duration))), step=1, key=f"range_{name}_{int(duration)}",
                             help="Shorter parts are faster. A new five-second window starts every 1.5 seconds.")
            start, length = float(secs[0]), float(secs[1] - secs[0])
            if predictor.device == "cpu" and length > 90:
                st.caption("Running on CPU: expect about 2 seconds per 30 seconds of audio.")
        if length is not None and length < MIN_SECONDS:
            st.warning(f"Choose at least {MIN_SECONDS:.0f} seconds.", icon=":material/warning:")
            st.stop()
        ready = True
        token = f"{name}|{start}|{length}"            # a new song or a new part needs a new click
        if needs_click and st.session_state.get("predicted_song") != token:
            ready = st.button("Predict genre", type="primary", icon=":material/graphic_eq:", key="predict_btn")
            if ready:
                st.session_state["predicted_song"] = token
            else:
                st.caption("Have a listen first if you like, then press Predict genre.")
        if ready:
            try:
                r = run_prediction(predictor, data, start, length)
            except AudioError as e:
                st.error(str(e), icon=":material/error:")
                st.stop()

            st.html(verdict_html(r, predictor))

            st.html('<div class="gc"><h3 class="gc-h">Along the song</h3><p class="gc-sub">Top: the spectrogram, '
                    'the picture of the sound the models look at. Bottom: the ensemble\'s genre probabilities for '
                    'each five-second window (a new one every 1.5 seconds). Darker means more likely. Hover a cell for '
                    'the exact value.</p></div>')
            st.altair_chart(spectrogram_chart(r), width="stretch")
            st.altair_chart(roll_chart(r), width="stretch")

            st.html('<div class="gc"><h3 class="gc-h">What each model said</h3><p class="gc-sub">The answer above '
                    'is the average of five copies of the same CNN. Each was trained on a different four fifths of the '
                    f'829 training songs. Bars show how likely each one thinks {esc(NAME[r.genre])} is.</p></div>')
            st.html(models_html(r))
            st.download_button("Download result (JSON)", result_json(r, name),
                               file_name=f"{Path(name).stem}_genre.json", mime="application/json",
                               icon=":material/download:")

with tab_how:
    arch, train = INFO["architecture"], INFO["training"]
    cd = arch["conv_dropout"]
    st.html("""<div class="gc"><h3 class="gc-h" style="margin-top:12px">From sound file to genre</h3>
<p class="gc-sub">The same steps were used to train the models, so the app sees songs exactly the way the
models learned them.</p>
<div class="gc-steps">
<div class="gc-step"><h4>Read the audio</h4><p>Any WAV, MP3, FLAC or OGG file. Stereo is mixed to mono and
the sound is resampled to 22,050 samples per second.</p></div>
<div class="gc-step"><h4>Even out the volume</h4><p>Every song is scaled to the same loudness (-20 dB RMS), so a
quiet recording is not mistaken for classical music.</p></div>
<div class="gc-step"><h4>Turn sound into a picture</h4><p>A log-mel spectrogram: 128 pitch bands, about 43 slices
per second. This is the image in the Classify tab.</p></div>
<div class="gc-step"><h4>Cut five-second windows</h4><p>The spectrogram is cut into windows of 215 slices
(5.0 seconds), a new one every 1.5 seconds. A 30-second clip gives 17 windows.</p></div>
<div class="gc-step"><h4>Five CNNs listen</h4><p>Each window goes through five copies of our network, each trained
on a different cross-validation fold. Each gives a probability for every genre.</p></div>
<div class="gc-step"><h4>Average the votes</h4><p>Each model's window scores are averaged, then the five models
are averaged. The highest average is the answer.</p></div>
</div></div>""")

    st.html(f"""<div class="gc"><h3 class="gc-h">Our network</h3>
<p class="gc-sub">A convolutional neural network we designed and trained from scratch: no pretrained weights.
It reads the spectrogram window like a one-channel image, {arch['trainable_params']:,} trainable parameters in
total (about 2.3 MB per model).</p>
<div class="gc-arch" role="table" aria-label="Network layers">
<div class="gc-arow gc-ahead" role="row"><span role="columnheader">Layer</span><span role="columnheader">What it does</span>
<span role="columnheader">Output</span></div>
<div class="gc-arow" role="row"><span>Input</span><span>Log-mel window, each pitch band standardised with the mean
and spread of the training songs</span><span>1 x 128 x 215</span></div>
<div class="gc-arow" role="row"><span>Block 1</span><span>Two 3x3 convolutions (32 filters), each with BatchNorm
and ReLU, 2x2 max-pool, dropout {cd[0]:g}</span><span>32 x 64 x 107</span></div>
<div class="gc-arow" role="row"><span>Block 2</span><span>Same, 64 filters, dropout {cd[1]:g}</span>
<span>64 x 32 x 53</span></div>
<div class="gc-arow" role="row"><span>Block 3</span><span>Same, 128 filters, dropout {cd[2]:g}</span>
<span>128 x 16 x 26</span></div>
<div class="gc-arow" role="row"><span>Block 4</span><span>One 3x3 convolution (256 filters), BatchNorm, ReLU,
2x2 max-pool, dropout {cd[3]:g}</span><span>256 x 8 x 13</span></div>
<div class="gc-arow" role="row"><span>Pooling</span><span>Average and maximum over pitch and time, side by side:
the typical sound and its strongest moments</span><span>512</span></div>
<div class="gc-arow" role="row"><span>Output</span><span>Dropout {arch['head_dropout']:.2f}, then a linear layer and
softmax</span><span>10 genres</span></div>
</div></div>""")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.html(f"""<div class="gc gc-prose"><h3 class="gc-h">How it was trained</h3>
<ul>
<li>Data: GTZAN's original .wav files only, cleaned to 967 songs (30 duplicates, 2 label conflicts and
1 corrupt file removed). 829 for training and validation, 138 locked away for the final test.</li>
<li>Every epoch the network sees {train['crops_per_clip']} random five-second crops of each training song, so it
learns from all parts of a song, not one fixed excerpt.</li>
<li>Against overfitting: random volume changes (up to {train['augmentation']['gain_db']} dB), SpecAugment (hiding a
random pitch band and time slice), dropout in every block, weight decay, label smoothing, and early stopping
when validation macro-F1 stops improving for {train['patience']} epochs.</li>
<li>AdamW with a one-cycle learning-rate schedule, batches of {train['batch']} crops.</li>
<li>Learning rate, weight decay, dropout, crop length and augmentation were chosen with Optuna, then confirmed
with 5-fold cross-validation. The five fold models are the five members of this ensemble.</li>
<li>For comparison we also ran pretrained networks (AST, PANNs, EfficientAT, MERT) and an MLP on hand-crafted
features with the same splits. They are in the Results tab; the app uses our own CNN.</li>
</ul></div>""")
    with c2:
        st.html("""<div class="gc gc-prose"><h3 class="gc-h">What it cannot do</h3>
<ul>
<li>It only knows ten genres. A song from any other genre, such as K-pop, EDM or dangdut, is still
forced into the closest of the ten. A low confidence or split vote is the hint.</li>
<li>GTZAN was collected around 2000 to 2001 from CDs and radio, so recent production styles are less
familiar to it.</li>
<li>It learned from 829 songs only. Large pretrained networks, which first heard millions of clips, score a
little higher in cross-validation, though on the small test set the difference is within the margin of error.</li>
<li>It learned from 30-second excerpts. Long songs are judged window by window, and the timeline shows where
the style changes.</li>
<li>With 138 test songs, one song is about 0.7% of the score. The test result has a 95% confidence interval
of roughly plus or minus 5%.</li>
<li>Microphone recordings add room noise and lose bass, which makes predictions less certain.</li>
</ul></div>""")

with tab_results:
    fin = next(m for m in REPORT["models"] if m["final"])
    st.html(f"""<div class="gc"><h3 class="gc-h" style="margin-top:12px">The final model</h3>
<p class="gc-sub">Our own CNN, an ensemble of its five cross-validation fold models. Its settings were chosen
by cross-validation score only. The 138 test songs were used once, at the end, to report these numbers.</p>
<div class="gc-figs">
<div class="gc-fig"><b>{res['cv_val_macro_f1_mean']:.3f}</b><span>Macro-F1 in 5-fold cross-validation
(plus or minus {res['cv_val_macro_f1_std']:.3f})</span></div>
<div class="gc-fig"><b>{res['test_macro_f1_ensemble']:.3f}</b><span>Macro-F1 on the locked test set,
95% interval {res['test_macro_f1_ensemble_ci95'][0]:.3f} to {res['test_macro_f1_ensemble_ci95'][1]:.3f}</span></div>
<div class="gc-fig"><b>{res['test_accuracy_ensemble']:.1%}</b><span>Test accuracy:
{round(res['test_accuracy_ensemble'] * INFO['data']['test_clips'])} of {INFO['data']['test_clips']} songs
correct</span></div>
<div class="gc-fig"><b>{fin['test_f1_single']:.3f}</b><span>Average test macro-F1 of one model alone. The
ensemble of five adds about {round((fin['test_f1_ensemble'] - fin['test_f1_single']) * 100)} points.</span></div>
</div></div>""")

    st.html(f"""<div class="gc"><h3 class="gc-h">Our CNN against the other models we tried</h3>
<p class="gc-sub">The app uses our own CNN (highlighted). The rest are a comparison only: earlier versions of our
CNN, an MLP on hand-crafted features, and large networks pretrained on other audio (AST, PANNs, EfficientAT,
MERT), all trained and tested on the same splits. Sorted by cross-validation score. Lines show the 95%
confidence interval of the test score; they overlap for most models, so the small test set cannot
separate them.</p>
<div class="gc-legend"><span><i style="background:{INK}"></i>Cross-validation macro-F1 (mean of 5 folds)</span>
<span><i style="background:#fff;border:2px solid {ACCENT}"></i>Test macro-F1, 5-model ensemble</span></div></div>""")
    mdf = pd.DataFrame(REPORT["models"]).sort_values("cv_f1", ascending=False)
    mdf["label"] = mdf.apply(lambda m: f"{m['group']}  {m['name']}" + ("  (final)" if m["final"] else ""), axis=1)
    mdf["ci_lo"], mdf["ci_hi"] = mdf.test_f1_ci.str[0], mdf.test_f1_ci.str[1]
    order = mdf.label.tolist()
    final_label = mdf[mdf.final].label.iloc[0]
    yax = alt.Y("label:N", sort=order, title=None,
                axis=alt.Axis(labelLimit=330, labelColor=INK, labelFontSize=13, ticks=False, domain=False,
                              labelFontWeight=alt.ExprRef(f"datum.value == '{final_label}' ? 750 : 400")))
    xs = alt.Scale(domain=[0.7, 1.0], nice=False)
    tips = [alt.Tooltip("name:N", title="Model"), alt.Tooltip("kind:N", title="Type"),
            alt.Tooltip("cv_f1:Q", title="CV macro-F1", format=".3f"),
            alt.Tooltip("cv_f1_std:Q", title="CV std", format=".3f"),
            alt.Tooltip("test_f1_ensemble:Q", title="Test macro-F1 (ensemble)", format=".3f"),
            alt.Tooltip("ci_lo:Q", title="95% CI low", format=".3f"),
            alt.Tooltip("ci_hi:Q", title="95% CI high", format=".3f"),
            alt.Tooltip("trainable_params:Q", title="Trained parameters", format=",")]
    base = alt.Chart(mdf)
    band = base.mark_rect(color="#E7E9FC").encode(y=yax).transform_filter("datum.final")
    ci = base.mark_rule(color="#AEB6F3", strokeWidth=2).encode(
        x=alt.X("ci_lo:Q", scale=xs, title="Macro-F1", axis=alt.Axis(format=".2f", gridColor="#ECEEF2",
                                                                      labelColor=INK2, titleColor=INK2,
                                                                      domain=False, tickColor=RULE)),
        x2="ci_hi:Q", y=yax, tooltip=tips)
    test = base.mark_point(shape="circle", size=110, filled=True, color="#FFFFFF", stroke=ACCENT,
                           strokeWidth=2.5).encode(x=alt.X("test_f1_ensemble:Q", scale=xs), y=yax, tooltip=tips)
    cvp = base.mark_point(shape="circle", size=110, filled=True, color=INK, stroke="#FFFFFF",
                          strokeWidth=1.5).encode(x=alt.X("cv_f1:Q", scale=xs), y=yax, tooltip=tips)
    comp = (alt.layer(band, ci, test, cvp).properties(height=34 * len(mdf), width="container")
            .configure(font=FONT).configure_view(stroke=None)
            .configure_axis(labelFont=FONT, titleFont=FONT))
    st.altair_chart(comp, width="stretch")

    c1, c2 = st.columns(2, gap="large")
    names = [NAME[g] for g in GENRES]
    with c1:
        pdf = pd.DataFrame({"genre": names, "f1": [REPORT["final_per_class_test_f1"][g] for g in GENRES]})
        low = pdf.nsmallest(3, "f1").genre.tolist()
        st.html(f'<div class="gc"><h3 class="gc-h">Test F1 per genre</h3><p class="gc-sub">Final model, '
                f'{N_TEST} test songs. {low[0]}, {low[1].lower()} and {low[2].lower()} are the hardest.</p></div>')
        bars = alt.Chart(pdf).mark_bar(color=ACCENT, cornerRadiusEnd=4, height=18).encode(
            x=alt.X("f1:Q", scale=alt.Scale(domain=[0, 1]), title="F1",
                    axis=alt.Axis(format=".1f", gridColor="#ECEEF2", labelColor=INK2, titleColor=INK2,
                                  domain=False, tickColor=RULE)),
            y=alt.Y("genre:N", sort=names, title=None, axis=alt.Axis(labelColor=INK, labelFontSize=13, ticks=False,
                                                                       domain=False)),
            tooltip=[alt.Tooltip("genre:N", title="Genre"), alt.Tooltip("f1:Q", title="F1", format=".2f")])
        txt = alt.Chart(pdf).mark_text(align="left", dx=6, color=INK, fontSize=12).encode(
            x="f1:Q", y=alt.Y("genre:N", sort=names), text=alt.Text("f1:Q", format=".2f"))
        st.altair_chart(alt.layer(bars, txt).properties(height=360, width="container").configure(font=FONT)
                        .configure_view(stroke=None), width="stretch")
    with c2:
        st.html('<div class="gc"><h3 class="gc-h">Where it gets confused</h3><p class="gc-sub">Rows: true genre. '
                'Columns: predicted genre. The diagonal is correct.</p></div>')
        cm = _CM
        cdf = pd.DataFrame([{"true": names[i], "pred": names[j], "n": int(cm[i, j])}
                            for i in range(10) for j in range(10)])
        heat = alt.Chart(cdf).mark_rect(stroke="#FFFFFF", strokeWidth=2, cornerRadius=3).encode(
            x=alt.X("pred:N", sort=names, title="Predicted", axis=alt.Axis(labelAngle=-45, labelColor=INK2,
                                                                          titleColor=INK2, ticks=False,
                                                                          domain=False, labelOverlap=False)),
            y=alt.Y("true:N", sort=names, title="True", axis=alt.Axis(labelColor=INK, titleColor=INK2, ticks=False,
                                                                     domain=False)),
            color=alt.Color("n:Q", scale=alt.Scale(domain=[0, 15], range=["#F1F2F6", "#AEB6F3", ACCENT,
                                                                           ACCENT_DEEP]), legend=None),
            tooltip=[alt.Tooltip("true:N", title="True"), alt.Tooltip("pred:N", title="Predicted"),
                     alt.Tooltip("n:Q", title="Songs")])
        num = alt.Chart(cdf[cdf.n > 0]).mark_text(fontSize=12, fontWeight=600).encode(
            x=alt.X("pred:N", sort=names), y=alt.Y("true:N", sort=names), text="n:Q",
            color=alt.condition("datum.n >= 8", alt.value("#FFFFFF"), alt.value(INK)))
        st.altair_chart(alt.layer(heat, num).properties(height=360, width="container").configure(font=FONT)
                        .configure_view(stroke=None), width="stretch")

    st.html('<div class="gc"><h3 class="gc-h">Full numbers</h3></div>')
    table = mdf[["group", "name", "kind", "trainable_params", "cv_f1", "cv_f1_std", "cv_gap", "test_f1_single",
                 "test_f1_ensemble", "ci_lo", "ci_hi", "minutes_per_fold"]]
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "group": "Group", "name": "Model", "kind": "Type",
        "trainable_params": st.column_config.NumberColumn("Trained parameters", format="localized"),
        "cv_f1": st.column_config.NumberColumn("CV macro-F1", format="%.3f"),
        "cv_f1_std": st.column_config.NumberColumn("CV std", format="%.3f"),
        "cv_gap": st.column_config.NumberColumn("Train-val gap", format="%.3f",
                                                help="Train F1 minus validation F1: bigger means more overfitting"),
        "test_f1_single": st.column_config.NumberColumn("Test F1, one model", format="%.3f"),
        "test_f1_ensemble": st.column_config.NumberColumn("Test F1, ensemble", format="%.3f"),
        "ci_lo": st.column_config.NumberColumn("95% CI low", format="%.3f"),
        "ci_hi": st.column_config.NumberColumn("95% CI high", format="%.3f"),
        "minutes_per_fold": st.column_config.NumberColumn("Minutes per fold", format="%.1f")})

st.html('<footer class="gc gc-foot">COMP6826001 Deep Learning final project, BINUS University. '
        'Dataset: GTZAN (Tzanetakis and Cook, 2002). Model: our own CNN, trained from scratch. Comparison '
        'models: AST (Gong et al., 2021), PANNs (Kong et al., 2020), EfficientAT (Schmid et al., 2023), '
        'MERT (Li et al., 2024).</footer>')
