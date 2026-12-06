"""Font + text-size pass for the slide figures (peer feedback #4 and #9).

Import this BEFORE running any plotting script. It changes only text:
  * every piece of text uses Century Gothic (MUN's font), with a fallback for glyphs it lacks (e.g. ⟨ ⟩ ₀);
  * on the slide, every axis label, axes title and figure title shows at LABEL bp and every tick label,
    legend entry and in-plot note at SMALL bp, the same in every figure.
Nothing else in the plots is changed.

How the sizes are made equal across figures: each figure has a slot on the slide (width x height in bp, from
slides.tex). The figure is saved with a tight bounding box, scaled to fit its slot, and the font sizes are set so
that after that scaling they come out at exactly LABEL / SMALL bp. Because the tight box depends on the font
sizes, this is repeated until it settles.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib import font_manager

for f in ("GOTHIC.TTF", "GOTHICB.TTF", "GOTHICI.TTF", "GOTHICBI.TTF"):
    for d in (os.path.expanduser("~/.fonts"), "C:/Windows/Fonts"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            font_manager.fontManager.addfont(p)
            break

FAMILY = ["Century Gothic", "DejaVu Sans"]          # DejaVu only for glyphs Century Gothic lacks
LABEL, SMALL = 24, 20                               # bp on the slide
def reset():
    """matplotlib defaults plus the slide font. Called before each plotting script, so no script inherits
    another script's settings (each one looks as it does when run on its own)."""
    plt.rcdefaults()
    plt.rcParams.update({"font.family": FAMILY, "mathtext.fontset": "custom",
                         "mathtext.rm": "Century Gothic", "mathtext.it": "Century Gothic:italic",
                         "mathtext.bf": "Century Gothic:bold", "mathtext.fallback": "stixsans"})


reset()

# slot (width, height) in bp of each figure on the slide, from the \Img lines in slides.tex
SLOTS = {"slide2_vanishing": (840, 560), "slide5_tasks": (840, 560), "slide_e1": (956, 640),
         "slide_e2": (941, 640), "slide_s2d": (980, 600), "slide_e4b": (900, 640), "slide_e4": (980, 637),
         "slide_e4b_adam": (941, 640), "slide_ansatz_screen": (980, 637), "thm41_check": (1000, 707),
         "e4b_noise_FakeNairobiV2_7q": (1700, 780), "slide_s3c": (1700, 780), "slide_e4b_7q": (1300, 740)}
# appendix figures that fill the whole slide: wider canvas, and the figure title moves to the slide caption
FIGSIZE = {}
# gap between a panel title and its plot, in points (main-deck figures)
TITLE_PAD = 20
# extra room between panels (tight_layout pads, in units of the font size)
PAD = {"e4b_noise_FakeNairobiV2_7q": dict(h_pad=3.0, w_pad=4.0), "slide_s3c": dict(h_pad=3.0, w_pad=4.0), "slide_e4b_7q": dict(h_pad=2.0, w_pad=2.5)}
NO_SUPTITLE = {"slide_s3c", "e4b_noise_FakeNairobiV2_7q"}
# figures kept exactly as drawn (layout and relative text sizes); only the font family changes and the
# figure title moves to the slide caption. They are scaled up on the slide as a whole.
KEEP_AS_DRAWN = {"e4b_noise_FakeNairobiV2_7q", "slide_s3c"}
# panel titles shortened to their letter, "(a) training loss ..." -> "(a)"; the full text goes in the slide caption
PANEL_LETTERS = {"e4b_noise_FakeNairobiV2_7q", "slide_s3c"}
# one shared legend: take the entries of the panel with the most of them, show it in panel 0 only
ONE_LEGEND = {"e4b_noise_FakeNairobiV2_7q", "slide_s3c"}
# y-axis labels per panel (in axes order)
YLABELS = {"e4b_noise_FakeNairobiV2_7q": ["Training loss", "Final training loss",
                                          "Noiseless energy", r"$\|\nabla f\|^2$ at start"],
           "slide_s3c": ["Test MSE"] * 4}
OUT = os.environ.get("SLIDE_FIG_OUT", ".")
# REPORT mode (Dec 6, run_report_figs.py): the figure title (suptitle) and the title of a single-panel figure are
# left out, because the report puts that text in the LaTeX caption. Panel titles of multi-panel figures stay.
# A legend placed outside the plot (a figure legend) goes to the bottom. Off by default: slides are unchanged.
REPORT = os.environ.get("REPORT_NO_TITLES") == "1"
# figures whose script laid them out with tight_layout(rect=...)
RECT = {"slide_e4b_7q": (0, 0, 1, 0.93)}
_orig_savefig = Figure.savefig
_done = set()


def _wrap_text(txt, n):
    """textwrap that never breaks inside $...$ maths."""
    import re, textwrap
    parts = re.split(r"(\$[^$]*\$)", txt)
    prot = "".join(p.replace(" ", "\x00") if p.startswith("$") else p for p in parts)
    return "\n".join(textwrap.wrap(prot, n, break_long_words=False)).replace("\x00", " ")


def _wrap(fig, scale):
    """Wrap a title or axis label only if it would not fit its axes (or the figure) at the slide size."""
    W = fig.get_figwidth() * 72 * scale                       # figure width on the slide, bp
    H = fig.get_figheight() * 72 * scale
    items = [(fig._suptitle, W, LABEL)] if fig._suptitle is not None else []
    for ax in fig.axes:
        p = ax.get_position()
        items += [(ax.title, p.width * W, LABEL), (ax.xaxis.label, p.width * W, LABEL),
                  (ax.yaxis.label, p.height * H, LABEL)]
    for t, width, size in items:
        if not hasattr(t, "_orig_text"):
            t._orig_text = t.get_text()
        txt = t._orig_text
        lines = txt.split("\n")
        n = max(10, int(width / (0.58 * size)))
        if txt and max(len(l) for l in lines) > n:
            t.set_text(_wrap_text(txt.replace("\n", " "), n))
        else:
            t.set_text(txt)


def _relayout(fig, name):
    """tight_layout that leaves room for the figure title and a figure legend above the panels."""
    if any(not hasattr(ax, "get_subplotspec") or ax.get_subplotspec() is None for ax in fig.axes):
        return                                                # hand-placed axes (task sketch): keep as is
    fig.tight_layout(rect=RECT.get(name, (0, 0, 1, 1)), **PAD.get(name, {}))
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    top = 1.0
    st = fig._suptitle
    if st is not None and st.get_text():
        st.set_y(0.995); st.set_va("top")
        y0 = st.get_window_extent(r).transformed(inv).y0
        top = min(top, y0 - 0.012)
    for lg in fig.legends:
        bb = lg.get_window_extent(r).transformed(inv)
        if (bb.y0 + bb.y1) / 2 > 0.7:
            lg.set_bbox_to_anchor((0.5, top), transform=fig.transFigure)
            lg._loc = 9                                       # upper center, just under the title
            top = min(top, lg.get_window_extent(r).transformed(inv).y0 - 0.01)
    bottom = 0.0
    for lg in fig.legends:                                    # figure legend below the panels
        bb = lg.get_window_extent(r).transformed(inv)
        if (bb.y0 + bb.y1) / 2 < 0.3:
            lg.set_bbox_to_anchor((0.5, 0.005), transform=fig.transFigure)
            lg._loc = 8                                       # lower center
            bottom = max(bottom, lg.get_window_extent(r).transformed(inv).y1 + 0.02)
    if bottom > 0:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig.tight_layout(rect=(0, bottom, 1, top), **PAD.get(name, {}))
        low = min(ax.get_tightbbox(r).transformed(inv).y0 for ax in fig.axes)
        if low < bottom:
            fig.subplots_adjust(bottom=fig.subplotpars.bottom + (bottom - low) + 0.005)
    if top < 1.0 and bottom == 0:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig.tight_layout(rect=(0, 0, 1, top), **PAD.get(name, {}))
        # if tight_layout could not make room, push the panels down until their titles clear the top block
        high = max(ax.get_tightbbox(r).transformed(inv).y1 for ax in fig.axes)
        if high > top:
            fig.subplots_adjust(top=fig.subplotpars.top - (high - top) - 0.005)


def _box(fig):
    """Draw the full box (all four axis lines) around every plot panel."""
    for ax in fig.axes:
        if ax.axison:
            for sp in ax.spines.values():
                sp.set_visible(True)


def _texts(fig):
    """(text artist, role) for every text in the figure."""
    out = []
    if fig._suptitle is not None:
        out.append((fig._suptitle, "label"))
    for t in fig.texts:
        if t is not fig._suptitle:
            out.append((t, "small"))
    for lg in fig.legends:
        out += [(t, "small") for t in lg.get_texts()]
    for ax in fig.axes:
        out += [(ax.xaxis.label, "label"), (ax.yaxis.label, "label")]
        out += [(t, "label") for t in (ax.title, ax._left_title, ax._right_title)]
        out += [(t, "small") for t in ax.get_xticklabels(which="both") + ax.get_yticklabels(which="both")]
        out += [(t, "small") for t in ax.texts]
        if ax.get_legend() is not None:
            out += [(t, "small") for t in ax.get_legend().get_texts()]
            if ax.get_legend().get_title().get_text():
                out.append((ax.get_legend().get_title(), "small"))
    return out


def _apply(fig, scale):
    for t, role in _texts(fig):
        t.set_fontfamily(FAMILY)
        t.set_fontsize((LABEL if role == "label" else SMALL) / scale)
    for ax in fig.axes:                                   # keep future tick labels in step too
        ax.tick_params(labelsize=SMALL / scale, which="both")


def _tight_size(fig, path):
    _orig_savefig(fig, path, bbox_inches="tight", pad_inches=0.05)
    import subprocess
    out = subprocess.run(["pdfinfo", path], capture_output=True, text=True).stdout
    w, h = [float(v) for v in out.split("Page size:")[1].split("pts")[0].split("x")]
    return w, h


def savefig(self, fname, *args, **kw):
    name = os.path.splitext(os.path.basename(str(fname)))[0]
    if name not in SLOTS or name in _done:
        return None                                       # only the slide figures, once each
    sw, sh = SLOTS[name]
    path = os.path.join(OUT, name + ".pdf")
    if REPORT:
        if self._suptitle is not None:                    # figure title -> LaTeX caption
            self._suptitle.remove()
            self._suptitle = None
        if len(self.axes) == 1:                           # single panel: its title is the figure title
            self.axes[0].set_title("")
        for lg in self.legends:                           # outside legend -> bottom centre
            lg._loc = 8
            lg.set_bbox_to_anchor((0.5, 0.0), transform=self.transFigure)
    _box(self)
    if name not in KEEP_AS_DRAWN:                         # more room between a plot and its title
        for ax in self.axes:
            if ax.get_title():
                ax._set_title_offset_trans(TITLE_PAD)
    if name in FIGSIZE:
        self.set_size_inches(*FIGSIZE[name])
    if name in NO_SUPTITLE and self._suptitle is not None:
        self._suptitle.remove()
        self._suptitle = None
    if name in PANEL_LETTERS:
        for ax in self.axes:
            t = ax.get_title()
            if t.startswith("(") and ")" in t:
                ax.set_title(t[:t.index(")") + 1], loc="left", fontsize=ax.title.get_fontsize(), fontweight="bold")
                ax.set_title("")
    if name in YLABELS:
        for ax, lab in zip(self.axes, YLABELS[name]):
            fs = ax.xaxis.label.get_fontsize()
            ax.set_ylabel(lab, fontsize=fs)
    if name in ONE_LEGEND:
        best = max(self.axes, key=lambda a: len(a.get_legend_handles_labels()[0]))
        h, l = best.get_legend_handles_labels()
        order = [i for i, t in enumerate(l) if not t.startswith("$E_0$")] + [i for i, t in enumerate(l) if t.startswith("$E_0$")]
        h, l = [h[i] for i in order], [l[i] for i in order]
        fs = None
        for ax in self.axes:
            if ax.get_legend() is not None:
                fs = fs or ax.get_legend().get_texts()[0].get_fontsize()
                ax.get_legend().remove()
        self.axes[0].legend(h, l, fontsize=fs)
    if name in KEEP_AS_DRAWN:
        for t, _role in _texts(self):
            t.set_fontfamily(FAMILY)
        self.tight_layout(**PAD.get(name, {}))
        w, h = _tight_size(self, path)
        _done.add(name)
        print(f"{name}: kept as drawn, {w:.0f}x{h:.0f} pt, shown at x{min(sw / w, sh / h):.3f}")
        return None
    scale = 1.0
    for _ in range(6):
        _apply(self, scale)
        _wrap(self, scale)
        eng = self.get_layout_engine()
        if eng is None or type(eng).__name__ in ("PlaceHolderLayoutEngine", "TightLayoutEngine"):
            _relayout(self, name)
        w, h = _tight_size(self, path)
        new = min(sw / w, sh / h)
        if abs(new - scale) / scale < 0.01:
            break
        scale = new
    _done.add(name)
    print(f"{name}: {w:.0f}x{h:.0f} pt, shown at x{new:.3f} -> labels {LABEL} bp, ticks/legend {SMALL} bp")
    return None


Figure.savefig = savefig
plt.savefig = lambda *a, **k: plt.gcf().savefig(*a, **k)
