"""Rebuild the REPORT versions of the slide figures, without titles: python run_report_figs.py

Same scripts and same look as run_slide_figs.py (Century Gothic, matched text sizes, full box), with one switch
(REPORT_NO_TITLES=1, read by slide_fig_style.py and plot_s3c.py):
  - no figure title, and no title on single-panel figures: that text goes in the LaTeX \\caption instead;
  - a legend outside the plot sits at the bottom.
Panel titles of multi-panel figures, in-plot notes, data, colours and sizes are unchanged.
Writes to report/figures/ only, so the slide figures (slides_beamer/figures, figures/slides) are not touched:
  slide_e1, slide_e2, slide_e4b, slide_e4b_adam, slide_e4, slide_ansatz_screen (.pdf)
  s3c_noisy_classifier (.pdf, .png)
"""
import os, sys, runpy, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["REPORT_NO_TITLES"] = "1"
os.environ["SLIDE_FIG_OUT"] = os.path.join(HERE, "report", "figures")
os.makedirs(os.environ["SLIDE_FIG_OUT"], exist_ok=True)
os.environ["R"] = os.path.join(HERE, "results")

# plot_s3c.py is not a slide-style figure: run it on its own, before the style patch is loaded
print("== plot_s3c.py")
subprocess.run([sys.executable, os.path.join(HERE, "code", "plot_s3c.py")], check=True, cwd=HERE)

sys.path.insert(0, os.path.join(HERE, "code"))
import slide_fig_style  # noqa: E402,F401  (patches matplotlib before the scripts run)
import matplotlib.pyplot as plt  # noqa: E402
os.chdir(HERE)
for script in ("plot_slides.py", "plot_ansatz_slide.py"):
    print("==", script)
    slide_fig_style.reset()
    saved = sys.argv; sys.argv = [script]
    runpy.run_path(os.path.join(HERE, "code", script), run_name="__main__")
    sys.argv = saved
    plt.close("all")
print("done: report/figures/")
