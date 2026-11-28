"""Rebuild every slide figure with Century Gothic and matched text sizes: python run_slide_figs.py <out dir>"""
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["SLIDE_FIG_OUT"] = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "figures/slides_cg")
os.makedirs(os.environ["SLIDE_FIG_OUT"], exist_ok=True)
os.environ["R"] = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(HERE, "code"))
import slide_fig_style  # noqa: F401  (patches matplotlib before the scripts run)
import matplotlib.pyplot as plt
os.chdir(HERE)
for script in ("slide_figs_intro.py", "slide_fig_tasks.py", "plot_slides.py", "plot_s2d_slide.py",
               "plot_ansatz_slide.py", "thm41_fig.py", "plot_s3c_slide.py", "plot_e4b.py"):
    print("==", script)
    slide_fig_style.reset()
    saved = sys.argv; sys.argv = [script]
    runpy.run_path(os.path.join(HERE, "code", script), run_name="__main__")
    sys.argv = saved
    plt.close("all")
