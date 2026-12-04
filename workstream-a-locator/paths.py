"""Where data lives.

examples/   bundled AI-generated camera + satellite pairs (moose, elephant) and their
            calibrations - enough to run the web app examples and experiments/pair_eval.py.
MOOSE_DATA  optional local folder with the extra test photos that are NOT in the repo
            (tabletop rig photos, Gothenburg window view, Gemini road images).
            Default: ~/AI-Work/AI-Fix
            Layout: PICS for AI/ (tabletop rig, Gothenburg), Synthetic-Pics/ (Gemini roads)
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(ROOT, "examples")
DATA = os.environ.get("MOOSE_DATA", os.path.expanduser("~/AI-Work/AI-Fix"))
