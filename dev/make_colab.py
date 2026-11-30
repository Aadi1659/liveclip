#!/usr/bin/env python3
"""Builds liveclip_colab.ipynb (the phone version). Edit this file, then run: python3 dev/make_colab.py

Phone-first layout: three short steps, the form cell right under them, everything else at the bottom.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "liveclip_colab.ipynb")

INTRO = """# 📱 liveclip: GTA clips from your phone

**1.** Paste a **Twitch** link in the box below (Twitch app → Share → Copy link).

**2.** Tap the **▶ button** at the top left of the box. If Colab says *"This notebook was not authored by Google"*, tap **Run anyway**.

**3.** Keep this tab open and don't lock your phone. Your clips appear under the box."""

FORM = r'''#@title ◀ Paste your link, then tap ▶ (top left of this box)
link = ""  #@param {type:"string"}
clips = 3  #@param {type:"slider", min:1, max:15, step:1}
facecam = "find it for me"  #@param ["find it for me", "top left", "top right", "bottom left", "bottom right", "no facecam"]
save_to_google_drive = "only on iPhone"  #@param ["only on iPhone", "always", "never"]

import os, re, signal, subprocess, sys, base64, shutil
from IPython.display import display, HTML

url = link.strip()
if not re.search(r"(youtube\.com|youtu\.be|twitch\.tv)/", url):
    raise SystemExit("Paste a Twitch (or YouTube) link in the link box first, then tap ▶ again.")


def banner(title, text, color="#d97757"):
    return HTML(f'<div style="border:2px solid {color};border-radius:14px;padding:14px 16px;margin:8px 0 12px;'
                f'font:15px/1.4 -apple-system,Segoe UI,Roboto,sans-serif">'
                f'<div style="font-weight:700;font-size:17px;margin-bottom:4px">{title}</div>{text}</div>')


status = display(banner("⏳ Working…", "Keep this tab open and don't lock your phone. Your clips appear below."), display_id=True)


def set_status(title, text, color="#d97757"):
    status.update(banner(title, text, color))


# iPhone/iPad browsers can't save a video from this page, so clips go to Google Drive there
on_iphone = False
try:
    from google.colab import output
    ua = output.eval_js("navigator.userAgent + ' touch=' + navigator.maxTouchPoints")
    on_iphone = bool(re.search(r"iPhone|iPad|iPod", ua) or ("Macintosh" in ua and not ua.endswith("touch=0")))
except Exception:
    pass
use_drive = save_to_google_drive == "always" or (save_to_google_drive == "only on iPhone" and on_iphone)

# 1) setup (first run only, about a minute)
if not os.path.exists("/content/liveclip/liveclip.py"):
    set_status("⏳ Setting up (first time only, about a minute)…", "Keep this tab open and don't lock your phone.")
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/Aadi1659/liveclip.git", "/content/liveclip"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "streamlink>=7.0", "faster-whisper>=1.0", "pillow>=10.0",
                    "yt-dlp", "opencv-python-headless<5"], check=True)
else:
    subprocess.run(["git", "-C", "/content/liveclip", "pull", "-q"])  # pick up fixes on a reused runtime

# ask for Drive access now, not after the wait
drive_dir = None
if use_drive:
    from google.colab import drive
    set_status("📁 Connect Google Drive", "Your clips will be saved to your Google Drive. Tap <b>Connect</b> and pick your Google account.")
    drive.mount("/content/drive")
    drive_dir = "/content/drive/MyDrive/liveclip"; os.makedirs(drive_dir, exist_ok=True)

face = {"find it for me": "auto", "no facecam": "none"}.get(facecam, facecam.replace(" ", "-"))
out_dir = "/content/clips"
# good defaults for everyone: 30 s clips, a live stream is watched for up to an hour, Hinglish captions
cmd = [sys.executable, "-u", "/content/liveclip/liveclip.py", url, "--mode", "auto", "--face", face, "--out", out_dir,
       "--pre", "24", "--post", "6", "--spike", "1.7", "--duration", "3600", "--max-clips", str(clips),
       "--captions", "hinglish", "--model", "auto", "--device", "auto"]
made = []


def show(path):
    """Show the clip with a player and a download button (or the Drive note on iPhone)."""
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    name = os.path.basename(path)
    html = (f'<p style="font:600 15px sans-serif;margin:16px 0 6px">🎬 Clip {len(made)}</p>'
            f'<video controls playsinline style="width:100%;max-width:360px;border-radius:12px" '
            f'src="data:video/mp4;base64,{b64}"></video><br>')
    if drive_dir:
        shutil.copy(path, drive_dir)
        html += ('<p style="font:15px sans-serif;margin:6px 0 0">✅ <b>Saved in Google Drive</b> → My Drive → liveclip. '
                 'To get it in your Photos: Google Drive app → ⋯ → <b>Send a copy</b> → <b>Save Video</b>.</p>')
    if not on_iphone:
        html += (f'<a download="{name}" href="data:video/mp4;base64,{b64}" '
                 f'style="display:inline-block;margin-top:8px;padding:12px 18px;border-radius:12px;'
                 f'background:#d97757;color:#fff;font:600 16px sans-serif;text-decoration:none">⬇ Download clip {len(made)}</a>')
    display(HTML(html))


env = dict(os.environ, HF_HUB_VERBOSITY="error", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONWARNINGS="ignore")
# own session: Colab's stop button only reaches this cell, which then asks liveclip to finish its open clips
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, start_new_session=True)
stopping, last = False, []
while True:
    try:
        line = p.stdout.readline()
        if not line:
            if p.poll() is not None: break
            continue
        line = line.rstrip()
        if "unauthenticated requests" in line or "[ctranslate2]" in line: continue
        last = (last + [line])[-15:]   # no raw log on screen (long lines run off a phone); shown at the end under "Details"
        msg = re.sub(r"^\d\d:\d\d:\d\d\s+", "", line)
        m = re.search(r"saved (\S+\.mp4)$", line)
        if m and os.path.exists(m.group(1)):
            made.append(m.group(1)); show(m.group(1))
            set_status(f"⏳ {len(made)} of {clips} clip(s) ready…", "Keep this tab open and don't lock your phone. More clips appear below.")
        elif not made and msg and not msg.startswith("Only clip"):
            set_status("⏳ Working…", f"{msg[:140]}<br>Keep this tab open and don't lock your phone.")
    except KeyboardInterrupt:
        if not stopping:
            stopping = True; set_status("⏹ Stopping…", "Finishing the clips that are being made.")
            p.send_signal(signal.SIGINT)
        else:
            p.kill(); break

if made:
    where = "They're also in your Google Drive → My Drive → liveclip." if drive_dir else "Tap Download under each clip."
    set_status(f"✅ Done: {len(made)} clip(s)", f"{where} Lost this page? Run <b>Show my clips again</b> below.", "#3a9d5d")
else:
    tip = ("YouTube often blocks Google's free computers. Try a <b>Twitch</b> link instead."
           if re.search(r"youtube|youtu\.be", url) else "Check the link, or try another stream.")
    set_status("⚠️ No clips this time", tip, "#c0392b")

import html as _html
display(HTML(f'<details{"" if made else " open"} style="margin-top:14px;font:13px sans-serif">'
             f'<summary style="color:#888">Details (for help with problems)</summary>'
             f'<pre style="white-space:pre-wrap;word-break:break-word;font-size:12px">{_html.escape(chr(10).join(last))}</pre></details>'))
'''

AGAIN = r'''#@title 🎞 Show my clips again
import glob, os, base64
from IPython.display import display, HTML
found = sorted(glob.glob("/content/clips/*.mp4"))
if not found: print("No clips yet. Run the box above first.")
for i, path in enumerate(found, 1):
    b64 = base64.b64encode(open(path, "rb").read()).decode(); name = os.path.basename(path)
    display(HTML(f'<p style="font:600 15px sans-serif;margin:16px 0 6px">🎬 Clip {i}</p>'
                 f'<video controls playsinline style="width:100%;max-width:360px;border-radius:12px" src="data:video/mp4;base64,{b64}"></video>'
                 f'<br><a download="{name}" href="data:video/mp4;base64,{b64}" style="display:inline-block;margin-top:8px;'
                 f'padding:12px 18px;border-radius:12px;background:#d97757;color:#fff;font:600 16px sans-serif;text-decoration:none">⬇ Download clip {i}</a>'))
'''

DETAILS = """### More info and tips
- **What you get:** vertical 9:16 clips, **streamer's face on top, gameplay below, captions on.**
- **Live stream:** it clips the moments when the chat explodes. **Finished video:** it finds the loudest moments (shouting, hype, big reactions).
- **YouTube links** often fail here: YouTube blocks Google's free computers. **Twitch links work.**
- **iPhone:** clips are saved to your Google Drive automatically (My Drive → liveclip), because iPhone browsers can't save videos from this page. In the Google Drive app: ⋯ → **Send a copy** → **Save Video**.
- **Wrong part shown as the face?** Pick the corner in **facecam** and tap ▶ again. No facecam on the stream: pick *no facecam*.
- **Want it faster?** Menu → **Runtime → Change runtime type → T4 GPU** before you tap ▶.
- **Phone locked or tab closed?** The clips stay on the Colab computer for a while. Come back and run **Show my clips again**.
- Watch each clip before you post it. Captions can have mistakes; fix them in Edits or CapCut.
- Free Colab sessions stop after a few hours or when idle. That's Google's limit, not this tool's.

> **Only clip streamers who allow clipping** (or who run an official clipping program). Clips without permission get copyright strikes and no payout.

Made by [@aaditya.knows](https://instagram.com/aaditya.knows) · code: [github.com/Aadi1659/liveclip](https://github.com/Aadi1659/liveclip)"""


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}


def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {"cellView": "form"}, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


nb = {"cells": [md(INTRO), code(FORM), code(AGAIN), md(DETAILS)],
      "metadata": {"colab": {"provenance": [], "name": "liveclip_colab.ipynb"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(OUT, "w"), indent=1, ensure_ascii=False)
print("wrote", os.path.relpath(OUT))
