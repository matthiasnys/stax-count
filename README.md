# 🔧 Pipe Counter

Count the **pipe ends** ("kopse kant" — the round open cross-section faces) in a folder
of photos, draw a bounding box on every one, and produce a self-contained **HTML report**
you can open in any browser.

It uses a vision AI that's purpose-built for object detection and counting, so it works on
messy real-world photos — steel, PVC, stacked, angled, dense racks — not just clean studio shots.

![what it does: photo of stacked pipes → same photo with a red box on each pipe end → a count](docs/example.png)

---

## What you get

* A red box around every detected pipe end, rendered on the original photo
* A per-photo count and a grand total
* A **confidence check**: a second, independent AI estimates each count. When the two agree
  you get a ✓; when they disagree the photo is flagged ⚠ so you know to eyeball it
* One portable `report.html` file (images embedded — you can email it, no folder needed)

Typical cost: **well under 1 cent per photo**.

---

## How it works

```
 your photos ─►  ① Perceptron Mk1   detects pipe ends, returns a box for each
                    (large/dense photos are auto-sliced into tiles so nothing
                     gets missed; duplicate boxes are merged)
             ─►  ② Gemini Flash Lite independently estimates the count (verify)
             ─►  ③ report.html       boxes + counts + agreement flag
```

Both models run through [OpenRouter](https://openrouter.ai), so you only need **one API key**.

---

## Requirements

* **Python 3.8 or newer**
* An **OpenRouter API key** (free to create) — https://openrouter.ai/keys
* One Python package: `Pillow` (installed below)

---

## Setup

### 🍎 macOS / Linux

```bash
# 1. Get the code
git clone <your-repo-url> pipe-counter
cd pipe-counter

# 2. (recommended) create an isolated environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install the one dependency
pip install -r requirements.txt

# 4. Add your OpenRouter API key (pick ONE option, see "API key" below)
cp .env.example .env          # then open .env and paste your key
```

### 🪟 Windows (PowerShell)

```powershell
# 1. Get the code
git clone <your-repo-url> pipe-counter
cd pipe-counter

# 2. (recommended) create an isolated environment
python -m venv .venv
.venv\Scripts\Activate.ps1     # if blocked, run once:
                               # Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 3. Install the one dependency
pip install -r requirements.txt

# 4. Add your OpenRouter API key (pick ONE option, see "API key" below)
copy .env.example .env         # then open .env in Notepad and paste your key
```

> Don't have Python? Install it from https://www.python.org/downloads/ (Windows: tick
> **"Add python.exe to PATH"** in the installer), or from the Microsoft Store ("Python 3.12").

---

## API key — three ways to provide it

The tool looks for your key in this order. **Any one** works; the `.env` file is easiest.

**A. `.env` file (recommended, cross-platform)**
Create a file named `.env` next to `pipecount.py` containing:
```
OPENROUTER_API_KEY=sk-or-...your-key...
```

**B. Environment variable**

macOS / Linux:
```bash
export OPENROUTER_API_KEY=sk-or-...your-key...
```
Windows (PowerShell), just for the current window:
```powershell
$env:OPENROUTER_API_KEY = "sk-or-...your-key..."
```
Windows, permanently (new terminals only):
```powershell
setx OPENROUTER_API_KEY "sk-or-...your-key..."
```

**C. Key file**
Save the key (and nothing else) in a file named `.openrouter_key` next to `pipecount.py`.

> 🔒 `.env`, `.openrouter_key`, and `report.html` are git-ignored — your key is never committed.

---

## Run it

The repo ships with sample photos in `input/`, so you can try it immediately:

```bash
# macOS / Linux
python3 pipecount.py

# Windows
python pipecount.py
```

That processes `./input` and writes `report.html`. Open it:

```bash
# macOS
open report.html
# Windows
start report.html
# Linux
xdg-open report.html
```

### Your own photos

```bash
python3 pipecount.py path/to/your/folder
```

### Add the verification pass (recommended)

```bash
python3 pipecount.py --verify
```

This adds the second-opinion count and the ✓ / ⚠ agreement flag in the report.

---

## Command-line options

```
python pipecount.py [folder] [--out FILE] [--verify] [--workers N] [--model SLUG]

  folder        folder of images to process            (default: input)
  --out FILE    output HTML file                        (default: report.html)
  --verify      add the independent Gemini count check  (default: off)
  --workers N   how many photos to process in parallel  (default: 5)
  --model SLUG  detector model on OpenRouter            (default: perceptron/perceptron-mk1)
```

Supported image types: `.jpg`, `.jpeg`, `.png`, `.webp`.

---

## Good to know / limitations

* **Dense racks are hard.** Photos with hundreds of overlapping, half-hidden pipes
  (deep warehouse shelves) are genuinely ambiguous — even two people would disagree.
  The count there is a strong estimate, not a guarantee, and `--verify` will flag it ⚠.
* **Low-resolution photos** (small thumbnails) give the AI less to work with; counts are
  rougher. Higher-resolution photos count better.
* **Counts can shift slightly between runs** on the dense images — that's the model
  exploring an ambiguous scene, not a bug.
* It boxes the **round open ends only** — pipes lying sideways (showing their long wall)
  are intentionally not counted as ends.

---

## Cost

Billed by OpenRouter per image. Detection is ~$0.001–0.018 per photo depending on size
(big photos get sliced into more tiles); the optional verify step adds ~$0.0002. The
10 sample photos cost roughly **4 cents total** with `--verify` on.

---

## Roadmap idea: make it free at scale

For thousands of photos, you can distill the expensive AI into a free, offline detector:
use this tool to auto-label a few hundred images, then train a small **YOLOv8n** model on
those labels. After that, detection runs locally on your own machine at no per-image cost.

---

## License

MIT — see [LICENSE](LICENSE).
