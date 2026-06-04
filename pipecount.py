#!/usr/bin/env python3
"""
pipecount.py — count pipe ends ("kopse kant") in photos and build an HTML report.

Usage:
    python3 pipecount.py <folder> [--out report.html] [--model perceptron/perceptron-mk1]

Stage 1  Perceptron Mk1 (via OpenRouter) detects every circular pipe-end face
         and returns native bounding boxes (normalised 0..1000) + a count.
Stage 2  Boxes are rendered onto the original images in a self-contained HTML
         report so the count can be visually verified.

The API key is read from $OPENROUTER_API_KEY or the file .openrouter_key.
"""
import argparse, base64, glob, html, json, os, re, sys, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
BOX_RE = re.compile(r"<point_box[^>]*>\s*\((\d+),(\d+)\)\s*\((\d+),(\d+)\)\s*</point_box>")

# Detector emits boxes; verifier independently estimates the count to cross-check.
VERIFY_SLUG = "google/gemini-2.5-flash-lite"
VERIFY_PROMPT = (
    "Carefully estimate how many pipe ends are visible in this image — the circular "
    "open cross-section faces (the 'kopse kant') of pipes facing the camera. Count "
    "every visible one, including partial and dark ones. Reply with ONLY JSON: "
    '{"type":"<few_large|clean_stack|dense_stack|multi_bundle|low_res>","approx_count":<int>}.')

# NB: do NOT use the word "count" — it triggers Perceptron's count-only mode
# (returns a bare number, no boxes). Ask only for boxes; we count the boxes.
PROMPT = (
    "Detect every pipe end in this image — the circular open cross-section face "
    "(the 'kopse kant') seen when looking into the bore of a pipe. Draw one tight "
    "bounding box around each pipe end. Box every single one, including partially "
    "visible ones at the edges and dark ones deep inside the stack. Do NOT box the "
    "long side walls of pipes lying sideways — only the round open ends."
)


def get_key():
    # 1) environment variable
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k.strip()
    # 2) a .env file in the working dir (KEY=VALUE lines)
    if os.path.exists(".env"):
        for line in open(".env"):
            line = line.strip()
            if line.startswith("OPENROUTER_API_KEY"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    # 3) a plain-text key file
    for p in (".openrouter_key", os.path.expanduser("~/.openrouter_key")):
        if os.path.exists(p):
            return open(p).read().strip()
    sys.exit(
        "No OpenRouter API key found. Provide one of:\n"
        "  - set the OPENROUTER_API_KEY environment variable, or\n"
        "  - create a .env file containing  OPENROUTER_API_KEY=sk-or-...  , or\n"
        "  - save the key in a file named .openrouter_key\n"
        "Get a key at https://openrouter.ai/keys")


def call_model(key, model, img_path, blob=None, prompt=PROMPT, max_retries=3):
    raw = blob if blob is not None else open(img_path, "rb").read()
    b64 = base64.b64encode(raw).decode()
    body = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        }],
    }
    req = urllib.request.Request(
        ENDPOINT, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    last = None
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                out = json.load(r)
            content = out["choices"][0]["message"]["content"]
            cost = out.get("usage", {}).get("cost", 0.0)
            return content, cost
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode()[:300]}"
        except Exception as e:  # noqa
            last = str(e)
    return f"__ERROR__ {last}", 0.0


def parse_boxes(content):
    """Return list of [x1,y1,x2,y2] in 0..1000 normalised space + reported count."""
    boxes = [[int(a), int(b), int(c), int(d)] for a, b, c, d in BOX_RE.findall(content)]
    reported = None
    m = re.search(r'"?count"?\s*[:=]\s*(\d+)', content)
    if m:
        reported = int(m.group(1))
    return boxes, reported


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _center_in(b, k):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return k[0] <= cx <= k[2] and k[1] <= cy <= k[3]


def nms(boxes, thresh=0.4):
    """Greedy dedup, no scores: prefer larger boxes (fuller circles). Suppresses a
    box if it overlaps a kept box (IoU) OR its centre sits inside a kept box —
    the latter catches the concentric/offset double-boxes Perceptron emits."""
    order = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept = []
    for b in order:
        if all(iou(b, k) < thresh and not _center_in(b, k) for k in kept):
            kept.append(b)
    return kept


def tile_grid(w, h, target=460, cap=4):
    cols = max(1, min(cap, round(w / target)))
    rows = max(1, min(cap, round(h / target)))
    return cols, rows


def verify_count(key, img_path):
    """Independent count estimate + scene type from the verifier model."""
    content, cost = call_model(key, VERIFY_SLUG, img_path, prompt=VERIFY_PROMPT)
    if content.startswith("__ERROR__"):
        return None, None, 0.0
    m = re.search(r'"approx_count"\s*:\s*(\d+)', content)
    t = re.search(r'"type"\s*:\s*"([^"]+)"', content)
    return (int(m.group(1)) if m else None,
            t.group(1) if t else None, cost)


def detect_one(key, model, img_path, overlap=0.18, verify=False):
    from PIL import Image
    import io
    full = Image.open(img_path).convert("RGB")
    W, H = full.size
    cols, rows = tile_grid(W, H)
    cost = 0.0
    boxes = []  # fractional coords in full-image space
    err = None

    if cols == 1 and rows == 1:
        content, c = call_model(key, model, img_path)
        cost += c
        if content.startswith("__ERROR__"):
            err = content[9:]
        else:
            bn, _ = parse_boxes(content)
            boxes = nms([[x1 / 1000, y1 / 1000, x2 / 1000, y2 / 1000]
                         for x1, y1, x2, y2 in bn])
    else:
        tw, th = W / cols, H / rows
        ox, oy = tw * overlap, th * overlap
        for r in range(rows):
            for cci in range(cols):
                x0 = max(0, int(cci * tw - ox)); y0 = max(0, int(r * th - oy))
                x1 = min(W, int((cci + 1) * tw + ox)); y1 = min(H, int((r + 1) * th + oy))
                crop = full.crop((x0, y0, x1, y1))
                buf = io.BytesIO(); crop.save(buf, format="JPEG", quality=90)
                content, c = call_model(key, model, img_path, blob=buf.getvalue())
                cost += c
                if content.startswith("__ERROR__"):
                    err = content[9:]; continue
                bn, _ = parse_boxes(content)
                cw, ch = x1 - x0, y1 - y0
                for bx1, by1, bx2, by2 in bn:
                    # tile-normalised 0..1000 -> full-image fractions
                    fx1 = (x0 + bx1 / 1000 * cw) / W
                    fy1 = (y0 + by1 / 1000 * ch) / H
                    fx2 = (x0 + bx2 / 1000 * cw) / W
                    fy2 = (y0 + by2 / 1000 * ch) / H
                    boxes.append([fx1, fy1, fx2, fy2])
        boxes = nms(boxes)

    gem_count, gem_type, vcost = (None, None, 0.0)
    if verify:
        gem_count, gem_type, vcost = verify_count(key, img_path)
        cost += vcost
    return dict(name=os.path.basename(img_path), w=W, h=H, boxes=boxes,
                count=len(boxes), reported=None, cost=cost, error=err,
                tiles=f"{cols}x{rows}", gem_count=gem_count, gem_type=gem_type)


def build_html(dets, out_path, folder, model):
    total = sum(d["count"] for d in dets)
    total_cost = sum(d["cost"] for d in dets)
    cards = []
    for d in dets:
        img_path = os.path.join(folder, d["name"])
        b64 = base64.b64encode(open(img_path, "rb").read()).decode()
        boxes_html = []
        for i, (x1, y1, x2, y2) in enumerate(d["boxes"], 1):
            left, top = x1 * 100, y1 * 100
            wp, hp = (x2 - x1) * 100, (y2 - y1) * 100
            boxes_html.append(
                f'<div class="bx" style="left:{left:.3f}%;top:{top:.3f}%;'
                f'width:{wp:.3f}%;height:{hp:.3f}%" data-n="{i}"></div>')
        # confidence: agreement between detector box-count and verifier estimate
        conf_html, warn = "", ""
        gc = d.get("gem_count")
        if d["error"]:
            warn = f'<div class="warn">⚠ error: {html.escape(d["error"])}</div>'
        if gc is not None:
            hi = max(d["count"], gc); lo = min(d["count"], gc)
            agree = lo >= 0.75 * hi  # within 25%
            cls = "ok" if agree else "bad"
            label = "✓ verified" if agree else "⚠ check"
            conf_html = (f'<span class="conf {cls}" title="Gemini Flash Lite estimate">'
                         f'{label} · verifier ~{gc}</span>')
        tile_badge = (f'<span class="tile">{d.get("tiles","1x1")}</span>'
                      if d.get("tiles", "1x1") != "1x1" else "")
        cards.append(f"""
      <figure class="card">
        <div class="frame">
          <img src="data:image/jpeg;base64,{b64}" alt="{html.escape(d['name'])}">
          <div class="overlay">{''.join(boxes_html)}</div>
          {tile_badge}
        </div>
        <figcaption>
          <span class="name">{html.escape(d['name'])}</span>
          <span class="count">{d['count']} <small>pipe ends</small></span>
        </figcaption>
        <div class="confrow">{conf_html}</div>
        {warn}
      </figure>""")

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pipe count — {total} pipe ends</title>
<style>
  :root {{ --bx:#ff2d55; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
         background:#0e0f13; color:#e7e9ee; }}
  header {{ position:sticky; top:0; z-index:10; padding:18px 24px;
           background:rgba(14,15,19,.92); backdrop-filter:blur(8px);
           border-bottom:1px solid #23252e; display:flex; align-items:baseline;
           gap:18px; flex-wrap:wrap; }}
  header h1 {{ font-size:18px; margin:0; font-weight:600; }}
  .big {{ font-size:30px; font-weight:700; color:#fff; }}
  .big small {{ font-size:14px; font-weight:500; color:#9aa0ad; }}
  .meta {{ margin-left:auto; color:#9aa0ad; font-size:13px; }}
  .toggle {{ cursor:pointer; user-select:none; padding:6px 12px; border:1px solid #353844;
            border-radius:8px; color:#cfd3dc; }}
  main {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(380px,1fr));
         gap:20px; padding:24px; }}
  .card {{ margin:0; background:#16181f; border:1px solid #23252e; border-radius:14px;
          overflow:hidden; }}
  .frame {{ position:relative; line-height:0; background:#000; }}
  .frame img {{ width:100%; height:auto; display:block; }}
  .overlay {{ position:absolute; inset:0; }}
  .bx {{ position:absolute; border:2px solid var(--bx);
        border-radius:4px; box-shadow:0 0 0 1px rgba(0,0,0,.45);
        background:rgba(255,45,85,.08); }}
  .bx::after {{ content:attr(data-n); position:absolute; top:-9px; left:-2px;
        font:700 9px/1 sans-serif; color:#fff; background:var(--bx);
        padding:1px 3px; border-radius:3px; }}
  body.hideboxes .overlay {{ display:none; }}
  body.hidenums .bx::after {{ display:none; }}
  figcaption {{ display:flex; justify-content:space-between; align-items:baseline;
               padding:12px 14px; }}
  .name {{ color:#9aa0ad; font-size:13px; }}
  .count {{ font-size:22px; font-weight:700; color:#fff; }}
  .count small {{ font-size:12px; font-weight:500; color:#9aa0ad; }}
  .confrow {{ padding:0 14px 12px; }}
  .conf {{ font-size:12px; padding:3px 8px; border-radius:6px; }}
  .conf.ok {{ background:rgba(48,209,88,.14); color:#5fe08a; }}
  .conf.bad {{ background:rgba(255,176,32,.16); color:#ffb020; }}
  .tile {{ position:absolute; top:6px; right:6px; font:600 10px/1 sans-serif;
          color:#cfd3dc; background:rgba(0,0,0,.55); padding:3px 6px; border-radius:6px; }}
  .warn {{ padding:0 14px 12px; color:#ffb020; font-size:12px; }}
</style></head>
<body>
<header>
  <h1>🔧 Pipe count</h1>
  <span class="big">{total} <small>pipe ends across {len(dets)} photos</small></span>
  <span class="toggle" onclick="document.body.classList.toggle('hideboxes')">toggle boxes</span>
  <span class="toggle" onclick="document.body.classList.toggle('hidenums')">toggle numbers</span>
  <span class="meta">{html.escape(model)} · ${total_cost:.4f}</span>
</header>
<main>{''.join(cards)}</main>
</body></html>"""
    with open(out_path, "w") as f:
        f.write(doc)


def main():
    ap = argparse.ArgumentParser(
        description="Count pipe ends ('kopse kant') in photos and build an HTML report.")
    ap.add_argument("folder", nargs="?", default="input",
                    help="folder of images to process (default: ./input)")
    ap.add_argument("--out", default="report.html")
    ap.add_argument("--model", default="perceptron/perceptron-mk1")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--verify", action="store_true",
                    help="cross-check each count with the verifier model (Gemini Flash Lite)")
    args = ap.parse_args()

    key = get_key()
    paths = sorted(
        p for ext in ("*.jpeg", "*.jpg", "*.png", "*.webp")
        for p in glob.glob(os.path.join(args.folder, ext)))
    if not paths:
        sys.exit(f"no images in {args.folder}")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        dets = list(ex.map(
            lambda p: detect_one(key, args.model, p, verify=args.verify), paths))
    dets.sort(key=lambda d: d["name"])

    for d in dets:
        flag = f"  !! {d['error']}" if d["error"] else ""
        gc = d.get("gem_count")
        vstr = ""
        if gc is not None:
            hi, lo = max(d["count"], gc), min(d["count"], gc)
            vstr = f"  verify~{gc:<4} {'ok' if lo >= 0.75 * hi else 'CHECK'}"
        print(f"{d['name']:18} {d['count']:>4} ends   ${d['cost']:.5f}{vstr}{flag}")
    print(f"{'TOTAL':18} {sum(d['count'] for d in dets):>4} pipe ends   "
          f"${sum(d['cost'] for d in dets):.5f}")

    with open("detections.json", "w") as f:
        json.dump(dets, f, indent=2)
    build_html(dets, args.out, args.folder, args.model)
    print(f"\nreport -> {args.out}")


if __name__ == "__main__":
    main()
