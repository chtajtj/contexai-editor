import os, re, json, wave, math, socket, subprocess, requests
import numpy as np
from faster_whisper import WhisperModel

# Force IPv4 on GitHub Actions runners
try:
    import urllib3.util.connection as urllib3_cn
    urllib3_cn.allowed_gai_family = lambda: socket.AF_INET
except Exception:
    pass

try:
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
except ImportError:
    subprocess.run(["pip", "install", "-q", "pillow"], check=True)
    from PIL import Image, ImageDraw, ImageFont, ImageFilter

post_id = os.environ["POST_ID"]
topic = os.environ.get("TOPIC", "").strip()[:120]
raw_script_text = os.environ.get("SCRIPT_TEXT", "").strip()
video_format = os.environ.get("VIDEO_FORMAT", "short").strip().lower()
raw_url = os.environ["RAW_URL"]
wp_callback = os.environ["WP_CALLBACK"]
wp_secret = os.environ["WP_SECRET"]
groq_key = os.environ.get("GROQ_API_KEY", "").strip()
gh_token = os.environ["GH_TOKEN"]
repo = os.environ["REPO_NAME"]

is_long = (video_format == "long")
W, H = (1920, 1080) if is_long else (1080, 1920)

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "*/*"
}

clean_script_text = re.sub(r"\[BROLL\s*:\s*[^\]]+\]", " ", raw_script_text, flags=re.IGNORECASE)
clean_script_text = re.sub(r"\s+", " ", clean_script_text).strip()

is_placeholder_title = topic.lower().startswith("uploaded video") or len(topic) < 3
effective_topic = "" if is_placeholder_title else topic
effective_script = "" if (clean_script_text.lower().startswith("uploaded video") or len(clean_script_text) < 15) else clean_script_text

raw_file = f"raw_{post_id}.mp4"
cfr_file = f"cfr_{post_id}.mp4"
tight_video = f"tight_{post_id}.mp4"
tight_wav = f"tight_audio_{post_id}.wav"
ass_file = f"subs_{post_id}.ass"
composed_video = f"comp_{post_id}.mp4"
out_file = f"edited_{post_id}.mp4"

# Font Loader
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

def get_font(size, bold=True, mono=False):
    path = FONT_MONO if mono else (FONT_BOLD if bold else FONT_REG)
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()

def wrap_lines(draw, text, font, max_w):
    words = text.split()
    lines, cur = [], []
    for w in words:
        test = " ".join(cur + [w])
        bbox = draw.textbbox((0, 0), test, font=font)
        if (bbox[2] - bbox[0]) <= max_w or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines

# 1. Download Raw Video over IPv4
print(f"1. Downloading raw video ({video_format.upper()} {W}x{H})...")
downloaded = False
try:
    r = requests.get(raw_url, headers=BROWSER_HEADERS, stream=True, timeout=60)
    if r.status_code == 200:
        with open(raw_file, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        if os.path.exists(raw_file) and os.path.getsize(raw_file) > 10000:
            downloaded = True
except Exception as dl_err:
    print("Python download warning, trying curl -4:", dl_err)

if not downloaded:
    subprocess.run(["curl", "-4", "-fSL", "--retry", "3", "-A", BROWSER_HEADERS["User-Agent"], "-o", raw_file, raw_url], check=True)

if not os.path.exists(raw_file) or os.path.getsize(raw_file) < 10000:
    raise RuntimeError("Failed to download raw video file.")

subprocess.run([
    "ffmpeg", "-y", "-i", raw_file,
    "-vf", f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1,format=yuv420p",
    "-r", "30", "-vsync", "cfr",
    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
    "-c:a", "aac", "-ar", "44100", "-ac", "2",
    cfr_file
], check=True)

dur_cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", cfr_file]
raw_duration = float(subprocess.check_output(dur_cmd).decode().strip())
print(f"Original duration: {raw_duration:.2f}s")

# 2. Waveform-Based Jump-Cut: Remove Pauses (>0.38s) & Isolated Fillers
print("2. Removing pauses & isolated fillers...")
sil_proc = subprocess.run(
    ["ffmpeg", "-i", cfr_file, "-af", "silencedetect=noise=-32dB:d=0.38", "-f", "null", "-"],
    capture_output=True, text=True
)
sil_log = sil_proc.stderr
sil_starts = [float(m) for m in re.findall(r"silence_start:\s*([0-9.]+)", sil_log)]
sil_ends = [float(m) for m in re.findall(r"silence_end:\s*([0-9.]+)", sil_log)]

silences = [(st, sil_ends[i] if i < len(sil_ends) else raw_duration) for i, st in enumerate(sil_starts)]
speech_blocks = []
cursor = 0.0
for st, en in silences:
    if st > cursor + 0.05:
        speech_blocks.append([max(0.0, cursor - 0.06), min(raw_duration, st + 0.06)])
    cursor = en
if cursor < raw_duration - 0.05:
    speech_blocks.append([max(0.0, cursor - 0.06), raw_duration])

clean_blocks = []
for idx, (st, en) in enumerate(speech_blocks):
    if (en - st) < 0.36 and 0 < idx < len(speech_blocks) - 1:
        continue
    if not clean_blocks:
        clean_blocks.append([st, en])
    elif st <= clean_blocks[-1][1] + 0.12:
        clean_blocks[-1][1] = max(clean_blocks[-1][1], en)
    else:
        clean_blocks.append([st, en])

if 1 <= len(clean_blocks) <= 65:
    print(f"Jump-cutting into {len(clean_blocks)} tight segments...")
    fc_lines, concat_in = [], []
    for idx, (st, en) in enumerate(clean_blocks):
        fc_lines.append(f"[0:v]trim=start={st:.3f}:end={en:.3f},setpts=PTS-STARTPTS[v{idx}];")
        fc_lines.append(f"[0:a]atrim=start={st:.3f}:end={en:.3f},asetpts=PTS-STARTPTS[a{idx}];")
        concat_in.append(f"[v{idx}][a{idx}]")
    fc_lines.append(f"{''.join(concat_in)}concat=n={len(clean_blocks)}:v=1:a=1[outv][outa]")
    subprocess.run([
        "ffmpeg", "-y", "-i", cfr_file,
        "-filter_complex", "".join(fc_lines),
        "-map", "[outv]", "-map", "[outa]",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
        "-c:a", "aac", "-b:a", "128k",
        tight_video
    ], check=True)
else:
    tight_video = cfr_file

dur_cmd2 = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", tight_video]
duration = float(subprocess.check_output(dur_cmd2).decode().strip())
print(f"Tightened duration: {duration:.2f}s")

# 3. Complete Speech Transcription & Translation (Fixes 0:28-0:56 missing caption gap)
print("3. Transcribing full audio (0:00 to end)...")
subprocess.run(["ffmpeg", "-y", "-i", tight_video, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tight_wav], check=True)
with wave.open(tight_wav, "rb") as wf:
    frames = wf.readframes(wf.getnframes())
    tight_audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

model = WhisperModel("small", device="cpu", compute_type="int8")
raw_segs, _ = model.transcribe(
    tight_audio_np,
    task="translate",
    beam_size=3,
    vad_filter=True,
    vad_parameters=dict(min_silence_duration_ms=400),
    condition_on_previous_text=True
)
segments = [{"start": float(s.start), "end": float(s.end), "text": s.text.strip()} for s in raw_segs if s.text.strip()]
print(f"Whisper captured {len(segments)} segments.")

# Polish all segments into crisp English using Script Reference
if groq_key and len(segments) > 0:
    try:
        seg_payload = [{"id": i, "text": s["text"]} for i, s in enumerate(segments)]
        tr_res = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Convert every subtitle segment's 'text' into clean, accurate, natural English "
                            "(using Script Reference to fix numbers, technical terms, or Hindi/Urdu words). "
                            "Keep the exact same 'id' numbers and concise length. "
                            "Return ONLY a valid JSON array: [{\"id\": 0, \"text\": \"...\"}]"
                        )
                    },
                    {
                        "role": "user",
                        "content": f"Topic: {effective_topic}\nScript Reference: {effective_script[:1500]}\n\nSegments:\n{json.dumps(seg_payload)}"
                    }
                ],
                "temperature": 0.1
            },
            timeout=18
        )
        tr_json = tr_res.json()
        if "choices" in tr_json:
            raw_out = tr_json["choices"][0]["message"]["content"].strip()
            s_i, e_i = raw_out.find("["), raw_out.rfind("]") + 1
            if s_i != -1 and e_i != -1:
                cleaned_list = json.loads(raw_out[s_i:e_i])
                id_map = {int(item["id"]): str(item["text"]).strip() for item in cleaned_list if isinstance(item, dict) and "id" in item}
                for i, s in enumerate(segments):
                    if i in id_map and id_map[i]:
                        s["text"] = id_map[i]
    except Exception as e:
        print("Caption polish fallback:", e)

full_spoken_transcript = " ".join(s["text"] for s in segments).strip()
print("Full English Transcript:", full_spoken_transcript[:350])

# 4. Creators-Suite Motion-Graphic Timeline Planner (Groq AI)
print("4. Planning Creators-Suite motion-graphic scenes...")

def build_default_scenes(dur, topic_str, segs):
    # Dynamic cadence: Hook (full) -> Split Browser -> Kinetic Full -> Split Flow -> Dark Terminal -> Split Stat -> CTA (full)
    plan = []
    if dur <= 12:
        return [{"start": 0.0, "end": dur, "mode": "split_card", "title": topic_str or "AI INSIGHT", "subtitle": "Key Takeaway", "items": ["Step 1", "Step 2"]}]

    t = 0.0
    plan.append({"start": 0.0, "end": min(2.8, dur), "mode": "fullscreen_speaker", "title": "", "subtitle": "", "items": []})
    t = min(2.8, dur)

    templates = [
        {"mode": "split_card", "title": topic_str[:26] or "Key Concept", "subtitle": "How it actually works", "items": []},
        {"mode": "fullscreen_kinetic", "title": "REAL DATA", "subtitle": "THE TRUTH", "items": []},
        {"mode": "split_flow", "title": "Process", "subtitle": "", "items": ["Input", "AI Engine", "Result"]},
        {"mode": "terminal_dark", "title": "KEY METRICS", "subtitle": "", "items": ["> Analyzing data...", "> Verified facts"]},
        {"mode": "split_card", "title": "Big Impact", "subtitle": "Why this matters now", "items": []}
    ]
    idx = 0
    while t < dur - 3.5:
        tpl = templates[idx % len(templates)]
        step = 2.2 if tpl["mode"] == "fullscreen_kinetic" else 4.5
        en = min(dur - 3.0, t + step)
        if en - t >= 1.2:
            plan.append({
                "start": round(t, 2),
                "end": round(en, 2),
                "mode": tpl["mode"],
                "title": tpl["title"],
                "subtitle": tpl["subtitle"],
                "items": tpl["items"]
            })
        t = en
        idx += 1

    if t < dur:
        plan.append({"start": round(t, 2), "end": round(dur, 2), "mode": "fullscreen_speaker", "title": "", "subtitle": "", "items": []})
    return plan

scene_plan = build_default_scenes(duration, effective_topic, segments)

if groq_key and duration >= 10:
    try:
        timed_dialogue = "\n".join([f"[{s['start']:.1f}s - {s['end']:.1f}s]: {s['text']}" for s in segments])
        groq_res = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            f"You are a viral SaaS/explainer motion-graphics video editor (Creators Suite style) editing a {duration:.1f}-second video.\n"
                            f"Topic: {effective_topic or 'Infer from dialogue'}\n"
                            f"Script Reference: {effective_script[:1200]}\n\n"
                            "Design a sequence of visual scenes covering 0.0s to the end without gaps. Mix these 5 modes dynamically like a high-retention tech/educational video:\n"
                            "1) 'fullscreen_speaker': Full-screen speaker close-up (use for the first 2.5s hook and the final 3-4s CTA).\n"
                            "2) 'split_card': Clean light grid background with a crisp browser/stat card in the graphic zone + framed speaker. Put the exact stat, number, or core point from that moment in 'title' (max 4 words, e.g. '0.24 Wh & 0.26 ml') and 'subtitle' (max 6 words, e.g. 'Only 5 drops of water').\n"
                            "3) 'split_flow': Clean light grid background showing 2 or 3 connected step cards in 'items' (e.g. [\"1 Prompt\", \"0.26 ml Water\"] or [\"Plain Idea\", \"Live App\", \"Demo\"]) + framed speaker.\n"
                            "4) 'fullscreen_kinetic': 2-second full-screen bold typography pattern interrupt (use 1-2 times in the middle for punchy emphasis). Put 2 words in 'title' (black) and 2 words in 'subtitle' (blue).\n"
                            "5) 'terminal_dark': Dark blurred speaker background with a sleek dark code/data terminal card in the center. Put header in 'title' and 2-3 short lines in 'items' (e.g. [\"> GPT-4 Annual Water\", \"> 1.2 Million People\", \"> Data Center Cooling\"]).\n\n"
                            "Return ONLY a valid JSON array of scene objects: [{\"start\": 0.0, \"end\": 2.6, \"mode\": \"fullscreen_speaker\", \"title\": \"\", \"subtitle\": \"\", \"items\": []}]"
                        )
                    },
                    {"role": "user", "content": f"Timed Spoken Dialogue:\n{timed_dialogue}"}
                ],
                "temperature": 0.2
            },
            timeout=20
        )
        res_json = groq_res.json()
        if "choices" in res_json:
            raw_plan = res_json["choices"][0]["message"]["content"].strip()
            s_i, e_i = raw_plan.find("["), raw_plan.rfind("]") + 1
            if s_i != -1 and e_i != -1:
                parsed_plan = json.loads(raw_plan[s_i:e_i])
                if isinstance(parsed_plan, list) and len(parsed_plan) >= 2:
                    sanitized = []
                    cursor_t = 0.0
                    for item in parsed_plan:
                        if not isinstance(item, dict):
                            continue
                        en_t = min(duration, float(item.get("end", cursor_t + 3.0)))
                        if en_t <= cursor_t + 0.4:
                            continue
                        mode = str(item.get("mode", "split_card")).strip()
                        if mode not in {"fullscreen_speaker", "split_card", "split_flow", "fullscreen_kinetic", "terminal_dark"}:
                            mode = "split_card"
                        sanitized.append({
                            "start": round(cursor_t, 2),
                            "end": round(en_t, 2),
                            "mode": mode,
                            "title": str(item.get("title", "")).strip()[:36],
                            "subtitle": str(item.get("subtitle", "")).strip()[:48],
                            "items": [str(x).strip()[:32] for x in (item.get("items") or [])[:3]]
                        })
                        cursor_t = en_t
                    if cursor_t < duration - 0.3:
                        sanitized.append({
                            "start": round(cursor_t, 2),
                            "end": round(duration, 2),
                            "mode": "fullscreen_speaker",
                            "title": "", "subtitle": "", "items": []
                        })
                    elif sanitized:
                        sanitized[-1]["end"] = round(duration, 2)
                    if sanitized:
                        scene_plan = sanitized
                        print(f"Groq generated {len(scene_plan)} custom Creators-Suite scenes.")
    except Exception as e:
        print("Groq scene planner fallback:", e)

for i, sc in enumerate(scene_plan):
    print(f"  Scene {i+1} [{sc['start']}s-{sc['end']}s] ({sc['mode']}): '{sc['title']}' | '{sc['subtitle']}' | {sc['items']}")

# 5. Pillow Motion-Graphic Card & Grid Renderer (Creators Suite Aesthetic)
def create_grid_canvas():
    img = Image.new("RGB", (W, H), color=(244, 244, 240))  # #F4F4F0 off-white grid
    draw = ImageDraw.Draw(img)
    grid_step = 64
    line_col = (228, 228, 222)
    for x in range(0, W, grid_step):
        draw.line([(x, 0), (x, H)], fill=line_col, width=2)
    for y in range(0, H, grid_step):
        draw.line([(0, y), (W, y)], fill=line_col, width=2)
    # Subtle architectural guide arcs like video_1.mp4
    draw.arc([-int(W * 0.3), int(H * 0.05), int(W * 1.1), int(H * 0.65)], start=190, end=350, fill=(218, 218, 212), width=2)
    return img

def draw_blue_selection_box(draw, x1, y1, x2, y2, fill_color=(255, 255, 255), border_w=4):
    # Subtle drop shadow
    draw.rounded_rectangle([x1 + 6, y1 + 10, x2 + 6, y2 + 10], radius=18, fill=(215, 218, 225))
    draw.rounded_rectangle([x1, y1, x2, y2], radius=18, fill=fill_color, outline=(37, 99, 235), width=border_w)
    # Corner anchor squares (exact Creators Suite / Figma frame handles)
    hs = 12
    for cx, cy in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
        draw.rectangle([cx - hs // 2, cy - hs // 2, cx + hs // 2, cy + hs // 2], fill=(255, 255, 255), outline=(37, 99, 235), width=3)

def draw_cursor_arrow(draw, x, y):
    pts = [(x, y), (x, y + 34), (x + 9, y + 26), (x + 16, y + 40), (x + 22, y + 37), (x + 15, y + 23), (x + 26, y + 23)]
    draw.polygon(pts, fill=(17, 24, 39), outline=(255, 255, 255))

def render_graphic_overlay_png(sc, idx):
    png_path = f"gfx_{idx}.png"
    mode = sc["mode"]
    title = sc["title"] or effective_topic or "Key Insight"
    subtitle = sc["subtitle"]
    items = sc["items"]

    # Define Graphic Zone & Speaker Frame Coordinates
    if is_long:
        gx1, gy1, gx2, gy2 = 60, 120, 1080, 880
        sx1, sy1, sx2, sy2 = 1130, 120, 1860, 880
    else:
        gx1, gy1, gx2, gy2 = 80, 90, 1000, 910
        sx1, sy1, sx2, sy2 = 110, 1050, 970, 1865

    if mode == "fullscreen_kinetic":
        img = create_grid_canvas()
        draw = ImageDraw.Draw(img)
        f_top = get_font(62 if is_long else 58, bold=True)
        f_main = get_font(104 if is_long else 96, bold=True)

        top_txt = (title or "KEY INSIGHT").upper()
        main_txt = (subtitle or "THE REAL DATA").upper()

        top_lines = wrap_lines(draw, top_txt, f_top, W - 140)
        main_lines = wrap_lines(draw, main_txt, f_main, W - 140)

        total_h = len(top_lines) * 76 + len(main_lines) * 114 + 30
        cur_y = (H - total_h) // 2
        for line in top_lines:
            bb = draw.textbbox((0, 0), line, font=f_top)
            draw.text(((W - (bb[2] - bb[0])) // 2, cur_y), line, fill=(17, 24, 39), font=f_top)
            cur_y += 76
        cur_y += 20
        for line in main_lines:
            bb = draw.textbbox((0, 0), line, font=f_main)
            draw.text(((W - (bb[2] - bb[0])) // 2, cur_y), line, fill=(37, 99, 235), font=f_main)
            cur_y += 114
        img.save(png_path)
        return png_path, None

    if mode == "terminal_dark":
        # Transparent PNG with dark sleek code/data card centered
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        cw = 1100 if is_long else 900
        ch = 440 if is_long else 460
        cx1 = (W - cw) // 2
        cy1 = (H - ch) // 2 - (40 if not is_long else 20)
        cx2, cy2 = cx1 + cw, cy1 + ch

        draw.rounded_rectangle([cx1, cy1, cx2, cy2], radius=22, fill=(17, 24, 39, 245), outline=(59, 130, 246, 255), width=4)
        # Window dots
        for di, dcol in enumerate([(239, 68, 68), (245, 158, 11), (34, 197, 94)]):
            draw.ellipse([cx1 + 26 + di * 26, cy1 + 22, cx1 + 42 + di * 26, cy1 + 38], fill=dcol)

        f_hdr = get_font(34, bold=True, mono=True)
        f_line = get_font(38 if is_long else 36, bold=True, mono=True)
        draw.text((cx1 + 120, cy1 + 16), f"# {title[:28]}", fill=(148, 163, 184), font=f_hdr)
        draw.line([(cx1 + 20, cy1 + 62), (cx2 - 20, cy1 + 62)], fill=(51, 65, 85), width=2)

        term_lines = items if items else [f"> {title}", f"> {subtitle or 'Verified Analysis'}"]
        ty = cy1 + 95
        for tl in term_lines[:3]:
            clean_tl = tl if tl.startswith(">") else f"> {tl}"
            for wl in wrap_lines(draw, clean_tl, f_line, cw - 70)[:2]:
                draw.text((cx1 + 36, ty), wl, fill=(96, 165, 250), font=f_line)
                ty += 56
            ty += 12
        img.save(png_path)
        return png_path, None

    # Split-Screen Modes ('split_card' or 'split_flow')
    img = create_grid_canvas()
    draw = ImageDraw.Draw(img)

    if mode == "split_flow" and len(items) >= 2:
        # Top section header
        f_sec = get_font(44, bold=True)
        sec_title = title[:28]
        bb = draw.textbbox((0, 0), sec_title, font=f_sec)
        draw.text(((gx1 + gx2 - (bb[2] - bb[0])) // 2, gy1 + 35), sec_title, fill=(17, 24, 39), font=f_sec)

        n_cards = min(3, len(items))
        gap = 46
        total_w = gx2 - gx1 - 40
        card_w = (total_w - gap * (n_cards - 1)) // n_cards
        card_h = 340
        cy1 = gy1 + 150
        cy2 = cy1 + card_h
        f_item = get_font(34 if n_cards == 3 else 40, bold=True)

        for ci in range(n_cards):
            bx1 = gx1 + 20 + ci * (card_w + gap)
            bx2 = bx1 + card_w
            is_active = (ci == n_cards - 1)
            draw.rounded_rectangle(
                [bx1, cy1, bx2, cy2],
                radius=24,
                fill=(255, 255, 255),
                outline=(37, 99, 235) if is_active else (203, 213, 225),
                width=4 if is_active else 2
            )
            # Blue rounded icon badge inside card
            ic_sz = 96
            ic_x1 = (bx1 + bx2 - ic_sz) // 2
            ic_y1 = cy1 + 48
            draw.rounded_rectangle([ic_x1, ic_y1, ic_x1 + ic_sz, ic_y1 + ic_sz], radius=22, fill=(37, 99, 235))
            num_txt = f"0{ci + 1}"
            f_num = get_font(38, bold=True)
            nb = draw.textbbox((0, 0), num_txt, font=f_num)
            draw.text(((bx1 + bx2 - (nb[2] - nb[0])) // 2, ic_y1 + 25), num_txt, fill=(255, 255, 255), font=f_num)

            # Label below icon
            lbl_lines = wrap_lines(draw, items[ci], f_item, card_w - 28)
            ly = ic_y1 + ic_sz + 36
            for ll in lbl_lines[:2]:
                lb = draw.textbbox((0, 0), ll, font=f_item)
                draw.text(((bx1 + bx2 - (lb[2] - lb[0])) // 2, ly), ll, fill=(17, 24, 39), font=f_item)
                ly += 44

            # Arrow between cards
            if ci < n_cards - 1:
                ax1 = bx2 + 8
                ax2 = bx2 + gap - 8
                ay = (cy1 + cy2) // 2
                draw.line([(ax1, ay), (ax2, ay)], fill=(17, 24, 39), width=4)
                draw.polygon([(ax2, ay), (ax2 - 12, ay - 9), (ax2 - 12, ay + 9)], fill=(17, 24, 39))
    else:
        # Mode: 'split_card' (Clean Browser / Stat Window with Blue Selection Box & Cursor)
        card_x1, card_y1 = gx1 + 30, gy1 + 80
        card_x2, card_y2 = gx2 - 30, gy2 - 90
        draw_blue_selection_box(draw, card_x1, card_y1, card_x2, card_y2, fill_color=(255, 255, 255), border_w=4)

        # Top macOS browser bar
        for di, dcol in enumerate([(239, 68, 68), (245, 158, 11), (34, 197, 94)]):
            draw.ellipse([card_x1 + 28 + di * 26, card_y1 + 24, card_x1 + 44 + di * 26, card_y1 + 40], fill=dcol)
        draw.line([(card_x1, card_y1 + 62), (card_x2, card_y1 + 62)], fill=(226, 232, 240), width=2)

        f_big = get_font(64 if is_long else 60, bold=True)
        f_sub = get_font(38 if is_long else 36, bold=False)

        t_lines = wrap_lines(draw, title, f_big, (card_x2 - card_x1) - 80)
        ty = card_y1 + 115
        for tl in t_lines[:2]:
            draw.text((card_x1 + 44, ty), tl, fill=(17, 24, 39), font=f_big)
            ty += 76

        if subtitle:
            ty += 12
            s_lines = wrap_lines(draw, subtitle, f_sub, (card_x2 - card_x1) - 80)
            for sl in s_lines[:2]:
                draw.text((card_x1 + 44, ty), sl, fill=(71, 85, 105), font=f_sub)
                ty += 48

        # Decorative clean UI skeleton bars + blue pill badge at bottom of card
        pill_y = card_y2 - 96
        draw.rounded_rectangle([card_x1 + 44, pill_y, card_x1 + 270, pill_y + 54], radius=14, fill=(37, 99, 235))
        f_btn = get_font(26, bold=True)
        draw.text((card_x1 + 74, pill_y + 13), "VERIFIED DATA", fill=(255, 255, 255), font=f_btn)
        draw_cursor_arrow(draw, card_x2 - 36, card_y2 - 28)

    # Draw Blue Selection Frame Around Speaker Box Area
    draw_blue_selection_box(draw, sx1, sy1, sx2, sy2, fill_color=(15, 23, 42), border_w=5)
    img.save(png_path)
    return png_path, (sx1, sy1, sx2 - sx1, sy2 - sy1)

# 6. Render Each Scene Segment & Concatenate Cleanly
print("5. Rendering Creators-Suite motion-graphic segments...")
seg_files = []
for idx, sc in enumerate(scene_plan):
    st, en, mode = sc["start"], sc["end"], sc["mode"]
    seg_dur = round(en - st, 3)
    if seg_dur <= 0.1:
        continue
    seg_out = f"seg_{idx}.mp4"

    if mode == "fullscreen_speaker":
        subprocess.run([
            "ffmpeg", "-y", "-ss", str(st), "-t", str(seg_dur), "-i", tight_video,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k", seg_out
        ], check=True)
    else:
        png_path, spk_rect = render_graphic_overlay_png(sc, idx)
        if mode == "fullscreen_kinetic":
            subprocess.run([
                "ffmpeg", "-y", "-ss", str(st), "-t", str(seg_dur), "-i", tight_video,
                "-loop", "1", "-t", str(seg_dur), "-i", png_path,
                "-filter_complex", "[1:v][0:v]scale2ref[bg][ref];[bg]format=yuv420p[outv]",
                "-map", "[outv]", "-map", "0:a",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
                "-c:a", "aac", "-b:a", "128k", seg_out
            ], check=True)
        elif mode == "terminal_dark":
            subprocess.run([
                "ffmpeg", "-y", "-ss", str(st), "-t", str(seg_dur), "-i", tight_video,
                "-loop", "1", "-t", str(seg_dur), "-i", png_path,
                "-filter_complex", "[0:v]boxblur=24:4,eq=brightness=-0.28[bg];[bg][1:v]overlay=0:0,format=yuv420p[outv]",
                "-map", "[outv]", "-map", "0:a",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
                "-c:a", "aac", "-b:a", "128k", seg_out
            ], check=True)
        else:
            # Split-screen: Place speaker cleanly inside the blue-bordered frame on top of the grid canvas
            sx, sy, sw, sh = spk_rect
            pad = 6
            ix, iy, iw, ih = sx + pad, sy + pad, sw - pad * 2, sh - pad * 2
            subprocess.run([
                "ffmpeg", "-y", "-ss", str(st), "-t", str(seg_dur), "-i", tight_video,
                "-loop", "1", "-t", str(seg_dur), "-i", png_path,
                "-filter_complex", (
                    f"[0:v]scale={iw}:{ih}:force_original_aspect_ratio=increase,crop={iw}:{ih}[spk];"
                    f"[1:v][spk]overlay={ix}:{iy},format=yuv420p[outv]"
                ),
                "-map", "[outv]", "-map", "0:a",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
                "-c:a", "aac", "-b:a", "128k", seg_out
            ], check=True)

    seg_files.append(seg_out)

concat_list = f"concat_{post_id}.txt"
with open(concat_list, "w") as cf:
    for sf in seg_files:
        cf.write(f"file '{sf}'\n")

subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list, "-c", "copy", composed_video], check=True)

# 7. Generate Pixel-Exact ASS Subtitles (Clean Typography + Blue Keyword Highlights on Divider)
print("6. Generating clean ASS subtitles with blue keyword highlights...")

def ass_time(sec):
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int((sec - int(sec)) * 100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"

def get_scene_mode_at(t_mid):
    for sc in scene_plan:
        if sc["start"] <= t_mid <= sc["end"]:
            return sc["mode"]
    return "fullscreen_speaker"

def style_caption_words(words_list, is_light_bg):
    # Highlight the longest meaningful word in Royal Blue (#2563EB -> BGR &HEB6325&) or Sky Blue (#38BDF8 -> &HF8BD38&)
    blue_tag = r"{\c&HEB6325&}" if is_light_bg else r"{\c&HF8BD38&}"
    base_tag = r"{\c&H271811&}" if is_light_bg else r"{\c&HFFFFFF&}"
    best_i = -1
    best_len = 3
    for i, w in enumerate(words_list):
        cw = re.sub(r"[^A-Za-z0-9]", "", w)
        if len(cw) > best_len:
            best_len = len(cw)
            best_i = i
    out_parts = []
    for i, w in enumerate(words_list):
        if i == best_i:
            out_parts.append(f"{blue_tag}{w}{base_tag}")
        else:
            out_parts.append(w)
    return " ".join(out_parts)

margin_split = 85 if is_long else 912
margin_full = 85 if is_long else 260
font_sz = 54 if is_long else 60

ass_header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: SplitLight,DejaVu Sans,{font_sz},&H00271811,&H00EB6325,&H00F0F4F4,&H00000000,-1,0,0,0,100,100,0,0,1,3,0,2,40,40,{margin_split},1
Style: FullDark,DejaVu Sans,{font_sz},&H00FFFFFF,&H00F8BD38,&H00111111,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,40,40,{margin_full},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

ass_events = []
for seg in segments:
    clean_words = [w for w in seg["text"].split() if w.lower() not in {"uh", "um", "hmm", "ah", "er"}]
    if not clean_words:
        continue
    total_w = len(clean_words)
    seg_dur = max(0.3, seg["end"] - seg["start"])
    for i in range(0, total_w, 3):
        chunk = clean_words[i:i+3]
        st = seg["start"] + (i / total_w) * seg_dur
        en = seg["start"] + (min(total_w, i + 3) / total_w) * seg_dur
        if en <= st + 0.08:
            continue
        mid_t = (st + en) / 2.0
        sc_mode = get_scene_mode_at(mid_t)
        if sc_mode == "fullscreen_kinetic":
            continue  # Kinetic full-screen text already fills the screen cleanly
        is_light = sc_mode in ("split_card", "split_flow")
        st_name = "SplitLight" if is_light else "FullDark"
        formatted_txt = style_caption_words(chunk, is_light)
        ass_events.append(f"Dialogue: 0,{ass_time(st)},{ass_time(en)},{st_name},,0,0,0,,{formatted_txt}")

with open(ass_file, "w", encoding="utf-8") as af:
    af.write(ass_header + "\n".join(ass_events) + "\n")

# 8. Burn ASS Captions + Loudness Mastering
print("7. Burning captions & exporting final MP4...")
subprocess.run([
    "ffmpeg", "-y", "-i", composed_video,
    "-vf", f"ass={ass_file}",
    "-af", "loudnorm",
    "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
    "-c:a", "aac", "-b:a", "128k",
    out_file
], check=True)

# 9. Upload Final Video to GitHub Releases
print("8. Uploading final video to GitHub Releases...")
gh_headers = {"Authorization": f"token {gh_token}", "Accept": "application/vnd.github.v3+json"}
rel_res = requests.post(
    f"https://api.github.com/repos/{repo}/releases",
    headers=gh_headers,
    json={"tag_name": f"v-{post_id}", "name": f"Video {post_id}"}
)
if rel_res.status_code not in [200, 201]:
    rel_res = requests.get(f"https://api.github.com/repos/{repo}/releases/tags/v-{post_id}", headers=gh_headers)

rel_json = rel_res.json()
if "upload_url" not in rel_json:
    raise RuntimeError(f"GitHub Release creation failed: {rel_json}")

upload_url = rel_json["upload_url"].split("{")[0]
with open(out_file, "rb") as vf:
    up_res = requests.post(
        f"{upload_url}?name={out_file}",
        headers={"Authorization": f"token {gh_token}", "Content-Type": "video/mp4"},
        data=vf
    )
up_json = up_res.json()
if "browser_download_url" not in up_json:
    raise RuntimeError(f"GitHub asset upload failed: {up_json}")

edited_cdn_url = up_json["browser_download_url"]

# 10. Notify WordPress Dashboard over IPv4
payload_dict = {
    "secret": wp_secret,
    "post_id": post_id,
    "edited_url": edited_cdn_url,
    "broll_count": sum(1 for s in scene_plan if s["mode"] != "fullscreen_speaker")
}
cb_ok = False
try:
    cb_res = requests.post(
        wp_callback,
        headers={"User-Agent": BROWSER_HEADERS["User-Agent"], "Content-Type": "application/json"},
        json=payload_dict,
        timeout=20
    )
    print("Callback HTTP status:", cb_res.status_code)
    cb_ok = (200 <= cb_res.status_code < 300)
except Exception as cb_err:
    print("Python callback warning, trying curl -4:", cb_err)

if not cb_ok:
    subprocess.run([
        "curl", "-4", "-sS", "-X", "POST",
        "-H", "Content-Type: application/json",
        "-A", BROWSER_HEADERS["User-Agent"],
        "-d", json.dumps(payload_dict),
        wp_callback
    ], check=False)

print("SUCCESS:", edited_cdn_url)
