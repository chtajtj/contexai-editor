import os, re, json, wave, subprocess, requests
import numpy as np
from faster_whisper import WhisperModel

post_id = os.environ["POST_ID"]
topic = os.environ.get("TOPIC", "Technology News")[:100]
script_text = os.environ.get("SCRIPT_TEXT", topic)
video_format = os.environ.get("VIDEO_FORMAT", "short").strip().lower()
raw_url = os.environ["RAW_URL"]
wp_callback = os.environ["WP_CALLBACK"]
wp_secret = os.environ["WP_SECRET"]
groq_key = os.environ.get("GROQ_API_KEY", "").strip()
pixabay_key = os.environ.get("PIXABAY_API_KEY", "").strip()
gh_token = os.environ["GH_TOKEN"]
repo = os.environ["REPO_NAME"]

is_long = (video_format == "long")
W, H = (1920, 1080) if is_long else (1080, 1920)
broll_w = W
broll_h = H if is_long else (H // 2)  # Long: 1920x1080 | Short: 1080x960 (top half)

# Compliant User-Agent so Wikimedia & Pixabay do not block requests
API_HEADERS = {
    "User-Agent": "BrolfyAIStudio/2.0 (https://brolfyai.site; admin@brolfyai.site)",
    "Accept": "application/json"
}

raw_file = f"raw_{post_id}.mp4"
wav_file = f"audio_{post_id}.wav"
srt_file = f"subs_{post_id}.srt"
broll_composed = f"broll_{post_id}.mp4"
out_file = f"edited_{post_id}.mp4"

# 1. Download Raw Video
print(f"1. Downloading raw video ({video_format.upper()} {W}x{H})...")
r = requests.get(raw_url, headers=API_HEADERS, stream=True)
with open(raw_file, "wb") as f:
    for chunk in r.iter_content(chunk_size=8192):
        f.write(chunk)

# Extract clean 16kHz mono WAV via FFmpeg
subprocess.run(["ffmpeg", "-y", "-i", raw_file, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", wav_file], check=True)

# Get video duration
dur_cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", raw_file]
duration = float(subprocess.check_output(dur_cmd).decode().strip())
print(f"Video duration: {duration:.2f}s")

num_clips = max(3, min(6, int(duration // 10)))

# 2. Generate Smart English B-Roll Keywords via Groq AI
print(f"2. Generating {num_clips} B-roll keywords...")
keywords = ["artificial intelligence", "microchip technology", "data server", "digital network", "futuristic screen", "computer code"][:num_clips]
if groq_key:
    try:
        groq_res = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {"role": "system", "content": f"Return ONLY a valid JSON array of {num_clips} simple 2-word English visual search queries for stock footage matching the script. Example: [\"computer chip\", \"data center\", \"ai robot\"]"},
                    {"role": "user", "content": f"Topic: {topic}. Script: {script_text[:800]}"}
                ],
                "temperature": 0.3
            },
            timeout=15
        )
        res_json = groq_res.json()
        if "choices" in res_json:
            raw_kw = res_json["choices"][0]["message"]["content"].strip()
            s_i, e_i = raw_kw.find("["), raw_kw.rfind("]") + 1
            if s_i != -1 and e_i != -1:
                parsed = json.loads(raw_kw[s_i:e_i])
                if isinstance(parsed, list) and len(parsed) > 0:
                    keywords = parsed[:num_clips]
    except Exception as e:
        print("Groq keyword fallback used:", e)

print("B-Roll Keywords:", keywords)

# 3. Fetch Stock Video OR Motion Graphic Clip (4-Layer Guaranteed Pipeline)
def build_normalized_broll(query, idx):
    final_clip = f"norm_br_{idx}.mp4"
    raw_vid = f"dl_vid_{idx}.mp4"
    raw_img = f"dl_img_{idx}.jpg"

    # Attempt A: Pixabay Stock Video (without strict orientation filter so hits never return 0)
    if pixabay_key:
        for q_try in [query, "technology", "abstract"]:
            try:
                px = requests.get(
                    "https://pixabay.com/api/videos/",
                    headers=API_HEADERS,
                    params={"key": pixabay_key, "q": q_try, "per_page": 6},
                    timeout=15
                )
                print(f"Pixabay video status ({q_try}): {px.status_code}")
                if px.status_code == 200:
                    hits = px.json().get("hits", [])
                    if hits:
                        pick = hits[idx % len(hits)]
                        vids = pick.get("videos", {})
                        link = vids.get("medium", {}).get("url") or vids.get("small", {}).get("url")
                        if link:
                            vr = requests.get(link, headers=API_HEADERS, stream=True, timeout=20)
                            if vr.status_code == 200:
                                with open(raw_vid, "wb") as bf:
                                    for ch in vr.iter_content(chunk_size=8192):
                                        bf.write(ch)
                                if os.path.getsize(raw_vid) > 40000:
                                    subprocess.run([
                                        "ffmpeg", "-y", "-stream_loop", "-1", "-i", raw_vid,
                                        "-t", "4", "-r", "30",
                                        "-vf", f"scale={broll_w}:{broll_h}:force_original_aspect_ratio=increase,crop={broll_w}:{broll_h},setsar=1,format=yuv420p",
                                        "-an", "-c:v", "libx264", "-preset", "fast", final_clip
                                    ], check=True)
                                    print(f"B-Roll {idx+1} (Pixabay Video): {q_try}")
                                    return final_clip
            except Exception as e:
                print(f"Pixabay video skip ({q_try}):", e)
    else:
        print("PIXABAY_API_KEY is empty in GitHub Secrets.")

    # Attempt B: Pixabay High-Res Image -> Ken Burns Motion Graphic
    if pixabay_key:
        for q_try in [query, "technology"]:
            try:
                px_img = requests.get(
                    "https://pixabay.com/api/",
                    headers=API_HEADERS,
                    params={"key": pixabay_key, "q": q_try, "image_type": "photo", "per_page": 6},
                    timeout=15
                )
                if px_img.status_code == 200:
                    hits = px_img.json().get("hits", [])
                    if hits:
                        img_url = hits[idx % len(hits)].get("largeImageURL")
                        if img_url:
                            ir = requests.get(img_url, headers=API_HEADERS, timeout=15)
                            if ir.status_code == 200 and len(ir.content) > 20000:
                                with open(raw_img, "wb") as imf:
                                    imf.write(ir.content)
                                subprocess.run([
                                    "ffmpeg", "-y", "-loop", "1", "-i", raw_img,
                                    "-vf", f"scale=1920:-1,zoompan=z='min(zoom+0.002,1.25)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=120:s={broll_w}x{broll_h}:fps=30,format=yuv420p",
                                    "-t", "4", "-c:v", "libx264", "-preset", "fast", final_clip
                                ], check=True)
                                print(f"B-Roll {idx+1} (Pixabay Motion Graphic): {q_try}")
                                return final_clip
            except Exception as e:
                print(f"Pixabay image skip ({q_try}):", e)

    # Attempt C: Wikimedia Commons Image -> Ken Burns Motion Graphic (Compliant User-Agent)
    for q_try in [query, "computer processor", "artificial intelligence", "data center"]:
        try:
            wm = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                headers=API_HEADERS,
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": f"filetype:bitmap {q_try}",
                    "gsrnamespace": 6,
                    "gsrlimit": 6,
                    "prop": "imageinfo",
                    "iiprop": "url|size",
                    "iiurlwidth": 1280,
                    "format": "json"
                },
                timeout=15
            )
            print(f"Wikimedia status ({q_try}): {wm.status_code}")
            if wm.status_code == 200:
                pages = list(wm.json().get("query", {}).get("pages", {}).values())
                if pages:
                    pick = pages[idx % len(pages)]
                    ii = pick.get("imageinfo", [{}])[0]
                    img_url = ii.get("thumburl") or ii.get("url", "")
                    if img_url:
                        ir = requests.get(img_url, headers=API_HEADERS, timeout=15)
                        if ir.status_code == 200 and len(ir.content) > 15000:
                            with open(raw_img, "wb") as imf:
                                imf.write(ir.content)
                            subprocess.run([
                                "ffmpeg", "-y", "-loop", "1", "-i", raw_img,
                                "-vf", f"scale=1920:-1,zoompan=z='min(zoom+0.002,1.25)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=120:s={broll_w}x{broll_h}:fps=30,format=yuv420p",
                                "-t", "4", "-c:v", "libx264", "-preset", "fast", final_clip
                            ], check=True)
                            print(f"B-Roll {idx+1} (Wikimedia Motion Graphic): {q_try}")
                            return final_clip
        except Exception as e:
            print(f"Wikimedia image skip ({q_try}):", e)

    # Attempt D: Built-in Kinetic Motion-Graphic Title Card (Zero external dependency)
    clean_label = re.sub(r"[^A-Za-z0-9 ]+", "", query).strip().upper()[:24] or "AI INSIGHT"
    box_h = 160
    box_y = (broll_h - box_h) // 2
    font_sz = 52 if is_long else 44
    vf_card = (
        f"drawbox=x=60:y={box_y}:w={broll_w - 120}:h={box_h}:color=#1d4ed8@0.92:t=fill,"
        f"drawbox=x=60:y={box_y}:w=14:h={box_h}:color=#38bdf8@1.0:t=fill,"
        f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
        f"text='{clean_label}':fontcolor=white:fontsize={font_sz}:x=(w-text_w)/2:y=(h-text_h)/2,"
        f"format=yuv420p"
    )
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", f"color=c=#0f172a:s={broll_w}x{broll_h}:d=4:r=30",
        "-vf", vf_card,
        "-t", "4", "-c:v", "libx264", "-preset", "fast", final_clip
    ], check=True)
    print(f"B-Roll {idx+1} (Built-in Motion Card): {clean_label}")
    return final_clip

broll_files = []
for idx, kw in enumerate(keywords):
    clip_path = build_normalized_broll(kw, idx)
    if clip_path and os.path.exists(clip_path):
        broll_files.append(clip_path)

print(f"Total ready B-roll clips: {len(broll_files)}")

# 4. Composite B-Roll: Short = Top-Half Split-Screen | Long = Full-Screen
if len(broll_files) > 0 and duration >= 6:
    print(f"3. Compositing {len(broll_files)} B-roll clips ({'Full Screen' if is_long else 'Top-Half Split Screen'})...")
    inputs = ["-i", raw_file]
    for bf in broll_files:
        inputs.extend(["-i", bf])

    if is_long:
        filter_parts = [
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1[base]"
        ]
        last_label = "base"
        interval = duration / (len(broll_files) + 1)
        for i, bf in enumerate(broll_files):
            start_t = round(max(1.5, interval * (i + 1) - 1.8), 2)
            end_t = round(min(duration - 0.5, start_t + 3.8), 2)
            if end_t > start_t + 0.5:
                filter_parts.append(f"[{i+1}:v]setpts=PTS-STARTPTS+{start_t}/TB[br{i}]")
                filter_parts.append(f"[{last_label}][br{i}]overlay=0:0:enable='between(t,{start_t},{end_t})'[tmp{i}]")
                last_label = f"tmp{i}"
    else:
        half_h = H // 2  # 960px
        filter_parts = [
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1,split=2[base][cam_src]",
            f"[cam_src]crop={W}:{half_h}:0:{H//4}[cam_bot]"
        ]
        last_label = "base"
        interval = duration / (len(broll_files) + 1)
        for i, bf in enumerate(broll_files):
            start_t = round(max(1.5, interval * (i + 1) - 1.8), 2)
            end_t = round(min(duration - 0.5, start_t + 3.8), 2)
            if end_t > start_t + 0.5:
                filter_parts.append(f"[{last_label}][cam_bot]overlay=0:{half_h}:enable='between(t,{start_t},{end_t})'[spk{i}]")
                filter_parts.append(f"[{i+1}:v]setpts=PTS-STARTPTS+{start_t}/TB[br{i}]")
                filter_parts.append(f"[spk{i}][br{i}]overlay=0:0:enable='between(t,{start_t},{end_t})'[tmp{i}]")
                last_label = f"tmp{i}"

    filter_complex = ";".join(filter_parts)
    broll_cmd = [
        "ffmpeg", "-y", *inputs,
        "-filter_complex", filter_complex,
        "-map", f"[{last_label}]", "-map", "0:a?",
        "-t", str(duration),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", broll_composed
    ]
    subprocess.run(broll_cmd, check=True)
    working_video = broll_composed
else:
    std_cmd = [
        "ffmpeg", "-y", "-i", raw_file,
        "-vf", f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", broll_composed
    ]
    subprocess.run(std_cmd, check=True)
    working_video = broll_composed

# 5. Generate English-Only 3-Word AI Subtitles (task="translate" forces English output)
print("4. Generating English-only AI captions...")
with wave.open(wav_file, "rb") as wf:
    frames = wf.readframes(wf.getnframes())
    audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

model = WhisperModel("base", device="cpu", compute_type="int8")
segments, _ = model.transcribe(audio_np, task="translate", beam_size=5, word_timestamps=True)

def fmt_time(sec):
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int((sec - int(sec)) * 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

caption_chunks = []
for seg in segments:
    words = getattr(seg, "words", None) or []
    if len(words) > 0:
        for i in range(0, len(words), 3):
            group = words[i:i+3]
            txt = " ".join(w.word.strip() for w in group).strip().upper()
            if txt:
                caption_chunks.append((group[0].start, group[-1].end, txt))
    else:
        raw_words = seg.text.strip().split()
        if raw_words:
            step = (seg.end - seg.start) / max(1, (len(raw_words) + 2) // 3)
            for idx, i in enumerate(range(0, len(raw_words), 3)):
                txt = " ".join(raw_words[i:i+3]).upper()
                st = seg.start + idx * step
                en = min(seg.end, st + step)
                caption_chunks.append((st, en, txt))

with open(srt_file, "w", encoding="utf-8") as srt:
    for i, (st, en, txt) in enumerate(caption_chunks, start=1):
        srt.write(f"{i}\n{fmt_time(st)} --> {fmt_time(en)}\n{txt}\n\n")

# 6. Burn Clean English Captions + Audio Mastering
print("5. Burning captions & exporting final MP4...")
font_size = 13 if is_long else 11
margin_v = 35 if is_long else 75
style = f"FontName=DejaVu Sans,FontSize={font_size},Bold=1,PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BackColour=&H80000000,BorderStyle=3,Outline=2,Alignment=2,MarginV={margin_v}"

final_cmd = [
    "ffmpeg", "-y", "-i", working_video,
    "-vf", f"subtitles={srt_file}:force_style='{style}'",
    "-af", "loudnorm",
    "-c:v", "libx264", "-preset", "fast", "-crf", "22",
    "-c:a", "aac", "-b:a", "128k",
    out_file
]
subprocess.run(final_cmd, check=True)

# 7. Upload Edited Video to GitHub Releases
print("6. Uploading final video to GitHub Releases...")
headers = {"Authorization": f"token {gh_token}", "Accept": "application/vnd.github.v3+json"}
rel_res = requests.post(
    f"https://api.github.com/repos/{repo}/releases",
    headers=headers,
    json={"tag_name": f"v-{post_id}", "name": f"Video {post_id}"}
)
if rel_res.status_code not in [200, 201]:
    rel_res = requests.get(f"https://api.github.com/repos/{repo}/releases/tags/v-{post_id}", headers=headers)

upload_url = rel_res.json()["upload_url"].split("{")[0]
with open(out_file, "rb") as vf:
    up_res = requests.post(
        f"{upload_url}?name={out_file}",
        headers={"Authorization": f"token {gh_token}", "Content-Type": "video/mp4"},
        data=vf
    )
edited_cdn_url = up_res.json()["browser_download_url"]

# 8. Send Final Link & B-Roll Count Back to WordPress
requests.post(wp_callback, json={
    "secret": wp_secret,
    "post_id": post_id,
    "edited_url": edited_cdn_url,
    "broll_count": len(broll_files)
})
print("SUCCESS:", edited_cdn_url)
