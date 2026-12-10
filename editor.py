import os, json, wave, subprocess, requests
import numpy as np
from faster_whisper import WhisperModel

post_id = os.environ["POST_ID"]
topic = os.environ.get("TOPIC", "Technology News")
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
UA_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BrolfyAI-Editor/1.0"}

raw_file = f"raw_{post_id}.mp4"
wav_file = f"audio_{post_id}.wav"
srt_file = f"subs_{post_id}.srt"
broll_composed = f"broll_{post_id}.mp4"
out_file = f"edited_{post_id}.mp4"

# 1. Download Raw Video from WordPress
print(f"1. Downloading raw video ({video_format.upper()} {W}x{H})...")
r = requests.get(raw_url, headers=UA_HEADERS, stream=True)
with open(raw_file, "wb") as f:
    for chunk in r.iter_content(chunk_size=8192):
        f.write(chunk)

# Extract clean 16kHz mono WAV via FFmpeg
subprocess.run(["ffmpeg", "-y", "-i", raw_file, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", wav_file], check=True)

# Get video duration
dur_cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", raw_file]
duration = float(subprocess.check_output(dur_cmd).decode().strip())
print(f"Video duration: {duration:.2f}s")

# Calculate how many B-roll clips to place (1 clip every ~12 seconds, minimum 3, max 6)
num_clips = max(3, min(6, int(duration // 12)))

# 2. Generate Smart 2-Word B-Roll Keywords via Groq AI
print(f"2. Generating {num_clips} B-roll keywords...")
keywords = ["artificial intelligence", "technology network", "digital screen", "data center", "future city", "smartphone tech"][:num_clips]
if groq_key:
    try:
        groq_res = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {"role": "system", "content": f"Return ONLY a valid JSON array of {num_clips} simple 2-word English stock video search queries matching the topic. Example: [\"computer code\", \"power plant\", \"ai robot\"]"},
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

# 3. Download HD B-Roll Clips (Pixabay Primary + Wikimedia Free Fallback)
def fetch_broll_clip(query, out_path):
    # Try Pixabay first
    if pixabay_key:
        for q_try in [query, "technology"]:
            try:
                px = requests.get(
                    "https://pixabay.com/api/videos/",
                    headers=UA_HEADERS,
                    params={"key": pixabay_key, "q": q_try, "per_page": 5},
                    timeout=15
                )
                if px.status_code == 200:
                    hits = px.json().get("hits", [])
                    if hits:
                        vids = hits[0].get("videos", {})
                        link = vids.get("medium", {}).get("url") or vids.get("small", {}).get("url")
                        if link:
                            vr = requests.get(link, headers=UA_HEADERS, stream=True, timeout=20)
                            if vr.status_code == 200:
                                with open(out_path, "wb") as bf:
                                    for ch in vr.iter_content(chunk_size=8192):
                                        bf.write(ch)
                                if os.path.getsize(out_path) > 50000:
                                    return True
            except Exception as e:
                print(f"Pixabay attempt failed ({q_try}):", e)

    # Fallback: Wikimedia Commons Free HD Video API (No API key needed)
    try:
        wm = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            headers=UA_HEADERS,
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f"filetype:video {query}",
                "gsrnamespace": 6,
                "gsrlimit": 5,
                "prop": "imageinfo",
                "iiprop": "url|size",
                "format": "json"
            },
            timeout=15
        )
        pages = wm.json().get("query", {}).get("pages", {})
        for p in pages.values():
            ii = p.get("imageinfo", [{}])[0]
            v_url = ii.get("url", "")
            if v_url.endswith((".webm", ".mp4")) and ii.get("size", 0) < 25000000:
                vr = requests.get(v_url, headers=UA_HEADERS, stream=True, timeout=25)
                if vr.status_code == 200:
                    with open(out_path, "wb") as bf:
                        for ch in vr.iter_content(chunk_size=8192):
                            bf.write(ch)
                    if os.path.getsize(out_path) > 50000:
                        return True
    except Exception as e:
        print(f"Wikimedia fallback failed ({query}):", e)
    return False

broll_files = []
for idx, kw in enumerate(keywords):
    b_path = f"br_{idx}.mp4"
    if fetch_broll_clip(kw, b_path):
        broll_files.append(b_path)
        print(f"Downloaded B-Roll {idx+1}: {kw}")

# 4. Compose Video: Short = Top-Half Split-Screen B-Roll | Long = Full-Screen B-Roll
if len(broll_files) > 0 and duration >= 6:
    print(f"3. Applying {len(broll_files)} B-roll overlays ({'Full Screen' if is_long else 'Top-Half Split Screen'})...")
    inputs = ["-i", raw_file]
    for bf in broll_files:
        inputs.extend(["-stream_loop", "-1", "-i", bf])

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
                filter_parts.append(f"[{i+1}:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1[br{i}]")
                filter_parts.append(f"[{last_label}][br{i}]overlay=0:0:enable='between(t,{start_t},{end_t})'[tmp{i}]")
                last_label = f"tmp{i}"
    else:
        # Short/Reel: Split camera into full-screen base + bottom-half framed speaker during B-roll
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
                # Place speaker in bottom half (y=960) and B-roll in top half (y=0)
                filter_parts.append(f"[{last_label}][cam_bot]overlay=0:{half_h}:enable='between(t,{start_t},{end_t})'[spk{i}]")
                filter_parts.append(f"[{i+1}:v]scale={W}:{half_h}:force_original_aspect_ratio=increase,crop={W}:{half_h},setsar=1[br{i}]")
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

# 5. Generate Short 3-Word AI Subtitles (Never covers face)
print("4. Generating 3-word AI captions...")
with wave.open(wav_file, "rb") as wf:
    frames = wf.readframes(wf.getnframes())
    audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

model = WhisperModel("base", device="cpu", compute_type="int8")
segments, _ = model.transcribe(audio_np, beam_size=5, word_timestamps=True)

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

# 6. Burn Clean Captions + Loudness Boost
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

# 8. Send Final Link Back to WordPress Dashboard
requests.post(wp_callback, json={
    "secret": wp_secret,
    "post_id": post_id,
    "edited_url": edited_cdn_url
})
print("SUCCESS:", edited_cdn_url)
