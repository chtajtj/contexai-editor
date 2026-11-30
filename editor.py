import os, json, wave, subprocess, requests
import numpy as np
from faster_whisper import WhisperModel

post_id = os.environ["POST_ID"]
topic = os.environ.get("TOPIC", "Technology News")
script_text = os.environ.get("SCRIPT_TEXT", topic)
video_format = os.environ.get("VIDEO_FORMAT", "short").strip().lower()  # 'short' or 'long'
raw_url = os.environ["RAW_URL"]
wp_callback = os.environ["WP_CALLBACK"]
wp_secret = os.environ["WP_SECRET"]
groq_key = os.environ.get("GROQ_API_KEY", "").strip()
pixabay_key = os.environ.get("PIXABAY_API_KEY", "").strip()
gh_token = os.environ["GH_TOKEN"]
repo = os.environ["REPO_NAME"]

is_long = (video_format == "long")
W, H = (1920, 1080) if is_long else (1080, 1920)

raw_file = f"raw_{post_id}.mp4"
wav_file = f"audio_{post_id}.wav"
srt_file = f"subs_{post_id}.srt"
broll_composed = f"broll_{post_id}.mp4"
out_file = f"edited_{post_id}.mp4"

# 1. Download Raw Video from WordPress
print(f"1. Downloading raw video (Format: {video_format.upper()} {W}x{H})...")
r = requests.get(raw_url, stream=True)
with open(raw_file, "wb") as f:
    for chunk in r.iter_content(chunk_size=8192):
        f.write(chunk)

# Extract clean 16kHz mono WAV via FFmpeg
subprocess.run(["ffmpeg", "-y", "-i", raw_file, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", wav_file], check=True)

# Get video duration
dur_cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", raw_file]
duration = float(subprocess.check_output(dur_cmd).decode().strip())
print(f"Video duration: {duration:.2f}s")

# 2. Ask Groq AI for 3 Exact 2-Word B-Roll Search Queries
print("2. Generating smart B-roll keywords via Groq...")
keywords = ["artificial intelligence", "technology network", "digital future"]
if groq_key:
    try:
        groq_res = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {"role": "system", "content": "Return ONLY a valid JSON array of 3 simple 2-word English stock video search queries matching the topic. Example: [\"computer code\", \"smartphone user\", \"data center\"]"},
                    {"role": "user", "content": f"Topic: {topic}. Script: {script_text[:600]}"}
                ],
                "temperature": 0.3
            },
            timeout=15
        )
        res_json = groq_res.json()
        if "choices" in res_json:
            raw_kw = res_json["choices"][0]["message"]["content"].strip()
            start_idx = raw_kw.find("[")
            end_idx = raw_kw.rfind("]") + 1
            if start_idx != -1 and end_idx != -1:
                keywords = json.loads(raw_kw[start_idx:end_idx])[:3]
    except Exception as e:
        print("Groq keyword fallback used:", e)

print("B-Roll Keywords:", keywords)

# 3. Download HD B-Roll Clips from Pixabay
broll_files = []
if not pixabay_key:
    print("WARNING: PIXABAY_API_KEY secret is empty!")
else:
    for idx, kw in enumerate(keywords):
        try:
            px_res = requests.get(
                "https://pixabay.com/api/videos/",
                params={"key": pixabay_key, "q": kw, "per_page": 3},
                timeout=15
            )
            hits = px_res.json().get("hits", [])
            if not hits:
                # Fallback generic search if specific query returns 0 hits
                px_res = requests.get(
                    "https://pixabay.com/api/videos/",
                    params={"key": pixabay_key, "q": "technology", "per_page": 3},
                    timeout=15
                )
                hits = px_res.json().get("hits", [])
            if hits:
                vids = hits[0].get("videos", {})
                dl_link = vids.get("medium", {}).get("url") or vids.get("small", {}).get("url")
                if dl_link:
                    b_path = f"br_{idx}.mp4"
                    vr = requests.get(dl_link, stream=True)
                    with open(b_path, "wb") as bf:
                        for chunk in vr.iter_content(chunk_size=8192):
                            bf.write(chunk)
                    broll_files.append(b_path)
                    print(f"Downloaded B-roll {idx+1}: {kw}")
        except Exception as e:
            print(f"Pixabay error for {kw}:", e)

# 4. Overlay B-Roll Clips (Long = Full Screen, Short = Top Half Screen)
working_video = raw_file
if len(broll_files) > 0 and duration >= 8:
    print(f"3. Overlaying {len(broll_files)} B-roll clips ({'Full Screen' if is_long else 'Top Half Screen'})...")
    inputs = ["-i", raw_file]
    for bf in broll_files:
        inputs.extend(["-stream_loop", "-1", "-i", bf])

    # Fit main camera video without excessive zoom/crop
    filter_parts = [
        f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[base]"
    ]
    last_label = "base"

    broll_w = W
    broll_h = H if is_long else (H // 2)  # Long = 1920x1080 full, Short = 1080x960 top half

    interval = duration / (len(broll_files) + 1)
    for i, bf in enumerate(broll_files):
        start_t = round(max(1.5, interval * (i + 1) - 1.5), 2)
        end_t = round(min(duration - 0.5, start_t + 3.5), 2)
        if end_t > start_t + 0.5:
            v_in = f"[{i+1}:v]"
            v_scaled = f"[br{i}]"
            v_out = f"[tmp{i}]"
            filter_parts.append(f"{v_in}scale={broll_w}:{broll_h}:force_original_aspect_ratio=increase,crop={broll_w}:{broll_h},setsar=1{v_scaled}")
            filter_parts.append(f"[{last_label}]{v_scaled}overlay=0:0:enable='between(t,{start_t},{end_t})'{v_out}")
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
    # Still standardize orientation/padding even if video < 8s
    std_cmd = [
        "ffmpeg", "-y", "-i", raw_file,
        "-vf", f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", broll_composed
    ]
    subprocess.run(std_cmd, check=True)
    working_video = broll_composed

# 5. Load WAV directly as NumPy array (bypasses PyAV bug)
print("4. Generating AI captions...")
with wave.open(wav_file, "rb") as wf:
    frames = wf.readframes(wf.getnframes())
    audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

model = WhisperModel("base", device="cpu", compute_type="int8")
segments, _ = model.transcribe(audio_np, beam_size=5)

def fmt_time(sec):
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int((sec - int(sec)) * 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

with open(srt_file, "w", encoding="utf-8") as srt:
    for i, seg in enumerate(segments, start=1):
        srt.write(f"{i}\n{fmt_time(seg.start)} --> {fmt_time(seg.end)}\n{seg.text.strip().upper()}\n\n")

# 6. Burn Captions + Loudness Boost
print("5. Burning captions & exporting final MP4...")
font_size = 16 if is_long else 14
margin_v = 35 if is_long else 60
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
