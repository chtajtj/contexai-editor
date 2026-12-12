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
broll_h = H if is_long else (H // 2)  # Long: 1920x1080 | Short: 1080x960 (top half above head)

API_HEADERS = {
    "User-Agent": "BrolfyAIStudio/2.2 (https://brolfyai.site; admin@brolfyai.site)",
    "Accept": "application/json"
}

raw_file = f"raw_{post_id}.mp4"
cfr_file = f"cfr_{post_id}.mp4"
raw_wav = f"raw_audio_{post_id}.wav"
tight_video = f"tight_{post_id}.mp4"
tight_wav = f"tight_audio_{post_id}.wav"
srt_file = f"subs_{post_id}.srt"
broll_composed = f"broll_{post_id}.mp4"
out_file = f"edited_{post_id}.mp4"

# Clean context prompt so Whisper transcribes technical terms & numbers accurately
clean_script_context = re.sub(r"\s+", " ", f"{topic}. {script_text}").strip()[:450]

# 1. Download & Normalize Raw Video to Constant 30fps
print(f"1. Downloading & normalizing raw video ({video_format.upper()} {W}x{H})...")
r = requests.get(raw_url, headers=API_HEADERS, stream=True)
with open(raw_file, "wb") as f:
    for chunk in r.iter_content(chunk_size=8192):
        f.write(chunk)

subprocess.run([
    "ffmpeg", "-y", "-i", raw_file,
    "-vf", f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1,format=yuv420p",
    "-r", "30", "-vsync", "cfr",
    "-c:v", "libx264", "-preset", "fast", "-crf", "21",
    "-c:a", "aac", "-ar", "44100", "-ac", "2",
    cfr_file
], check=True)

dur_cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", cfr_file]
raw_duration = float(subprocess.check_output(dur_cmd).decode().strip())
print(f"Original duration: {raw_duration:.2f}s")

# 2. Auto Jump-Cut: Remove Pauses (>0.45s) & Fillers (hmm, ahh, um, uh)
print("2. Detecting speech & cutting pauses/fillers...")
subprocess.run(["ffmpeg", "-y", "-i", cfr_file, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", raw_wav], check=True)

with wave.open(raw_wav, "rb") as wf:
    frames = wf.readframes(wf.getnframes())
    raw_audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

model = WhisperModel("base", device="cpu", compute_type="int8")
raw_segments, _ = model.transcribe(
    raw_audio_np,
    task="translate",
    beam_size=5,
    word_timestamps=True,
    initial_prompt=clean_script_context
)

FILLERS = {"uh", "um", "umm", "uhh", "hmm", "hmmm", "ah", "ahh", "er", "erm", "huh", "mm", "mmm"}
speech_intervals = []

for seg in raw_segments:
    words = getattr(seg, "words", None) or []
    if words:
        for w in words:
            clean_w = re.sub(r"[^a-zA-Z]", "", w.word).lower()
            if clean_w and clean_w not in FILLERS:
                speech_intervals.append([max(0.0, w.start - 0.08), min(raw_duration, w.end + 0.10)])
    else:
        if seg.text.strip():
            speech_intervals.append([max(0.0, seg.start - 0.08), min(raw_duration, seg.end + 0.10)])

merged_cuts = []
for st, en in speech_intervals:
    if en <= st + 0.05:
        continue
    if not merged_cuts:
        merged_cuts.append([st, en])
    else:
        if st - merged_cuts[-1][1] < 0.45:
            merged_cuts[-1][1] = max(merged_cuts[-1][1], en)
        else:
            merged_cuts.append([st, en])

if 1 <= len(merged_cuts) <= 45:
    print(f"Cutting video into {len(merged_cuts)} tight speech clips...")
    fc_lines = []
    concat_in = []
    for idx, (st, en) in enumerate(merged_cuts):
        fc_lines.append(f"[0:v]trim=start={st:.3f}:end={en:.3f},setpts=PTS-STARTPTS[v{idx}];")
        fc_lines.append(f"[0:a]atrim=start={st:.3f}:end={en:.3f},asetpts=PTS-STARTPTS[a{idx}];")
        concat_in.append(f"[v{idx}][a{idx}]")
    fc_lines.append(f"{''.join(concat_in)}concat=n={len(merged_cuts)}:v=1:a=1[outv][outa]")

    subprocess.run([
        "ffmpeg", "-y", "-i", cfr_file,
        "-filter_complex", "".join(fc_lines),
        "-map", "[outv]", "-map", "[outa]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k",
        tight_video
    ], check=True)
else:
    tight_video = cfr_file

dur_cmd2 = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", tight_video]
duration = float(subprocess.check_output(dur_cmd2).decode().strip())
print(f"Tightened duration: {duration:.2f}s")

# 3. Transcribe Tightened Audio for Exact English Captions
print("3. Generating exact English captions...")
subprocess.run(["ffmpeg", "-y", "-i", tight_video, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tight_wav], check=True)
with wave.open(tight_wav, "rb") as wf:
    frames = wf.readframes(wf.getnframes())
    tight_audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

segments, _ = model.transcribe(
    tight_audio_np,
    task="translate",
    beam_size=5,
    word_timestamps=True,
    initial_prompt=clean_script_context
)
segments = list(segments)

def fmt_time(sec):
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int((sec - int(sec)) * 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

caption_chunks = []
for seg in segments:
    words = getattr(seg, "words", None) or []
    if words:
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

# 4. Scene-by-Scene Script & Speech Keyword Matcher (AI + Smart Rule Fallback)
def extract_smart_scene_visual(text_snippet, slot_index):
    t = text_snippet.lower()
    # Map spoken/script concepts to clean visual stock queries (never "train")
    rules = [
        (["gpu", "chip", "nvidia", "tsmc", "silicon", "processor", "semiconductor", "taiwan"], "computer microchip", "AI CHIP POWER"),
        (["water", "paani", "bottle", "cooling", "liter", "litre", "electricity", "bijli", "power"], "water bottle", "AI ENERGY & WATER"),
        (["rupee", "rupees", "dollar", "money", "expensive", "cost", "price", "billion", "65", "40"], "money finance", "AI COMPUTE COST"),
        (["server", "data center", "cloud", "compute", "supercomputer", "network"], "server room", "AI DATA CENTERS"),
        (["china", "america", "us ", "india", "government", "sarkar", "ban", "restrict", "race"], "digital globe", "GLOBAL AI RACE"),
        (["phone", "mobile", "app", "video", "reel", "social", "youtube", "instagram"], "smartphone screen", "MOBILE AI"),
        (["robot", "human", "future", "chatgpt", "openai", "prompt"], "futuristic robot", "NEXT-GEN AI")
    ]
    matched = []
    for triggers, q, head in rules:
        if any(w in t for w in triggers):
            matched.append((q, head))
    if matched:
        return matched[slot_index % len(matched)]
    defaults = [
        ("computer microchip", "AI HARDWARE"),
        ("server room", "CLOUD COMPUTE"),
        ("futuristic technology", "AI INNOVATION"),
        ("digital network", "TECH INSIGHT")
    ]
    return defaults[slot_index % len(defaults)]

num_clips = max(3, min(6, int(duration // 9)))
interval = duration / (num_clips + 1)
scene_slots = []

# Divide both spoken translation and original script into matching chunks
script_words = script_text.split()
chunk_len = max(1, len(script_words) // num_clips)

for i in range(num_clips):
    start_t = round(max(1.2, interval * (i + 1) - 1.6), 2)
    end_t = round(min(duration - 0.5, start_t + 3.6), 2)
    spoken_window = " ".join(
        seg.text.strip() for seg in segments
        if seg.end >= (start_t - 2.0) and seg.start <= (end_t + 2.0)
    ).strip()
    script_slice = " ".join(script_words[i * chunk_len : (i + 1) * chunk_len]).strip()
    combined_context = f"{spoken_window} | {script_slice}".strip(" |")
    scene_slots.append({"start": start_t, "end": end_t, "context": combined_context or topic})

print(f"4. Matching {num_clips} B-roll visuals directly to script scenes...")
scene_queries = []
for idx, s in enumerate(scene_slots):
    q_def, h_def = extract_smart_scene_visual(s["context"], idx)
    scene_queries.append({"query": q_def, "headline": h_def})

if groq_key:
    try:
        scenes_prompt = "\n".join([f"Scene {i+1}: \"{s['context'][:260]}\"" for i, s in enumerate(scene_slots)])
        groq_res = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            f"You are a video B-roll editor for {num_clips} scenes. "
                            "Read each scene's script/dialogue and return a JSON array of objects with:\n"
                            "1) 'query': a 2-word English visual noun phrase for stock footage (e.g., 'computer microchip', 'Nvidia GPU', 'server room', 'pouring water', 'money stack', 'smartphone user'). "
                            "CRITICAL: NEVER output the word 'train' (if the script says 'train AI model', output 'supercomputer servers' or 'computer microchip').\n"
                            "2) 'headline': a 2-3 word uppercase fact/stat from that scene (e.g., '60% AI COMPUTE', '₹65 PER HOUR', 'CHIP EXPORT BAN').\n"
                            "Return ONLY valid JSON array."
                        )
                    },
                    {"role": "user", "content": f"Topic: {topic}\n\n{scenes_prompt}"}
                ],
                "temperature": 0.2
            },
            timeout=15
        )
        res_json = groq_res.json()
        if "choices" in res_json:
            raw_kw = res_json["choices"][0]["message"]["content"].strip()
            s_i, e_i = raw_kw.find("["), raw_kw.rfind("]") + 1
            if s_i != -1 and e_i != -1:
                parsed = json.loads(raw_kw[s_i:e_i])
                if isinstance(parsed, list):
                    for idx in range(min(num_clips, len(parsed))):
                        if isinstance(parsed[idx], dict):
                            q_val = str(parsed[idx].get("query", "")).strip()
                            if "train" in q_val.lower():
                                q_val = "supercomputer servers"
                            if q_val:
                                scene_queries[idx]["query"] = q_val
                            h_val = str(parsed[idx].get("headline", "")).strip()
                            if h_val:
                                scene_queries[idx]["headline"] = h_val
        else:
            print("Groq API non-200 response:", res_json)
    except Exception as e:
        print("Groq fallback used:", e)
else:
    print("GROQ_API_KEY not set; using smart script keyword matcher.")

for idx, sq in enumerate(scene_queries):
    print(f"  Scene {idx+1} ({scene_slots[idx]['start']}s-{scene_slots[idx]['end']}s): query='{sq['query']}' | card='{sq['headline']}'")

# 5. Fetch Clean Real Stock Video / Photo (Strict Anti-Train & Anti-Diagram Filter)
BAD_WORDS = (
    "train", "railway", "locomotive", "viaduct", "steam", "station", "railroad",
    "diagram", "chart", "graph", "scheme", "svg", "logo", "icon", "map",
    "screenshot", "vector", "table", "уровень", "схема"
)

def build_scene_broll(query, headline, idx):
    final_clip = f"norm_br_{idx}.mp4"
    raw_vid = f"dl_vid_{idx}.mp4"
    raw_img = f"dl_img_{idx}.jpg"

    # Source 1: Pixabay Stock Video
    if pixabay_key:
        try:
            px = requests.get(
                "https://pixabay.com/api/videos/",
                headers=API_HEADERS,
                params={"key": pixabay_key, "q": query, "safesearch": "true", "per_page": 8},
                timeout=15
            )
            if px.status_code == 200:
                hits = [
                    h for h in px.json().get("hits", [])
                    if not any(b in h.get("tags", "").lower() for b in BAD_WORDS)
                ]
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
                                print(f"  -> Matched Pixabay Video for '{query}'")
                                return final_clip
        except Exception as e:
            print(f"  Pixabay video skip ({query}):", e)

    # Source 2: Pixabay Real Photo -> Ken Burns Motion
    if pixabay_key:
        try:
            px_img = requests.get(
                "https://pixabay.com/api/",
                headers=API_HEADERS,
                params={"key": pixabay_key, "q": query, "image_type": "photo", "safesearch": "true", "per_page": 8},
                timeout=15
            )
            if px_img.status_code == 200:
                hits = [
                    h for h in px_img.json().get("hits", [])
                    if not any(b in h.get("tags", "").lower() for b in BAD_WORDS)
                ]
                if hits:
                    img_url = hits[idx % len(hits)].get("largeImageURL")
                    if img_url:
                        ir = requests.get(img_url, headers=API_HEADERS, timeout=15)
                        if ir.status_code == 200 and len(ir.content) > 25000:
                            with open(raw_img, "wb") as imf:
                                imf.write(ir.content)
                            subprocess.run([
                                "ffmpeg", "-y", "-loop", "1", "-i", raw_img,
                                "-vf", f"scale=1920:-1,zoompan=z='min(zoom+0.002,1.25)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=120:s={broll_w}x{broll_h}:fps=30,format=yuv420p",
                                "-t", "4", "-c:v", "libx264", "-preset", "fast", final_clip
                            ], check=True)
                            print(f"  -> Matched Pixabay Photo for '{query}'")
                            return final_clip
        except Exception as e:
            print(f"  Pixabay photo skip ({query}):", e)

    # Source 3: Wikipedia Lead Photo (Title-focused search so random train pages never match)
    try:
        wp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            headers=API_HEADERS,
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f"intitle:{query}",
                "gsrlimit": 6,
                "prop": "pageimages",
                "piprop": "thumbnail",
                "pithumbsize": 1280,
                "format": "json"
            },
            timeout=15
        )
        if wp.status_code == 200:
            pages = list(wp.json().get("query", {}).get("pages", {}).values())
            for p in pages:
                page_title = p.get("title", "").lower()
                thumb = p.get("thumbnail", {})
                img_url = thumb.get("source", "")
                w_px, h_px = thumb.get("width", 0), thumb.get("height", 0)
                low_url = img_url.lower()
                if (
                    img_url
                    and w_px >= 600
                    and h_px >= 350
                    and any(low_url.endswith(ext) for ext in [".jpg", ".jpeg"])
                    and not any(bad in low_url or bad in page_title for bad in BAD_WORDS)
                ):
                    ir = requests.get(img_url, headers=API_HEADERS, timeout=15)
                    if ir.status_code == 200 and len(ir.content) > 25000:
                        with open(raw_img, "wb") as imf:
                            imf.write(ir.content)
                        subprocess.run([
                            "ffmpeg", "-y", "-loop", "1", "-i", raw_img,
                            "-vf", f"scale=1920:-1,zoompan=z='min(zoom+0.002,1.25)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=120:s={broll_w}x{broll_h}:fps=30,format=yuv420p",
                            "-t", "4", "-c:v", "libx264", "-preset", "fast", final_clip
                        ], check=True)
                        print(f"  -> Matched Wikipedia Photo ({p.get('title')}) for '{query}'")
                        return final_clip
    except Exception as e:
        print(f"  Wikipedia photo skip ({query}):", e)

    # Source 4: Script-Matched Kinetic Stat Card (Uses the exact fact/stat from that scene)
    clean_head = re.sub(r"[^A-Za-z0-9 %₹$+-]+", "", headline).strip().upper()[:24] or "KEY INSIGHT"
    clean_sub = re.sub(r"[^A-Za-z0-9 ]+", "", query).strip().upper()[:28]
    box_h = 210
    box_y = (broll_h - box_h) // 2
    head_sz = 54 if is_long else 46
    sub_sz = 28 if is_long else 24
    vf_card = (
        f"drawbox=x=50:y={box_y}:w={broll_w - 100}:h={box_h}:color=#1e293b@0.95:t=fill,"
        f"drawbox=x=50:y={box_y}:w=16:h={box_h}:color=#38bdf8@1.0:t=fill,"
        f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
        f"text='{clean_head}':fontcolor=#facc15:fontsize={head_sz}:x=(w-text_w)/2:y={box_y + 44},"
        f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
        f"text='{clean_sub}':fontcolor=#e2e8f0:fontsize={sub_sz}:x=(w-text_w)/2:y={box_y + 126},"
        f"format=yuv420p"
    )
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", f"color=c=#090d16:s={broll_w}x{broll_h}:d=4:r=30",
        "-vf", vf_card,
        "-t", "4", "-c:v", "libx264", "-preset", "fast", final_clip
    ], check=True)
    print(f"  -> Generated Script Stat Card: {clean_head}")
    return final_clip

broll_entries = []
for idx, sq in enumerate(scene_queries):
    clip_path = build_scene_broll(sq["query"], sq["headline"], idx)
    if clip_path and os.path.exists(clip_path):
        broll_entries.append((scene_slots[idx]["start"], scene_slots[idx]["end"], clip_path))

# 6. Overlay B-Roll Directly Above Head (Short: top 1080x960 | Long: Full Screen)
if len(broll_entries) > 0 and duration >= 5:
    print(f"5. Overlaying {len(broll_entries)} B-roll clips ({'Full Screen' if is_long else 'Top Half Above Head'})...")
    inputs = ["-i", tight_video]
    for _, _, bf in broll_entries:
        inputs.extend(["-i", bf])

    filter_parts = []
    last_label = "0:v"
    for i, (start_t, end_t, _) in enumerate(broll_entries):
        if end_t > start_t + 0.4:
            filter_parts.append(f"[{i+1}:v]setpts=PTS-STARTPTS+{start_t}/TB[br{i}]")
            filter_parts.append(f"[{last_label}][br{i}]overlay=0:0:enable='between(t,{start_t},{end_t})'[tmp{i}]")
            last_label = f"tmp{i}"

    filter_complex = ";".join(filter_parts)
    subprocess.run([
        "ffmpeg", "-y", *inputs,
        "-filter_complex", filter_complex,
        "-map", f"[{last_label}]", "-map", "0:a?",
        "-t", str(duration),
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-c:a", "aac", broll_composed
    ], check=True)
    working_video = broll_composed
else:
    working_video = tight_video

# 7. Burn Clean Lower-Third English Captions + Loudness Boost
print("6. Burning English captions & exporting final MP4...")
font_size = 13 if is_long else 11
margin_v = 35 if is_long else 45
style = f"FontName=DejaVu Sans,FontSize={font_size},Bold=1,PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BackColour=&H80000000,BorderStyle=3,Outline=2,Alignment=2,MarginV={margin_v}"

subprocess.run([
    "ffmpeg", "-y", "-i", working_video,
    "-vf", f"subtitles={srt_file}:force_style='{style}'",
    "-af", "loudnorm",
    "-c:v", "libx264", "-preset", "fast", "-crf", "22",
    "-c:a", "aac", "-b:a", "128k",
    out_file
], check=True)

# 8. Upload Final Video to GitHub Releases
print("7. Uploading final video to GitHub Releases...")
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

# 9. Notify WordPress Dashboard
requests.post(wp_callback, json={
    "secret": wp_secret,
    "post_id": post_id,
    "edited_url": edited_cdn_url,
    "broll_count": len(broll_entries)
})
print("SUCCESS:", edited_cdn_url)
