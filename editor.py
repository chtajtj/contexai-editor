import os, re, json, wave, subprocess, requests
import numpy as np
from faster_whisper import WhisperModel

post_id = os.environ["POST_ID"]
topic = os.environ.get("TOPIC", "").strip()[:120]
script_text = os.environ.get("SCRIPT_TEXT", "").strip()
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
    "User-Agent": "BrolfyAIStudio/2.6 (https://brolfyai.site; admin@brolfyai.site)",
    "Accept": "application/json"
}

is_placeholder_title = topic.lower().startswith("uploaded video") or len(topic) < 4
effective_topic = "" if is_placeholder_title else topic
effective_script = "" if (script_text.lower().startswith("uploaded video") or len(script_text) < 25) else script_text

raw_file = f"raw_{post_id}.mp4"
cfr_file = f"cfr_{post_id}.mp4"
tight_video = f"tight_{post_id}.mp4"
tight_wav = f"tight_audio_{post_id}.wav"
srt_file = f"subs_{post_id}.srt"
broll_composed = f"broll_{post_id}.mp4"
out_file = f"edited_{post_id}.mp4"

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

# 2. Waveform-Based Jump-Cut: Cut Pauses (>0.35s) & Isolated Fillers (hmm/ahh)
print("2. Detecting audio pauses & isolated fillers (hmm/ahh)...")
sil_proc = subprocess.run(
    ["ffmpeg", "-i", cfr_file, "-af", "silencedetect=noise=-32dB:d=0.35", "-f", "null", "-"],
    capture_output=True, text=True
)
sil_log = sil_proc.stderr
sil_starts = [float(m) for m in re.findall(r"silence_start:\s*([0-9.]+)", sil_log)]
sil_ends = [float(m) for m in re.findall(r"silence_end:\s*([0-9.]+)", sil_log)]

silences = []
for i, st in enumerate(sil_starts):
    en = sil_ends[i] if i < len(sil_ends) else raw_duration
    silences.append((st, en))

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
    seg_len = en - st
    if seg_len < 0.36 and 0 < idx < len(speech_blocks) - 1:
        continue
    if not clean_blocks:
        clean_blocks.append([st, en])
    elif st <= clean_blocks[-1][1] + 0.12:
        clean_blocks[-1][1] = max(clean_blocks[-1][1], en)
    else:
        clean_blocks.append([st, en])

if 1 <= len(clean_blocks) <= 55:
    print(f"Cutting video into {len(clean_blocks)} tight speech segments...")
    fc_lines = []
    concat_in = []
    for idx, (st, en) in enumerate(clean_blocks):
        fc_lines.append(f"[0:v]trim=start={st:.3f}:end={en:.3f},setpts=PTS-STARTPTS[v{idx}];")
        fc_lines.append(f"[0:a]atrim=start={st:.3f}:end={en:.3f},asetpts=PTS-STARTPTS[a{idx}];")
        concat_in.append(f"[v{idx}][a{idx}]")
    fc_lines.append(f"{''.join(concat_in)}concat=n={len(clean_blocks)}:v=1:a=1[outv][outa]")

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

# 3. Transcribe & Translate Full Audio into Pure English
print("3. Transcribing & translating full speech into English...")
subprocess.run(["ffmpeg", "-y", "-i", tight_video, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tight_wav], check=True)
with wave.open(tight_wav, "rb") as wf:
    frames = wf.readframes(wf.getnframes())
    tight_audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

model = WhisperModel("small", device="cpu", compute_type="int8")
raw_segs, _ = model.transcribe(
    tight_audio_np,
    task="translate",
    beam_size=5,
    vad_filter=False,
    condition_on_previous_text=False
)
segments = [s for s in raw_segs if s.text.strip()]

if groq_key and len(segments) > 0:
    try:
        seg_payload = [{"id": i, "text": s.text.strip()} for i, s in enumerate(segments)]
        tr_res = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Convert every subtitle segment's 'text' into clean, natural English "
                            "(fixing any Hindi/Hinglish words or phonetic transcription errors). "
                            "Keep the exact same 'id' numbers and concise length. "
                            "Return ONLY a valid JSON array: [{\"id\": 0, \"text\": \"...\"}]"
                        )
                    },
                    {
                        "role": "user",
                        "content": f"Optional Script Reference: {effective_script[:800]}\n\nSegments:\n{json.dumps(seg_payload)}"
                    }
                ],
                "temperature": 0.1
            },
            timeout=15
        )
        tr_json = tr_res.json()
        if "choices" in tr_json:
            raw_out = tr_json["choices"][0]["message"]["content"].strip()
            s_i, e_i = raw_out.find("["), raw_out.rfind("]") + 1
            if s_i != -1 and e_i != -1:
                cleaned_list = json.loads(raw_out[s_i:e_i])
                id_map = {item["id"]: str(item["text"]).strip() for item in cleaned_list if isinstance(item, dict) and "id" in item}
                for i, s in enumerate(segments):
                    if i in id_map and id_map[i]:
                        s.text = id_map[i]
    except Exception as e:
        print("Caption English polish fallback:", e)

full_spoken_transcript = " ".join(s.text.strip() for s in segments).strip()
print("Full Spoken English Transcript:", full_spoken_transcript[:300])

def fmt_time(sec):
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int((sec - int(sec)) * 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

caption_chunks = []
for seg in segments:
    clean_words = [w for w in seg.text.strip().split() if w.lower() not in {"uh", "um", "hmm", "ah", "er"}]
    if not clean_words:
        continue
    total_w = len(clean_words)
    seg_dur = max(0.3, seg.end - seg.start)
    for i in range(0, total_w, 3):
        chunk_words = clean_words[i:i+3]
        txt = " ".join(chunk_words).upper()
        st = seg.start + (i / total_w) * seg_dur
        en = seg.start + (min(total_w, i + 3) / total_w) * seg_dur
        if en > st + 0.08:
            caption_chunks.append((st, en, txt))

with open(srt_file, "w", encoding="utf-8") as srt:
    for i, (st, en, txt) in enumerate(caption_chunks, start=1):
        srt.write(f"{i}\n{fmt_time(st)} --> {fmt_time(en)}\n{txt}\n\n")

# 4. Topic-Locked Scene Director (Prevents random house/universe/metaphor clips)
num_clips = max(4, min(6, int(duration // 8)))
interval = duration / (num_clips + 0.5)
scene_slots = []

script_words = effective_script.split()
chunk_len = max(1, len(script_words) // num_clips) if script_words else 0

for i in range(num_clips):
    start_t = round(max(1.0, interval * (i + 0.6) - 1.5), 2)
    end_t = round(min(duration - 0.5, start_t + 3.6), 2)
    spoken_window = " ".join(
        seg.text.strip() for seg in segments
        if seg.end >= (start_t - 2.2) and seg.start <= (end_t + 2.2)
    ).strip()
    script_slice = " ".join(script_words[i * chunk_len : (i + 1) * chunk_len]).strip() if script_words else ""
    context_str = spoken_window if spoken_window else (script_slice or effective_topic or full_spoken_transcript[:200])
    scene_slots.append({"start": start_t, "end": end_t, "spoken": context_str})

def detect_domain_defaults(combined_text, n_scenes):
    t = combined_text.lower()
    if any(k in t for k in ["ai", "artificial intelligence", "chatgpt", "llm", "gpt", "model", "robot", "chip", "gpu", "nvidia", "software", "code", "coding", "tech"]):
        pool = [
            ("artificial intelligence", "ai", ["ai", "artificial", "technology", "digital", "robot", "computer", "cyber"]),
            ("computer microchip", "microchip", ["chip", "processor", "circuit", "hardware", "technology", "computer", "electronic"]),
            ("coding laptop", "coding", ["code", "coding", "programming", "software", "computer", "screen", "developer"]),
            ("robotic technology", "robot", ["robot", "robotics", "ai", "automation", "futuristic", "technology"]),
            ("data analytics", "data", ["data", "analytics", "network", "digital", "technology", "screen"]),
            ("futuristic interface", "technology", ["technology", "digital", "screen", "interface", "cyber", "hud"])
        ]
        core = "artificial intelligence"
    elif any(k in t for k in ["money", "finance", "stock", "invest", "rupee", "dollar", "business", "startup", "market", "bank", "tax"]):
        pool = [
            ("stock market", "finance", ["stock", "market", "finance", "trading", "chart", "business", "money"]),
            ("counting money", "money", ["money", "cash", "currency", "finance", "business", "bank"]),
            ("business meeting", "business", ["business", "office", "meeting", "startup", "laptop", "finance"]),
            ("financial growth", "investment", ["finance", "growth", "chart", "economy", "business", "money"])
        ]
        core = "finance business"
    elif any(k in t for k in ["health", "fitness", "diet", "doctor", "medical", "workout", "sleep", "brain"]):
        pool = [
            ("medical research", "medical", ["medical", "doctor", "hospital", "science", "health", "lab"]),
            ("healthy lifestyle", "fitness", ["fitness", "workout", "exercise", "health", "running"]),
            ("human brain", "brain", ["brain", "neuroscience", "medical", "mind", "health"])
        ]
        core = "health medical"
    else:
        pool = [
            ("modern technology", "technology", ["technology", "digital", "computer", "screen", "modern"]),
            ("smartphone app", "smartphone", ["smartphone", "mobile", "phone", "screen", "app", "digital"]),
            ("creative studio", "studio", ["studio", "camera", "video", "production", "creative"])
        ]
        core = effective_topic or "modern technology"

    out = []
    for i in range(n_scenes):
        q2, q1, rtags = pool[i % len(pool)]
        out.append({"video_2w": q2, "video_1w": q1, "req_tags": rtags, "headline": q2.upper()})
    return core, out

combined_all = f"{effective_topic} {effective_script} {full_spoken_transcript}"
core_topic, scene_queries = detect_domain_defaults(combined_all, num_clips)

print(f"4. Matching B-rolls to main topic '{core_topic}' (PIXABAY_API_KEY set: {bool(pixabay_key)})...")

if groq_key:
    try:
        scenes_prompt = "\n".join([f"Scene {i+1} ({s['start']}s-{s['end']}s): \"{s['spoken'][:280]}\"" for i, s in enumerate(scene_slots)])
        groq_res = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            f"You are a strict topic-locked B-roll director for a {num_clips}-scene video.\n"
                            f"Topic Hint: {effective_topic or 'Infer from full transcript'}\n"
                            f"Full Transcript: {full_spoken_transcript[:700]}\n\n"
                            "First, identify the SINGLE overarching subject of the video as 'core_topic' (e.g. 'artificial intelligence', 'stock market', 'smartphone camera').\n"
                            "Then, for EACH of the scenes, choose B-roll that STRICTLY illustrates that core_topic AND the specific point in that scene.\n"
                            "CRITICAL RULES:\n"
                            "- IGNORE casual Hindi/Hinglish figure-of-speech words like 'ghar' (house/home), 'duniya' (world/universe), 'log' (people), 'cheez' (thing), or 'baat'. NEVER output 'house', 'home', 'universe', 'galaxy', 'planet', 'earth', 'forest', 'train', or 'skull' unless the entire video is literally about real estate or astronomy.\n"
                            "- Every 'video_2w' and 'video_1w' MUST directly depict the core_topic (e.g. for an AI video: 'artificial intelligence', 'robot hand', 'computer microchip', 'coding screen', 'neural network', 'ai chat').\n"
                            "- Include 'req_tags': 4-6 lowercase single-word tags that a matching stock clip MUST have (e.g. [\"ai\", \"technology\", \"computer\", \"robot\", \"digital\", \"chip\"]).\n"
                            "Return ONLY valid JSON object:\n"
                            "{\"core_topic\": \"...\", \"scenes\": [{\"video_2w\": \"...\", \"video_1w\": \"...\", \"req_tags\": [\"...\"], \"headline\": \"...\"}]}"
                        )
                    },
                    {"role": "user", "content": scenes_prompt}
                ],
                "temperature": 0.15
            },
            timeout=15
        )
        res_json = groq_res.json()
        if "choices" in res_json:
            raw_kw = res_json["choices"][0]["message"]["content"].strip()
            s_i, e_i = raw_kw.find("{"), raw_kw.rfind("}") + 1
            if s_i != -1 and e_i != -1:
                parsed_obj = json.loads(raw_kw[s_i:e_i])
                if isinstance(parsed_obj, dict):
                    ct = str(parsed_obj.get("core_topic", "")).strip()
                    if ct:
                        core_topic = ct
                    sc_list = parsed_obj.get("scenes", [])
                    for idx in range(min(num_clips, len(sc_list))):
                        if isinstance(sc_list[idx], dict):
                            v2 = str(sc_list[idx].get("video_2w", "")).strip()
                            v1 = str(sc_list[idx].get("video_1w", "")).strip()
                            rt = sc_list[idx].get("req_tags", [])
                            hd = str(sc_list[idx].get("headline", "")).strip()
                            if v2:
                                scene_queries[idx]["video_2w"] = v2
                            if v1:
                                scene_queries[idx]["video_1w"] = v1
                            if isinstance(rt, list) and len(rt) > 0:
                                scene_queries[idx]["req_tags"] = [str(x).lower().strip() for x in rt if str(x).strip()]
                            if hd:
                                scene_queries[idx]["headline"] = hd
    except Exception as e:
        print("Groq scene extraction fallback:", e)

print(f"Locked Core Topic: '{core_topic}'")
for idx, sq in enumerate(scene_queries):
    print(f"  Scene {idx+1} ({scene_slots[idx]['start']}s-{scene_slots[idx]['end']}s): 2w='{sq['video_2w']}' | 1w='{sq['video_1w']}' | tags={sq['req_tags']}")

# 5. Tag-Validated Pixabay Video Fetcher (Blocks house/universe/off-topic media & prevents duplicates)
BASE_BAD_WORDS = (
    "house", "home", "apartment", "bedroom", "kitchen", "living room", "architecture", "real estate",
    "universe", "galaxy", "nebula", "cosmos", "planet", "astronomy", "outer space", "milky way",
    "train", "railway", "locomotive", "viaduct", "steam", "station", "railroad",
    "skull", "skeleton", "wedding", "flower", "forest", "waterfall", "beach", "cat", "dog",
    "diagram", "chart", "graph", "scheme", "svg", "logo", "icon", "map", "vector", "table"
)
# Only block words that are NOT part of the video's actual core topic
ACTIVE_BAD_WORDS = tuple(b for b in BASE_BAD_WORDS if b not in core_topic.lower())
used_media_ids = set()

def make_ken_burns_from_image(img_path, out_mp4):
    subprocess.run([
        "ffmpeg", "-y", "-loop", "1", "-i", img_path,
        "-vf", f"scale=1920:-1,zoompan=z='min(zoom+0.002,1.25)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=120:s={broll_w}x{broll_h}:fps=30,format=yuv420p",
        "-t", "4", "-c:v", "libx264", "-preset", "fast", out_mp4
    ], check=True)

def filter_relevant_hits(hits, req_tags):
    clean_hits = []
    for h in hits:
        mid = h.get("id")
        if mid in used_media_ids:
            continue
        tags_str = h.get("tags", "").lower()
        if any(b in tags_str for b in ACTIVE_BAD_WORDS):
            continue
        clean_hits.append(h)

    if not clean_hits:
        return []

    # Prioritize hits whose tags explicitly match the scene's required topic tags
    if req_tags:
        tag_matched = [
            h for h in clean_hits
            if any(rt in h.get("tags", "").lower() for rt in req_tags)
        ]
        if tag_matched:
            return tag_matched

    return clean_hits

def try_pixabay_video(query, req_tags, idx, out_mp4):
    if not pixabay_key or not query:
        return False
    raw_vid = f"dl_vid_{idx}.mp4"
    try:
        px = requests.get(
            "https://pixabay.com/api/videos/",
            headers=API_HEADERS,
            params={"key": pixabay_key, "q": query, "safesearch": "true", "per_page": 10},
            timeout=15
        )
        if px.status_code != 200:
            return False
        hits = filter_relevant_hits(px.json().get("hits", []), req_tags)
        if hits:
            # Always pick the highest-ranked relevant clip (index 0)
            pick = hits[0]
            vids = pick.get("videos", {})
            link = (
                vids.get("medium", {}).get("url")
                or vids.get("small", {}).get("url")
                or vids.get("tiny", {}).get("url")
                or vids.get("large", {}).get("url")
            )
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
                            "-an", "-c:v", "libx264", "-preset", "fast", out_mp4
                        ], check=True)
                        used_media_ids.add(pick.get("id"))
                        print(f"  -> Matched Pixabay Video [{pick.get('tags', '')[:50]}] for '{query}'")
                        return True
    except Exception as e:
        print(f"  Pixabay video skip ({query}):", e)
    return False

def try_pixabay_photo(query, req_tags, idx, out_mp4):
    if not pixabay_key or not query:
        return False
    raw_img = f"dl_px_{idx}.jpg"
    try:
        px_img = requests.get(
            "https://pixabay.com/api/",
            headers=API_HEADERS,
            params={"key": pixabay_key, "q": query, "image_type": "photo", "safesearch": "true", "per_page": 10},
            timeout=15
        )
        if px_img.status_code == 200:
            hits = filter_relevant_hits(px_img.json().get("hits", []), req_tags)
            if hits:
                pick = hits[0]
                img_url = pick.get("largeImageURL")
                if img_url:
                    ir = requests.get(img_url, headers=API_HEADERS, timeout=15)
                    if ir.status_code == 200 and len(ir.content) > 25000:
                        with open(raw_img, "wb") as imf:
                            imf.write(ir.content)
                        make_ken_burns_from_image(raw_img, out_mp4)
                        used_media_ids.add(pick.get("id"))
                        print(f"  -> Matched Pixabay Photo [{pick.get('tags', '')[:50]}] for '{query}'")
                        return True
    except Exception as e:
        print(f"  Pixabay photo skip ({query}):", e)
    return False

def build_scene_broll(sq_obj, idx):
    final_clip = f"norm_br_{idx}.mp4"
    v2 = sq_obj["video_2w"]
    v1 = sq_obj["video_1w"]
    rtags = sq_obj["req_tags"]
    headline = sq_obj["headline"]

    # 1. Try Scene-Specific 2-Word Stock Video
    if try_pixabay_video(v2, rtags, idx, final_clip):
        return final_clip

    # 2. Try Scene-Specific 1-Word Core Noun Stock Video
    if v1.lower() != v2.lower() and try_pixabay_video(v1, rtags, idx, final_clip):
        return final_clip

    # 3. Fallback to Overall Locked Core Topic Stock Video (e.g. 'artificial intelligence')
    if core_topic.lower() not in (v2.lower(), v1.lower()) and try_pixabay_video(core_topic, rtags, idx, final_clip):
        return final_clip

    # 4. Try Topic-Validated Stock Photo with Ken Burns Motion
    if try_pixabay_photo(v2, rtags, idx, final_clip) or try_pixabay_photo(core_topic, rtags, idx, final_clip):
        return final_clip

    # 5. Scene-Matched Kinetic Stat Card
    clean_head = re.sub(r"[^A-Za-z0-9 %₹$+-]+", "", headline).strip().upper()[:24] or "KEY INSIGHT"
    clean_sub = re.sub(r"[^A-Za-z0-9 ]+", "", v2).strip().upper()[:28]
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
    print(f"  -> Generated Scene Stat Card: {clean_head}")
    return final_clip

broll_entries = []
for idx, sq in enumerate(scene_queries):
    clip_path = build_scene_broll(sq, idx)
    if clip_path and os.path.exists(clip_path):
        broll_entries.append((scene_slots[idx]["start"], scene_slots[idx]["end"], clip_path))

# 6. Overlay B-Roll Above Head (Shifts camera down 360px during Short B-roll so eyes stay visible)
if len(broll_entries) > 0 and duration >= 5:
    print(f"5. Overlaying {len(broll_entries)} B-roll clips ({'Full Screen' if is_long else 'Top Half Above Head'})...")
    inputs = ["-i", tight_video]
    valid_entries = [(st, en, bf) for st, en, bf in broll_entries if en > st + 0.4]
    for _, _, bf in valid_entries:
        inputs.extend(["-i", bf])

    if is_long:
        filter_parts = []
        last_label = "0:v"
        for i, (start_t, end_t, _) in enumerate(valid_entries):
            filter_parts.append(f"[{i+1}:v]setpts=PTS-STARTPTS+{start_t}/TB[br{i}]")
            filter_parts.append(f"[{last_label}][br{i}]overlay=0:0:enable='between(t,{start_t},{end_t})'[tmp{i}]")
            last_label = f"tmp{i}"
    else:
        n_valid = len(valid_entries)
        split_labels = "".join([f"[cam{i}]" for i in range(n_valid)])
        filter_parts = [f"[0:v]split={n_valid + 1}[base]{split_labels}"]
        last_label = "base"
        for i, (start_t, end_t, _) in enumerate(valid_entries):
            filter_parts.append(f"[{last_label}][cam{i}]overlay=0:360:enable='between(t,{start_t},{end_t})'[sh{i}]")
            filter_parts.append(f"[{i+1}:v]setpts=PTS-STARTPTS+{start_t}/TB[br{i}]")
            filter_parts.append(f"[sh{i}][br{i}]overlay=0:0:enable='between(t,{start_t},{end_t})'[tmp{i}]")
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
