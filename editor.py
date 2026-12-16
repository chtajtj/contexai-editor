import os, re, json, wave, socket, subprocess, requests
import numpy as np
from faster_whisper import WhisperModel

# Force IPv4 on GitHub Actions runners
try:
    import urllib3.util.connection as urllib3_cn
    urllib3_cn.allowed_gai_family = lambda: socket.AF_INET
except Exception:
    pass

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    subprocess.run(["pip", "install", "-q", "pillow"], check=True)
    from PIL import Image, ImageDraw, ImageFont

post_id = os.environ["POST_ID"]
topic = os.environ.get("TOPIC", "").strip()[:120]
raw_script_text = os.environ.get("SCRIPT_TEXT", "").strip()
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

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "*/*"
}

def parse_explicit_broll_cues(text):
    tokens = re.split(r"(\[BROLL\s*:\s*[^\]]+\])", text, flags=re.IGNORECASE)
    cues = []
    plain = re.sub(r"\[BROLL\s*:\s*[^\]]+\]", "", text, flags=re.IGNORECASE)
    total_chars = max(1, len(plain))
    char_cursor = 0
    pending_query = None

    for tok in tokens:
        m = re.match(r"^\[BROLL\s*:\s*([^\]]+)\]$", tok.strip(), flags=re.IGNORECASE)
        if m:
            if pending_query is not None:
                cues.append({"query": pending_query, "cue_text": "", "rel_pos": min(0.92, max(0.05, char_cursor / total_chars))})
            pending_query = m.group(1).strip()
        else:
            clean_part = tok.strip()
            if pending_query is not None:
                cues.append({"query": pending_query, "cue_text": clean_part[:220], "rel_pos": min(0.92, max(0.05, char_cursor / total_chars))})
                pending_query = None
            char_cursor += len(clean_part)

    if pending_query is not None:
        cues.append({"query": pending_query, "cue_text": "", "rel_pos": 0.85})
    return cues

explicit_cues = parse_explicit_broll_cues(raw_script_text)
clean_script_text = re.sub(r"\[BROLL\s*:\s*[^\]]+\]", " ", raw_script_text, flags=re.IGNORECASE)
clean_script_text = re.sub(r"\s+", " ", clean_script_text).strip()

is_placeholder_title = topic.lower().startswith("uploaded video") or len(topic) < 3
effective_topic = "" if is_placeholder_title else topic
effective_script = "" if (clean_script_text.lower().startswith("uploaded video") or len(clean_script_text) < 15) else clean_script_text

raw_file = f"raw_{post_id}.mp4"
cfr_file = f"cfr_{post_id}.mp4"
tight_video = f"tight_{post_id}.mp4"
tight_wav = f"tight_audio_{post_id}.wav"
srt_file = f"subs_{post_id}.srt"
broll_composed = f"broll_{post_id}.mp4"
out_file = f"edited_{post_id}.mp4"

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
    subprocess.run([
        "curl", "-4", "-fSL", "--retry", "3",
        "-A", BROWSER_HEADERS["User-Agent"],
        "-o", raw_file, raw_url
    ], check=True)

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

# 2. Waveform-Based Jump-Cut: Remove Pauses (>0.35s) & Isolated Fillers (hmm/ahh)
print("2. Removing pauses & isolated fillers...")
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

if 1 <= len(clean_blocks) <= 60:
    print(f"Jump-cutting into {len(clean_blocks)} speech segments...")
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
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
        "-c:a", "aac", "-b:a", "128k",
        tight_video
    ], check=True)
else:
    tight_video = cfr_file

dur_cmd2 = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", tight_video]
duration = float(subprocess.check_output(dur_cmd2).decode().strip())
print(f"Tightened duration: {duration:.2f}s")

# 3. Fast English Transcription + Groq Script-Aware Polish
print("3. Transcribing & translating speech into English...")
subprocess.run(["ffmpeg", "-y", "-i", tight_video, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tight_wav], check=True)
with wave.open(tight_wav, "rb") as wf:
    frames = wf.readframes(wf.getnframes())
    tight_audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

model = WhisperModel("base", device="cpu", compute_type="int8")
raw_segs, _ = model.transcribe(
    tight_audio_np,
    task="translate",
    beam_size=2,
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
                            "(fixing any Hindi/Hinglish words or phonetic errors using the Script Reference if provided — e.g. 'arabon' means 'billions', not 'Arab'). "
                            "Keep the exact same 'id' numbers and concise length. "
                            "Return ONLY a valid JSON array: [{\"id\": 0, \"text\": \"...\"}]"
                        )
                    },
                    {
                        "role": "user",
                        "content": f"Topic: {effective_topic}\nScript Reference: {effective_script[:1200]}\n\nSegments:\n{json.dumps(seg_payload)}"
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
        print("Caption polish fallback:", e)

full_spoken_transcript = " ".join(s.text.strip() for s in segments).strip()
print("Spoken English Transcript:", full_spoken_transcript[:300])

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

# 4. Topic-Locked Scene & B-Roll Planner (Ignores passing examples/analogies)
def universal_keyword_fallback(text_snippet, fallback_topic):
    stop = {
        "this", "that", "with", "from", "have", "what", "when", "where", "which", "their",
        "about", "there", "these", "those", "would", "could", "should", "into", "just",
        "like", "know", "your", "they", "them", "then", "than", "very", "more", "some",
        "also", "only", "even", "such", "make", "made", "does", "doing", "been", "being",
        "will", "here", "today", "going", "want", "need", "people", "thing", "things",
        "world", "home", "house", "video", "watch", "tell", "talk", "talking", "delhi", "india"
    }
    src = fallback_topic if len(fallback_topic) >= 4 else text_snippet
    words = [w for w in re.findall(r"[A-Za-z]{3,}", src) if w.lower() not in stop]
    q2 = " ".join(words[:2]).lower() if len(words) >= 2 else (words[0].lower() if words else "technology")
    q1 = words[0].lower() if words else "technology"
    head = " ".join(words[:3]).upper() if words else "KEY POINT"
    return q2, q1, [w.lower() for w in words[:5]], head

planned_brolls = []
dynamic_avoid_words = []
topic_domain_tags = []

if len(explicit_cues) > 0:
    print(f"4A. Using {len(explicit_cues)} explicit [BROLL] tags...")
    cue_times = [round(max(0.8, min(duration - 3.8, c["rel_pos"] * duration)), 2) for c in explicit_cues]
    if groq_key and len(segments) > 0:
        try:
            timed_segs = [{"t": round(s.start, 2), "text": s.text.strip()} for s in segments]
            cue_list = [{"id": i, "broll": c["query"], "line": c["cue_text"]} for i, c in enumerate(explicit_cues)]
            align_res = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.1-8b-instant",
                    "messages": [
                        {"role": "system", "content": "Match each script cue 'line' to the timestamp 't' in Spoken Segments where that idea starts. Return ONLY JSON: [{\"id\": 0, \"start_t\": 3.5}]"},
                        {"role": "user", "content": f"Spoken Segments:\n{json.dumps(timed_segs)}\n\nScript Cues:\n{json.dumps(cue_list)}"}
                    ],
                    "temperature": 0.1
                },
                timeout=15
            )
            a_json = align_res.json()
            if "choices" in a_json:
                raw_a = a_json["choices"][0]["message"]["content"].strip()
                s_i, e_i = raw_a.find("["), raw_a.rfind("]") + 1
                if s_i != -1 and e_i != -1:
                    for item in json.loads(raw_a[s_i:e_i]):
                        cid, st_val = int(item.get("id", -1)), float(item.get("start_t", -1))
                        if 0 <= cid < len(cue_times) and 0.0 <= st_val < (duration - 1.0):
                            cue_times[cid] = round(st_val, 2)
        except Exception as e:
            print("Explicit cue alignment fallback:", e)

    last_end = 0.0
    for idx, c in enumerate(explicit_cues):
        st = max(cue_times[idx], last_end + 0.4)
        en = min(duration - 0.3, st + 3.8)
        if en > st + 0.6:
            q_clean = c["query"]
            wq = [w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", q_clean)]
            planned_brolls.append({
                "start": round(st, 2),
                "end": round(en, 2),
                "video_2w": q_clean,
                "video_1w": wq[-1] if wq else q_clean,
                "req_tags": wq,
                "headline": q_clean.upper(),
                "subline": effective_topic.upper()[:28] or "VISUAL CUE"
            })
            topic_domain_tags.extend(wq)
            last_end = en
    detected_topic = effective_topic or explicit_cues[0]["query"]
else:
    print("4B. Topic-Locked Scene Planner (Ignoring passing examples)...")
    num_clips = max(4, min(6, int(duration // 8)))
    interval = duration / (num_clips + 0.5)
    scene_slots = []

    script_words = effective_script.split()
    chunk_len = max(1, len(script_words) // num_clips) if script_words else 0

    for i in range(num_clips):
        start_t = round(max(1.0, interval * (i + 0.6) - 1.5), 2)
        end_t = round(min(duration - 0.5, start_t + 3.7), 2)
        spoken_window = " ".join(
            seg.text.strip() for seg in segments
            if seg.end >= (start_t - 2.2) and seg.start <= (end_t + 2.2)
        ).strip()
        script_slice = " ".join(script_words[i * chunk_len : (i + 1) * chunk_len]).strip() if script_words else ""
        combined_scene = f"Script: {script_slice} | Spoken: {spoken_window}".strip(" |")
        if not script_slice and not spoken_window:
            combined_scene = effective_topic or full_spoken_transcript[:220] or "creative story"
        scene_slots.append({"start": start_t, "end": end_t, "context": combined_scene})

    detected_topic = effective_topic or "technology"
    for idx, s in enumerate(scene_slots):
        q2, q1, rtags, head = universal_keyword_fallback(s["context"], effective_topic)
        planned_brolls.append({
            "start": s["start"],
            "end": s["end"],
            "video_2w": q2,
            "video_1w": q1,
            "req_tags": rtags,
            "headline": head,
            "subline": q2.upper()
        })
        topic_domain_tags.extend(rtags)

    if groq_key:
        try:
            scenes_prompt = "\n".join([f"Scene {i+1}: {s['context'][:320]}" for i, s in enumerate(scene_slots)])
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
                                f"Title Hint: {effective_topic or 'Infer from script/transcript'}\n"
                                f"Full Script: {effective_script[:1200]}\n"
                                f"Full Spoken Transcript: {full_spoken_transcript[:800]}\n\n"
                                "CRITICAL RULE: Identify the ONE overarching main subject ('detected_topic', e.g. 'artificial intelligence', 'stock trading', 'indian street food'). "
                                "NEVER search for passing examples, metaphors, city names, or analogies mentioned inside a sentence (for example, if an AI video says 'Suppose you type capital of India Delhi' or 'billions of sentences', DO NOT search for 'Delhi', 'India', 'city', 'street', 'books', or 'mosque' — every scene MUST still depict AI, chatbots, typing prompts, neural networks, or data!).\n\n"
                                "Return ONLY a valid JSON object:\n"
                                "{\n"
                                "  \"detected_topic\": \"2-3 word main subject\",\n"
                                "  \"topic_tags\": [\"8 lowercase single-word Pixabay tags that strictly belong to this main subject\"],\n"
                                "  \"avoid_words\": [\"6 lowercase words from passing examples/false matches to block\"],\n"
                                f"  \"scenes\": [\n"
                                "    {\n"
                                "      \"video_2w\": \"2-word stock video query strictly depicting the main subject's concept in this scene\",\n"
                                "      \"video_1w\": \"single concrete visual noun for the main subject\",\n"
                                "      \"req_tags\": [\"4 lowercase tags a matching clip MUST have\"],\n"
                                "      \"headline\": \"2-3 word uppercase takeaway from this scene\"\n"
                                "    }\n"
                                "  ]\n"
                                "}"
                            )
                        },
                        {"role": "user", "content": scenes_prompt}
                    ],
                    "temperature": 0.15
                },
                timeout=18
            )
            res_json = groq_res.json()
            if "choices" in res_json:
                raw_kw = res_json["choices"][0]["message"]["content"].strip()
                s_i, e_i = raw_kw.find("{"), raw_kw.rfind("}") + 1
                if s_i != -1 and e_i != -1:
                    parsed = json.loads(raw_kw[s_i:e_i])
                    if isinstance(parsed, dict):
                        dt = str(parsed.get("detected_topic", "")).strip()
                        if dt:
                            detected_topic = dt
                        tt = parsed.get("topic_tags", [])
                        if isinstance(tt, list) and tt:
                            topic_domain_tags = [str(w).lower().strip() for w in tt if len(str(w).strip()) >= 2]
                        av = parsed.get("avoid_words", [])
                        if isinstance(av, list):
                            dynamic_avoid_words = [str(w).lower().strip() for w in av if str(w).strip()]
                        sc_list = parsed.get("scenes", [])
                        for idx in range(min(num_clips, len(sc_list))):
                            if isinstance(sc_list[idx], dict):
                                v2 = str(sc_list[idx].get("video_2w", "")).strip()
                                v1 = str(sc_list[idx].get("video_1w", "")).strip()
                                rt = sc_list[idx].get("req_tags", [])
                                hd = str(sc_list[idx].get("headline", "")).strip()
                                if v2:
                                    planned_brolls[idx]["video_2w"] = v2
                                    planned_brolls[idx]["subline"] = v2.upper()
                                if v1:
                                    planned_brolls[idx]["video_1w"] = v1
                                if isinstance(rt, list) and rt:
                                    planned_brolls[idx]["req_tags"] = [str(x).lower().strip() for x in rt if len(str(x).strip()) >= 2]
                                if hd:
                                    planned_brolls[idx]["headline"] = hd
        except Exception as e:
            print("Groq planner fallback:", e)

topic_domain_tags = list(set(topic_domain_tags + [w.lower() for w in re.findall(r"[A-Za-z]{2,}", detected_topic)]))
print(f"Detected Main Topic: '{detected_topic}' | Domain Tags: {topic_domain_tags}")
for idx, pb in enumerate(planned_brolls):
    print(f"  Scene {idx+1} ({pb['start']}s-{pb['end']}s): 2w='{pb['video_2w']}' | 1w='{pb['video_1w']}' | card='{pb['headline']}'")

# 5. Strictly Tag-Verified Stock Video / Photo / Pillow Card (Never accepts unverified random clips)
TECHNICAL_NOISE_WORDS = ("diagram", "chart", "graph", "scheme", "svg", "logo", "icon", "vector", "table", "screenshot", "greenscreen", "template")
ALL_AVOID_WORDS = tuple(set(TECHNICAL_NOISE_WORDS + tuple(dynamic_avoid_words)))
used_media_ids = set()

def make_ken_burns_from_image(img_path, out_mp4):
    subprocess.run([
        "ffmpeg", "-y", "-loop", "1", "-i", img_path,
        "-vf", f"scale=1920:-1,zoompan=z='min(zoom+0.002,1.25)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=120:s={broll_w}x{broll_h}:fps=30,format=yuv420p",
        "-t", "4", "-c:v", "libx264", "-preset", "ultrafast", out_mp4
    ], check=True)

def filter_strict_hits(hits, req_tags):
    clean = []
    for h in hits:
        if h.get("id") in used_media_ids:
            continue
        tags_str = h.get("tags", "").lower()
        if any(bad in tags_str for bad in ALL_AVOID_WORDS):
            continue
        clean.append(h)

    if not clean:
        return []

    # 1. Must match scene-specific required tags
    if req_tags:
        scene_matched = [h for h in clean if any(rt in h.get("tags", "").lower() for rt in req_tags)]
        if scene_matched:
            return scene_matched

    # 2. Or must match overall locked topic domain tags
    if topic_domain_tags:
        domain_matched = [h for h in clean if any(dt in h.get("tags", "").lower() for dt in topic_domain_tags)]
        if domain_matched:
            return domain_matched

    # 3. Never return unverified off-topic hits
    return []

def try_pixabay_video(query, req_tags, idx, out_mp4):
    if not pixabay_key or not query:
        return False
    raw_vid = f"dl_vid_{idx}.mp4"
    try:
        px = requests.get(
            "https://pixabay.com/api/videos/",
            headers=BROWSER_HEADERS,
            params={"key": pixabay_key, "q": query, "safesearch": "true", "per_page": 15},
            timeout=15
        )
        if px.status_code != 200:
            return False
        hits = filter_strict_hits(px.json().get("hits", []), req_tags)
        if hits:
            pick = hits[0]
            vids = pick.get("videos", {})
            link = (
                vids.get("medium", {}).get("url")
                or vids.get("small", {}).get("url")
                or vids.get("tiny", {}).get("url")
                or vids.get("large", {}).get("url")
            )
            if link:
                vr = requests.get(link, headers=BROWSER_HEADERS, stream=True, timeout=25)
                if vr.status_code == 200:
                    with open(raw_vid, "wb") as bf:
                        for ch in vr.iter_content(chunk_size=8192):
                            if ch:
                                bf.write(ch)
                    if os.path.getsize(raw_vid) > 40000:
                        subprocess.run([
                            "ffmpeg", "-y", "-stream_loop", "-1", "-i", raw_vid,
                            "-t", "4", "-r", "30",
                            "-vf", f"scale={broll_w}:{broll_h}:force_original_aspect_ratio=increase,crop={broll_w}:{broll_h},setsar=1,format=yuv420p",
                            "-an", "-c:v", "libx264", "-preset", "ultrafast", out_mp4
                        ], check=True)
                        used_media_ids.add(pick.get("id"))
                        print(f"  -> Verified Video [{pick.get('tags', '')[:50]}] for '{query}'")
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
            headers=BROWSER_HEADERS,
            params={"key": pixabay_key, "q": query, "image_type": "photo", "safesearch": "true", "per_page": 15},
            timeout=15
        )
        if px_img.status_code == 200:
            hits = filter_strict_hits(px_img.json().get("hits", []), req_tags)
            if hits:
                pick = hits[0]
                img_url = pick.get("largeImageURL")
                if img_url:
                    ir = requests.get(img_url, headers=BROWSER_HEADERS, timeout=15)
                    if ir.status_code == 200 and len(ir.content) > 25000:
                        with open(raw_img, "wb") as imf:
                            imf.write(ir.content)
                        make_ken_burns_from_image(raw_img, out_mp4)
                        used_media_ids.add(pick.get("id"))
                        print(f"  -> Verified Photo [{pick.get('tags', '')[:50]}] for '{query}'")
                        return True
    except Exception as e:
        print(f"  Pixabay photo skip ({query}):", e)
    return False

def generate_pillow_card_mp4(headline, subline, idx, out_mp4):
    card_png = f"card_{idx}.png"
    clean_head = re.sub(r"[^A-Za-z0-9 %$+-]+", "", headline).strip().upper()[:24] or "KEY POINT"
    clean_sub = re.sub(r"[^A-Za-z0-9 ]+", "", subline).strip().upper()[:28]

    img = Image.new("RGB", (broll_w, broll_h), color=(9, 13, 22))
    draw = ImageDraw.Draw(img)

    box_h = 220
    box_y1 = (broll_h - box_h) // 2
    box_y2 = box_y1 + box_h
    draw.rectangle([50, box_y1, broll_w - 50, box_y2], fill=(30, 41, 59))
    draw.rectangle([50, box_y1, broll_w - 50, box_y1 + 10], fill=(56, 189, 248))

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    try:
        head_font = ImageFont.truetype(font_path, 54 if is_long else 46)
        sub_font = ImageFont.truetype(font_path, 28 if is_long else 24)
    except Exception:
        head_font = ImageFont.load_default()
        sub_font = ImageFont.load_default()

    hb = draw.textbbox((0, 0), clean_head, font=head_font)
    hw = hb[2] - hb[0]
    draw.text(((broll_w - hw) // 2, box_y1 + 48), clean_head, fill=(250, 204, 21), font=head_font)

    sb = draw.textbbox((0, 0), clean_sub, font=sub_font)
    sw = sb[2] - sb[0]
    draw.text(((broll_w - sw) // 2, box_y1 + 132), clean_sub, fill=(226, 232, 240), font=sub_font)

    img.save(card_png)
    subprocess.run([
        "ffmpeg", "-y", "-loop", "1", "-i", card_png,
        "-t", "4", "-r", "30",
        "-vf", f"scale={broll_w}:{broll_h},format=yuv420p",
        "-c:v", "libx264", "-preset", "ultrafast", out_mp4
    ], check=True)
    print(f"  -> Generated Topic Takeaway Card: {clean_head}")

def build_broll_clip(pb, idx):
    final_clip = f"norm_br_{idx}.mp4"
    v2 = pb["video_2w"]
    v1 = pb["video_1w"]
    rtags = pb["req_tags"]
    headline = pb["headline"]
    subline = pb["subline"]

    # 1. Scene-specific 2-word verified stock video
    if try_pixabay_video(v2, rtags, idx, final_clip):
        return final_clip
    # 2. Scene-specific 1-word verified stock video
    if v1.lower() != v2.lower() and try_pixabay_video(v1, rtags, idx, final_clip):
        return final_clip
    # 3. Overall locked main topic verified stock video (fetches top 15 distinct clips)
    if detected_topic.lower() not in (v2.lower(), v1.lower()):
        if try_pixabay_video(detected_topic, topic_domain_tags, idx, final_clip):
            return final_clip
    # 4. Topic-verified photo with Ken Burns motion
    if try_pixabay_photo(v2, rtags, idx, final_clip) or try_pixabay_photo(detected_topic, topic_domain_tags, idx, final_clip):
        return final_clip

    # 5. Clean Topic Takeaway Card
    generate_pillow_card_mp4(headline, subline, idx, final_clip)
    return final_clip

broll_entries = []
for idx, pb in enumerate(planned_brolls):
    try:
        clip_path = build_broll_clip(pb, idx)
        if clip_path and os.path.exists(clip_path):
            broll_entries.append((pb["start"], pb["end"], clip_path))
    except Exception as e:
        print(f"  B-roll slot {idx+1} skipped:", e)

# 6. Overlay B-Roll Above Head (Shifts camera down 360px during Short B-roll)
if len(broll_entries) > 0 and duration >= 5:
    print(f"5. Overlaying {len(broll_entries)} verified B-roll clips...")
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
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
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

try:
    subprocess.run([
        "ffmpeg", "-y", "-i", working_video,
        "-vf", f"subtitles={srt_file}:force_style='{style}'",
        "-af", "loudnorm",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k",
        out_file
    ], check=True)
except Exception as sub_err:
    print("Subtitle filter fallback:", sub_err)
    subprocess.run([
        "ffmpeg", "-y", "-i", working_video,
        "-af", "loudnorm",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k",
        out_file
    ], check=True)

# 8. Upload Final Video to GitHub Releases
print("7. Uploading final video to GitHub Releases...")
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

# 9. Notify WordPress Dashboard over IPv4
payload_dict = {
    "secret": wp_secret,
    "post_id": post_id,
    "edited_url": edited_cdn_url,
    "broll_count": len(broll_entries)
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
