import os, json
from dotenv import load_dotenv
from googleapiclient.discovery import build
from tqdm import tqdm

load_dotenv()
yt = build("youtube", "v3", developerKey=os.getenv("YOUTUBE_API_KEY"))

OUT_DIR = "data/raw/metadata"
os.makedirs(OUT_DIR, exist_ok=True)

with open("data/video_ids.json") as f:
    video_ids = json.load(f)

# Skip videos we already saved (so the script can be re-run safely)
todo = [v for v in video_ids if not os.path.exists(f"{OUT_DIR}/{v}.json")]
print(f"Total: {len(video_ids)} | Already saved: {len(video_ids) - len(todo)} | To fetch: {len(todo)}")

missing = []
for i in tqdm(range(0, len(todo), 50), desc="Fetching"):
    batch = todo[i:i + 50]
    r = yt.videos().list(
        part="snippet,contentDetails,statistics",
        id=",".join(batch)
    ).execute()

    returned = set()
    for item in r["items"]:
        returned.add(item["id"])
        with open(f"{OUT_DIR}/{item['id']}.json", "w", encoding="utf-8") as f:
            json.dump(item, f, ensure_ascii=False, indent=2)

    # IDs the API didn't return (deleted / private)
    missing += [v for v in batch if v not in returned]

print(f"\nSaved: {len(os.listdir(OUT_DIR))} files in {OUT_DIR}")
if missing:
    print(f"Not returned by API ({len(missing)}): {missing}")
    with open("data/missing_ids.json", "w") as f:
        json.dump(missing, f)