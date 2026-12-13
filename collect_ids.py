import os, json
from dotenv import load_dotenv
from googleapiclient.discovery import build

load_dotenv()
yt = build("youtube", "v3", developerKey=os.getenv("YOUTUBE_API_KEY"))

# 1. Channel -> uploads playlist ID + official video count
res = yt.channels().list(
    part="contentDetails,statistics",
    forHandle=os.getenv("CHANNEL_HANDLE")
).execute()

channel = res["items"][0]
uploads_id = channel["contentDetails"]["relatedPlaylists"]["uploads"]
expected = int(channel["statistics"]["videoCount"])
print("Uploads playlist:", uploads_id)

# 2. Page through the uploads playlist (50 per page)
video_ids, token = [], None
while True:
    r = yt.playlistItems().list(
        part="contentDetails",
        playlistId=uploads_id,
        maxResults=50,
        pageToken=token
    ).execute()

    video_ids += [item["contentDetails"]["videoId"] for item in r["items"]]
    print(f"Collected {len(video_ids)} IDs...", end="\r")

    token = r.get("nextPageToken")
    if not token:
        break

# 3. Remove duplicates, keep order
video_ids = list(dict.fromkeys(video_ids))

# 4. Save
os.makedirs("data", exist_ok=True)
with open("data/video_ids.json", "w") as f:
    json.dump(video_ids, f, indent=2)

print(f"\nFound   : {len(video_ids)}")
print(f"Expected: {expected}")
print(f"Gap     : {expected - len(video_ids)}")