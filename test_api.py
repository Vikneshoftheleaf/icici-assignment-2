import os
from dotenv import load_dotenv
from googleapiclient.discovery import build

load_dotenv()
yt = build("youtube", "v3", developerKey=os.getenv("YOUTUBE_API_KEY"))

res = yt.channels().list(
    part="snippet,statistics",
    forHandle=os.getenv("CHANNEL_HANDLE")
).execute()

ch = res["items"][0]
print("Channel:", ch["snippet"]["title"])
print("Videos :", ch["statistics"]["videoCount"])