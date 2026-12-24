#!/bin/sh
# Local, silent CFR clips. The model and the browser use the same video timeline.
set -eu
cd "$(dirname "$0")"
if [ "$#" -eq 1 ]; then
    # Local copy of the replay linked in the README, with the same time origin.
    ffmpeg -y -i "$1" -t 18 -an -vf fps=30 -c:v libx264 -preset fast -crf 19 -movflags +faststart durant.mp4
else
    src=$(mktemp)
    trap 'rm -f "$src"' EXIT
    curl -fLsS https://videos.pexels.com/video-files/7061381/7061381-hd_1920_1080_30fps.mp4 -o "$src"
    # Start with the reveal in reverse. Cut the spectator pointing at the cup.
    ffmpeg -y -i "$src" -an -filter_complex \
        '[0:v]split[a][b];[a]trim=start=17.2:end=19.8,setpts=PTS-STARTPTS,reverse[x];[b]trim=start=6.8:end=14.4,setpts=PTS-STARTPTS,reverse[y];[x][y]concat=n=2:v=1:a=0,tpad=stop_mode=clone:stop_duration=1,fps=30' \
        -c:v libx264 -preset fast -crf 18 -movflags +faststart cups.mp4
fi
