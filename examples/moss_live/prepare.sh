#!/bin/sh
# Local CFR clips. The model and the browser use the same video timeline.
set -eu
if [ "$#" -eq 1 ]; then
    # Keep the source broadcast track local to the player.
    ffmpeg -y -i "$1" -t 39.5 -map 0:v:0 -map 0:a:0 -vf fps=30 \
        -c:v libx264 -preset fast -crf 19 -c:a aac -b:a 192k -movflags +faststart "$(dirname "$0")/durant.mp4"
else
    cd "$(dirname "$0")"
    src=$(mktemp)
    trap 'rm -f "$src"' EXIT
    curl -fLsS https://videos.pexels.com/video-files/7061381/7061381-hd_1920_1080_30fps.mp4 -o "$src"
    # Stop before anyone points at a cup. Only the separate reveal shows the lift.
    ffmpeg -y -ss 6.78 -i "$src" -t 8.42 -an \
        -vf 'trim=duration=7.62,tpad=start_mode=clone:start_duration=0.8,fps=30' \
        -c:v libx264 -preset fast -crf 18 -movflags +faststart cups.mp4
    ffmpeg -y -ss 16.9 -i "$src" -t 2.9 -an -vf fps=30 \
        -c:v libx264 -preset fast -crf 18 -movflags +faststart reveal.mp4
fi
