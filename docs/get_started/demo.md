# A demo across the internet

This page sets up a PersonaPlex demo that callers reach over the public
internet: PersonaPlex on a rented H100, called through the playground
over WebRTC. The setup below is the one that was run, called from a
laptop in another country. It takes about twenty minutes from scratch and
costs about $4.50 an hour while it is up.

```text
browser ──UDP──▶ TURN relay ──TCP──▶ cesium on the GPU
          the internet        one data center
```

A RunPod pod accepts only TCP and HTTP, not UDP, so the call's audio
reaches it through a TURN relay that accepts UDP. **Put the relay in the
same region as the GPU, not near the caller.** The long path across the
internet is then UDP, where a lost packet delays nothing, and the TCP leg
is a few milliseconds inside one region.

## 1. A GPU

A RunPod pod, Secure Cloud, in a data center near your callers. The run
here used `AP-JP-1`, one H100 SXM, 28 vCPUs:

| | |
|---|---|
| Image | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` |
| Container disk | 80 GB |
| Ports | `8000/http` (the playground), `22/tcp` (SSH) |

## 2. A relay in the same region

Any machine with a public address and open UDP works. The run here used
an AWS `t4g.small` in `ap-northeast-1`, Ubuntu 24.04, about $0.03 an
hour. Allow inbound TCP and UDP on 3478 and UDP on 49152-65535. Then:

```bash
sudo apt-get install -y coturn
echo TURNSERVER_ENABLED=1 | sudo tee /etc/default/coturn
```

Write `/etc/turnserver.conf` with the machine's public and private
addresses and a user name and password of your own:

```text
listening-port=3478
external-ip=PUBLIC_IP/PRIVATE_IP
min-port=49152
max-port=65535
fingerprint
lt-cred-mech
user=USER:PASS
realm=cesium
no-tls
no-dtls
no-cli
denied-peer-ip=10.0.0.0-10.255.255.255
denied-peer-ip=172.16.0.0-172.31.255.255
denied-peer-ip=192.168.0.0-192.168.255.255
denied-peer-ip=169.254.0.0-169.254.255.255
```

```bash
sudo systemctl restart coturn
```

## 3. The server and the playground, on the pod

```bash
export PIP_BREAK_SYSTEM_PACKAGES=1 HF_HOME=/workspace/.cache/huggingface
git clone https://github.com/justkyriecai/cesium && cd cesium
pip install -q --ignore-installed cryptography
pip install -q 'cesium-engine[duplex]' -r playground/requirements.txt   # or from the checkout: pip install -e '.[duplex]', with Rust
hf auth login        # PersonaPlex's weights are gated: accept them on Hugging Face first

cesium serve nvidia/personaplex-7b-v1 --host 127.0.0.1 --port 8011 \
  --ice-server 'turn:USER:PASS@RELAY_IP:3478?transport=tcp' &
python playground/app.py --api-base http://127.0.0.1:8011 --host 0.0.0.0 --port 8000 \
  --ice-server stun:RELAY_IP:3478 &
```

Once the weights are downloaded, the server is ready in under a minute.

## 4. Call

Open `https://POD_ID-8000.proxy.runpod.net`, pick a voice, and click
Call. Under the button the page shows which transport the call uses; it
should say WebRTC. When a call ends, the server logs a line for it, where
`slipped` counts the beats the call missed because of its network. In
the run here no call missed more than 2. For comparison, a call from the
same laptop over the WebSocket, through a VPN and an SSH tunnel, missed
676 of its 950.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| The call says WebSocket | No UDP path was found. A VPN, or a proxy in TUN mode, on the laptop may be carrying UDP over TCP itself: turn it off, or let the relay's address bypass it. |
| `address already in use` on 8001 | The RunPod image's nginx uses that port. Serve on another port, as above. |
| `Not logged in` from a script | The image keeps the Hugging Face token under `/workspace`, which only a login shell knows about. Set `HF_HOME` as above. |
| `Cannot uninstall cryptography` | The image's copy is Debian's package. `--ignore-installed cryptography` installs aiortc's version beside it. |

When you are done, terminate both the pod and the relay. A stopped pod
still charges for its disk.
