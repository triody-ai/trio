# A demo across the internet

A call is what its caller hears, and a caller is not in the data center.
This is the demo as one was run: PersonaPlex on a rented H100, called from
a laptop in another country, through the playground, over WebRTC. About
twenty minutes from nothing, and about $4.50 an hour while it is up.

```text
browser ──UDP──▶ TURN relay ──TCP──▶ cesium on the GPU
          the internet        one data center
```

A pod takes no UDP (RunPod's take TCP and HTTP alone), so the call comes
in through a relay that does. **The relay goes beside the GPU, not beside
the caller**: the long way is then UDP, where a lost packet holds nothing
up, and the TCP is a few milliseconds inside one region.

## 1. A GPU

A RunPod pod, Secure Cloud, in a data center near your callers (the run
here: `AP-JP-1`, one H100 SXM, 28 vCPUs):

| | |
|---|---|
| Image | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` |
| Container disk | 80 GB |
| Ports | `8000/http` (the playground), `22/tcp` (SSH) |

## 2. A relay in the same region

Any machine with a public address and UDP open will do. The run here: an
AWS `t4g.small` in `ap-northeast-1`, Ubuntu 24.04, about $0.03 an hour.
Let in TCP and UDP 3478 and UDP 49152-65535. Then:

```bash
sudo apt-get install -y coturn
echo TURNSERVER_ENABLED=1 | sudo tee /etc/default/coturn
```

and `/etc/turnserver.conf`, with the machine's public and private
addresses and a user of your own:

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

The server is ready in under a minute once the weights are down.

## 4. Call

Open `https://POD_ID-8000.proxy.runpod.net`, pick a voice, and Call.
Under the button the page says which wire the call is on: it should say
WebRTC. When a call ends, the server's log has a line for it; `slipped`
counts the beats the call missed for its network. The run here: no call
over 2, where a call from the same laptop over the WebSocket, through a
VPN and an SSH tunnel, missed 676 of its 950.

## What gets in the way

| | |
|---|---|
| The call says WebSocket | No way over UDP was found. A VPN or a proxy in TUN mode on the laptop may be carrying UDP itself, over TCP: turn it off, or let the relay's address go direct. |
| `address already in use` on 8001 | The RunPod image's nginx has it. Serve on another port, as above. |
| `Not logged in` from a script | The image keeps the Hugging Face token under `/workspace`, which only a login shell is told: set `HF_HOME` as above. |
| `Cannot uninstall cryptography` | The image's is Debian's. `--ignore-installed cryptography` puts aiortc's beside it. |

When it is over, terminate the pod and the relay. A stopped pod still
pays for its disk.
