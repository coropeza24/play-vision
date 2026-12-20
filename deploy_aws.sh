#!/usr/bin/env bash
# Play Vision: one-command setup on an AWS Lightsail (or EC2) Ubuntu server.
#
# First time, in the Lightsail browser terminal:
#   sudo apt-get update && sudo apt-get install -y git
#   git clone https://github.com/YOUR-USERNAME/play-vision.git
#   cd play-vision && bash deploy_aws.sh
#
# To update after you change the code on GitHub:
#   cd play-vision && bash deploy_aws.sh
set -euo pipefail
cd "$(dirname "$0")"

# HTTPS: by default the site gets a free address like https://3-22-138-53.sslip.io with a real
# certificate (padlock). If you buy a domain, point it at the server and run:  DOMAIN=yourname.com bash deploy_aws.sh
# Needs the HTTPS (443) port open in Lightsail > Networking > IPv4 firewall.

# Limits for your server (change and rerun this script to apply):
MAX_CLIP_MINUTES="${MAX_CLIP_MINUTES:-30}"     # longest clip someone can analyze
MAX_UPLOAD_MB="${MAX_UPLOAD_MB:-800}"           # largest upload (the 2 GB server can handle about this much)

echo "== 1/5 Swap space (lets a 2 GB server build PyTorch without running out of memory)"
if ! sudo swapon --show | grep -q /swapfile; then
  sudo fallocate -l 4G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile >/dev/null
  sudo swapon /swapfile
  grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

echo "== 2/5 Docker"
if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sudo sh
fi

echo "== 3/5 Latest code"
if [ -d .git ]; then git pull --ff-only || echo "(couldn't pull; building the code that's here)"; fi

echo "== 4/5 Building the app (about 10 minutes the first time)"
sudo docker build -t play-vision .

echo "== 5/5 Starting it"
IP=$(curl -s https://checkip.amazonaws.com || echo "")
DOMAIN="${DOMAIN:-${IP//./-}.sslip.io}"
sudo mkdir -p /srv/play-vision/workspaces /srv/play-vision/caddy
sudo chown -R 1000:1000 /srv/play-vision/workspaces   # the app runs as user 1000 inside the container
sudo docker network create pv-net >/dev/null 2>&1 || true
sudo docker rm -f play-vision caddy >/dev/null 2>&1 || true
sudo docker run -d --name play-vision --restart unless-stopped --network pv-net \
  -e PV_MAX_CLIP_MINUTES="$MAX_CLIP_MINUTES" \
  -e STREAMLIT_SERVER_MAX_UPLOAD_SIZE="$MAX_UPLOAD_MB" \
  -v /srv/play-vision/workspaces:/home/user/app/data/workspaces \
  play-vision >/dev/null

# Caddy: HTTPS in front of the app; gets and renews the certificate by itself
sudo tee /srv/play-vision/Caddyfile >/dev/null <<CADDY
$DOMAIN {
	encode gzip
	reverse_proxy play-vision:7860
}
http:// {
	redir https://$DOMAIN{uri} permanent
}
CADDY
sudo docker run -d --name caddy --restart unless-stopped --network pv-net \
  -p 80:80 -p 443:443 \
  -v /srv/play-vision/Caddyfile:/etc/caddy/Caddyfile:ro \
  -v /srv/play-vision/caddy:/data \
  caddy:2 >/dev/null

echo
echo "Play Vision is starting. In about 30 seconds open:  https://$DOMAIN"
echo "(the old address http://$IP sends people there too)"
echo "Logs:     sudo docker logs -f play-vision      HTTPS logs: sudo docker logs caddy"
echo "Restart:  sudo docker restart play-vision"
echo "Limits:   clips up to $MAX_CLIP_MINUTES min, uploads up to $MAX_UPLOAD_MB MB"
echo "          (change with:  MAX_CLIP_MINUTES=45 MAX_UPLOAD_MB=1000 bash deploy_aws.sh)"
