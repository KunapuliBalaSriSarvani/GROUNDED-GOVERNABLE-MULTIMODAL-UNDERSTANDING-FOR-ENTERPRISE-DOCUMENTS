# Deploy for free: Oracle Cloud Always Free + Docker + Cloudflare Tunnel

The result is an always-on HTTPS site on your own domain, with persistent storage, no open ports and no monthly
bill. Setup takes about 45 minutes the first time.

## 1. Create the VM (Oracle Cloud)
1. Sign up at cloud.oracle.com. A card is needed for identity checks; Always Free resources are not charged.
2. Go to **Compute → Instances → Create instance**.
   - Image: **Ubuntu 24.04**.
   - Shape: **VM.Standard.A1.Flex** (Ampere, ARM), **2 OCPU / 12 GB**. This is the whole Always Free allowance;
     do not exceed it.
   - Boot volume: 100 GB. The Always Free allowance is 200 GB in total.
   - Add your SSH public key.
3. If the console says "Out of capacity", try another availability domain or try again later.

## 2. Install Docker
```bash
ssh ubuntu@<vm-ip>
sudo apt-get update && sudo apt-get install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker ubuntu && exit     # log in again so the group applies
```

## 3. Get the code and configure it
```bash
ssh ubuntu@<vm-ip>
git clone https://github.com/KunapuliBalaSriSarvani/GROUNDED-GOVERNABLE-MULTIMODAL-UNDERSTANDING-FOR-ENTERPRISE-DOCUMENTS.git aiml35
cd aiml35
cp .env.example .env
python3 -c "import secrets; print('JWT_SECRET=' + secrets.token_hex(32))" >> .env
nano .env      # optional: LLM_API_KEY (Gemini free key), MMQA_VISION=on, MMQA_ENABLE_DEMO=true for a demo
```

## 4. Create the tunnel (Cloudflare, free)
1. Add your domain to a free Cloudflare account. If you have no domain, use the laptop quick tunnel in
   `LAPTOP_DEMO.md`, or buy a cheap domain.
2. Go to **Zero Trust → Networks → Tunnels → Create tunnel (cloudflared)** and copy the **token**.
3. In the tunnel's **Public hostname** tab, add `docs.yourdomain.com` → service `http://app:8000`.
4. Put the token in `.env`: `CF_TUNNEL_TOKEN=...`

## 5. Start
```bash
docker compose --profile tunnel up -d --build      # first build: about 10 minutes on ARM
docker compose logs -f app                          # wait for "AIML-35 v6.0.0 ready"
```
Open `https://docs.yourdomain.com`. Port 8000 is bound to 127.0.0.1 only. The internet reaches the app through
the tunnel and nothing else, so you do not need to open any Oracle security-list ports.

## 6. Operate
| Task | Command |
| --- | --- |
| Status | `curl -s localhost:8000/api/health` |
| Update to a new version | `git pull && docker compose --profile tunnel up -d --build && docker compose exec app python backend/scripts/reprocess_all.py` |
| Daily backup at 02:30 | `crontab -e` and add `30 2 * * * /home/ubuntu/aiml35/deploy/backup.sh >> /home/ubuntu/aiml35-backups/backup.log 2>&1` |
| Restore a backup | `docker compose down`, extract the archive into the volume (`docker volume inspect aiml35_aiml35-data`), rename `backup.sqlite3` to `mmqa.sqlite3`, then `docker compose up -d` |
| Verify the audit log | Sign in, open **Audit → Verify audit chain** |

## Capacity guide (2 OCPU / 12 GB)
- **RAM.** About 1.5 GB with Whisper `base` and the semantic models loaded. You can switch to
  `WHISPER_MODEL=small` (about 2.5 GB) for better transcripts.
- **Speed.** Text, PDF and image documents are processed in seconds. Audio is transcribed at roughly real-time
  divided by 3 to 5 on 2 ARM cores; a 30-minute meeting takes about 6 to 10 minutes. Uploads return at once and
  finish in the background.
- **Concurrency.** Two ingestion workers by default (`MMQA_INGEST_WORKERS`). Questions are answered in
  milliseconds, so dozens of concurrent users are fine.
