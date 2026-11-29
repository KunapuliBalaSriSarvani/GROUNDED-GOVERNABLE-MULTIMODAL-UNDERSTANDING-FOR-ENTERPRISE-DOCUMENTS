#!/bin/sh
# Daily backup of the database and uploaded files from the Docker volume. Keeps the last 7 days.
#   crontab -e  ->  30 2 * * * /home/ubuntu/aiml35/deploy/backup.sh >> /home/ubuntu/aiml35-backups/backup.log 2>&1
set -eu
DEST="${BACKUP_DIR:-$HOME/aiml35-backups}"
STAMP=$(date +%Y%m%d-%H%M)
mkdir -p "$DEST"
cd "$(dirname "$0")/.."
# consistent SQLite snapshot even while the app is writing
docker compose exec -T app sqlite3 /data/mmqa.sqlite3 ".backup '/data/backup.sqlite3'"
docker compose exec -T app tar czf - -C /data backup.sqlite3 uploads > "$DEST/aiml35-$STAMP.tar.gz"
docker compose exec -T app rm -f /data/backup.sqlite3
find "$DEST" -name 'aiml35-*.tar.gz' -mtime +7 -delete
echo "$(date) backup written: $DEST/aiml35-$STAMP.tar.gz"
