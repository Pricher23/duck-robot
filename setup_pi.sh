#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
PROJECT_DIR="$(pwd)"

echo "== 1. system packages =="
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip libgl1 libglib2.0-0 v4l-utils

echo "== 2. permissions: serial port + camera =="
sudo usermod -aG dialout,video "$USER"

echo "== 3. virtual environment + packages =="
python3 --version
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

echo "== 4. models + tests =="
.venv/bin/python duck_vision/download_models.py
(cd duck_vision && ../.venv/bin/python -m pytest -q tests)

if [ "$1" = "--autostart" ]; then
    PROFILE="${2:-pi4}"
    echo "== 5. autostart service (profile $PROFILE) =="
    sudo tee /etc/systemd/system/duck.service > /dev/null <<EOF
[Unit]
Description=DUCK follower robot (vision + control)
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$PROJECT_DIR/duck_vision
ExecStart=$PROJECT_DIR/.venv/bin/python main.py --profile $PROFILE --mode local --headless
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF
    sudo systemctl daemon-reload
    sudo systemctl enable duck
    echo "Autostart enabled. Logs: journalctl -u duck -f    Stop: sudo systemctl stop duck"
fi

echo
echo "Done. IMPORTANT: log out and back in (or reboot) once so the dialout/video groups apply."
echo "Run:  cd ~/DUCK/duck_vision && ../.venv/bin/python main.py --profile pi4 --mode local --headless"
echo "Then open http://$(hostname -I | awk '{print $1}'):8080/ on your laptop or phone."
