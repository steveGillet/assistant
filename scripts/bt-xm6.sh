#!/usr/bin/env bash
# Put WF-1000XM6 on Bluetooth audio with both Sound-settings profiles:
#   High Fidelity Playback (A2DP) and Headset Head Unit (HFP, mic).
# Disconnects GMC IntelliLink first (this adapter only does one A2DP sink).
set -euo pipefail
XM6=58:18:62:61:36:C8
GMC=64:D4:BD:F2:FF:66
CARD=bluez_card.58_18_62_61_36_C8

bluetoothctl disconnect "$GMC" >/dev/null 2>&1 || true
sleep 1
bluetoothctl connect "$XM6" >/dev/null || true
sleep 3

profiles() {
  pactl list cards 2>/dev/null | awk '/Name: '"$CARD"'/,/^Card #/' | grep -E 'headset-head-unit|a2dp-sink' || true
}

if ! profiles | grep -q 'headset-head-unit'; then
  echo "Headset profile missing; restarting user audio (earbuds will blip)..."
  systemctl --user restart wireplumber.service
  sleep 2
  bluetoothctl disconnect "$XM6" >/dev/null 2>&1 || true
  sleep 1
  bluetoothctl connect "$XM6" >/dev/null || true
  sleep 4
fi

if ! profiles | grep -q 'headset-head-unit'; then
  echo "Still no handsfree. Run: sudo systemctl restart bluetooth"
  echo "then: $0"
  pactl list cards | awk '/Name: '"$CARD"'/,/^Card #/' | grep -E 'description|Profiles:|Active Profile|a2dp|headset' || true
  exit 1
fi

# Leave A2DP as the playing profile; both options stay listed.
pactl set-card-profile "$CARD" a2dp-sink >/dev/null 2>&1 || true
SINK=$(pactl list short sinks | awk '/bluez_output.58_18_62_61_36_C8/{print $2; exit}')
if [ -n "${SINK:-}" ]; then
  pactl set-default-sink "$SINK"
fi
echo "WF-1000XM6 profiles:"
profiles
echo "Active: $(pactl list cards | awk '/Name: '"$CARD"'/,/^Card #/' | awk -F': ' '/Active Profile/{print $2}')"
echo "In Settings → Sound pick Headset Head Unit when you need the mic."
