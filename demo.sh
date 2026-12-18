#!/bin/bash
# BoneVQA demo — một lệnh để chạy hệ thống JF (YOLOv8 + V4 + lớp tin cậy) trên máy này.
#
#   bash ~/Downloads/BONEVQA/demo.sh            khởi động (nếu chưa chạy) và mở trình duyệt
#   bash ~/Downloads/BONEVQA/demo.sh stop       dừng máy chủ demo
#   bash ~/Downloads/BONEVQA/demo.sh status     kiểm tra trạng thái
#   bash ~/Downloads/BONEVQA/demo.sh video      quay lại video demo theo kịch bản (máy chủ phải đang chạy)
#
# Trang demo:              http://127.0.0.1:8021/
# Trang kết quả thử nghiệm: http://127.0.0.1:8021/static/ket_qua.html
set -u
ROOT=/Users/uyen/Downloads/BONEVQA
DEMO=$ROOT/v4_grounded_next/demo_jf
PORT=${BONEVQA_DEMO_PORT:-8021}
URL="http://127.0.0.1:$PORT"
LOG=$DEMO/server.log
PIDFILE=$DEMO/server.pid

# One request of each kind, so the first real question is not slowed by weights that macOS paged out while idle.
warmup() {
  local ex=$DEMO/web/examples
  for q in "Ảnh này có gãy xương không?" "Đây là vùng cơ thể nào?"; do curl -s -m 60 -F "image=@$ex/mau_4.jpg" -F "question=$q" "$URL/api/ask"; done
  for q in "Có u xương không?" "Chẩn đoán có khả năng nhất là gì?"; do curl -s -m 60 -F "image=@$ex/u_BT_IMG000276.jpg" -F "question=$q" "$URL/api/ask"; done
}

healthy() { curl -s -m 3 "$URL/api/health" 2>/dev/null | grep -q '"status":"ok"'; }

start() {
  if healthy; then
    echo "✓ Demo đã chạy sẵn tại $URL"
  else
    if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
      echo "✗ Cổng $PORT đang bị một chương trình khác dùng:"; lsof -nP -iTCP:"$PORT" -sTCP:LISTEN; exit 1
    fi
    echo "… Đang khởi động demo JF (nạp mô hình mất khoảng 20–60 giây). Nhật ký: $LOG"
    nohup bash "$DEMO/run_jf_demo.sh" >"$LOG" 2>&1 &
    echo $! >"$PIDFILE"
    for i in $(seq 1 180); do
      if healthy; then break; fi
      if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo "✗ Máy chủ dừng khi khởi động. 20 dòng cuối của nhật ký:"; tail -20 "$LOG"; exit 1
      fi
      sleep 1
    done
    healthy || { echo "✗ Quá 3 phút mà máy chủ chưa sẵn sàng; xem $LOG"; exit 1; }
    echo "✓ Demo sẵn sàng sau ${i} giây tại $URL"
  fi
  warmup >/dev/null 2>&1 &
  curl -s "$URL/api/health" | python3 -c 'import json,sys; h=json.load(sys.stdin); print("  Mô hình:", h["model"], "· checkpoint", h["checkpoint_sha256"], "·", h["device"])'
  echo "  Trang kết quả thử nghiệm: $URL/static/ket_qua.html"
  [ "${BONEVQA_NO_BROWSER:-0}" = 1 ] || open "$URL/"
}

stop() {
  local pids
  pids=$(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null)
  if [ -z "$pids" ]; then echo "Demo không chạy."; rm -f "$PIDFILE"; return; fi
  # Only stop our own server: the uvicorn process serving demo_jf.
  for p in $pids; do
    if ps -o command= -p "$p" | grep -q 'demo_jf.serve_jf_demo'; then kill "$p"; echo "✓ Đã dừng demo (PID $p)."; else echo "✗ PID $p trên cổng $PORT không phải demo BoneVQA, không dừng."; fi
  done
  rm -f "$PIDFILE"
}

case "${1:-start}" in
  start) start ;;
  stop) stop ;;
  restart) stop; sleep 2; start ;;
  status) if healthy; then echo "✓ Đang chạy tại $URL"; curl -s "$URL/api/health"; echo; else echo "✗ Không chạy"; fi ;;
  video) healthy || BONEVQA_NO_BROWSER=1 start; echo "… Làm nóng mô hình"; warmup >/dev/null 2>&1; shift; node "$DEMO/video/record.mjs" "$@" ;;
  *) sed -n '2,11p' "$0"; exit 1 ;;
esac
