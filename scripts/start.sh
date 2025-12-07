#!/bin/bash

# --- ĐỊNH NGHĨA MÀU SẮC ---
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

# Kiểm tra xem thư mục venv có tồn tại không
if [ ! -d ".venv" ]; then
    echo -e "${RED}Lỗi: Môi trường ảo chưa được khởi tạo.${NC}"
    echo -e "${YELLOW}👉 Vui lòng chạy './init.sh' trước.${NC}"
    exit 1
fi

# Kích hoạt môi trường ảo
source .venv/bin/activate

# Thông báo bắt đầu
echo -e "${CYAN}Đang khởi động IMDB Success Prediction Pipeline...${NC}"
echo -e "${YELLOW}Mode: $(if [[ "$*" == *"--reload"* ]]; then echo "Force Update"; else echo "Normal Run"; fi)${NC}"
echo "---------------------------------------------------"

# Chạy file main.py và truyền mọi tham số (nếu có) vào python script
# "$@" cho phép bạn gõ: ./start.sh --reload
if python3 main.py "$@"; then
    echo "---------------------------------------------------"
    echo -e "${GREEN}Pipeline chạy thành công!${NC}"
else
    echo "---------------------------------------------------"
    echo -e "${RED}Có lỗi xảy ra trong quá trình chạy Pipeline.${NC}"
    exit 1
fi
