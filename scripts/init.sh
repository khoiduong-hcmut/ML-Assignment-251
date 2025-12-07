#!/bin/bash

# Dừng script nếu có lỗi xảy ra
set -e

# --- ĐỊNH NGHĨA MÀU SẮC ---
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

echo -e "${BLUE}==========================================${NC}"
echo -e "${BLUE}   IMDB PROJECT INITIALIZATION${NC}"
echo -e "${BLUE}==========================================${NC}"

# 1. Kiểm tra Python
echo -e "${CYAN}[Step 1] Kiểm tra môi trường Python...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: Python3 chưa được cài đặt. Vui lòng cài đặt Python 3.8+${NC}"
    exit 1
fi
echo -e "${GREEN}Python3 đã sẵn sàng.${NC}"

# 2. Tạo môi trường ảo (Virtual Environment)
echo -e "\n${CYAN}[Step 2] Cấu hình Virtual Environment...${NC}"
if [ -d "venv" ]; then
    echo -e "${YELLOW}Thư mục 'venv' đã tồn tại. Bỏ qua bước tạo mới.${NC}"
else
    echo -e "Đang tạo môi trường ảo (venv)..."
    python3 -m venv .venv
    echo -e "${GREEN}Tạo venv thành công.${NC}"
fi

# 3. Kích hoạt môi trường và Cài đặt thư viện
echo -e "\n${CYAN}[Step 3] Cài đặt Dependencies...${NC}"
source .venv/bin/activate

# Nâng cấp pip
echo -e "Đang nâng cấp pip..."
pip install --upgrade pip > /dev/null

# Cài đặt dependencies
if [ -f "requirements.txt" ]; then
    echo -e "Đang cài đặt thư viện từ requirements.txt..."
    # Dùng pip install nhưng ẩn output bớt, chỉ hiện lỗi
    if pip install -r requirements.txt; then
        echo -e "${GREEN}Cài đặt thư viện hoàn tất.${NC}"
    else
        echo -e "${RED}Lỗi khi cài đặt thư viện.${NC}"
        exit 1
    fi
else
    echo -e "${RED}Error: Không tìm thấy file requirements.txt${NC}"
    exit 1
fi

# 4. Tạo các thư mục cần thiết
echo -e "\n${CYAN}[Step 4] Khởi tạo cấu trúc thư mục...${NC}"
mkdir -p data features reports modules
echo -e "${GREEN}Cấu trúc thư mục: /data, /features, /reports, /modules đã sẵn sàng.${NC}"

# 5. Cấp quyền thực thi cho start.sh
if [ -f "start.sh" ]; then
    chmod +x start.sh
    echo -e "${GREEN}Đã cấp quyền thực thi cho start.sh${NC}"
fi

echo -e "\n${BLUE}==========================================${NC}"
echo -e "${GREEN}🎉 KHỞI TẠO HOÀN TẤT!${NC}"
echo -e "${YELLOW}👉 Hãy chạy lệnh: ./start.sh để bắt đầu.${NC}"
echo -e "${BLUE}==========================================${NC}"