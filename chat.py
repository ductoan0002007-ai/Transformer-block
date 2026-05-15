import torch

# Nhập khẩu công cụ từ các trạm trước
from dataset import prepare_dataset
from model import ToyTransformer

def chat():
    print("1. Đang nạp hệ thống Từ điển...")
    # Lấy lại bộ tokenizer để máy biết cách dịch chữ thành số và ngược lại
    dataset = prepare_dataset()
    src_tokenizer = dataset["src_tokenizer"]
    tgt_tokenizer = dataset["tgt_tokenizer"]

    print("2. Đang lắp ráp Động cơ và tải Trí tuệ...")
    # LƯU Ý CHẾT NGƯỜI: Phải khai báo kích thước khung gầm (d_model, num_heads...) 
    # y hệt như lúc bạn train ở file train.py!
    model = ToyTransformer(
        src_vocab_size=src_tokenizer.vocab_size, 
        tgt_vocab_size=tgt_tokenizer.vocab_size, 
        d_model=64, 
        num_heads=8, 
        d_ff=256
    )

    # 3. Nạp "Linh hồn" (Trọng số đã huấn luyện) vào cỗ máy
    try:
        model.load_state_dict(torch.load("toy_transformer_weights.pth", weights_only=True))
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file 'toy_transformer_weights.pth'. Bạn đã chạy file train.py chưa?")
        return

    # 4. ĐÓNG BĂNG HỆ THỐNG (Cực kỳ quan trọng)
    # Tắt các cơ chế ngẫu nhiên của lúc đi học, đưa máy về trạng thái chạy thực tế ổn định
    model.eval()

    print("\n" + "="*50)
    print("🚀 TOY-TRANSFORMER ĐÃ SẴN SÀNG! (Gõ 'quit' để thoát)")
    print("Thử gõ các câu đã học: I love you, Hello AI, Transformer is great...")
    print("="*50 + "\n")

    # 5. VÒNG LẶP GIAO TIẾP VÔ TẬN
    while True:
        user_input = input("Bạn (Tiếng Anh): ")
        if user_input.lower() == 'quit':
            print("Tạm biệt! Cỗ máy đi ngủ đây.")
            break

        # Băm câu hỏi của bạn thành ID (Không lấy thẻ <START> <END> vì đây là Encoder)
        src_ids = src_tokenizer.encode(user_input, is_target=False)
        # Bọc thêm dấu ngoặc vuông để tạo chiều Batch: Shape [1, seq_len]
        src_tensor = torch.tensor([src_ids]) 

        # Khởi tạo mảng mớm lời cho Decoder, bắt đầu duy nhất bằng thẻ <START>
        tgt_ids = [tgt_tokenizer.word2id["<START>"]]

        print("AI (Tiếng Việt):  ", end="", flush=True)

        # Tắt bộ nhớ Đạo hàm của Adam để tiết kiệm 70% RAM
        with torch.no_grad():
            # Máy tự nói chuyện với chính nó (Autoregressive) tối đa 20 chữ
            for _ in range(20):
                tgt_tensor = torch.tensor([tgt_ids])
                
                # Phóng luồng điện qua mô hình
                logits = model(src_tensor, tgt_tensor)
                
                # Bắt lấy bộ 19 điểm số của TỪ CUỐI CÙNG vừa được nhả ra
                # logits đang có shape [1 (Batch), Chiều_dài_hiện_tại, 19 (Vocab_size)]
                next_word_logits = logits[0, -1, :] 
                
                # Thuật toán Greedy Search: Nhắm mắt lấy từ có % cao nhất
                next_word_id = torch.argmax(next_word_logits).item()
                
                # Nếu bốc trúng thẻ <END>, cỗ máy báo hiệu: "Tôi dịch xong rồi!" -> Cắt luồng!
                if next_word_id == tgt_tokenizer.word2id["<END>"]:
                    break
                    
                # Nối chữ mới đoán được vào mảng để vòng sau nó nhai tiếp
                tgt_ids.append(next_word_id)
                
                # Dịch ngược ID ra chữ tiếng Việt và in thẳng lên màn hình
                word_str = tgt_tokenizer.id2word.get(next_word_id, "<UNK>")
                print(word_str + " ", end="", flush=True)
                
        print("\n") # Xuống dòng chờ câu hỏi mới

if __name__ == "__main__":
    chat()
    