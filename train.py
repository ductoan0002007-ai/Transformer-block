import torch
import torch.nn as nn
import torch.optim as optim

# Nhập khẩu nguyên liệu và động cơ từ 2 nhà máy trước
from dataset import prepare_dataset
from model import ToyTransformer

def train():
    print("1. Đang nạp nhiên liệu...")
    dataset = prepare_dataset()
    src_data = dataset["src_tensor"]
    tgt_input = dataset["tgt_input"]
    label = dataset["label"]
    
    src_vocab_size = dataset["src_tokenizer"].vocab_size
    tgt_vocab_size = dataset["tgt_tokenizer"].vocab_size
    
    print("2. Đang khởi động Động cơ lõi (Transformer)...")
    # Khởi tạo cỗ máy với kích thước mini cho nhẹ
    model = ToyTransformer(
        src_vocab_size=src_vocab_size, 
        tgt_vocab_size=tgt_vocab_size, 
        d_model=64,       # Thực tế là 512, nhưng data mình bé nên để 64 thôi
        num_heads=8, 
        d_ff=256
    )
    
    # Bật chế độ "Đi học" (Kích hoạt các tính năng training như Dropout nếu có)
    model.train()
    
    # 3. Thuê Giám thị và Thợ máy
    # Giám thị (Ignore index = 0 tức là dặn bà giáo KHÔNG chấm điểm thẻ <PAD>)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0) 
    # Thợ máy Adam
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 100 # Bắt cỗ máy học thuộc lòng cuốn sách 100 lần
    
    print("3. BẮT ĐẦU HUẤN LUYỆN!\n" + "="*30)
    
    for epoch in range(epochs):
        # Reset tay vặn ốc
        optimizer.zero_grad()
        
        # Bước 1: Forward (Chạy luồng dữ liệu)
        # Ném cả cụm Tiếng Anh và Tiếng Việt (mớm lời) vào máy
        logits = model(src=src_data, tgt=tgt_input)
        
        # Bước 2: Ép phẳng ma trận 3D thành 2D để cô giáo chấm điểm
        # logits đang là [Batch, Seq_len, Vocab_size] -> Thành [Batch * Seq_len, Vocab_size]
        logits_flat = logits.contiguous().view(-1, logits.shape[-1])
        # label đang là [Batch, Seq_len] -> Thành [Batch * Seq_len]
        label_flat = label.contiguous().view(-1)
        
        # Bước 3: Tính Loss (Vung gậy)
        loss = loss_fn(logits_flat, label_flat)
        
        # Bước 4: Backward (Truyền nỗi đau về các con ốc)
        loss.backward()
        
        # Bước 5: Vặn ốc
        optimizer.step()
        
        # In ra màn hình mỗi 10 Epoch để xem máy có đang khôn lên không
        if (epoch + 1) % 10 == 0:
            print(f"Kỷ nguyên {epoch + 1:03d}/{epochs} | Sai số (Loss): {loss.item():.4f}")

    print("="*30 + "\n4. HUẤN LUYỆN HOÀN TẤT!")
    
    # 4. Lưu lại trí tuệ (Trọng số) vào file
    torch.save(model.state_dict(), "toy_transformer_weights.pth")
    print("Đã đóng băng và lưu trí tuệ vào file 'toy_transformer_weights.pth'")

if __name__ == "__main__":
    train()