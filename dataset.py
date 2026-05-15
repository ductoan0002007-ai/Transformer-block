import torch 
class BasicTokenizier:
    def __init__(self,dataset_text_list):
        self.PAD="<PAD>"
        self.UNK="<UNK>"
        self.START="<START>"
        self.END="<END>"

        self.word2id={self.PAD:0,self.UNK:1,self.START:2,self.END:3}
        self.id2word={0:self.PAD,1:self.UNK,2:self.START,3:self.END}
        idx=4
        for text in dataset_text_list:
            for word in text.split():
                if word not in self.word2id:
                    self.word2id[word]=idx
                    self.id2word[idx]=word
                    idx+=1
        self.vocab_size=len(self.word2id)
    
    def encode(self,text,is_target=False):
        ids=[]

        if is_target:
            ids.append(self.word2id[self.START])
        
        for word in text.split():
            ids.append(self.word2id.get(word,self.word2id[self.UNK]))
        
        if is_target:
            ids.append(self.word2id[self.END])

        return ids
    
    def decode(self,ids):
        words=[self.id2word.get(id,self.UNK) for id in ids]
        return " ".join([word for word in words if word not in [self.PAD,self.START,self.END]])
    
# Bộ dữ liệu tí hon (Giống như cuốn SGK cho cỗ máy)
raw_data = [
("I love you", "Tôi yêu bạn"),
("Hello AI", "Xin chào AI"),
("Transformer is great", "Mô hình rất tuyệt"),
("I learn code", "Tôi học code"),
("AI is the future", "AI là tương lai"),
("Thồn is handsome","Thồn rất đẹp trai")
]

def prepare_dataset():
    # Tách riêng 2 mảng Anh - Việt để xây 2 bộ từ điển riêng biệt
    src_texts=[pair[0] for pair in raw_data]
    tgt_texts=[pair[1] for pair in raw_data]
    
    src_tokenizer = BasicTokenizier(src_texts)
    tgt_tokenizer = BasicTokenizier(tgt_texts)

    # Biến toàn bộ sách giáo khoa thành số
    src_encoded = [src_tokenizer.encode(text, is_target=False) for text in src_texts]
    tgt_encoded = [tgt_tokenizer.encode(text, is_target=True) for text in tgt_texts]

    # Tìm câu dài nhất để lấy chuẩn Padding
    max_src_len = max(len(seq) for seq in src_encoded)
    max_tgt_len = max(len(seq) for seq in tgt_encoded)

    src_tensors=[]
    tgt_inputs=[]
    labels=[]

    for src_seq, tgt_seq in zip(src_encoded, tgt_encoded):
        # 1. TEACHER FORCING: Cắt mảng TRƯỚC
        tgt_in_seq = tgt_seq[:-1] # Bỏ đuôi <END>
        label_seq = tgt_seq[1:]   # Bỏ đầu <START>
        
        # 2. PADDING: Độn số 0 SAU 
        # (Lưu ý: Vì tgt_seq đã bị cắt đi 1 phần tử, nên max_len của nó giờ là max_tgt_len - 1)
        src_padded = src_seq + [src_tokenizer.word2id["<PAD>"]] * (max_src_len - len(src_seq))
        tgt_input = tgt_in_seq + [tgt_tokenizer.word2id["<PAD>"]] * (max_tgt_len - 1 - len(tgt_in_seq))
        label = label_seq + [tgt_tokenizer.word2id["<PAD>"]] * (max_tgt_len - 1 - len(label_seq))

        src_tensors.append(src_padded)
        tgt_inputs.append(tgt_input)
        labels.append(label)

    # Ép kiểu thành Tensor 2D vuông vức của PyTorch
    return {
        "src_tensor": torch.tensor(src_tensors),  # [Batch, Seq_len]
        "tgt_input": torch.tensor(tgt_inputs),    # [Batch, Seq_len - 1]
        "label": torch.tensor(labels),            # [Batch, Seq_len - 1]
        "src_tokenizer": src_tokenizer,
        "tgt_tokenizer": tgt_tokenizer
        }

# Đoạn mã này chỉ chạy khi bạn bấm Run trực tiếp file dataset.py
if __name__ == "__main__":
    dataset = prepare_dataset()
    print("--- KIỂM TRA HỆ THỐNG NẠP NHIÊN LIỆU ---")
    print(f"Kích thước Tủ hồ sơ Tiếng Anh: {dataset['src_tokenizer'].vocab_size} từ")
    print(f"Kích thước Tủ hồ sơ Tiếng Việt: {dataset['tgt_tokenizer'].vocab_size} từ")
    print(f"Hình dáng ma trận Nguồn (src_tensor): {dataset['src_tensor'].shape}")
    print(f"Hình dáng ma trận Mớm lời (tgt_input): {dataset['tgt_input'].shape}")
    print(f"Hình dáng ma trận Đáp án (label): {dataset['label'].shape}")
    
    print("\n--- MỔ XẺ CÂU ĐẦU TIÊN (I love you -> Tôi yêu bạn) ---")
    print("Nguồn (Tiếng Anh):", dataset["src_tensor"][0].tolist())
    print("Mớm lời (tgt_input):", dataset["tgt_input"][0].tolist())
    print("Đáp án (label):     ", dataset["label"][0].tolist())