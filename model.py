import torch 
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self,d_model,num_heads):
        super().__init__()
        self.num_heads=num_heads
        self.d_head=d_model//num_heads

        self.W_q=nn.Linear(d_model,d_model)
        self.W_k=nn.Linear(d_model,d_model)
        self.W_v=nn.Linear(d_model,d_model)
        self.W_o=nn.Linear(d_model,d_model)

    def forward(self,q_input,k_input,v_input,mask=None):
        batch=q_input.shape[0]
        seq_len_q=q_input.shape[1]
        seq_len_k=k_input.shape[1]
        d_model=q_input.shape[2]

        Q=self.W_q(q_input).view(batch,seq_len_q,self.num_heads,self.d_head).transpose(1,2)
        K=self.W_k(k_input).view(batch,seq_len_k,self.num_heads,self.d_head).transpose(1,2)
        V=self.W_v(v_input).view(batch,seq_len_k,self.num_heads,self.d_head).transpose(1,2)

        scores=torch.matmul(Q,K.transpose(-2,-1))/math.sqrt(self.d_head)

        if mask is not None:
            scores=scores.masked_fill(mask==0,float("-inf"))

        attention_weights=torch.softmax(scores,dim=-1)

        out=attention_weights@V
        out=out.transpose(1,2).contiguous().view(batch,seq_len_q,d_model)

        return self.W_o(out)
    
class FeedForward(nn.Module):
    def __init__(self,d_model,d_ff):
        super().__init__()
        self.brain=nn.Sequential(
            nn.Linear(d_model,d_ff),
            nn.ReLU(),
            nn.Linear(d_ff,d_model)
        )

    def forward(self,x):
        return self.brain(x)
        
class TransformerBlock(nn.Module):
    def __init__(self, d_model, d_ff, num_heads):
        super().__init__()
        self.attention=MultiHeadAttention(d_model, num_heads)
        self.ffn=FeedForward(d_model, d_ff)

        self.norm1=nn.LayerNorm(d_model)
        self.norm2=nn.LayerNorm(d_model)

    def forward(self,x):
        attn_out=self.attention(x,x,x)
        x=self.norm1(x+attn_out)

        ffn_out=self.ffn(x)
        x=self.norm2(x+ffn_out)

        return x

class DecoderBlock(nn.Module):
    def __init__(self,d_model,d_ff,num_heads):
        super().__init__()
        self.masked_self_attention=MultiHeadAttention(d_model,num_heads)
        self.cross_attention=MultiHeadAttention(d_model,num_heads)
        self.ffn=FeedForward(d_model,d_ff)

        self.norm1=nn.LayerNorm(d_model)
        self.norm2=nn.LayerNorm(d_model)
        self.norm3=nn.LayerNorm(d_model)

    def forward(self,x,encoder_out,target_mask):
        # Nhịp 1: Tự đọc lại chính mình (có bịt mắt)
        masked_attn_out=self.masked_self_attention(x,x,x,target_mask)
        x=self.norm1(x+masked_attn_out)

        # Nhịp 2: Bắc cầu sang bản gốc
        cross_attn_out=self.cross_attention(x,encoder_out,encoder_out)
        x=self.norm2(x+cross_attn_out)

        # Nhịp 3: Tự suy luận
        ffn_out=self.ffn(x)
        x=self.norm3(x+ffn_out)

        return x

class PositionalEncoding(nn.Module):
    def __init__(self,d_model,max_len=100):
        super().__init__()
        pe=torch.zeros(max_len,d_model)
        position=torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)
        div_term=torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))
        pe[:,0::2]=torch.sin(position*div_term)
        pe[:,1::2]=torch.cos(position*div_term)
        self.register_buffer("pe",pe.unsqueeze(0))

    def forward(self,x):
        return x+self.pe[:,:x.size(1)]
    
class ToyTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=256, num_heads=8, d_ff=512):
        super().__init__()
        
        # Tủ hồ sơ
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Tháp xử lý (1 tầng)
        self.encoder = TransformerBlock(d_model, d_ff, num_heads)
        self.decoder = DecoderBlock(d_model, d_ff, num_heads)
        
        # Cái Loa
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
    def generate_square_subsequent_mask(self, sz):
        """Tạo mặt nạ Look-ahead hình tam giác cho Decoder"""
        mask = torch.tril(torch.ones(sz, sz))
        mask = mask.view(1, 1, sz, sz)
        return mask

    def forward(self, src, tgt):
        # 1. Chọc Tủ hồ sơ & Gắn mã vạch
        src_emb = self.pos_encoder(self.src_embedding(src))
        tgt_emb = self.pos_encoder(self.tgt_embedding(tgt))
        
        # 2. Đúc Tinh hoa bản gốc
        encoder_out = self.encoder(src_emb)
        
        # 3. Tạo mặt nạ cho Decoder dựa trên độ dài câu dịch
        seq_len_tgt = tgt.shape[1]
        tgt_mask = self.generate_square_subsequent_mask(seq_len_tgt)
        
        # 4. Viết bản dịch
        decoder_out = self.decoder(x=tgt_emb, encoder_out=encoder_out, target_mask=tgt_mask)
        
        # 5. Phóng ra Loa
        logits = self.fc_out(decoder_out)
        
        return logits