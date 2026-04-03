# ============================================================
# FortiPrompt — Local Inference Script (NO COLAB)
# ============================================================

import torch
import torch.nn as nn
import pickle
from transformers import BertTokenizer, BertModel

# =========================
# DEVICE
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# =========================
# MODEL CLASS (SAME AS TRAINING)
# =========================
class BertRNNClassifier(nn.Module):
    def __init__(self, model_name, num_classes, rnn_type="LSTM",
                 hidden_size=128, num_layers=2, bidirectional=True, dropout=0.3):
        super().__init__()

        self.bert = BertModel.from_pretrained(model_name)
        self.rnn_type = rnn_type.upper()
        self.bidirectional = bidirectional

        RNNClass = nn.LSTM if self.rnn_type == "LSTM" else nn.GRU

        self.rnn = RNNClass(
            input_size=self.bert.config.hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0
        )

        rnn_out_dim = hidden_size * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(rnn_out_dim, num_classes)

    def forward(self, input_ids, attention_mask):
        seq_out = self.bert(input_ids=input_ids,
                            attention_mask=attention_mask).last_hidden_state

        if self.rnn_type == "LSTM":
            _, (hidden, _) = self.rnn(seq_out)
        else:
            _, hidden = self.rnn(seq_out)

        if self.bidirectional:
            hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            hidden = hidden[-1]

        return self.fc(self.dropout(hidden))


# =========================
# LOAD MODEL FUNCTION
# =========================
def load_fortiprompt():
    save_dir = r"D:\Users\ASUS\Downloads"   # 👈 YOUR PATH

    ckpt = torch.load(f"{save_dir}/fortiprompt_bert_rnn.pt", map_location=DEVICE)
    cfg = ckpt["config"]

    model = BertRNNClassifier(
        model_name=cfg["model_name"],
        num_classes=ckpt["num_classes"],
        rnn_type=cfg["rnn_type"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        bidirectional=cfg["bidirectional"],
        dropout=cfg["rnn_dropout"]
    ).to(DEVICE)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tokenizer = BertTokenizer.from_pretrained(cfg["model_name"])

    with open(f"{save_dir}/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)

    print("Model loaded successfully")
    print("Classes:", le.classes_)

    return model, tokenizer, le


# =========================
# PREDICT FUNCTION
# =========================
def predict(prompt, model, tokenizer, le):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(inputs["input_ids"], inputs["attention_mask"])
        probs = torch.softmax(outputs, dim=1)

    pred_idx = torch.argmax(probs, dim=1).item()
    confidence = probs[0][pred_idx].item()

    label = le.inverse_transform([pred_idx])[0]

    return label, confidence, probs[0].cpu().numpy()


# =========================
# MAIN LOOP (MANUAL INPUT)
# =========================
if __name__ == "__main__":

    model, tokenizer, le = load_fortiprompt()

    print("\n=== FortiPrompt Detection System ===")

    while True:
        prompt = input("\nEnter prompt (type 'exit' to quit): ")

        if prompt.lower() == "exit":
            print("Exiting...")
            break

        label, confidence, probs = predict(prompt, model, tokenizer, le)

        print("\nPrediction:", label.upper())
        print(f"Confidence: {confidence*100:.2f}%")

        print("\nTop Classes:")
        for i, p in enumerate(probs):
            print(f"{le.classes_[i]:25s} {p:.4f}")