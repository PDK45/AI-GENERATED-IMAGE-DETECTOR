import torch
import torch.nn as nn
import torchvision.models as models

class CNNRNNClassifier(nn.Module):
    def __init__(self, num_classes=3, hidden_size=512, num_layers=1):
        super(CNNRNNClassifier, self).__init__()

        # CNN backbone (ResNet50 → outputs 2048-dim features)
        base_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        layers = list(base_model.children())[:-1]  # remove last FC
        self.cnn = nn.Sequential(*layers)
        self.cnn_out_features = 2048  # ResNet50 feature size

        # RNN part (input_size must match cnn_out_features)
        self.rnn = nn.LSTM(input_size=self.cnn_out_features,
                           hidden_size=hidden_size,
                           num_layers=num_layers,
                           batch_first=True)

        # Fully connected output
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # CNN feature extraction
        features = self.cnn(x)
        features = features.view(features.size(0), -1)  # [batch, 2048]

        # RNN expects [batch, seq_len, input_size]
        seq = features.unsqueeze(1)  # add sequence length dimension [B,1,2048]
        out, _ = self.rnn(seq)
        out = out[:, -1, :]  # last time step
        out = self.fc(out)
        return out
