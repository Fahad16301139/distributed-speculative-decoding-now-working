# Distributed Speculative Decoding

A distributed implementation of speculative decoding using UDP communication between a drafter client and target server.

## 🚀 Overview

This project implements speculative decoding in a distributed setting where:
- **Drafter Client**: Runs Llama 3.2 1B model for fast draft generation
- **Target Server**: Runs Llama 3.2 3B model for draft verification
- **Communication**: UDP-based inter-process communication

## 🏗️ Architecture

### Components

1. **`udp_drafter_client.py`** - Drafter client that generates speculative tokens
2. **`udp_target_server.py`** - Target server that verifies drafts using rejection sampling
3. **`utils/`** - Utility functions for caching and logits processing
4. **`sampling/`** - Reference implementation of speculative decoding

### How It Works

1. **Draft Generation**: Drafter model generates γ speculative tokens
2. **Network Transfer**: Drafts and probabilities sent via UDP to target server
3. **Verification**: Target model runs rejection sampling on embedded drafts
4. **Acceptance**: Accepted drafts are kept, rejected ones trigger fallback to target model
5. **Cache Management**: KV cache is maintained for performance

## 🛠️ Setup

### Prerequisites

- Python 3.8+
- PyTorch
- Transformers (4.55.2+)
- CUDA-compatible GPU (recommended)

### Installation

```bash
# Clone the repository
git clone https://github.com/Fahad16301139/distributed-speculative-decoding-now-working.git
cd distributed-speculative-decoding-now-working

# Install dependencies
pip install torch transformers
```

### Configuration

1. **Set Hugging Face Token**: Set `HUGGING_FACE_HUB_TOKEN` environment variable
2. **Update Server IP**: Modify `SERVER_IP` in `udp_drafter_client.py`
3. **Adjust Ports**: Default port is 5001, change if needed

## 🚀 Usage

### Start Target Server

```bash
python udp_target_server.py
```

### Run Drafter Client

```bash
python udp_drafter_client.py
```

## 📊 Performance

- **Acceptance Rate**: Typically 15-25% (varies by prompt)
- **Speed**: Faster than standard autoregressive generation
- **Quality**: Maintains output quality through rejection sampling

## 🔧 Key Features

- **Proper Rejection Sampling**: Mathematically correct implementation
- **KV Cache Management**: Efficient memory usage
- **Error Handling**: Robust network communication
- **Configurable Parameters**: Adjustable γ (draft count) and max length

## 📁 File Structure

```
├── udp_drafter_client.py      # Main drafter client
├── udp_target_server.py       # Main target server
├── utils/
│   ├── caching.py            # Cache management utilities
│   └── logits_processor.py   # Logits processing utilities
├── sampling/
│   └── speculative_decoding.py # Reference implementation
└── README.md                 # This file
```

## 🎯 Algorithm Details

### Speculative Decoding

1. **Draft Generation**: Generate γ tokens using fast drafter model
2. **Target Verification**: Run target model on embedded drafts
3. **Rejection Sampling**: Accept/reject based on probability ratios
4. **Fallback**: Use target model for rejected positions

### Rejection Sampling

```
fractions = p / q
r = random(0, 1)
accept if r ≤ fractions[token]
```

Where:
- `p` = target model probabilities
- `q` = drafter model probabilities
- `r` = random number for sampling

## 🐛 Troubleshooting

### Common Issues

1. **Cache Pruning Warnings**: Normal for newer Transformers versions
2. **Network Timeouts**: Check server connectivity and firewall settings
3. **CUDA Memory**: Reduce batch size or γ if out of memory

### Debug Mode

Enable debug output by checking server responses in client logs.

## 📈 Future Improvements

- [ ] TCP communication for reliability
- [ ] Multiple drafter models
- [ ] Dynamic γ adjustment
- [ ] Load balancing across servers

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is open source. Please check individual file headers for specific licenses.

## 🙏 Acknowledgments

- Based on the Leviathan speculative decoding implementation
- Uses Meta's Llama 3.2 models
- Built with PyTorch and Transformers libraries