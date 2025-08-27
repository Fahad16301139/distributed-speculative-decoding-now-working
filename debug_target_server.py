import torch
import socket
import pickle
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.logits_processor import GreedyProcessor

class SimpleTargetServer:
    def __init__(self, port=8888):
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(('', port))
        
        # Load target model
        print("Loading target model...")
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.target = AutoModelForCausalLM.from_pretrained(
            "microsoft/DialoGPT-medium",
            use_safetensors=True
        )
        self.logits_processor = GreedyProcessor()
        print("Target server ready!")

    def handle_request(self, data, client_address):
        """Handle draft verification request"""
        print(f"📥 Received {len(data)} bytes from {client_address}")
        print(f"📥 First 50 bytes: {data[:50]}")
        
        try:
            request = pickle.loads(data)
            print(f"📥 Pickle loaded successfully!")
            print(f"📥 Request keys: {request.keys()}")
            
            # Extract data
            input_ids = torch.tensor(request['input_ids'], dtype=torch.long)
            drafts = request['drafts']
            current_position = request['current_position']
            
            print(f"📥 Data extracted: drafts={drafts}, pos={current_position}")
            
            # Simple fake response for testing
            response = {'n_accepted': 2, 'next_token': 999}
            response_data = pickle.dumps(response)
            self.sock.sendto(response_data, client_address)
            
            print(f"✅ Sent fake response: {response}")
            
        except Exception as e:
            print(f"❌ ERROR: {e}")
            import traceback
            traceback.print_exc()

    def run(self):
        print(f"Server listening on port {self.port}...")
        while True:
            try:
                data, client_address = self.sock.recvfrom(8192)
                print(f"🔥 RAW RECEIVE: {len(data)} bytes from {client_address}")
                self.handle_request(data, client_address)
            except Exception as e:
                print(f"💥 CRASH in main loop: {e}")
                import traceback
                traceback.print_exc()

if __name__ == "__main__":
    server = SimpleTargetServer()
    server.run()
